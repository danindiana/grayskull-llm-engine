// ============================================================================
// grayskull-llm-engine — Custom RISC-V Reader Kernel (BRISC / NoC 0):
//   Phase 2H: Single-Pass Fused L1 Mamba-2 / Gated-DeltaNet State Space
//             Duality (SSD) Recurrent Step + Gated Skip Readout
//   (SERESA arXiv:2612.39043 + SSDi8 arXiv:2608.21952 + DeltaNet 2412.06464)
//
// Fuses ALL 11 SSM recurrence + gated readout operations in ONE L1 pass:
//   H_next = exp(G_log) * H_prev + BX
//   Y_out  = SiLU(Z_gate) * (C_proj * H_next + d_skip * X_skip)
//
// Balanced Dual-NoC Full-Duplex Split (NoC 0 = BRISC: 3 RX + 1 TX):
//   RX: H_prev (CB0), G_log (CB1), BX (CB2)
//   TX: H_next (CB6) (pipelined 1 block behind -> deadlock-free!)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t hprev_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr     = get_arg_val<uint32_t>(1);
    const uint32_t bx_addr    = get_arg_val<uint32_t>(2);
    const uint32_t hnext_addr = get_arg_val<uint32_t>(3);
    const uint32_t start_tile = get_arg_val<uint32_t>(4);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(5);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_hprev = tt::CBIndex::c_0;
    constexpr uint32_t cb_g     = tt::CBIndex::c_1;
    constexpr uint32_t cb_bx    = tt::CBIndex::c_2;
    constexpr uint32_t cb_hnext = tt::CBIndex::c_6;
    constexpr uint32_t BLOCK    = 4u;

    const uint32_t tile_bytes = get_tile_size(cb_hprev);
    const DataFormat df       = get_dataformat(cb_hprev);

    const InterleavedAddrGenFast<true> s_hp = {.bank_base_address = hprev_addr, .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_g  = {.bank_base_address = g_addr,     .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_bx = {.bank_base_address = bx_addr,    .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_hn = {.bank_base_address = hnext_addr, .page_size = tile_bytes, .data_format = df};

    uint32_t out_t = 0;

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        cb_reserve_back(cb_hprev, b);
        cb_reserve_back(cb_g,     b);
        cb_reserve_back(cb_bx,    b);
        uint32_t l1_hp = get_write_ptr(cb_hprev);
        uint32_t l1_g  = get_write_ptr(cb_g);
        uint32_t l1_bx = get_write_ptr(cb_bx);
        for (uint32_t j = 0; j < b; ++j) {
            const uint32_t tid = start_tile + t + j;
            noc_async_read_tile(tid, s_hp, l1_hp);
            noc_async_read_tile(tid, s_g,  l1_g);
            noc_async_read_tile(tid, s_bx, l1_bx);
            l1_hp += tile_bytes;
            l1_g  += tile_bytes;
            l1_bx += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_hprev, b);
        cb_push_back(cb_g,     b);
        cb_push_back(cb_bx,    b);

        if (t > 0) {
            const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
            cb_wait_front(cb_hnext, ob);
            uint32_t l1_ho = get_read_ptr(cb_hnext);
            for (uint32_t j = 0; j < ob; ++j) {
                noc_async_write_tile(start_tile + out_t + j, s_hn, l1_ho);
                l1_ho += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_hnext, ob);
            out_t += ob;
        }
    }

    while (out_t < num_tiles) {
        const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
        cb_wait_front(cb_hnext, ob);
        uint32_t l1_ho = get_read_ptr(cb_hnext);
        for (uint32_t j = 0; j < ob; ++j) {
            noc_async_write_tile(start_tile + out_t + j, s_hn, l1_ho);
            l1_ho += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_hnext, ob);
        out_t += ob;
    }
    noc_async_write_barrier();
}
