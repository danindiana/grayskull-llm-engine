// ============================================================================
// grayskull-llm-engine — Custom RISC-V Reader Kernel (BRISC / NoC 0):
//   Single-Pass Fused L1 SelectivePLIF Spiking SSM Membrane Step
//   (NeuronSpark: Selective Spiking State Space Models, arXiv:2603.16148)
//
// Fuses 7 separate operations into ONE Grayskull launch across 8 contiguous CBs:
//   V_pre  = Beta * V_prev + Gain * I_t
//   S_t    = H(V_pre - Theta)             (binary spike in {0, 1})
//   V_next = V_pre - S_t * Theta          (soft reset preserving excess!)
//
// Dual-NoC Full-Duplex Split (BLOCK=8, 16-tile double-buffered CBs):
//   BRISC  (NoC 0): RX V_prev (CB0) + Beta (CB1) + Gain (CB2), TX S_out (CB6)
//   NCRISC (NoC 1): RX I_t    (CB3) + Theta(CB4),              TX V_out (CB7)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t vp_addr     = get_arg_val<uint32_t>(0);
    const uint32_t beta_addr   = get_arg_val<uint32_t>(1);
    const uint32_t gain_addr   = get_arg_val<uint32_t>(2);
    const uint32_t sout_addr   = get_arg_val<uint32_t>(3);
    const uint32_t tile_offset = get_arg_val<uint32_t>(4);
    const uint32_t num_tiles   = get_arg_val<uint32_t>(5);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_vp   = tt::CBIndex::c_0;
    constexpr uint32_t cb_beta = tt::CBIndex::c_1;
    constexpr uint32_t cb_gain = tt::CBIndex::c_2;
    constexpr uint32_t cb_sout = tt::CBIndex::c_6;
    constexpr uint32_t BLOCK   = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_vp);
    const DataFormat df       = get_dataformat(cb_vp);

    const InterleavedAddrGenFast<true> s_vp   = {vp_addr,   tile_bytes, df};
    const InterleavedAddrGenFast<true> s_beta = {beta_addr, tile_bytes, df};
    const InterleavedAddrGenFast<true> s_gain = {gain_addr, tile_bytes, df};
    const InterleavedAddrGenFast<true> s_sout = {sout_addr, tile_bytes, df};

    uint32_t out_t = 0;
    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        cb_reserve_back(cb_vp,   b);
        cb_reserve_back(cb_beta, b);
        cb_reserve_back(cb_gain, b);
        uint32_t l1_v = get_write_ptr(cb_vp);
        uint32_t l1_b = get_write_ptr(cb_beta);
        uint32_t l1_g = get_write_ptr(cb_gain);
        for (uint32_t j = 0; j < b; ++j) {
            noc_async_read_tile(tile_offset + t + j, s_vp,   l1_v);
            noc_async_read_tile(tile_offset + t + j, s_beta, l1_b);
            noc_async_read_tile(tile_offset + t + j, s_gain, l1_g);
            l1_v += tile_bytes; l1_b += tile_bytes; l1_g += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_vp,   b);
        cb_push_back(cb_beta, b);
        cb_push_back(cb_gain, b);

        if (t > 0) {
            const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
            cb_wait_front(cb_sout, ob);
            uint32_t l1_s = get_read_ptr(cb_sout);
            for (uint32_t j = 0; j < ob; ++j) {
                noc_async_write_tile(tile_offset + out_t + j, s_sout, l1_s);
                l1_s += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_sout, ob);
            out_t += ob;
        }
    }

    while (out_t < num_tiles) {
        const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
        cb_wait_front(cb_sout, ob);
        uint32_t l1_s = get_read_ptr(cb_sout);
        for (uint32_t j = 0; j < ob; ++j) {
            noc_async_write_tile(tile_offset + out_t + j, s_sout, l1_s);
            l1_s += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_sout, ob);
        out_t += ob;
    }
    noc_async_write_barrier();
}
