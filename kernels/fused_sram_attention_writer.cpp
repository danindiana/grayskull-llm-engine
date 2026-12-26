// ============================================================================
// grayskull-llm-engine — Custom RISC-V Writer Kernel (NCRISC / NoC 1):
//   Full-Duplex Peer for Single-Pass Fused L1 Flash-Attention-in-SRAM
//   - NoC 1 RX: caches V[head] in L1 CB2 ONCE per head (parallel with BRISC K^T!)
//   - NoC 1 TX: drains final attended Out_row [Kt] directly to DRAM!
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t v_addr      = get_arg_val<uint32_t>(0);
    const uint32_t out_addr    = get_arg_val<uint32_t>(1);
    const uint32_t start_work  = get_arg_val<uint32_t>(2);
    const uint32_t num_work    = get_arg_val<uint32_t>(3);
    const uint32_t St          = get_arg_val<uint32_t>(4);
    const uint32_t Kt          = get_arg_val<uint32_t>(5);
    if (num_work == 0u || St == 0u || Kt == 0u) return;

    constexpr uint32_t cb_v   = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_7;

    const uint32_t tile_bytes = get_tile_size(cb_v);
    const DataFormat df       = get_dataformat(cb_v);

    const InterleavedAddrGenFast<true> s_v   = {v_addr,   tile_bytes, df};
    const InterleavedAddrGenFast<true> s_out = {out_addr, tile_bytes, df};

    const uint32_t head_v_tiles = St * Kt;
    uint32_t prev_head = 0xFFFFFFFFu;

    for (uint32_t w = 0; w < num_work; ++w) {
        const uint32_t g_row = start_work + w;
        const uint32_t head  = g_row / St;

        // Reload V[head] into L1 CB2 ONLY when transitioning to a new head!
        if (head != prev_head) {
            const uint32_t v_base = head * head_v_tiles;
            cb_reserve_back(cb_v, head_v_tiles);
            uint32_t l1_v = get_write_ptr(cb_v);
            for (uint32_t i = 0; i < head_v_tiles; ++i) {
                noc_async_read_tile(v_base + i, s_v, l1_v);
                l1_v += tile_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_v, head_v_tiles);
            prev_head = head;
        }

        // Drain final attended Out_row [0..Kt-1] directly to DRAM!
        const uint32_t out_base = g_row * Kt;
        cb_wait_front(cb_out, Kt);
        uint32_t l1_o = get_read_ptr(cb_out);
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            noc_async_write_tile(out_base + kt, s_out, l1_o);
            l1_o += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, Kt);
    }
    noc_async_write_barrier();
}
