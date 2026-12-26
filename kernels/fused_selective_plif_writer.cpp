// ============================================================================
// grayskull-llm-engine — Custom RISC-V Writer Kernel (NCRISC / NoC 1):
//   Full-Duplex Peer for Fused L1 SelectivePLIF Spiking SSM Membrane Step
//   - NoC 1 RX: streams I_t (CB3) + Theta (CB4) in parallel with BRISC!
//   - NoC 1 TX: drains soft-reset V_next (CB7) to DRAM!
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t it_addr     = get_arg_val<uint32_t>(0);
    const uint32_t th_addr     = get_arg_val<uint32_t>(1);
    const uint32_t vout_addr   = get_arg_val<uint32_t>(2);
    const uint32_t tile_offset = get_arg_val<uint32_t>(3);
    const uint32_t num_tiles   = get_arg_val<uint32_t>(4);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_it   = tt::CBIndex::c_3;
    constexpr uint32_t cb_th   = tt::CBIndex::c_4;
    constexpr uint32_t cb_vout = tt::CBIndex::c_7;
    constexpr uint32_t BLOCK   = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_it);
    const DataFormat df       = get_dataformat(cb_it);

    const InterleavedAddrGenFast<true> s_it   = {it_addr,   tile_bytes, df};
    const InterleavedAddrGenFast<true> s_th   = {th_addr,   tile_bytes, df};
    const InterleavedAddrGenFast<true> s_vout = {vout_addr, tile_bytes, df};

    uint32_t out_t = 0;
    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        cb_reserve_back(cb_it, b);
        cb_reserve_back(cb_th, b);
        uint32_t l1_i = get_write_ptr(cb_it);
        uint32_t l1_t = get_write_ptr(cb_th);
        for (uint32_t j = 0; j < b; ++j) {
            noc_async_read_tile(tile_offset + t + j, s_it, l1_i);
            noc_async_read_tile(tile_offset + t + j, s_th, l1_t);
            l1_i += tile_bytes; l1_t += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_it, b);
        cb_push_back(cb_th, b);

        if (t > 0) {
            const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
            cb_wait_front(cb_vout, ob);
            uint32_t l1_v = get_read_ptr(cb_vout);
            for (uint32_t j = 0; j < ob; ++j) {
                noc_async_write_tile(tile_offset + out_t + j, s_vout, l1_v);
                l1_v += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_vout, ob);
            out_t += ob;
        }
    }

    while (out_t < num_tiles) {
        const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
        cb_wait_front(cb_vout, ob);
        uint32_t l1_v = get_read_ptr(cb_vout);
        for (uint32_t j = 0; j < ob; ++j) {
            noc_async_write_tile(tile_offset + out_t + j, s_vout, l1_v);
            l1_v += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_vout, ob);
        out_t += ob;
    }
    noc_async_write_barrier();
}
