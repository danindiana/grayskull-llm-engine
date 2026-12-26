// ============================================================================
// Custom RISC-V Tensix Writer Kernel (NCRISC / NoC 1):
//   Full-Duplex Peer for Fused L1 Residual-Add + RMSNorm (arXiv:2606.09879)
//   - NoC 1 RX: streams residual R tiles (CB1) in parallel with BRISC X RX!
//   - NoC 1 TX: streams normalized output Y_out (CB7) to DRAM!
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t r_addr       = get_arg_val<uint32_t>(0);
    const uint32_t yout_addr    = get_arg_val<uint32_t>(1);
    const uint32_t start_mt     = get_arg_val<uint32_t>(2);
    const uint32_t num_mt_core  = get_arg_val<uint32_t>(3);
    const uint32_t Kt           = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_r    = tt::CBIndex::c_1;
    constexpr uint32_t cb_yout = tt::CBIndex::c_7;
    constexpr uint32_t BLOCK   = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_r);
    const DataFormat df       = get_dataformat(cb_r);

    const InterleavedAddrGenFast<true> s_r    = {r_addr,    tile_bytes, df};
    const InterleavedAddrGenFast<true> s_yout = {yout_addr, tile_bytes, df};

    for (uint32_t m = 0; m < num_mt_core; ++m) {
        const uint32_t row_base = (start_mt + m) * Kt;

        // 1. Stream entire row of residual R tiles into CB1 (wraparound-safe BLOCK stride!)
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_reserve_back(cb_r, BLOCK);
            uint32_t l1_r = get_write_ptr(cb_r);
            for (uint32_t j = 0; j < b; ++j) {
                noc_async_read_tile(row_base + kt + j, s_r, l1_r);
                l1_r += tile_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_r, BLOCK);
        }

        // 2. Drain normalized Y_out tiles for this row to DRAM over NoC 1 TX!
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_wait_front(cb_yout, BLOCK);
            uint32_t l1_yo = get_read_ptr(cb_yout);
            for (uint32_t j = 0; j < b; ++j) {
                noc_async_write_tile(row_base + kt + j, s_yout, l1_yo);
                l1_yo += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_yout, BLOCK);
        }
    }
    noc_async_write_barrier();
}
