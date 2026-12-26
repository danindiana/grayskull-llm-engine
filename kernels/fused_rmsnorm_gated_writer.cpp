// ============================================================================
// Custom RISC-V Tensix Writer Kernel (NCRISC / NoC 1):
//   Full-Duplex Peer for Fused L1 RMSNormGated (Qwen3.5 / Gated DeltaNet)
//   - NoC 1 RX: streams gate Z tiles (CB1) in parallel with BRISC Y RX!
//   - NoC 1 TX: drains gated normalized Out tiles (CB6) to DRAM!
//   Uses constant BLOCK=8 CB strides for wraparound safety when Kt % 8 != 0.
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t z_addr       = get_arg_val<uint32_t>(0);
    const uint32_t out_addr     = get_arg_val<uint32_t>(1);
    const uint32_t start_mt     = get_arg_val<uint32_t>(2);
    const uint32_t num_mt_core  = get_arg_val<uint32_t>(3);
    const uint32_t Kt           = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_z   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_6;
    constexpr uint32_t BLOCK  = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_z);
    const DataFormat df       = get_dataformat(cb_z);

    const InterleavedAddrGenFast<true> s_z   = {z_addr,   tile_bytes, df};
    const InterleavedAddrGenFast<true> s_out = {out_addr, tile_bytes, df};

    for (uint32_t m = 0; m < num_mt_core; ++m) {
        const uint32_t row_base = (start_mt + m) * Kt;

        // 1. Stream full row of gate Z tiles into CB1 (overlaps with TRISC Stage 1-3!)
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_reserve_back(cb_z, BLOCK);
            uint32_t l1_z = get_write_ptr(cb_z);
            for (uint32_t j = 0; j < b; ++j) {
                noc_async_read_tile(row_base + kt + j, s_z, l1_z);
                l1_z += tile_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_z, BLOCK);
        }

        // 2. Drain normalized & gated Out tiles for this row to DRAM over NoC 1 TX!
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_wait_front(cb_out, BLOCK);
            uint32_t l1_o = get_read_ptr(cb_out);
            for (uint32_t j = 0; j < b; ++j) {
                noc_async_write_tile(row_base + kt + j, s_out, l1_o);
                l1_o += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, BLOCK);
        }
    }
    noc_async_write_barrier();
}
