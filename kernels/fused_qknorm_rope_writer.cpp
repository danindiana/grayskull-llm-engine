// ============================================================================
// Custom RISC-V Dataflow Kernel (NCRISC / NOC_1):
//   Single-Pass Fused L1 QK-RMSNorm + RoPE Dual-NoC Sin-Reader + Out-Writer
//
// Overlaps Sin [Kt] reads (into CB2) with 1-row-lagged Out [Kt] writes (from CB8)
// on NOC_1, achieving balanced Dual-NoC bandwidth with BRISC on NOC_0!
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t sin_addr      = get_arg_val<uint32_t>(0);
    const uint32_t out_addr      = get_arg_val<uint32_t>(1);
    const uint32_t start_mt      = get_arg_val<uint32_t>(2);
    const uint32_t num_mt        = get_arg_val<uint32_t>(3);
    const uint32_t Kt            = get_arg_val<uint32_t>(4);
    const uint32_t cos_mod_mt    = get_arg_val<uint32_t>(5);
    const uint32_t start_cos_m   = get_arg_val<uint32_t>(6);
    if (num_mt == 0u || Kt == 0u) return;

    constexpr uint32_t cb_sin = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_8;

    const uint32_t tile_bytes = get_tile_size(cb_sin);
    const DataFormat df = get_dataformat(cb_sin);

    const InterleavedAddrGenFast<true> s_sin = {.bank_base_address = sin_addr, .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_out = {.bank_base_address = out_addr, .page_size = tile_bytes, .data_format = df};

    uint32_t out_tile_base = 0u;
    for (uint32_t m = 0u; m < start_mt; ++m) out_tile_base += Kt;

    uint32_t sin_m = start_cos_m;
    uint32_t sin_tile_base = 0u;
    for (uint32_t m = 0u; m < start_cos_m; ++m) sin_tile_base += Kt;

    uint32_t prev_out_base = out_tile_base;
    for (uint32_t m = 0u; m < num_mt; ++m) {
        cb_reserve_back(cb_sin, Kt);
        const uint32_t sin_dst = get_write_ptr(cb_sin);
        for (uint32_t k = 0u; k < Kt; ++k) {
            noc_async_read_tile(sin_tile_base + k, s_sin, sin_dst + k * tile_bytes);
        }

        // Overlap previous row's DRAM write with current row's Sin DRAM read!
        if (m > 0u) {
            cb_wait_front(cb_out, Kt);
            const uint32_t out_src = get_read_ptr(cb_out);
            for (uint32_t k = 0u; k < Kt; ++k) {
                noc_async_write_tile(prev_out_base + k, s_out, out_src + k * tile_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, Kt);
        }

        noc_async_read_barrier();
        cb_push_back(cb_sin, Kt);

        prev_out_base = out_tile_base;
        out_tile_base += Kt;
        if (++sin_m == cos_mod_mt) {
            sin_m = 0u;
            sin_tile_base = 0u;
        } else {
            sin_tile_base += Kt;
        }
    }

    // Drain final row's output
    cb_wait_front(cb_out, Kt);
    const uint32_t out_src = get_read_ptr(cb_out);
    for (uint32_t k = 0u; k < Kt; ++k) {
        noc_async_write_tile(prev_out_base + k, s_out, out_src + k * tile_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, Kt);
}
