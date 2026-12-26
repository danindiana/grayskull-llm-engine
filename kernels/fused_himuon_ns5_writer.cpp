// ============================================================================
// Custom RISC-V Dataflow Kernel (NCRISC / NOC_1):
//   Single-Pass Fused L1 Hierarchical Muon (HiMuon) 5-Step Quintic Newton-Schulz
//   Polar Orthogonalizer Writer (arXiv:2606.27216, arXiv:2606.27153)
//
// Writes orthogonalized 32x32 polar factors X_5 from CB7 -> DRAM (1 single tile
// write per 44 fused L1 ops & 15 FPU matrix multiplies!).
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr   = get_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(2);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_out = tt::CBIndex::c_7;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const DataFormat df = get_dataformat(cb_out);
    const InterleavedAddrGenFast<true> s_out = {.bank_base_address = out_addr, .page_size = tile_bytes, .data_format = df};

    for (uint32_t i = 0u; i < num_tiles; ++i) {
        cb_wait_front(cb_out, 1u);
        noc_async_write_tile(start_tile + i, s_out, get_read_ptr(cb_out));
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1u);
    }
}
