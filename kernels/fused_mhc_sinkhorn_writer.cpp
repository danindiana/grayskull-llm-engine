// ============================================================================
// Custom RISC-V Dataflow Kernel (NCRISC / NOC_1):
//   DeepSeek mHC 20-Step Sinkhorn-Knopp Birkhoff-Polytope Writer (arXiv:2512.24880)
//   Writes doubly-stochastic projected 32x32 tiles from CB5 -> DRAM.
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr   = get_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(2);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_out = tt::CBIndex::c_5;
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
