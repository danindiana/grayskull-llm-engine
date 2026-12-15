// Baseline Unicast DRAM Reader Kernel: Every Tensix core independently reads the decode vector from DRAM
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t dram_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t iters     = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_id = tt::CBIndex::c_0;
    const uint32_t tile_bytes = get_tile_size(cb_id);
    const DataFormat df = get_dataformat(cb_id);
    const uint32_t l1_buf = get_write_ptr(cb_id);

    const InterleavedAddrGenFast<true> s_dram = {
        .bank_base_address = dram_addr,
        .page_size = tile_bytes,
        .data_format = df
    };

    for (uint32_t it = 0; it < iters; ++it) {
        for (uint32_t t = 0; t < num_tiles; ++t) {
            noc_async_read_tile(t, s_dram, l1_buf + t * tile_bytes);
        }
        noc_async_read_barrier();
    }
}
