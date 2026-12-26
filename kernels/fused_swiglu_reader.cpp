// ============================================================================
// Custom RISC-V Tensix Reader Kernel v3 (BRISC / NoC 0):
//   Dual-NoC Full-Duplex Split: NoC 0 reads gate (CB0) ONLY;
//   NCRISC NoC 1 reads up (CB1) RX in parallel + writes out (CB2) TX!
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t gate_addr  = get_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_gate = tt::CBIndex::c_0;
    constexpr uint32_t BLOCK   = 8u;
    const uint32_t tile_bytes  = get_tile_size(cb_gate);
    const DataFormat df        = get_dataformat(cb_gate);

    const InterleavedAddrGenFast<true> s_gate = {
        .bank_base_address = gate_addr,
        .page_size = tile_bytes,
        .data_format = df
    };

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;
        cb_reserve_back(cb_gate, b);
        uint32_t l1_gate = get_write_ptr(cb_gate);
        for (uint32_t j = 0; j < b; ++j) {
            noc_async_read_tile(start_tile + t + j, s_gate, l1_gate);
            l1_gate += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_gate, b);
    }
}
