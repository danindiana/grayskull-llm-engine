// Custom RISC-V Tensix Reader Kernel: Fused L1 SwiGLU (gate -> CB0, up -> CB1)
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t gate_addr    = get_arg_val<uint32_t>(0);
    const uint32_t up_addr      = get_arg_val<uint32_t>(1);
    const uint32_t start_tile   = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles    = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_gate = tt::CBIndex::c_0;
    constexpr uint32_t cb_up   = tt::CBIndex::c_1;
    const uint32_t tile_bytes  = get_tile_size(cb_gate);
    const DataFormat df        = get_dataformat(cb_gate);

    const InterleavedAddrGenFast<true> s_gate = {
        .bank_base_address = gate_addr,
        .page_size = tile_bytes,
        .data_format = df
    };
    const InterleavedAddrGenFast<true> s_up = {
        .bank_base_address = up_addr,
        .page_size = tile_bytes,
        .data_format = df
    };

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t tid = start_tile + i;
        cb_reserve_back(cb_gate, 1);
        cb_reserve_back(cb_up, 1);
        const uint32_t l1_gate = get_write_ptr(cb_gate);
        const uint32_t l1_up   = get_write_ptr(cb_up);
        noc_async_read_tile(tid, s_gate, l1_gate);
        noc_async_read_tile(tid, s_up,   l1_up);
        noc_async_read_barrier();
        cb_push_back(cb_gate, 1);
        cb_push_back(cb_up, 1);
    }
}
