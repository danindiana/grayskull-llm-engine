// ============================================================================
// Custom RISC-V Tensix Writer Kernel v3 (NCRISC / NoC 1):
//   Dual-NoC Full-Duplex Peer: reads up (CB1) on NoC 1 RX concurrently with
//   BRISC NoC 0 reading gate (CB0), AND streams out (CB2) on NoC 1 TX!
//   Deadlock-free 1-block pipeline (CBs sized to 16 = 2*BLOCK tiles).
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t up_addr    = get_arg_val<uint32_t>(0);
    const uint32_t out_addr   = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_up  = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_2;
    constexpr uint32_t BLOCK  = 8u;
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const DataFormat df       = get_dataformat(cb_out);

    const InterleavedAddrGenFast<true> s_up = {
        .bank_base_address = up_addr,
        .page_size = tile_bytes,
        .data_format = df
    };
    const InterleavedAddrGenFast<true> s_out = {
        .bank_base_address = out_addr,
        .page_size = tile_bytes,
        .data_format = df
    };

    uint32_t out_t = 0;

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;
        cb_reserve_back(cb_up, b);
        uint32_t l1_up = get_write_ptr(cb_up);
        for (uint32_t j = 0; j < b; ++j) {
            noc_async_read_tile(start_tile + t + j, s_up, l1_up);
            l1_up += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_up, b);

        if (t > 0) {
            const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
            cb_wait_front(cb_out, ob);
            uint32_t l1_out = get_read_ptr(cb_out);
            for (uint32_t j = 0; j < ob; ++j) {
                noc_async_write_tile(start_tile + out_t + j, s_out, l1_out);
                l1_out += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, ob);
            out_t += ob;
        }
    }

    while (out_t < num_tiles) {
        const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
        cb_wait_front(cb_out, ob);
        uint32_t l1_out = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < ob; ++j) {
            noc_async_write_tile(start_tile + out_t + j, s_out, l1_out);
            l1_out += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, ob);
        out_t += ob;
    }
    noc_async_write_barrier();
}
