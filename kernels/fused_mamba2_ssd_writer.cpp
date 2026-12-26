// ============================================================================
// grayskull-llm-engine — Custom RISC-V Writer Kernel (NCRISC / NoC 1):
//   Full-Duplex Peer for Phase 2H Fused L1 Mamba-2 SSD Recurrent Step
//
// Balanced Dual-NoC Full-Duplex Split (NoC 1 = NCRISC: 3 RX + 1 TX):
//   RX: C_proj (CB3), X_skip (CB4), Z_gate (CB5)
//   TX: Y_out (CB7) (pipelined 1 block behind -> deadlock-free!)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t c_addr     = get_arg_val<uint32_t>(0);
    const uint32_t x_addr     = get_arg_val<uint32_t>(1);
    const uint32_t z_addr     = get_arg_val<uint32_t>(2);
    const uint32_t y_addr     = get_arg_val<uint32_t>(3);
    const uint32_t start_tile = get_arg_val<uint32_t>(4);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(5);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_c = tt::CBIndex::c_3;
    constexpr uint32_t cb_x = tt::CBIndex::c_4;
    constexpr uint32_t cb_z = tt::CBIndex::c_5;
    constexpr uint32_t cb_y = tt::CBIndex::c_7;
    constexpr uint32_t BLOCK = 4u;

    const uint32_t tile_bytes = get_tile_size(cb_c);
    const DataFormat df       = get_dataformat(cb_c);

    const InterleavedAddrGenFast<true> s_c = {.bank_base_address = c_addr, .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_x = {.bank_base_address = x_addr, .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_z = {.bank_base_address = z_addr, .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_y = {.bank_base_address = y_addr, .page_size = tile_bytes, .data_format = df};

    uint32_t out_t = 0;

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        cb_reserve_back(cb_c, b);
        cb_reserve_back(cb_x, b);
        cb_reserve_back(cb_z, b);
        uint32_t l1_c = get_write_ptr(cb_c);
        uint32_t l1_x = get_write_ptr(cb_x);
        uint32_t l1_z = get_write_ptr(cb_z);
        for (uint32_t j = 0; j < b; ++j) {
            const uint32_t tid = start_tile + t + j;
            noc_async_read_tile(tid, s_c, l1_c);
            noc_async_read_tile(tid, s_x, l1_x);
            noc_async_read_tile(tid, s_z, l1_z);
            l1_c += tile_bytes;
            l1_x += tile_bytes;
            l1_z += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_c, b);
        cb_push_back(cb_x, b);
        cb_push_back(cb_z, b);

        if (t > 0) {
            const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
            cb_wait_front(cb_y, ob);
            uint32_t l1_yo = get_read_ptr(cb_y);
            for (uint32_t j = 0; j < ob; ++j) {
                noc_async_write_tile(start_tile + out_t + j, s_y, l1_yo);
                l1_yo += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_y, ob);
            out_t += ob;
        }
    }

    while (out_t < num_tiles) {
        const uint32_t ob = (num_tiles - out_t < BLOCK) ? (num_tiles - out_t) : BLOCK;
        cb_wait_front(cb_y, ob);
        uint32_t l1_yo = get_read_ptr(cb_y);
        for (uint32_t j = 0; j < ob; ++j) {
            noc_async_write_tile(start_tile + out_t + j, s_y, l1_yo);
            l1_yo += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_y, ob);
        out_t += ob;
    }
    noc_async_write_barrier();
}
