// Custom RISC-V Tensix 2D-Torus Hardware Multicast Sender Kernel
// Reads a decode activation vector ONCE from DRAM and broadcasts it to ALL worker cores
// across the 2D Tensix mesh in a single hardware NOC0 multicast sweep!
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t dram_addr       = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles       = get_arg_val<uint32_t>(1);
    const uint32_t mcast_start_x   = get_arg_val<uint32_t>(2);
    const uint32_t mcast_start_y   = get_arg_val<uint32_t>(3);
    const uint32_t mcast_end_x     = get_arg_val<uint32_t>(4);
    const uint32_t mcast_end_y     = get_arg_val<uint32_t>(5);
    const uint32_t num_dests       = get_arg_val<uint32_t>(6);
    const uint32_t sem_id          = get_arg_val<uint32_t>(7);
    const uint32_t iters           = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_id = tt::CBIndex::c_0;
    const uint32_t tile_bytes = get_tile_size(cb_id);
    const DataFormat df = get_dataformat(cb_id);
    const uint32_t l1_buf = get_write_ptr(cb_id);
    const uint32_t sem_addr = get_semaphore(sem_id);
    volatile tt_l1_ptr uint32_t* local_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);

    const InterleavedAddrGenFast<true> s_dram = {
        .bank_base_address = dram_addr,
        .page_size = tile_bytes,
        .data_format = df
    };

    const uint64_t mcast_data_addr = get_noc_multicast_addr(
        mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, l1_buf);
    const uint64_t mcast_sem_addr = get_noc_multicast_addr(
        mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, sem_addr);

    const uint32_t total_bytes = num_tiles * tile_bytes;

    for (uint32_t it = 1; it <= iters; ++it) {
        // 1. Read decode activation vector ONCE from DRAM into local L1
        for (uint32_t t = 0; t < num_tiles; ++t) {
            noc_async_read_tile(t, s_dram, l1_buf + t * tile_bytes);
        }
        noc_async_read_barrier();

        // 2. Single-hop 2D-Torus Hardware Multicast to ALL Tensix cores!
        noc_async_write_multicast(l1_buf, mcast_data_addr, total_bytes, num_dests);
        noc_async_write_barrier();

        // 3. Signal all receivers via multicast semaphore
        *local_sem = it;
        noc_semaphore_set_multicast(sem_addr, mcast_sem_addr, num_dests);
        noc_async_write_barrier();
    }
}
