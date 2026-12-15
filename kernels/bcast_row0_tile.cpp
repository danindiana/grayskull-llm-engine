// ============================================================================
// Custom Bare-Metal RISC-V Kernel: Broadcast Row 0 of K_rope [1, n_kv, 32, hd]
// to all 32 rows of K0_bcast [1, n_kv, 32, hd] (runs ONCE at start_pos == 0).
// Enables exact Key-Zero-Centering: K_centered = K_rope - K_0, canceling
// Qwen2.5's ~384 attention logit DC offset on Grayskull's 16-bit BF16 DST!
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

static inline uint32_t tile_elem_off(uint32_t tr, uint32_t tc) {
    uint32_t face = ((tr >> 4) << 1) | (tc >> 4);
    return (face << 8) | ((tr & 15u) << 4) | (tc & 15u);
}

void kernel_main() {
    const uint32_t k_in_addr  = get_arg_val<uint32_t>(0);
    const uint32_t k0_addr    = get_arg_val<uint32_t>(1);
    const uint32_t kvh        = get_arg_val<uint32_t>(2);
    const uint32_t hd         = get_arg_val<uint32_t>(3);

    const uint32_t tile_bytes = 2048;
    const uint32_t hd_tiles   = hd / 32u;

    const InterleavedAddrGenFast<true> s_in  = {k_in_addr, tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_out = {k0_addr,   tile_bytes, DataFormat::Float16_b};

    const uint32_t l1_in  = get_write_ptr(tt::CBIndex::c_0);
    const uint32_t l1_out = get_write_ptr(tt::CBIndex::c_1);

    for (uint32_t dt = 0; dt < hd_tiles; ++dt) {
        uint32_t tid = kvh * hd_tiles + dt;
        noc_async_read_tile(tid, s_in, l1_in + dt * tile_bytes);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* in_p  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_in);
    volatile tt_l1_ptr uint16_t* out_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out);

    for (uint32_t dt = 0; dt < hd_tiles; ++dt) {
        uint16_t row0[32];
        for (uint32_t c = 0; c < 32u; ++c) {
            row0[c] = in_p[(dt << 10) + tile_elem_off(0u, c)];
        }
        for (uint32_t r = 0; r < 32u; ++r) {
            for (uint32_t c = 0; c < 32u; ++c) {
                out_p[(dt << 10) + tile_elem_off(r, c)] = row0[c];
            }
        }
        uint32_t tid = kvh * hd_tiles + dt;
        noc_async_write_tile(tid, s_out, l1_out + dt * tile_bytes);
    }
    noc_async_write_barrier();
}
