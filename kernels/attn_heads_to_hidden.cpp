// ============================================================================
// Custom Bare-Metal RISC-V Kernel: Head-Parallel Attention Output -> Hidden
// Runs across ALL n_q cores in parallel (14 cores for 0.5B, 16 cores for 3B)!
// Each core handles exactly 1 attention head qh -> writes hd_tiles disjoint tiles!
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

static inline uint32_t tile_elem_off(uint32_t tr, uint32_t tc) {
    uint32_t face = ((tr >> 4) << 1) | (tc >> 4);
    return (face << 8) | ((tr & 15u) << 4) | (tc & 15u);
}

void kernel_main() {
    const uint32_t attn_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_arg_val<uint32_t>(1);
    const uint32_t S         = get_arg_val<uint32_t>(2);
    const uint32_t n_q       = get_arg_val<uint32_t>(3);
    const uint32_t n_kv      = get_arg_val<uint32_t>(4);
    const uint32_t hd        = get_arg_val<uint32_t>(5);
    const uint32_t qh        = get_arg_val<uint32_t>(6); // assigned Q head (0..n_q-1)

    const uint32_t tile_bytes = 2048;
    if (n_kv == 0u || n_q < n_kv || hd < 32u || S > 32u) return;
    const uint32_t gqa        = n_q / n_kv;
    if (gqa == 0u || S * gqa > 32u) return;
    const uint32_t kvh        = qh / gqa;
    const uint32_t gh         = qh % gqa;
    const uint32_t hd_tiles   = hd / 32u;

    const InterleavedAddrGenFast<true> s_in  = {attn_addr, tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_out = {out_addr,  tile_bytes, DataFormat::Float16_b};

    const uint32_t l1_in  = get_write_ptr(tt::CBIndex::c_0); // hd_tiles (2 or 4 tiles!)
    const uint32_t l1_out = get_write_ptr(tt::CBIndex::c_1); // hd_tiles

    const uint32_t in_tile_base = kvh * hd_tiles;
    for (uint32_t dt = 0; dt < hd_tiles; ++dt) {
        noc_async_read_tile(in_tile_base + dt, s_in, l1_in + dt * tile_bytes);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* in_p  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_in);
    volatile tt_l1_ptr uint16_t* out_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out);

    uint32_t out_u32 = (hd_tiles * tile_bytes) / 4u;
    volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_out);
    for (uint32_t i = 0; i < out_u32; ++i) zp[i] = 0;

    for (uint32_t s = 0; s < S; ++s) {
        uint32_t src_row = s * gqa + gh;
        for (uint32_t dt = 0; dt < hd_tiles; ++dt) {
            for (uint32_t c = 0; c < 32u; ++c) {
                out_p[(dt << 10) + tile_elem_off(s, c)] = in_p[(dt << 10) + tile_elem_off(src_row, c)];
            }
        }
    }

    const uint32_t out_tile_base = qh * hd_tiles;
    for (uint32_t dt = 0; dt < hd_tiles; ++dt) {
        noc_async_write_tile(out_tile_base + dt, s_out, l1_out + dt * tile_bytes);
    }
    noc_async_write_barrier();
}
