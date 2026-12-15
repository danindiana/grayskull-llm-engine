// ============================================================================
// Custom Bare-Metal RISC-V Kernel: Exact BF16 Tile-Space rotate_half(Q) & rotate_half(K)
// Runs on n_kv parallel Tensix cores (after Qwen3 per-head q_norm / k_norm!).
// Because head_dim / 2 (32 or 64) is an exact multiple of tile width (32),
// every intra-tile (face, r, c) offset is preserved:
//   out_tile[dt]              = -in_tile[dt + half_tiles]  (BF16 sign-bit XOR)
//   out_tile[dt + half_tiles] =  in_tile[dt]
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

static inline void rotate_one_tensor(
    uint32_t in_addr,
    uint32_t out_addr,
    uint32_t kvh,
    uint32_t hd_tiles,
    uint32_t l1_in,
    uint32_t l1_out) {
    const uint32_t tile_bytes = 2048;
    const uint32_t half_tiles = hd_tiles >> 1;
    const InterleavedAddrGenFast<true> s_in  = {in_addr,  tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_out = {out_addr, tile_bytes, DataFormat::Float16_b};

    for (uint32_t dt = 0; dt < hd_tiles; ++dt) {
        noc_async_read_tile(kvh * hd_tiles + dt, s_in, l1_in + dt * tile_bytes);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* in_p  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_in);
    volatile tt_l1_ptr uint16_t* out_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_out);

    for (uint32_t dt = 0; dt < half_tiles; ++dt) {
        uint32_t src_hi = (dt + half_tiles) << 10;
        uint32_t src_lo = dt << 10;
        for (uint32_t i = 0; i < 1024u; ++i) {
            uint16_t b_hi = in_p[src_hi + i];
            out_p[src_lo + i] = ((b_hi & 0x7FFFu) == 0u) ? 0u : static_cast<uint16_t>(b_hi ^ 0x8000u);
            out_p[src_hi + i] = in_p[src_lo + i];
        }
    }

    for (uint32_t dt = 0; dt < hd_tiles; ++dt) {
        noc_async_write_tile(kvh * hd_tiles + dt, s_out, l1_out + dt * tile_bytes);
    }
    noc_async_write_barrier();
}

void kernel_main() {
    const uint32_t q_in_addr  = get_arg_val<uint32_t>(0);
    const uint32_t q_rot_addr = get_arg_val<uint32_t>(1);
    const uint32_t k_in_addr  = get_arg_val<uint32_t>(2);
    const uint32_t k_rot_addr = get_arg_val<uint32_t>(3);
    const uint32_t kvh        = get_arg_val<uint32_t>(4);
    const uint32_t hd         = get_arg_val<uint32_t>(5);

    const uint32_t hd_tiles = hd / 32u;
    const uint32_t l1_in    = get_write_ptr(tt::CBIndex::c_0);
    const uint32_t l1_out   = get_write_ptr(tt::CBIndex::c_1);

    rotate_one_tensor(q_in_addr, q_rot_addr, kvh, hd_tiles, l1_in, l1_out);
    rotate_one_tensor(k_in_addr, k_rot_addr, kvh, hd_tiles, l1_in, l1_out);
}
