// ============================================================================
// Custom Bare-Metal RISC-V Kernel v2: Zero-Copy + 32-Bit Packed rotate_half
// Runs on n_kv parallel Tensix cores (after Qwen3 per-head q_norm / k_norm!).
// Because head_dim / 2 (32 or 64) is an exact multiple of tile width (32):
//   - Positive half out_tile[dt + half_tiles] = in_tile[dt]:
//       ZERO RV32 CPU COPY! Streamed directly from l1_in to DRAM via NoC!
//   - Negated half out_tile[dt] = -in_tile[dt + half_tiles]:
//       32-bit word-packed sign-bit XOR (2 BF16 elems/word, 2x fewer loads!)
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

    // 1. Immediately dispatch zero-copy NoC writes for positive half (overlaps RV32 XOR!)
    for (uint32_t dt = 0; dt < half_tiles; ++dt) {
        noc_async_write_tile(kvh * hd_tiles + dt + half_tiles, s_out, l1_in + dt * tile_bytes);
    }

    // 2. 32-bit word-packed BF16 sign-bit negation for upper half (512 words/tile vs 1024 u16)
    const uint32_t* in_w = reinterpret_cast<const uint32_t*>(l1_in);
    uint32_t* out_w      = reinterpret_cast<uint32_t*>(l1_out);

    for (uint32_t dt = 0; dt < half_tiles; ++dt) {
        const uint32_t src_hi = (dt + half_tiles) << 9; // 512 u32 words per 2048B tile
        const uint32_t dst_lo = dt << 9;
        for (uint32_t i = 0; i < 512u; ++i) {
            uint32_t w = in_w[src_hi + i];
            uint32_t lo = w & 0xFFFFu;
            uint32_t hi = w >> 16;
            lo = ((lo & 0x7FFFu) == 0u) ? 0u : (lo ^ 0x8000u);
            hi = ((hi & 0x7FFFu) == 0u) ? 0u : (hi ^ 0x8000u);
            out_w[dst_lo + i] = lo | (hi << 16);
        }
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
