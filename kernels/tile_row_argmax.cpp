// ============================================================================
// Custom Bare-Metal RISC-V Tensix Kernel v2: 32-Bit Packed TILE BF16 ArgMax
//
// Runs across ALL 108 cores (e150) or 88 cores (e75) directly on TILE-layout
// BF16 logits [1, 1, 32, V] in DRAM — ZERO untilize pass, ZERO soft-float!
//
// v2 Improvements:
//   - Hardened bounds clamp: num_rows clamped to 16 (prevents RV32 stack smash!)
//   - 32-bit aligned L1 word loads (2 BF16 logits per load -> 2x fewer L1 loads!)
//   - Strict NaN immunity (mag > 0x7F80 mapped to -INT32_MAX) & -0.0 normalization
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

static FORCE_INLINE int32_t bf16_order_key(uint32_t b) {
    uint32_t mag = b & 0x7FFFu;
    if (mag > 0x7F80u) return -2147483647; // NaN
    return (b & 0x8000u) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
}

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr    = get_arg_val<uint32_t>(1);
    const uint32_t start_tile  = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles   = get_arg_val<uint32_t>(3);
    uint32_t       num_rows    = get_arg_val<uint32_t>(4); // active rows S (1..16)
    const uint32_t core_idx    = get_arg_val<uint32_t>(5);
    const uint32_t col_offset  = get_arg_val<uint32_t>(6); // base vocab offset for this chunk

    if (num_rows > 16u) num_rows = 16u; // Adversarial bounds safety clamp!

    constexpr uint32_t cb_in  = tt::CBIndex::c_0;
    constexpr uint32_t cb_out = tt::CBIndex::c_1;
    const uint32_t tile_bytes = 2048; // BF16 32x32 tile
    const uint32_t out_page_bytes = 128; // 16 rows * (int32 key + uint32 col) = 128 bytes/core

    const InterleavedAddrGenFast<true> s_in = {
        .bank_base_address = logits_addr,
        .page_size = tile_bytes,
        .data_format = DataFormat::Float16_b
    };
    const InterleavedAddrGen<true> s_out = {
        .bank_base_address = out_addr,
        .page_size = out_page_bytes
    };

    int32_t  best_key[16];
    uint32_t best_col[16];
    for (uint32_t r = 0; r < num_rows; ++r) {
        best_key[r] = -2147483647;
        best_col[r] = 0;
    }

    const uint32_t l1_in = get_write_ptr(cb_in);

    // Double-buffer DRAM reads for latency hiding
    const uint32_t l1_buf[2] = {l1_in, l1_in + tile_bytes};
    if (num_tiles > 0) {
        noc_async_read_tile(start_tile, s_in, l1_buf[0]);
    }

    for (uint32_t i = 0; i < num_tiles; ++i) {
        uint32_t cur = i & 1u;
        uint32_t nxt = cur ^ 1u;
        noc_async_read_barrier();
        if (i + 1 < num_tiles) {
            noc_async_read_tile(start_tile + i + 1, s_in, l1_buf[nxt]);
        }

        const uint32_t base_col = col_offset + (start_tile + i) * 32u;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(l1_buf[cur]);

        for (uint32_t r = 0; r < num_rows; ++r) {
            int32_t bk  = best_key[r];
            uint32_t bc = best_col[r];
            // Face 0: rows 0..15, cols 0..15 -> 8 x uint32 words per row
            const uint32_t f0 = r * 8u;
            for (uint32_t c2 = 0; c2 < 8u; ++c2) {
                uint32_t w = p32[f0 + c2];
                int32_t k0 = bf16_order_key(w & 0xFFFFu);
                if (k0 > bk) { bk = k0; bc = base_col + (c2 << 1); }
                int32_t k1 = bf16_order_key(w >> 16);
                if (k1 > bk) { bk = k1; bc = base_col + (c2 << 1) + 1u; }
            }
            // Face 1: rows 0..15, cols 16..31 -> offset 128 u32 words + r*8
            const uint32_t f1 = 128u + r * 8u;
            for (uint32_t c2 = 0; c2 < 8u; ++c2) {
                uint32_t w = p32[f1 + c2];
                int32_t k0 = bf16_order_key(w & 0xFFFFu);
                if (k0 > bk) { bk = k0; bc = base_col + 16u + (c2 << 1); }
                int32_t k1 = bf16_order_key(w >> 16);
                if (k1 > bk) { bk = k1; bc = base_col + 16u + (c2 << 1) + 1u; }
            }
            best_key[r] = bk;
            best_col[r] = bc;
        }
    }

    // Pack 128-byte per-core summary into L1 and write to DRAM page `core_idx`
    uint32_t l1_out = get_write_ptr(cb_out);
    volatile tt_l1_ptr uint32_t* out_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_out);
    for (uint32_t r = 0; r < 16u; ++r) {
        out_u32[2 * r]     = (r < num_rows) ? static_cast<uint32_t>(best_key[r]) : static_cast<uint32_t>(-2147483647);
        out_u32[2 * r + 1] = (r < num_rows) ? best_col[r] : 0u;
    }
    uint64_t dst_noc = get_noc_addr(core_idx, s_out);
    noc_async_write(l1_out, dst_noc, out_page_bytes);
    noc_async_write_barrier();
}
