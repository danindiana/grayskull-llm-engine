// ============================================================================
// Custom Bare-Metal RISC-V Tensix Kernel: Direct TILE-Layout BF16 Row ArgMax
//
// Runs across ALL 108 cores (e150) or 88 cores (e75) directly on TILE-layout
// BF16 logits [1, 1, 32, V] in DRAM — ZERO untilize pass, ZERO soft-float!
//
// Exploits IEEE-754 BF16 monotonic integer ordering on RV32IM:
//   int32_t key(uint16_t b):
//     if (b & 0x8000) return -(int32_t)(b & 0x7FFF);   // negative BF16
//     else            return  (int32_t)(b & 0x7FFF);   // positive BF16
//
// For each row r in [0, num_rows) (with num_rows <= 16, living purely in
// Face 0 [rows 0..15, cols 0..15] and Face 1 [rows 0..15, cols 16..31]),
// each core scans its assigned column tiles and writes ONE 8-byte (key, col)
// pair per row to a tiny DRAM reduction buffer (~7 KiB total vs 9.72 MB!).
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

static inline int32_t bf16_order_key(uint16_t b) {
    // Handle -0.0 and negative numbers monotonically; NaN mapped to -INT32_MAX
    uint16_t mag = b & 0x7FFFu;
    if (mag > 0x7F80u) return -2147483647; // NaN
    return (b & 0x8000u) ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag);
}

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr    = get_arg_val<uint32_t>(1);
    const uint32_t start_tile  = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles   = get_arg_val<uint32_t>(3);
    const uint32_t num_rows    = get_arg_val<uint32_t>(4); // active rows S (1..16)
    const uint32_t core_idx    = get_arg_val<uint32_t>(5);
    const uint32_t col_offset  = get_arg_val<uint32_t>(6); // base vocab offset for this chunk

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
    volatile tt_l1_ptr uint16_t* tile_u16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_in);

    // Double-buffer DRAM reads for latency hiding
    const uint32_t l1_buf[2] = {l1_in, l1_in + tile_bytes};
    if (num_tiles > 0) {
        noc_async_read_tile(start_tile, s_in, l1_buf[0]);
    }

    for (uint32_t i = 0; i < num_tiles; ++i) {
        uint32_t cur = i & 1u;
        uint32_t nxt = cur ^ 1u;
        // Wait for current tile, issue prefetch for next tile
        noc_async_read_barrier();
        if (i + 1 < num_tiles) {
            noc_async_read_tile(start_tile + i + 1, s_in, l1_buf[nxt]);
        }

        const uint32_t base_col = col_offset + (start_tile + i) * 32u;
        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_buf[cur]);

        for (uint32_t r = 0; r < num_rows; ++r) {
            int32_t bk = best_key[r];
            uint32_t bc = best_col[r];
            // Face 0: rows 0..15, cols 0..15 -> offset r*16 + c
            uint32_t f0 = r * 16u;
            for (uint32_t c = 0; c < 16u; ++c) {
                int32_t k = bf16_order_key(p[f0 + c]);
                if (k > bk) { bk = k; bc = base_col + c; }
            }
            // Face 1: rows 0..15, cols 16..31 -> offset 256 + r*16 + c
            uint32_t f1 = 256u + r * 16u;
            for (uint32_t c = 0; c < 16u; ++c) {
                int32_t k = bf16_order_key(p[f1 + c]);
                if (k > bk) { bk = k; bc = base_col + 16u + c; }
            }
            best_key[r] = bk;
            best_col[r] = bc;
        }
    }
    (void)tile_u16;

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
