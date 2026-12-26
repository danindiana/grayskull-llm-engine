// ============================================================================
// grayskull-llm-engine — Custom RISC-V Ternary Unpacker Kernel v2 (NCRISC / NoC 1):
//   Phase 2G: Batched-Burst On-The-Fly 2-Bit Packed BitNet b1.58 -> BF16 L1
//   (8.0x DRAM weight compression: 256 B/tile in DRAM -> 2048 B BF16 in L1!)
//
// v2 Optimizations:
//   - Weight-stationary BM-row amortization (up to 8x fewer unpacks on Batch!)
//   - Kt-burst DRAM prefetch (reads K_BURST packed 256B tiles per NoC barrier
//     into CB3 staging -> cuts DRAM read barriers by up to 4x!)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

static constexpr uint32_t TERNARY_LUT_2X[16] = {
    0x00000000u, 0x00003F80u, 0x0000BF80u, 0x00000000u,
    0x3F800000u, 0x3F803F80u, 0x3F80BF80u, 0x3F800000u,
    0xBF800000u, 0xBF803F80u, 0xBF80BF80u, 0xBF800000u,
    0x00000000u, 0x00003F80u, 0x0000BF80u, 0x00000000u,
};

void kernel_main() {
    const uint32_t wpack_addr  = get_arg_val<uint32_t>(0);
    const uint32_t num_mt      = get_arg_val<uint32_t>(1);
    const uint32_t Kt          = get_arg_val<uint32_t>(2);
    const uint32_t Nt_total    = get_arg_val<uint32_t>(3);
    const uint32_t start_nt    = get_arg_val<uint32_t>(4);
    const uint32_t num_nt      = get_arg_val<uint32_t>(5);
    const uint32_t BM          = get_arg_val<uint32_t>(6);
    const uint32_t BN          = get_arg_val<uint32_t>(7);
    if (num_mt == 0u || Kt == 0u || num_nt == 0u || BM == 0u || BN == 0u) return;

    constexpr uint32_t cb_w    = tt::CBIndex::c_1; // 16 tiles, fixed stride 8
    constexpr uint32_t cb_pack = tt::CBIndex::c_3; // 16 * 256B = 4 KB staging
    constexpr uint32_t STRIDE  = 8u;
    constexpr uint32_t PACKED_TILE_BYTES = 256u;
    constexpr uint32_t PACKED_WORDS      = 64u;
    constexpr uint32_t STAGE_SLOTS       = 16u;

    const uint32_t bf16_tile_bytes = get_tile_size(cb_w);
    const InterleavedAddrGen<true> g_wp = {.bank_base_address = wpack_addr, .page_size = PACKED_TILE_BYTES};
    uint32_t* stage_base = reinterpret_cast<uint32_t*>(get_write_ptr(cb_pack));

    for (uint32_t m_off = 0; m_off < num_mt; m_off += BM) {
        for (uint32_t n_off = 0; n_off < num_nt; n_off += BN) {
            const uint32_t bn = (num_nt - n_off < BN) ? (num_nt - n_off) : BN;
            const uint32_t nt0 = start_nt + n_off;
            // Batch multiple kt steps per NoC read barrier (up to 16 packed tiles = 4 KB!)
            const uint32_t k_burst = (STAGE_SLOTS / bn >= 1u) ? (STAGE_SLOTS / bn) : 1u;

            for (uint32_t kt0 = 0; kt0 < Kt; kt0 += k_burst) {
                const uint32_t kb = (Kt - kt0 < k_burst) ? (Kt - kt0) : k_burst;

                // 1. Burst-read kb * bn packed 256B ternary tiles in ONE DRAM barrier!
                uint32_t stage_addr = reinterpret_cast<uint32_t>(stage_base);
                for (uint32_t ki = 0; ki < kb; ++ki) {
                    const uint32_t wp_base = (kt0 + ki) * Nt_total + nt0;
                    for (uint32_t ni = 0; ni < bn; ++ni) {
                        noc_async_read(get_noc_addr(wp_base + ni, g_wp), stage_addr, PACKED_TILE_BYTES);
                        stage_addr += PACKED_TILE_BYTES;
                    }
                }
                noc_async_read_barrier();

                // 2. Unpack each kt slice directly into CB1 using branchless 64-byte LUT
                for (uint32_t ki = 0; ki < kb; ++ki) {
                    cb_reserve_back(cb_w, STRIDE);
                    uint32_t l1_w = get_write_ptr(cb_w);
                    for (uint32_t ni = 0; ni < bn; ++ni) {
                        const uint32_t* src = stage_base + (ki * bn + ni) * PACKED_WORDS;
                        uint32_t* dst = reinterpret_cast<uint32_t*>(l1_w);
                        for (uint32_t i = 0; i < PACKED_WORDS; ++i) {
                            const uint32_t p = src[i];
                            dst[8u * i + 0u] = TERNARY_LUT_2X[p & 0xFu];
                            dst[8u * i + 1u] = TERNARY_LUT_2X[(p >> 4)  & 0xFu];
                            dst[8u * i + 2u] = TERNARY_LUT_2X[(p >> 8)  & 0xFu];
                            dst[8u * i + 3u] = TERNARY_LUT_2X[(p >> 12) & 0xFu];
                            dst[8u * i + 4u] = TERNARY_LUT_2X[(p >> 16) & 0xFu];
                            dst[8u * i + 5u] = TERNARY_LUT_2X[(p >> 20) & 0xFu];
                            dst[8u * i + 6u] = TERNARY_LUT_2X[(p >> 24) & 0xFu];
                            dst[8u * i + 7u] = TERNARY_LUT_2X[(p >> 28) & 0xFu];
                        }
                        l1_w += bf16_tile_bytes;
                    }
                    cb_push_back(cb_w, STRIDE);
                }
            }
        }
    }
}
