// ============================================================================
// Custom RISC-V Dataflow + Compute Co-Processor Kernel (NCRISC / NOC_1):
//   Hybrid TRISC+RV32I Sparse MoE Top-K Selector (DeepSeek-V3 / Qwen3-MoE K=8)
//
// Consumes Softmax probabilities directly from TRISC L1 CB4 (ZERO DRAM write
// of [M, E] probs!), extracts exact Top-8 (expert_id, bf16_prob) per token using
// 32-bit word-packed L1 loads & branchless monotonic uint16_t IEEE-754 BF16
// integer compares (ZERO RV32I float emulation!), and writes ONLY 1024 B
// (32 tokens x 8 packed uint32_t entries) per tile-row to DRAM!
//
// Packed output format: (bf16_prob << 16) | expert_id   (sorted descending!)
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

static constexpr uint32_t OUT_PAGE_BYTES = 1024u; // 32 tokens x 8 experts x 4 B
static constexpr uint32_t TOPK_K         = 8u;

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_mt = get_arg_val<uint32_t>(1);
    const uint32_t num_mt   = get_arg_val<uint32_t>(2);
    const uint32_t Kt       = get_arg_val<uint32_t>(3);
    if (num_mt == 0u || Kt == 0u) return;

    constexpr uint32_t cb_probs   = tt::CBIndex::c_4; // Produced by TRISC in L1 SRAM!
    constexpr uint32_t cb_out_buf = tt::CBIndex::c_5; // 2 x 1024 B ping-pong DRAM write buffer

    const uint32_t tile_bytes = get_tile_size(cb_probs); // 2048 B
    const InterleavedAddrGen<true> s_out = {.bank_base_address = out_addr, .page_size = OUT_PAGE_BYTES};

    const uint32_t out_ping = get_write_ptr(cb_out_buf);
    const uint32_t out_pong = out_ping + OUT_PAGE_BYTES;

    for (uint32_t m = 0u; m < num_mt; ++m) {
        cb_wait_front(cb_probs, Kt);
        asm volatile("" ::: "memory");

        const uint32_t probs_base = get_read_ptr(cb_probs);
        const uint32_t out_l1     = (m & 1u) ? out_pong : out_ping;
        uint32_t* out_words       = reinterpret_cast<uint32_t*>(out_l1);

        // Wait for previous ping/pong write before reusing its L1 buffer (overlaps compute!)
        if (m >= 2u) {
            noc_async_write_barrier();
        }

        // Process all 32 token rows in this tile-row directly from L1 face-tiled BF16!
        for (uint32_t r = 0u; r < 32u; ++r) {
            // Face layout in 32-bit words (512 words/tile):
            //   r < 16:  face0 = (r << 3),           face1 = 128 + (r << 3)
            //   r >= 16: face2 = 256 + ((r-16) << 3), face3 = 384 + ((r-16) << 3)
            const uint32_t face_lo_off = (r < 16u) ? (r << 3) : (256u + ((r - 16u) << 3));
            const uint32_t face_hi_off = face_lo_off + 128u;

            // Keep Top-8 keys = (bf16_prob << 16) | (0xFFFF - expert_id) in 32-byte stack array
            // (Deterministic tie-break: smaller expert_id has larger lower-16 bits!)
            uint32_t topk[TOPK_K] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            uint32_t min_val = 0u;
            uint32_t min_idx = 0u;

            auto consider_prob = [&](uint32_t p16, uint32_t eid) {
                // Non-negative BF16 softmax probs (sign bit == 0) sort identically as uint16!
                const uint32_t clean_p = (p16 & 0x8000u) ? 0u : p16;
                const uint32_t key = (clean_p << 16) | (0xFFFFu - eid);
                if (__builtin_expect(key > min_val, 0)) {
                    topk[min_idx] = key;
                    uint32_t nw = topk[0];
                    uint32_t ni = 0u;
                    for (uint32_t j = 1u; j < TOPK_K; ++j) {
                        if (topk[j] < nw) {
                            nw = topk[j];
                            ni = j;
                        }
                    }
                    min_val = nw;
                    min_idx = ni;
                }
            };

            for (uint32_t k = 0u; k < Kt; ++k) {
                const uint32_t* tile_w = reinterpret_cast<const uint32_t*>(probs_base + k * tile_bytes);
                const uint32_t col_base = k << 5; // k * 32

                // 32-bit word-packed reads (8 words = 16 BF16 experts per face!)
                const uint32_t* f0 = tile_w + face_lo_off;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t w = f0[i];
                    const uint32_t e0 = col_base + (i << 1);
                    consider_prob(w & 0xFFFFu, e0);
                    consider_prob(w >> 16,     e0 + 1u);
                }
                const uint32_t* f1 = tile_w + face_hi_off;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t w = f1[i];
                    const uint32_t e0 = col_base + 16u + (i << 1);
                    consider_prob(w & 0xFFFFu, e0);
                    consider_prob(w >> 16,     e0 + 1u);
                }
            }

            // Insertion sort Top-8 descending & unpack expert_id into output page
            for (uint32_t i = 1u; i < TOPK_K; ++i) {
                const uint32_t v = topk[i];
                uint32_t j = i;
                while (j > 0u && topk[j - 1u] < v) {
                    topk[j] = topk[j - 1u];
                    --j;
                }
                topk[j] = v;
            }
            uint32_t* dst_r = out_words + (r << 3);
            for (uint32_t j = 0u; j < TOPK_K; ++j) {
                const uint32_t key = topk[j];
                dst_r[j] = (key & 0xFFFF0000u) | ((0xFFFFu - (key & 0xFFFFu)) & 0xFFFFu);
            }
        }

        cb_pop_front(cb_probs, Kt);
        asm volatile("" ::: "memory");
        noc_async_write(out_l1, get_noc_addr(start_mt + m, s_out), OUT_PAGE_BYTES);
    }

    noc_async_write_barrier();
}
