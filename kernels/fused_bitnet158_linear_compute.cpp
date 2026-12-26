// ============================================================================
// grayskull-llm-engine — Custom RISC-V Compute Kernel v2 (TRISC):
//   Phase 2G: Weight-Stationary BM-Amortized 1.58-Bit Ternary BitNet Linear
//   Y[m0..m0+bm-1, n0..n0+bn-1] = (sum_{kt} X[mi, kt] @ W_ternary[kt, ni]) * gamma
//
// Each unpacked ternary weight tile in CB1 is reused across ALL bm rows inside
// DST[0..bm*bn-1] (up to 8x unpack amortization on Batch!) at MathFidelity::LoFi
// (100% exact on {-1, 0, +1} mantissas!) with fused in-DST gamma scaling!
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_mt     = get_arg_val<uint32_t>(0);
    const uint32_t Kt         = get_arg_val<uint32_t>(1);
    const uint32_t num_nt     = get_arg_val<uint32_t>(2);
    const uint32_t BM         = get_arg_val<uint32_t>(3);
    const uint32_t BN         = get_arg_val<uint32_t>(4);
    const uint32_t gamma_bits = get_arg_val<uint32_t>(5);
    if (num_mt == 0u || Kt == 0u || num_nt == 0u || BM == 0u || BN == 0u) return;

    constexpr uint32_t cb_x   = tt::CBIndex::c_0;
    constexpr uint32_t cb_w   = tt::CBIndex::c_1;
    constexpr uint32_t cb_y   = tt::CBIndex::c_2;
    constexpr uint32_t STRIDE = 8u;

    mm_init(cb_x, cb_w, cb_y);
    binop_with_scalar_tile_init();

    for (uint32_t m_off = 0; m_off < num_mt; m_off += BM) {
        const uint32_t bm = (num_mt - m_off < BM) ? (num_mt - m_off) : BM;

        for (uint32_t n_off = 0; n_off < num_nt; n_off += BN) {
            const uint32_t bn = (num_nt - n_off < BN) ? (num_nt - n_off) : BN;
            const uint32_t out_tiles = bm * bn;
            cb_reserve_back(cb_y, STRIDE);

            tile_regs_acquire();
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                cb_wait_front(cb_x, STRIDE);
                cb_wait_front(cb_w, STRIDE);
                for (uint32_t mi = 0; mi < bm; ++mi) {
                    for (uint32_t ni = 0; ni < bn; ++ni) {
                        matmul_tiles(cb_x, cb_w, mi, ni, mi * bn + ni, false);
                    }
                }
                cb_pop_front(cb_x, STRIDE);
                cb_pop_front(cb_w, STRIDE);
            }
            for (uint32_t d = 0; d < out_tiles; ++d) {
                mul_unary_tile(d, gamma_bits);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t d = 0; d < out_tiles; ++d) pack_tile(d, cb_y);
            tile_regs_release();

            cb_push_back(cb_y, STRIDE);
        }
    }
}
} // namespace NAMESPACE
