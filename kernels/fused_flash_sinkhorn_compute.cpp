// ============================================================================
// grayskull-llm-engine — Phase 2M: IO-Aware FlashSinkhorn (arXiv:2602.03067)
//   TRISC Compute Kernel (HiFi4, 8 Contiguous CBs CB0..CB7, ZERO O(N*M) DRAM!)
//
// Implements Algorithm 1 / Proposition 1 of FlashSinkhorn (Ye et al., 2026):
//   S_{I,j} = (1 / eps) * (Q_I @ K_j^T) + B_j    (B_j = (g_hat + eps*log(b))/eps)
//   m_I     = row_max(S_I)
//   lse_I   = m_I + log(row_sum(exp(S_I - m_I)))
//   f_hat_I = -eps * lse_I                       -> CB7 (DRAM, M x compressed!)
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/exp.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_nt       = get_arg_val<uint32_t>(0);
    const uint32_t Kt           = get_arg_val<uint32_t>(1); // D / 32
    const uint32_t Mt           = get_arg_val<uint32_t>(2); // M / 32
    const uint32_t inv_eps_bits = get_arg_val<uint32_t>(3); // 1.0f / eps
    const uint32_t neg_eps_bits = get_arg_val<uint32_t>(4); // -eps
    if (num_nt == 0u || Kt == 0u || Mt == 0u) return;

    constexpr uint32_t cb_q      = tt::CBIndex::c_0; // Source Q_I [2*Kt]
    constexpr uint32_t cb_kt     = tt::CBIndex::c_1; // Persistent target K^T [Kt * Mt]
    constexpr uint32_t cb_bias   = tt::CBIndex::c_2; // Persistent key bias B [Mt]
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3; // Persistent 1.0f scaler [1]
    constexpr uint32_t cb_scores = tt::CBIndex::c_4; // Biased logits S_I [Mt] (reused for log_sum)
    constexpr uint32_t cb_m      = tt::CBIndex::c_5; // RowMax m_I [2]
    constexpr uint32_t cb_exp    = tt::CBIndex::c_6; // Stabilized exp(S_I - m_I) [Mt]
    constexpr uint32_t cb_out    = tt::CBIndex::c_7; // Dual potential f_hat_I -> DRAM [2]
    constexpr uint32_t BN        = 8u;

    const uint32_t kt_tiles = Kt * Mt;
    cb_wait_front(cb_scaler, 1u);
    cb_wait_front(cb_kt,     kt_tiles);
    cb_wait_front(cb_bias,   Mt);

    mm_init(cb_q, cb_kt, cb_scores);

    for (uint32_t r = 0u; r < num_nt; ++r) {
        cb_wait_front(cb_q, Kt);

        // Stage 1: S_{I,j} = (Q_I @ K_j^T) * (1/eps) + B_j -> CB4 [Mt] (zero-spill DST!)
        for (uint32_t mt = 0u; mt < Mt; mt += BN) {
            const uint32_t b = (Mt - mt < BN) ? (Mt - mt) : BN;
            cb_reserve_back(cb_scores, b);

            mm_init_short(cb_q, cb_kt);
            tile_regs_acquire();
            for (uint32_t j = 0u; j < b; ++j) {
                for (uint32_t kt = 0u; kt < Kt; ++kt) {
                    matmul_tiles(cb_q, cb_kt, kt, kt * Mt + (mt + j), j, false);
                }
            }
            binop_with_scalar_tile_init();
            for (uint32_t j = 0u; j < b; ++j) {
                mul_unary_tile(j, inv_eps_bits);
            }
            binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_bias);
            for (uint32_t j = 0u; j < b; ++j) {
                binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_bias, mt + j, j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0u; j < b; ++j) pack_tile(j, cb_scores);
            tile_regs_release();
            cb_push_back(cb_scores, b);
        }
        cb_pop_front(cb_q, Kt);

        // Stage 2: m_I = row_max(S_I) -> CB5 [1]
        cb_wait_front(cb_scores, Mt);
        cb_reserve_back(cb_m, 1u);
        reduce_init_delta<false, PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_m, cb_scores, cb_scaler);
        tile_regs_acquire();
        for (uint32_t mt = 0u; mt < Mt; ++mt) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_scores, cb_scaler, mt, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_m);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_m);
        cb_push_back(cb_m, 1u);

        // Stage 3: E_{I,j} = exp(S_{I,j} - bcast_col(m_I)) -> CB6 [Mt]
        cb_wait_front(cb_m, 1u);
        sub_bcast_cols_init_short(cb_scores, cb_m);
        exp_tile_init<false>();
        for (uint32_t mt = 0u; mt < Mt; mt += BN) {
            const uint32_t b = (Mt - mt < BN) ? (Mt - mt) : BN;
            cb_reserve_back(cb_exp, b);

            tile_regs_acquire();
            for (uint32_t j = 0u; j < b; ++j) {
                sub_tiles_bcast_cols(cb_scores, cb_m, mt + j, 0, j);
            }
            for (uint32_t j = 0u; j < b; ++j) {
                exp_tile<false>(j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0u; j < b; ++j) pack_tile(j, cb_exp);
            tile_regs_release();
            cb_push_back(cb_exp, b);
        }
        cb_pop_front(cb_scores, Mt);

        // Stage 4a: log_sum_I = log(row_sum(E_I)) -> reuse CB4 [1]
        cb_wait_front(cb_exp, Mt);
        cb_reserve_back(cb_scores, 1u);
        reduce_init_delta<false, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_scores, cb_exp, cb_scaler);
        tile_regs_acquire();
        for (uint32_t mt = 0u; mt < Mt; ++mt) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exp, cb_scaler, mt, 0, 0);
        }
        log_tile_init();
        log_tile(0);
        tile_regs_commit();
        cb_pop_front(cb_exp, Mt);
        tile_regs_wait();
        pack_tile(0, cb_scores);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_scores);
        cb_push_back(cb_scores, 1u);

        // Stage 4b: f_hat_I = -eps * (m_I + log_sum_I) -> CB7 [1] (DRAM!)
        cb_wait_front(cb_scores, 1u);
        cb_reserve_back(cb_out, 1u);
        add_tiles_init(cb_m, cb_scores);
        tile_regs_acquire();
        add_tiles(cb_m, cb_scores, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, neg_eps_bits);
        tile_regs_commit();
        cb_pop_front(cb_m,      1u);
        cb_pop_front(cb_scores, 1u);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1u);
    }

    cb_pop_front(cb_bias,   Mt);
    cb_pop_front(cb_kt,     kt_tiles);
    cb_pop_front(cb_scaler, 1u);
}
} // namespace NAMESPACE
