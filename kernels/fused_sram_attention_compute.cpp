// ============================================================================
// grayskull-llm-engine — Custom RISC-V Compute Kernel (TRISC):
//   Single-Pass Fused L1 Flash-Attention-in-SRAM
//   (arXiv:2407.13885 + arXiv:2507.11331 + arXiv:2606.16310)
//
// Executes ALL 6 stages of Scaled Dot-Product Attention inside 1 MB L1 SRAM
// with ZERO O(S^2) DRAM score/probability round-trips (8 contiguous CB0..CB7):
//   Stage 1: Scores[0..St-1] = (Q_row @ K^T[head]) * inv_sqrt_d -> CB4 [St]
//   Stage 2: RowMax          = reduce_row_max(Scores)           -> CB5 [1]
//   Stage 3: Exp[0..St-1]    = exp(Scores - bcast_col(RowMax))  -> CB6 [St]
//   Stage 4: InvSum          = recip(reduce_row_sum(Exp))       -> CB5 [1]
//   Stage 5: Probs[0..St-1]  = Exp * bcast_col(InvSum)          -> CB4 [St]
//   Stage 6: Out[0..Kt-1]    = Probs @ V[head]                  -> CB7 [Kt]
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/bcast.h"
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/exp.h"
#include "compute_kernel_api/eltwise_unary/recip.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t start_work = get_arg_val<uint32_t>(0);
    const uint32_t num_work   = get_arg_val<uint32_t>(1);
    const uint32_t St         = get_arg_val<uint32_t>(2); // S / 32
    const uint32_t Kt         = get_arg_val<uint32_t>(3); // D / 32 (<= 8)
    const uint32_t scale_bits = get_arg_val<uint32_t>(4); // FP32 bits of 1 / sqrt(D)
    if (num_work == 0u || St == 0u || Kt == 0u) return;

    constexpr uint32_t cb_q      = tt::CBIndex::c_0;
    constexpr uint32_t cb_kt     = tt::CBIndex::c_1;
    constexpr uint32_t cb_v      = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    constexpr uint32_t cb_scores = tt::CBIndex::c_4; // Scores [St] -> reused for Probs [St]
    constexpr uint32_t cb_stat   = tt::CBIndex::c_5; // RowMax [1]  -> reused for InvSum [1]
    constexpr uint32_t cb_exp    = tt::CBIndex::c_6; // Exp [St]
    constexpr uint32_t cb_out    = tt::CBIndex::c_7; // Out_row [Kt]
    constexpr uint32_t BN        = 8u;

    const uint32_t head_kv_tiles = Kt * St;
    uint32_t prev_head = 0xFFFFFFFFu;

    // Initialize FPU/UNPACK/PACK & MATH-PACK sync ONCE outside the work loop!
    // Inside the loop we ONLY use *_init_short / reduce_init_delta so we NEVER
    // clobber the hardware double-buffered DST toggle between MATH and PACK.
    mm_init(cb_q, cb_kt, cb_scores);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t w = 0; w < num_work; ++w) {
        const uint32_t g_row = start_work + w;
        const uint32_t head  = g_row / St;

        // Pop previous head's K^T & V when transitioning to a new head
        if (head != prev_head) {
            if (prev_head != 0xFFFFFFFFu) {
                cb_pop_front(cb_kt, head_kv_tiles);
                cb_pop_front(cb_v,  head_kv_tiles);
            }
            cb_wait_front(cb_kt, head_kv_tiles);
            cb_wait_front(cb_v,  head_kv_tiles);
            prev_head = head;
        }

        cb_wait_front(cb_q, Kt);

        // ====================================================================
        // Stage 1: Scores[0..St-1] = (Q_row @ K^T) * (1/sqrt(D)) -> CB4 [St]
        // ====================================================================
        mm_init_short(cb_q, cb_kt);
        binop_with_scalar_tile_init();
        for (uint32_t st = 0; st < St; st += BN) {
            const uint32_t b = (St - st < BN) ? (St - st) : BN;
            cb_reserve_back(cb_scores, b);

            tile_regs_acquire();
            for (uint32_t j = 0; j < b; ++j) {
                for (uint32_t kt = 0; kt < Kt; ++kt) {
                    matmul_tiles(cb_q, cb_kt, kt, kt * St + (st + j), j, false);
                }
            }
            for (uint32_t j = 0; j < b; ++j) {
                mul_unary_tile(j, scale_bits);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_scores);
            tile_regs_release();

            cb_push_back(cb_scores, b);
        }
        cb_pop_front(cb_q, Kt);

        // ====================================================================
        // Stage 2: RowMax = max_row(Scores) -> CB5 [1]
        // ====================================================================
        cb_wait_front(cb_scores, St);
        reduce_init_delta<false, PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_stat, cb_scores, cb_scaler);
        tile_regs_acquire();
        for (uint32_t st = 0; st < St; ++st) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_scores, cb_scaler, st, 0, 0);
        }
        tile_regs_commit();

        cb_reserve_back(cb_stat, 1);
        tile_regs_wait();
        pack_tile(0, cb_stat);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_stat);
        cb_push_back(cb_stat, 1);

        // ====================================================================
        // Stage 3: Exp[0..St-1] = exp(Scores - bcast_col(RowMax)) -> CB6 [St]
        // ====================================================================
        cb_wait_front(cb_stat, 1);
        sub_bcast_cols_init_short(cb_scores, cb_stat);
        exp_tile_init<false>();
        for (uint32_t st = 0; st < St; st += BN) {
            const uint32_t b = (St - st < BN) ? (St - st) : BN;
            cb_reserve_back(cb_exp, b);

            tile_regs_acquire();
            for (uint32_t j = 0; j < b; ++j) {
                sub_tiles_bcast_cols(cb_scores, cb_stat, st + j, 0, j);
            }
            for (uint32_t j = 0; j < b; ++j) {
                exp_tile<false>(j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_exp);
            tile_regs_release();

            cb_push_back(cb_exp, b);
        }
        cb_pop_front(cb_scores, St);
        cb_pop_front(cb_stat,   1);

        // ====================================================================
        // Stage 4: InvSum = recip(sum_row(Exp)) -> CB5 [1]
        // ====================================================================
        cb_wait_front(cb_exp, St);
        reduce_init_delta<false, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_stat, cb_exp, cb_scaler);
        recip_tile_init();
        tile_regs_acquire();
        for (uint32_t st = 0; st < St; ++st) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exp, cb_scaler, st, 0, 0);
        }
        recip_tile(0);
        tile_regs_commit();

        cb_reserve_back(cb_stat, 1);
        tile_regs_wait();
        pack_tile(0, cb_stat);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_stat);
        cb_push_back(cb_stat, 1);

        // ====================================================================
        // Stage 5: Probs[0..St-1] = Exp * bcast_col(InvSum) -> reuse CB4 [St]
        // ====================================================================
        cb_wait_front(cb_stat, 1);
        mul_bcast_cols_init_short(cb_exp, cb_stat);
        for (uint32_t st = 0; st < St; st += BN) {
            const uint32_t b = (St - st < BN) ? (St - st) : BN;
            cb_reserve_back(cb_scores, b);

            tile_regs_acquire();
            for (uint32_t j = 0; j < b; ++j) {
                mul_tiles_bcast_cols(cb_exp, cb_stat, st + j, 0, j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_scores);
            tile_regs_release();

            cb_push_back(cb_scores, b);
        }
        cb_pop_front(cb_exp,  St);
        cb_pop_front(cb_stat, 1);

        // ====================================================================
        // Stage 6: Out[0..Kt-1] = Probs @ V[head] -> CB7 [Kt] (DRAM!)
        // Blocked by BN=8 so arbitrary head dimensions D > 256 never overflow DST!
        // ====================================================================
        cb_wait_front(cb_scores, St);
        mm_init_short(cb_scores, cb_v);
        for (uint32_t k0 = 0; k0 < Kt; k0 += BN) {
            const uint32_t kb = (Kt - k0 < BN) ? (Kt - k0) : BN;
            cb_reserve_back(cb_out, kb);

            tile_regs_acquire();
            for (uint32_t j = 0; j < kb; ++j) {
                for (uint32_t st = 0; st < St; ++st) {
                    matmul_tiles(cb_scores, cb_v, st, st * Kt + (k0 + j), j, false);
                }
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < kb; ++j) pack_tile(j, cb_out);
            tile_regs_release();

            cb_push_back(cb_out, kb);
        }
        cb_pop_front(cb_scores, St);
    }

    if (prev_head != 0xFFFFFFFFu) {
        cb_pop_front(cb_kt, head_kv_tiles);
        cb_pop_front(cb_v,  head_kv_tiles);
    }
    cb_pop_front(cb_scaler, 1);
}
} // namespace NAMESPACE
