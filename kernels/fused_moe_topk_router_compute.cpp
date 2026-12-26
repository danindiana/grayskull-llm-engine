// ============================================================================
// Custom RISC-V Tensix Compute Kernel (TRISC):
//   Hybrid TRISC+RV32I Sparse MoE Top-K Router — Stage 1: L1 Numerically Stable Softmax
//   Refactors RedFuser (arXiv:2603.10026) & Mega-Gate SRAM MoE Routing.
//
// Computes exact row-wise Softmax(L) in L1 SRAM across E = 64/128/256 experts
// (Kt = 2, 4, or 8 tiles) and hands BF16 probabilities directly to NCRISC via
// L1 CB5 (ZERO [M, E] probability matrix written to DRAM!).
//
// Strict TRISC sync discipline: single binary_op_init_common outside loop,
// ONLY *_init_short & reduce_init_delta<false> inside loop (HiFi4).
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/exp.h"
#include "compute_kernel_api/eltwise_unary/recip.h"
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "compute_kernel_api/reduce.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_mt = get_arg_val<uint32_t>(0);
    const uint32_t Kt     = get_arg_val<uint32_t>(1); // 2 (E=64), 4 (E=128), or 8 (E=256)
    if (num_mt == 0u || Kt == 0u || Kt > 8u) return;

    constexpr uint32_t cb_logits = tt::CBIndex::c_0; // Router logits [2*Kt]
    constexpr uint32_t cb_scaler = tt::CBIndex::c_1; // Persistent 1.0f scaler [1]
    constexpr uint32_t cb_stat   = tt::CBIndex::c_2; // Reused RowMax -> InvSum [2]
    constexpr uint32_t cb_exp    = tt::CBIndex::c_3; // exp(L - RowMax) [2*Kt]
    constexpr uint32_t cb_probs  = tt::CBIndex::c_4; // Output Softmax probs -> NCRISC L1 Top-K [2*Kt]

    cb_wait_front(cb_scaler, 1u);
    binary_op_init_common(cb_logits, cb_scaler, cb_probs);

    for (uint32_t m = 0u; m < num_mt; ++m) {
        cb_wait_front(cb_logits, Kt);

        // 1. RowMax = max_row(Logits) -> CB2
        cb_reserve_back(cb_stat, 1u);
        reduce_init_delta<false, PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_stat, cb_logits, cb_scaler);
        tile_regs_acquire();
        for (uint32_t k = 0u; k < Kt; ++k) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_logits, cb_scaler, k, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_stat);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_stat);
        cb_push_back(cb_stat, 1u);

        // 2. Exp = exp(Logits - bcast_col(RowMax)) -> CB3
        cb_wait_front(cb_stat, 1u);
        cb_reserve_back(cb_exp, Kt);
        sub_bcast_cols_init_short(cb_logits, cb_stat);
        exp_tile_init<false>();
        tile_regs_acquire();
        for (uint32_t k = 0u; k < Kt; ++k) {
            sub_tiles_bcast_cols(cb_logits, cb_stat, k, 0, k);
            exp_tile<false>(k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0u; k < Kt; ++k) pack_tile(k, cb_exp);
        tile_regs_release();
        cb_pop_front(cb_logits, Kt);
        cb_pop_front(cb_stat, 1u);
        cb_push_back(cb_exp, Kt);

        // 3. InvSum = recip(sum_row(Exp)) -> CB2
        cb_wait_front(cb_exp, Kt);
        cb_reserve_back(cb_stat, 1u);
        reduce_init_delta<false, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_stat, cb_exp, cb_scaler);
        recip_tile_init();
        tile_regs_acquire();
        for (uint32_t k = 0u; k < Kt; ++k) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_exp, cb_scaler, k, 0, 0);
        }
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_stat);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_stat);
        cb_push_back(cb_stat, 1u);

        // 4. Probs = Exp * bcast_col(InvSum) -> CB4 (handed directly to NCRISC in L1 SRAM!)
        cb_wait_front(cb_stat, 1u);
        cb_reserve_back(cb_probs, Kt);
        mul_bcast_cols_init_short(cb_exp, cb_stat);
        tile_regs_acquire();
        for (uint32_t k = 0u; k < Kt; ++k) {
            mul_tiles_bcast_cols(cb_exp, cb_stat, k, 0, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0u; k < Kt; ++k) pack_tile(k, cb_probs);
        tile_regs_release();
        cb_pop_front(cb_exp, Kt);
        cb_pop_front(cb_stat, 1u);
        cb_push_back(cb_probs, Kt);
    }

    cb_pop_front(cb_scaler, 1u);
}
} // namespace NAMESPACE
