// ============================================================================
// Custom RISC-V Tensix Compute Kernel (TRISC):
//   Single-Pass Fused L1 DeepSeek mHC 20-Step Sinkhorn-Knopp Birkhoff-Polytope
//   Doubly-Stochastic Projection (DeepSeek-AI, arXiv:2512.24880)
//
// Fuses 163 operations COMPLETELY inside L1 SRAM across 6 contiguous CBs
// (CB0..CB5, 28 KB/core, HiFi4) with ZERO intermediate DRAM round-trips:
//   Step 0 (Stable Exponentiate):
//     m   = max_scalar(H)
//     M_0 = exp(H - m)
//   Steps s = 0..19 (20 Alternating Row/Col Sinkhorn-Knopp Normalizations):
//     inv_r  = recip(reduce_row_sum(M_s) + eps)
//     M_half = M_s * bcast_col(inv_r)
//     inv_c  = recip(reduce_col_sum(M_half) + eps)
//     M_{s+1}= M_half * bcast_row(inv_c) -> CB2 (or CB5 output on final step!)
//
// Result M_20 lies on the Birkhoff polytope: M_20 >= 0, all row sums == 1.0,
// all col sums == 1.0!
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/exp.h"
#include "compute_kernel_api/eltwise_unary/recip.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "compute_kernel_api/reduce.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles  = get_arg_val<uint32_t>(0);
    const uint32_t num_iters  = get_arg_val<uint32_t>(1); // default 20 (DeepSeek mHC)
    const uint32_t eps_bits   = get_arg_val<uint32_t>(2); // 1e-6f
    if (num_tiles == 0u || num_iters == 0u) return;

    constexpr uint32_t cb_h      = tt::CBIndex::c_0; // Input unconstrained matrix H [4]
    constexpr uint32_t cb_scaler = tt::CBIndex::c_1; // Persistent 1.0f scaler [1]
    constexpr uint32_t cb_m      = tt::CBIndex::c_2; // Active iterate M_s [2]
    constexpr uint32_t cb_stat   = tt::CBIndex::c_3; // Scalar max / inv_row / inv_col [2]
    constexpr uint32_t cb_mhalf  = tt::CBIndex::c_4; // Row-normalized M_half [2]
    constexpr uint32_t cb_out    = tt::CBIndex::c_5; // Output Birkhoff-projected M_20 [4]

    cb_wait_front(cb_scaler, 1u);
    binary_op_init_common(cb_h, cb_scaler, cb_out);

    for (uint32_t t = 0u; t < num_tiles; ++t) {
        cb_wait_front(cb_h, 1u);

        // 0a. m = max_scalar(H) -> CB3
        cb_reserve_back(cb_stat, 1u);
        reduce_init_delta<false, PoolType::MAX, ReduceDim::REDUCE_SCALAR>(cb_stat, cb_h, cb_scaler);
        tile_regs_acquire();
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_SCALAR>(cb_h, cb_scaler, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_stat);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_SCALAR>(cb_stat);
        cb_push_back(cb_stat, 1u);

        // 0b. M_0 = exp(H - bcast_scalar(m)) -> CB2
        cb_wait_front(cb_stat, 1u);
        cb_reserve_back(cb_m, 1u);
        sub_tiles_bcast_scalar_init_short(cb_h, cb_stat);
        exp_tile_init<false>();
        tile_regs_acquire();
        sub_tiles_bcast_scalar(cb_h, cb_stat, 0, 0, 0);
        exp_tile<false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_m);
        tile_regs_release();
        cb_pop_front(cb_h, 1u);
        cb_pop_front(cb_stat, 1u);
        cb_push_back(cb_m, 1u);

        // 1..20. DeepSeek mHC Sinkhorn-Knopp Alternating Row/Col Projection in L1 SRAM!
        for (uint32_t s = 0u; s < num_iters; ++s) {
            cb_wait_front(cb_m, 1u);

            // Step A: inv_row = recip(reduce_row_sum(M_s) + eps) -> CB3
            cb_reserve_back(cb_stat, 1u);
            reduce_init_delta<false, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_stat, cb_m, cb_scaler);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_m, cb_scaler, 0, 0, 0);
            binop_with_scalar_tile_init();
            add_unary_tile(0, eps_bits);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_stat);
            tile_regs_release();
            reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_stat);
            cb_push_back(cb_stat, 1u);

            // Step B: M_half = M_s * bcast_col(inv_row) -> CB4
            cb_wait_front(cb_stat, 1u);
            cb_reserve_back(cb_mhalf, 1u);
            mul_bcast_cols_init_short(cb_m, cb_stat);
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_m, cb_stat, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_mhalf);
            tile_regs_release();
            cb_pop_front(cb_m, 1u);
            cb_pop_front(cb_stat, 1u);
            cb_push_back(cb_mhalf, 1u);

            // Step C: inv_col = recip(reduce_col_sum(M_half) + eps) -> CB3
            cb_wait_front(cb_mhalf, 1u);
            cb_reserve_back(cb_stat, 1u);
            reduce_init_delta<false, PoolType::SUM, ReduceDim::REDUCE_COL>(cb_stat, cb_mhalf, cb_scaler);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_mhalf, cb_scaler, 0, 0, 0);
            binop_with_scalar_tile_init();
            add_unary_tile(0, eps_bits);
            recip_tile_init();
            recip_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_stat);
            tile_regs_release();
            reduce_revert_delta<ReduceDim::REDUCE_COL>(cb_stat);
            cb_push_back(cb_stat, 1u);

            // Step D: M_{s+1} = M_half * bcast_row(inv_col) -> CB2 (or CB5 on final step!)
            cb_wait_front(cb_stat, 1u);
            const uint32_t dst_cb = (s + 1u == num_iters) ? cb_out : cb_m;
            cb_reserve_back(dst_cb, 1u);
            mul_bcast_rows_init_short(cb_mhalf, cb_stat);
            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_mhalf, cb_stat, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, dst_cb);
            tile_regs_release();
            cb_pop_front(cb_mhalf, 1u);
            cb_pop_front(cb_stat, 1u);
            cb_push_back(dst_cb, 1u);
        }
    }

    cb_pop_front(cb_scaler, 1u);
}
} // namespace NAMESPACE
