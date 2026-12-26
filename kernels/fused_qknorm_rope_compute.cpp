// ============================================================================
// Custom RISC-V Tensix Compute Kernel (TRISC):
//   Single-Pass Fused L1 QK-RMSNorm + RoPE (Qwen3 / Gemma-3 / DeepSeek-V3 / FlashMLA)
//   Refactors RedFuser (arXiv:2603.10026) & FlashMLA QK-Norm+RoPE SRAM Fusion.
//
// Fuses 9 operations (RMSNorm + rotate_half + RoPE) into ONE Grayskull launch
// across 9 contiguous CBs (CB0..CB8, HiFi4) with ZERO rotate_half DRAM passes
// and ZERO RV32I bit-flipping!
//
// Supports head_dim = 64 (Kt=2), 128 (Kt=4), 256 (Kt=8) directly inside DST[0..Kt-1]:
//   Stage 1: X^2 = X * X -> CB5 [Kt]
//   Stage 2: inv_rms = rsqrt(row_sum(X^2 * (1/D)) + eps) -> CB6 [1]
//   Stage 3: X_norm = (X * bcast_col(inv_rms)) * Gamma (DEST_TO_SRCA!) -> reuse CB5 [Kt]
//   Stage 4a: X_cos = X_norm * Cos -> CB7 [Kt]
//   Stage 4b: Out[0..h-1] = X_cos[j] - X_norm[j+h]*Sin[j]
//             Out[h..Kt-1]= X_cos[j+h] + X_norm[j]*Sin[j+h] -> CB8 [Kt] (DRAM!)
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/bcast.h"
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "compute_kernel_api/reduce.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/negative.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_mt   = get_arg_val<uint32_t>(0);
    const uint32_t Kt       = get_arg_val<uint32_t>(1); // 2 (D=64), 4 (D=128), or 8 (D=256)
    const uint32_t eps_bits = get_arg_val<uint32_t>(2);
    if (num_mt == 0u || Kt < 2u || Kt > 8u) return;

    const uint32_t half_kt = Kt >> 1;

    constexpr uint32_t cb_x      = tt::CBIndex::c_0; // X row [Kt]
    constexpr uint32_t cb_cos    = tt::CBIndex::c_1; // Cos row [Kt]
    constexpr uint32_t cb_sin    = tt::CBIndex::c_2; // Sin row [Kt]
    constexpr uint32_t cb_g      = tt::CBIndex::c_3; // Persistent Gamma [Kt]
    constexpr uint32_t cb_scaler = tt::CBIndex::c_4; // Persistent (1/D) [1]
    constexpr uint32_t cb_scr    = tt::CBIndex::c_5; // Reused L1 row scratch: X^2 -> X_norm [2*Kt]
    constexpr uint32_t cb_invrms = tt::CBIndex::c_6; // inv_rms [2]
    constexpr uint32_t cb_xcos   = tt::CBIndex::c_7; // X_norm * Cos [2*Kt]
    constexpr uint32_t cb_out    = tt::CBIndex::c_8; // Output RoPE(RMSNorm(X)) [2*Kt]

    cb_wait_front(cb_scaler, 1u);
    cb_wait_front(cb_g, Kt);

    // Call *_init_common ONCE outside the loop; ONLY *_init_short / reduce_init_delta inside!
    binary_op_init_common(cb_x, cb_x, cb_out);

    for (uint32_t m = 0u; m < num_mt; ++m) {
        // ====================================================================
        // Stage 1: X^2 = X * X -> CB5 [Kt]
        // ====================================================================
        cb_wait_front(cb_x, Kt);
        cb_reserve_back(cb_scr, Kt);
        mul_tiles_init(cb_x, cb_x);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < Kt; ++j) mul_tiles(cb_x, cb_x, j, j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0u; j < Kt; ++j) pack_tile(j, cb_scr);
        tile_regs_release();
        cb_push_back(cb_scr, Kt);

        // ====================================================================
        // Stage 2: inv_rms = rsqrt(row_sum(X^2 * (1/D)) + eps) -> CB6 [1]
        // ====================================================================
        cb_wait_front(cb_scr, Kt);
        cb_reserve_back(cb_invrms, 1u);
        reduce_init_delta<false, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_scr, cb_scaler, cb_invrms);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < Kt; ++j) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_scr, cb_scaler, j, 0, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init<false>();
        rsqrt_tile<false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_invrms);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_invrms);
        cb_pop_front(cb_scr, Kt);
        cb_push_back(cb_invrms, 1u);

        // ====================================================================
        // Stage 3: X_norm = (X * bcast_col(inv_rms)) * Gamma -> reuse CB5 [Kt]
        // ====================================================================
        cb_wait_front(cb_invrms, 1u);
        cb_reserve_back(cb_scr, Kt);
        mul_bcast_cols_init_short(cb_x, cb_invrms);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < Kt; ++j) {
            mul_tiles_bcast<BroadcastType::COL>(cb_x, cb_invrms, j, 0, j);
        }
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g);
        for (uint32_t j = 0u; j < Kt; ++j) {
            binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0u; j < Kt; ++j) pack_tile(j, cb_scr);
        tile_regs_release();
        cb_pop_front(cb_x, Kt);
        cb_pop_front(cb_invrms, 1u);
        cb_push_back(cb_scr, Kt);

        // ====================================================================
        // Stage 4a: X_cos = X_norm * Cos -> CB7 [Kt]
        // ====================================================================
        cb_wait_front(cb_scr, Kt);
        cb_wait_front(cb_cos, Kt);
        cb_reserve_back(cb_xcos, Kt);
        mul_tiles_init(cb_scr, cb_cos);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < Kt; ++j) mul_tiles(cb_scr, cb_cos, j, j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0u; j < Kt; ++j) pack_tile(j, cb_xcos);
        tile_regs_release();
        cb_pop_front(cb_cos, Kt);
        cb_push_back(cb_xcos, Kt);

        // ====================================================================
        // Stage 4b: Fused Zero-Copy RoPE directly from L1 X_norm[0..Kt-1]:
        //   Out[0..h-1]  = X_cos[j]   - X_norm[j+h] * Sin[j]
        //   Out[h..Kt-1] = X_cos[j+h] + X_norm[j]   * Sin[j+h]
        // ====================================================================
        cb_wait_front(cb_xcos, Kt);
        cb_wait_front(cb_sin, Kt);
        cb_reserve_back(cb_out, Kt);
        mul_tiles_init(cb_scr, cb_sin);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < half_kt; ++j) {
            mul_tiles(cb_scr, cb_sin, j + half_kt, j, j);
            mul_tiles(cb_scr, cb_sin, j, j + half_kt, j + half_kt);
        }
        negative_tile_init();
        for (uint32_t j = 0u; j < half_kt; ++j) {
            negative_tile(j);
        }
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_xcos);
        for (uint32_t j = 0u; j < Kt; ++j) {
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_xcos, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0u; j < Kt; ++j) pack_tile(j, cb_out);
        tile_regs_release();
        cb_pop_front(cb_scr, Kt);
        cb_pop_front(cb_xcos, Kt);
        cb_pop_front(cb_sin, Kt);
        cb_push_back(cb_out, Kt);
    }

    cb_pop_front(cb_g, Kt);
    cb_pop_front(cb_scaler, 1u);
}
} // namespace NAMESPACE
