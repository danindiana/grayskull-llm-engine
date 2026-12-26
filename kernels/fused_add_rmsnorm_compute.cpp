// ============================================================================
// Custom RISC-V Tensix Compute Kernel (TRISC):
//   Single-Pass Fused L1 Residual-Add + RMSNorm (arXiv:2606.09879)
//
// Fuses 8 separate operations across Residual-Add & RMSNorm into ONE launch
// with ZERO intermediate DRAM round-trips & 8 contiguous CBs (CB0..CB7):
//   Stage 1 (batched BLOCK=4): Z = X + R -> dual-packed to CB6 (DRAM) & CB4 (L1)
//   Stage 2 (batched BLOCK=4): Z^2 = square(Z) -> CB5 (L1)
//   Stage 3 (single DST[0]):   mean_sq = sum_kt row_sum(Z^2 * (1/D))
//                              inv_rms = rsqrt(mean_sq + eps) -> CB5 (1 tile)
//   Stage 4 (batched BLOCK=4): Y = (Z * bcast_col(inv_rms)) * G (DEST_TO_SRCA!) -> CB7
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
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_mt_core = get_arg_val<uint32_t>(0);
    const uint32_t Kt          = get_arg_val<uint32_t>(1);
    const uint32_t eps_bits    = get_arg_val<uint32_t>(2); // FP32 bits of rms_norm_eps (e.g. 1e-6f)

    constexpr uint32_t cb_x      = tt::CBIndex::c_0; // X stream (8 tiles)
    constexpr uint32_t cb_r      = tt::CBIndex::c_1; // R residual stream (8 tiles)
    constexpr uint32_t cb_g      = tt::CBIndex::c_2; // Persistent gamma [Kt]
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3; // Constant (1/D) tile [1]
    constexpr uint32_t cb_z      = tt::CBIndex::c_4; // L1 row buffer: Z = X + R [Kt]
    constexpr uint32_t cb_sq     = tt::CBIndex::c_5; // L1 scratch: Z^2 [Kt] -> reused for inv_rms [1]
    constexpr uint32_t cb_zout   = tt::CBIndex::c_6; // Output Z_out -> DRAM via NoC 0
    constexpr uint32_t cb_yout   = tt::CBIndex::c_7; // Output Y_out -> DRAM via NoC 1
    constexpr uint32_t BLOCK     = 8u;

    // Wait ONCE for persistent scaler (1/D) and gamma tiles [0..Kt-1]
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_g, Kt);

    for (uint32_t m = 0; m < num_mt_core; ++m) {
        // ====================================================================
        // Stage 1: Z = X + R -> dual-packed to CB6 (DRAM Z_out) AND CB4 (L1 Z)
        // ====================================================================
        binary_op_init_common(cb_x, cb_r, cb_z);
        add_tiles_init(cb_x, cb_r);
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_wait_front(cb_x, BLOCK);
            cb_wait_front(cb_r, BLOCK);
            cb_reserve_back(cb_z,    b);
            cb_reserve_back(cb_zout, BLOCK);

            tile_regs_acquire();
            for (uint32_t j = 0; j < b; ++j) {
                add_tiles(cb_x, cb_r, j, j, j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) {
                pack_tile(j, cb_zout);
                pack_tile(j, cb_z);
            }
            tile_regs_release();

            cb_pop_front(cb_x, BLOCK);
            cb_pop_front(cb_r, BLOCK);
            cb_push_back(cb_zout, BLOCK);
            cb_push_back(cb_z,    b);
        }

        // ====================================================================
        // Stage 2: Z^2 = Z * Z -> CB5 (batched BLOCK=4 in DST!)
        // ====================================================================
        cb_wait_front(cb_z, Kt);
        mul_tiles_init(cb_z, cb_z);
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_reserve_back(cb_sq, b);

            tile_regs_acquire();
            for (uint32_t j = 0; j < b; ++j) {
                mul_tiles(cb_z, cb_z, kt + j, kt + j, j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) {
                pack_tile(j, cb_sq);
            }
            tile_regs_release();

            cb_push_back(cb_sq, b);
        }

        // ====================================================================
        // Stage 3: Row-wise Mean(Z^2) + SFPU rsqrt(mean_sq + eps) -> CB5 [1]
        //   Scaler tile already holds (1/D) so reduce_tile accumulates mean_sq
        //   directly with zero BF16 overflow and zero extra multiply!
        // ====================================================================
        cb_wait_front(cb_sq, Kt);
        reduce_init<true, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_sq);

        tile_regs_acquire();
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, kt, 0, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init<false>();
        rsqrt_tile<false>(0);
        tile_regs_commit();

        cb_pop_front(cb_sq, Kt);
        cb_reserve_back(cb_sq, 1);

        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();

        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_sq);
        cb_push_back(cb_sq, 1);

        // ====================================================================
        // Stage 4: Y_out = (Z * bcast_col(inv_rms)) * G (DEST_TO_SRCA!) -> CB7
        // ====================================================================
        cb_wait_front(cb_sq, 1);
        init_bcast<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_z, cb_sq, cb_yout);
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_reserve_back(cb_yout, BLOCK);

            tile_regs_acquire();
            mul_bcast_cols_init_short(cb_z, cb_sq);
            for (uint32_t j = 0; j < b; ++j) {
                mul_tiles_bcast<BroadcastType::COL>(cb_z, cb_sq, kt + j, 0, j);
            }
            binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g);
            for (uint32_t j = 0; j < b; ++j) {
                binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g, kt + j, j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) {
                pack_tile(j, cb_yout);
            }
            tile_regs_release();

            cb_push_back(cb_yout, BLOCK);
        }

        cb_pop_front(cb_sq, 1);
        cb_pop_front(cb_z,  Kt);
    }

    cb_pop_front(cb_g, Kt);
    cb_pop_front(cb_scaler, 1);
}
} // namespace NAMESPACE
