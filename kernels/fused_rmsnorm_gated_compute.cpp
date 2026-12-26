// ============================================================================
// Custom RISC-V Tensix Compute Kernel (TRISC):
//   Single-Pass Fused L1 RMSNormGated (Qwen3.5 / Gated DeltaNet, arXiv:2412.06464)
//
// Fuses 8 separate operations into ONE Grayskull program launch across 7
// contiguous CBs (CB0..CB6) with HiFi4 precision and DEST_TO_SRCA zero-spill:
//   Stage 1 (BLOCK=8):        Y^2 = Y * Y -> CB4 [Kt]
//   Stage 2 (single DST[0]):  inv_rms = rsqrt(row_sum(Y^2 * (1/D)) + eps) -> CB5 [1]
//   Stage 3 (BLOCK=8):        GZ = SiLU(Z) * G (in-DST DEST_TO_SRCA!) -> reuse CB4 [Kt]
//   Stage 4 (BLOCK=8):        Out = (Y * bcast_col(inv_rms)) * GZ (DEST_TO_SRCA!) -> CB6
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
    const uint32_t eps_bits    = get_arg_val<uint32_t>(2); // FP32 bits of rms_norm_eps

    constexpr uint32_t cb_y       = tt::CBIndex::c_0; // Y full row [Kt]
    constexpr uint32_t cb_z       = tt::CBIndex::c_1; // Z gate stream [16]
    constexpr uint32_t cb_g       = tt::CBIndex::c_2; // Persistent gamma [Kt]
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_3; // Constant (1/D) tile [1]
    constexpr uint32_t cb_scratch = tt::CBIndex::c_4; // Reused L1 row buffer: Y^2 [Kt], then G*SiLU(Z) [Kt]
    constexpr uint32_t cb_invrms  = tt::CBIndex::c_5; // Single inv_rms tile [1]
    constexpr uint32_t cb_out     = tt::CBIndex::c_6; // Output stream [16]
    constexpr uint32_t BLOCK      = 8u;

    // Wait ONCE for persistent scaler (1/D) and gamma tiles [0..Kt-1]
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_g, Kt);

    for (uint32_t m = 0; m < num_mt_core; ++m) {
        // ====================================================================
        // Stage 1: Y^2 = Y * Y -> CB4 [Kt] (FPU HiFi4 batched BLOCK=8)
        // ====================================================================
        cb_wait_front(cb_y, Kt);
        binary_op_init_common(cb_y, cb_y, cb_scratch);
        mul_tiles_init(cb_y, cb_y);
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_reserve_back(cb_scratch, b);

            tile_regs_acquire();
            for (uint32_t j = 0; j < b; ++j) {
                mul_tiles(cb_y, cb_y, kt + j, kt + j, j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) {
                pack_tile(j, cb_scratch);
            }
            tile_regs_release();

            cb_push_back(cb_scratch, b);
        }

        // ====================================================================
        // Stage 2: Row-wise Mean(Y^2) + SFPU rsqrt(mean_sq + eps) -> CB5 [1]
        // ====================================================================
        cb_wait_front(cb_scratch, Kt);
        reduce_init<true, PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_scratch, cb_scaler, cb_invrms);

        tile_regs_acquire();
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_scratch, cb_scaler, kt, 0, 0);
        }
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init<false>();
        rsqrt_tile<false>(0);
        tile_regs_commit();

        cb_pop_front(cb_scratch, Kt);
        cb_reserve_back(cb_invrms, 1);

        tile_regs_wait();
        pack_tile(0, cb_invrms);
        tile_regs_release();

        reduce_revert_delta<ReduceDim::REDUCE_ROW>(cb_invrms);
        cb_push_back(cb_invrms, 1);

        // ====================================================================
        // Stage 3: GZ = SiLU(Z) * G (in-DST DEST_TO_SRCA!) -> reuse CB4 [Kt]
        //   Clean separation from Stage 4 eliminates bcast/unary mode ping-pong!
        // ====================================================================
        unary_op_init_common(cb_z, cb_scratch);
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_wait_front(cb_z, BLOCK);
            cb_reserve_back(cb_scratch, b);

            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_z);
            silu_tile_init();
            for (uint32_t j = 0; j < b; ++j) {
                copy_tile(cb_z, j, j);
                silu_tile(j);
            }
            binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g);
            for (uint32_t j = 0; j < b; ++j) {
                binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_g, kt + j, j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) {
                pack_tile(j, cb_scratch);
            }
            tile_regs_release();

            cb_pop_front(cb_z, BLOCK);
            cb_push_back(cb_scratch, b);
        }

        // ====================================================================
        // Stage 4: Out = (Y * bcast_col(inv_rms)) * GZ (DEST_TO_SRCA!) -> CB6
        //   init_bcast hoisted ONCE before the kt loop (Grayskull semaphore rule!)
        // ====================================================================
        cb_wait_front(cb_invrms,  1);
        cb_wait_front(cb_scratch, Kt);
        init_bcast<EltwiseBinaryType::ELWMUL, BroadcastType::COL>(cb_y, cb_invrms, cb_out);
        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_reserve_back(cb_out, BLOCK);

            tile_regs_acquire();
            mul_bcast_cols_init_short(cb_y, cb_invrms);
            for (uint32_t j = 0; j < b; ++j) {
                mul_tiles_bcast<BroadcastType::COL>(cb_y, cb_invrms, kt + j, 0, j);
            }
            binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scratch);
            for (uint32_t j = 0; j < b; ++j) {
                binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scratch, kt + j, j);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t j = 0; j < b; ++j) {
                pack_tile(j, cb_out);
            }
            tile_regs_release();

            cb_push_back(cb_out, BLOCK);
        }

        cb_pop_front(cb_scratch, Kt);
        cb_pop_front(cb_invrms,  1);
        cb_pop_front(cb_y,       Kt);
    }

    cb_pop_front(cb_g, Kt);
    cb_pop_front(cb_scaler, 1);
}
} // namespace NAMESPACE
