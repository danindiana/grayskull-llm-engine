// ============================================================================
// grayskull-llm-engine — Custom RISC-V Compute Kernel (TRISC):
//   Phase 2H: Single-Pass Fused L1 Mamba-2 / Gated-DeltaNet State Space
//             Duality (SSD) Recurrent Step + Gated Skip Readout
//   (SERESA arXiv:2612.39043 + SSDi8 arXiv:2608.21952 + DeltaNet 2412.06464)
//
// Fuses ALL 11 SSM recurrence + gated readout ops across 9 contiguous CBs
// (CB0..CB8, 1 single 16-tile scratch CB, HiFi4, DEST_TO_SRCA zero-spill):
//   Pass 1: H_next = exp(G_log) * H_prev + BX           -> CB6 (DRAM) & CB8 (L1)
//   Pass 2: S1     = C_proj * H_next                    -> CB8 (L1)
//   Pass 3: S1     = d_skip * X_skip + S1               -> CB8 (L1)
//   Pass 4: Y_out  = SiLU(Z_gate) * S1                  -> CB7 (DRAM!)
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/exp.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles   = get_arg_val<uint32_t>(0);
    const uint32_t d_skip_bits = get_arg_val<uint32_t>(1); // FP32 bits of skip weight D
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_hprev = tt::CBIndex::c_0;
    constexpr uint32_t cb_g     = tt::CBIndex::c_1;
    constexpr uint32_t cb_bx    = tt::CBIndex::c_2;
    constexpr uint32_t cb_c     = tt::CBIndex::c_3;
    constexpr uint32_t cb_x     = tt::CBIndex::c_4;
    constexpr uint32_t cb_z     = tt::CBIndex::c_5;
    constexpr uint32_t cb_hnext = tt::CBIndex::c_6;
    constexpr uint32_t cb_y     = tt::CBIndex::c_7;
    constexpr uint32_t cb_s1    = tt::CBIndex::c_8; // Single reused 16-tile L1 scratch
    constexpr uint32_t BLOCK    = 4u;

    binary_op_init_common(cb_c, cb_s1, cb_y);

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        // ====================================================================
        // Pass 1: H_next = exp(G_log) * H_prev + BX -> CB6 (DRAM) & CB8 (L1)
        // ====================================================================
        cb_wait_front(cb_hprev, b);
        cb_wait_front(cb_g,     b);
        cb_wait_front(cb_bx,    b);
        cb_reserve_back(cb_hnext, b);
        cb_reserve_back(cb_s1,    b);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_g);
        for (uint32_t j = 0; j < b; ++j) copy_tile(cb_g, j, j);
        exp_tile_init<false>();
        for (uint32_t j = 0; j < b; ++j) exp_tile<false>(j);
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_hprev);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_hprev, j, j);
        }
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_bx);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_bx, j, j);
        }
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) {
            pack_tile(j, cb_hnext);
            pack_tile(j, cb_s1);
        }
        tile_regs_release();

        cb_pop_front(cb_hprev, b);
        cb_pop_front(cb_g,     b);
        cb_pop_front(cb_bx,    b);
        cb_push_back(cb_hnext, b);
        cb_push_back(cb_s1,    b);

        // ====================================================================
        // Pass 2: S1 = C_proj * H_next -> reuse CB8 (L1)
        // ====================================================================
        cb_wait_front(cb_c,  b);
        cb_wait_front(cb_s1, b);

        tile_regs_acquire();
        mul_tiles_init(cb_c, cb_s1);
        for (uint32_t j = 0; j < b; ++j) mul_tiles(cb_c, cb_s1, j, j, j);
        tile_regs_commit();

        cb_pop_front(cb_c,  b);
        cb_pop_front(cb_s1, b);
        cb_reserve_back(cb_s1, b);
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_s1);
        tile_regs_release();
        cb_push_back(cb_s1, b);

        // ====================================================================
        // Pass 3: S1 = d_skip * X_skip + S1 -> reuse CB8 (L1)
        // ====================================================================
        cb_wait_front(cb_x,  b);
        cb_wait_front(cb_s1, b);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_x);
        for (uint32_t j = 0; j < b; ++j) copy_tile(cb_x, j, j);
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < b; ++j) mul_unary_tile(j, d_skip_bits);
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_s1);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_s1, j, j);
        }
        tile_regs_commit();

        cb_pop_front(cb_x,  b);
        cb_pop_front(cb_s1, b);
        cb_reserve_back(cb_s1, b);
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_s1);
        tile_regs_release();
        cb_push_back(cb_s1, b);

        // ====================================================================
        // Pass 4: Y_out = SiLU(Z_gate) * S1 -> CB7 (DRAM!)
        // ====================================================================
        cb_wait_front(cb_z,  b);
        cb_wait_front(cb_s1, b);
        cb_reserve_back(cb_y, b);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_z);
        for (uint32_t j = 0; j < b; ++j) copy_tile(cb_z, j, j);
        silu_tile_init();
        for (uint32_t j = 0; j < b; ++j) silu_tile(j);
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_s1);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_s1, j, j);
        }
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_y);
        tile_regs_release();

        cb_pop_front(cb_z,  b);
        cb_pop_front(cb_s1, b);
        cb_push_back(cb_y,  b);
    }
}
} // namespace NAMESPACE
