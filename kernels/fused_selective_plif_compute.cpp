// ============================================================================
// grayskull-llm-engine — Custom RISC-V Compute Kernel (TRISC):
//   Single-Pass Fused L1 SelectivePLIF Spiking SSM Membrane Step
//   (NeuronSpark: Selective Spiking State Space Models, arXiv:2603.16148)
//
// Fuses 7 separate ops across 8 contiguous CBs (CB0..CB7) using DEST_TO_SRCA:
//   Pass 1a: Scr   = Gain * I_t
//   Pass 1b: Scr   = Beta * V_prev + Scr                (V_pre, reuses CB5!)
//   Pass 2a: S_out = gez(V_pre - Theta)                 -> CB6 (DRAM!)
//   Pass 2b: V_out = V_pre - gez(V_pre - Theta) * Theta -> CB7 (DRAM!)
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/negative.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_vp   = tt::CBIndex::c_0;
    constexpr uint32_t cb_beta = tt::CBIndex::c_1;
    constexpr uint32_t cb_gain = tt::CBIndex::c_2;
    constexpr uint32_t cb_it   = tt::CBIndex::c_3;
    constexpr uint32_t cb_th   = tt::CBIndex::c_4;
    constexpr uint32_t cb_scr  = tt::CBIndex::c_5; // 8-tile L1 scratch (Gain*I_t -> V_pre)
    constexpr uint32_t cb_sout = tt::CBIndex::c_6; // Output spikes S_t -> DRAM
    constexpr uint32_t cb_vout = tt::CBIndex::c_7; // Output soft-reset V_next -> DRAM
    constexpr uint32_t BLOCK   = 8u;

    binary_op_init_common(cb_vp, cb_beta, cb_vout);

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        // Pass 1a: Scr = Gain * I_t
        cb_wait_front(cb_gain, b);
        cb_wait_front(cb_it,   b);
        cb_reserve_back(cb_scr, b);
        tile_regs_acquire();
        mul_tiles_init(cb_gain, cb_it);
        for (uint32_t j = 0; j < b; ++j) {
            mul_tiles(cb_gain, cb_it, j, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_scr);
        tile_regs_release();
        cb_pop_front(cb_gain, b);
        cb_pop_front(cb_it,   b);
        cb_push_back(cb_scr,  b);

        // Pass 1b: V_pre = Beta * V_prev + Scr -> reuse CB5 (pop -> reserve!)
        cb_wait_front(cb_vp,   b);
        cb_wait_front(cb_beta, b);
        cb_wait_front(cb_scr,  b);
        tile_regs_acquire();
        mul_tiles_init(cb_beta, cb_vp);
        for (uint32_t j = 0; j < b; ++j) {
            mul_tiles(cb_beta, cb_vp, j, j, j);
        }
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scr);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scr, j, j);
        }
        tile_regs_commit();
        cb_pop_front(cb_vp,   b);
        cb_pop_front(cb_beta, b);
        cb_pop_front(cb_scr,  b);
        cb_reserve_back(cb_scr, b);
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_scr);
        tile_regs_release();
        cb_push_back(cb_scr, b);

        // Pass 2a: S_out = gez(V_pre - Theta) -> CB6 (DRAM)
        cb_wait_front(cb_scr, b);
        cb_wait_front(cb_th,  b);
        cb_reserve_back(cb_sout, b);
        tile_regs_acquire();
        sub_tiles_init(cb_scr, cb_th);
        for (uint32_t j = 0; j < b; ++j) {
            sub_tiles(cb_scr, cb_th, j, j, j);
        }
        gez_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            gez_tile(j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_sout);
        tile_regs_release();
        cb_push_back(cb_sout, b);

        // Pass 2b: V_out = V_pre - gez(V_pre - Theta) * Theta (5-op in-DST chain!) -> CB7 (DRAM)
        cb_reserve_back(cb_vout, b);
        tile_regs_acquire();
        sub_tiles_init(cb_scr, cb_th);
        for (uint32_t j = 0; j < b; ++j) {
            sub_tiles(cb_scr, cb_th, j, j, j);
        }
        gez_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            gez_tile(j);
        }
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_th);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_th, j, j);
        }
        negative_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            negative_tile(j);
        }
        binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scr);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_scr, j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) pack_tile(j, cb_vout);
        tile_regs_release();
        cb_pop_front(cb_scr, b);
        cb_pop_front(cb_th,  b);
        cb_push_back(cb_vout, b);
    }
}
} // namespace NAMESPACE
