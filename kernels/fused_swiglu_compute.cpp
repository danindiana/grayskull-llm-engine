// ============================================================================
// Custom RISC-V Tensix Compute Kernel v2: Zero-Spill DST-Resident SwiGLU
// Computes out = SiLU(gate) * up in ONE SINGLE DST PASS with ZERO L1 scratch!
//   - Contiguous CB0 (gate), CB1 (up), CB2 (out) -> eliminates CB16 dispatch penalty!
//   - Uses Grayskull hardware DEST_TO_SRCA register reuse (SiLU(gate) never leaves DST!)
//   - Batches BLOCK=8 tiles per tile_regs_acquire -> 16x fewer sync barriers vs v1!
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/tile_move_copy.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_gate = tt::CBIndex::c_0;
    constexpr uint32_t cb_up   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out  = tt::CBIndex::c_2; // Contiguous CB0..CB2, ZERO scratch CB!
    constexpr uint32_t BLOCK   = 8u;

    unary_op_init_common(cb_gate, cb_out);

    for (uint32_t t = 0; t < num_tiles; t += BLOCK) {
        const uint32_t b = (num_tiles - t < BLOCK) ? (num_tiles - t) : BLOCK;

        cb_wait_front(cb_gate, b);
        cb_wait_front(cb_up,   b);
        cb_reserve_back(cb_out, b);

        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_gate);
        for (uint32_t j = 0; j < b; ++j) {
            copy_tile(cb_gate, j, j);
        }
        silu_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            silu_tile(j);
        }
        binary_dest_reuse_tiles_init<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_up);
        for (uint32_t j = 0; j < b; ++j) {
            binary_dest_reuse_tiles<ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_up, j, j);
        }
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t j = 0; j < b; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();

        cb_pop_front(cb_gate, b);
        cb_pop_front(cb_up,   b);
        cb_push_back(cb_out,  b);
    }
}
} // namespace NAMESPACE
