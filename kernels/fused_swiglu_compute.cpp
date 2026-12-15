// Custom RISC-V Tensix Compute Kernel: Single-Pass Fused L1 SwiGLU
// Computes out = SiLU(gate) * up with ZERO intermediate DRAM round-trip!
// CB0 (gate) -> DST -> SFPU silu_tile -> L1 scratch CB2 -> FPU mul_tiles(CB2, CB1) -> CB16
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
    constexpr uint32_t cb_tmp  = tt::CBIndex::c_2;  // L1-resident scratch (never touches DRAM!)
    constexpr uint32_t cb_out  = tt::CBIndex::c_16;

    unary_op_init_common(cb_gate, cb_tmp);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        // Stage 1: SiLU(gate) -> L1 scratch CB2
        cb_wait_front(cb_gate, 1);
        cb_reserve_back(cb_tmp, 1);

        copy_tile_to_dst_init_short(cb_gate);
        silu_tile_init();
        tile_regs_acquire();
        copy_tile(cb_gate, 0, 0);
        silu_tile(0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();

        cb_pop_front(cb_gate, 1);
        cb_push_back(cb_tmp, 1);

        // Stage 2: CB2 (SiLU(gate)) * CB1 (up) -> CB16
        cb_wait_front(cb_tmp, 1);
        cb_wait_front(cb_up, 1);
        cb_reserve_back(cb_out, 1);

        mul_tiles_init(cb_tmp, cb_up);
        tile_regs_acquire();
        mul_tiles(cb_tmp, cb_up, 0, 0, 0);
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_pop_front(cb_tmp, 1);
        cb_pop_front(cb_up, 1);
        cb_push_back(cb_out, 1);
    }
}
} // namespace NAMESPACE
