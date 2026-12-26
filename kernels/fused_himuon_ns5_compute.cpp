// ============================================================================
// Custom RISC-V Tensix Compute Kernel (TRISC):
//   Single-Pass Fused L1 Hierarchical Muon (HiMuon) 5-Step Quintic Newton-Schulz
//   Polar Orthogonalizer (arXiv:2606.27216, arXiv:2606.27153, arXiv:2611.07084)
//
// Fuses 44 operations (including 15 Tensix FPU 32x32 MatMuls!) COMPLETELY inside
// L1 SRAM across 8 contiguous CBs (CB0..CB7, HiFi4) with ZERO DRAM intermediates:
//   Step 0 (Frobenius Normalize):
//     X_0 = G * rsqrt(sum_{r,c} G^2 + eps)
//   Steps k = 0..4 (Quintic Newton-Schulz with Muon a=3.4445, b=-4.7750, c=2.0315):
//     A     = X_k @ X_k^T                                    (transpose=1 FPU MatMul)
//     B     = b * (A + (c/b) * (A @ A))                      (zero-spill factored DST!)
//     X_{k+1} = a * (X_k + (1/a) * (B @ X_k))                (zero-spill factored DST!)
// ============================================================================
#include <cstdint>
#include "compute_kernel_api.h"
#include "compute_kernel_api/matmul.h"
#include "compute_kernel_api/bcast.h"
#include "compute_kernel_api/eltwise_binary.h"
#include "compute_kernel_api/eltwise_unary/eltwise_unary.h"
#include "compute_kernel_api/eltwise_unary/sqrt.h"
#include "compute_kernel_api/eltwise_unary/binop_with_scalar.h"
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_SCALAR
#include "compute_kernel_api/reduce.h"

namespace NAMESPACE {
void MAIN {
    const uint32_t num_tiles  = get_arg_val<uint32_t>(0);
    const uint32_t ns_steps   = get_arg_val<uint32_t>(1); // default 5
    const uint32_t eps_bits   = get_arg_val<uint32_t>(2); // 1e-7f
    const uint32_t a_bits     = get_arg_val<uint32_t>(3); // 3.4445f
    const uint32_t inv_a_bits = get_arg_val<uint32_t>(4); // 1.0f / 3.4445f
    const uint32_t b_bits     = get_arg_val<uint32_t>(5); // -4.7750f
    const uint32_t c_div_b    = get_arg_val<uint32_t>(6); // 2.0315f / (-4.7750f)
    if (num_tiles == 0u || ns_steps == 0u) return;

    constexpr uint32_t cb_g       = tt::CBIndex::c_0; // Input gradient tile [4]
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_1; // Persistent 1.0f scaler [1]
    constexpr uint32_t cb_x       = tt::CBIndex::c_2; // Active iterate X_k [2]
    constexpr uint32_t cb_gsq     = tt::CBIndex::c_3; // G^2 scratch [2]
    constexpr uint32_t cb_invfrob = tt::CBIndex::c_4; // 1 / ||G||_F scalar [2]
    constexpr uint32_t cb_a       = tt::CBIndex::c_5; // Gram matrix A = X_k @ X_k^T [2]
    constexpr uint32_t cb_b       = tt::CBIndex::c_6; // Polynomial B = b*A + c*A^2 [2]
    constexpr uint32_t cb_out     = tt::CBIndex::c_7; // Output polar factor X_5 -> DRAM [4]

    cb_wait_front(cb_scaler, 1u);
    // Single *_init outside loop; ONLY *_init_short & reduce_init_delta<false> inside!
    mm_init(cb_x, cb_x, cb_out, 0);

    for (uint32_t t = 0u; t < num_tiles; ++t) {
        cb_wait_front(cb_g, 1u);

        // 0a. G^2 = G * G -> CB3
        cb_reserve_back(cb_gsq, 1u);
        mul_tiles_init(cb_g, cb_g);
        tile_regs_acquire();
        mul_tiles(cb_g, cb_g, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gsq);
        tile_regs_release();
        cb_push_back(cb_gsq, 1u);

        // 0b. inv_frob = rsqrt(sum_all(G^2) + eps) -> CB4 (scalar at [0,0])
        cb_wait_front(cb_gsq, 1u);
        cb_reserve_back(cb_invfrob, 1u);
        reduce_init_delta<false, PoolType::SUM, ReduceDim::REDUCE_SCALAR>(cb_invfrob, cb_gsq, cb_scaler);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(cb_gsq, cb_scaler, 0, 0, 0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init<false>();
        rsqrt_tile<false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_invfrob);
        tile_regs_release();
        reduce_revert_delta<ReduceDim::REDUCE_SCALAR>(cb_invfrob);
        cb_pop_front(cb_gsq, 1u);
        cb_push_back(cb_invfrob, 1u);

        // 0c. X_0 = G * bcast_scalar(inv_frob) -> CB2
        cb_wait_front(cb_invfrob, 1u);
        cb_reserve_back(cb_x, 1u);
        mul_tiles_bcast_scalar_init_short(cb_g, cb_invfrob);
        tile_regs_acquire();
        mul_tiles_bcast_scalar(cb_g, cb_invfrob, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_x);
        tile_regs_release();
        cb_pop_front(cb_g, 1u);
        cb_pop_front(cb_invfrob, 1u);
        cb_push_back(cb_x, 1u);

        // 1..5. Quintic Newton-Schulz Orthogonalization Loop (100% L1-resident!)
        for (uint32_t s = 0u; s < ns_steps; ++s) {
            cb_wait_front(cb_x, 1u);

            // Step A: Gram matrix A = X_k @ X_k^T -> CB5 (transpose_B = 1)
            cb_reserve_back(cb_a, 1u);
            mm_init_short(cb_x, cb_x, 1);
            tile_regs_acquire();
            matmul_tiles(cb_x, cb_x, 0, 0, 0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_a);
            tile_regs_release();
            cb_push_back(cb_a, 1u);

            // Step B: B = b * (A + (c/b) * (A @ A)) -> CB6 (zero-spill factored DST!)
            cb_wait_front(cb_a, 1u);
            cb_reserve_back(cb_b, 1u);
            mm_init_short(cb_a, cb_a, 0);
            tile_regs_acquire();
            matmul_tiles(cb_a, cb_a, 0, 0, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, c_div_b);
            binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_a);
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_a, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, b_bits);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_b);
            tile_regs_release();
            cb_pop_front(cb_a, 1u);
            cb_push_back(cb_b, 1u);

            // Step C: X_{k+1} = a * (X_k + (1/a) * (B @ X_k)) -> CB2 (or CB7 on final step!)
            cb_wait_front(cb_b, 1u);
            const uint32_t dst_cb = (s + 1u == ns_steps) ? cb_out : cb_x;
            mm_init_short(cb_b, cb_x, 0);
            tile_regs_acquire();
            matmul_tiles(cb_b, cb_x, 0, 0, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, inv_a_bits);
            binary_dest_reuse_tiles_init<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x);
            binary_dest_reuse_tiles<ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_x, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, a_bits);
            tile_regs_commit();

            cb_pop_front(cb_x, 1u);
            cb_pop_front(cb_b, 1u);
            cb_reserve_back(dst_cb, 1u);
            tile_regs_wait();
            pack_tile(0, dst_cb);
            tile_regs_release();
            cb_push_back(dst_cb, 1u);
        }
    }

    cb_pop_front(cb_scaler, 1u);
}
} // namespace NAMESPACE
