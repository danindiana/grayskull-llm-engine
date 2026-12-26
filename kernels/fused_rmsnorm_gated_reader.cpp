// ============================================================================
// Custom RISC-V Tensix Reader Kernel (BRISC / NoC 0):
//   Single-Pass Fused L1 RMSNormGated (Qwen3.5 / Gated DeltaNet, arXiv:2412.06464)
//
// Computes in ONE Grayskull launch with ZERO intermediate DRAM round-trips:
//   Out = RMSNorm(Y) * G * SiLU(Z)
//       = (Y * rsqrt(mean(Y^2) + eps)) * G * (Z * sigmoid(Z))
//
// Contiguous CB0..CB6 (7 CBs, zero non-contiguous CB dispatch gaps!):
//   CB0 = Y full row [Kt] (loaded ONCE per row via BRISC NoC 0)
//   CB1 = Z gate stream [16] (double-buffered 2xBLOCK=8 via NCRISC NoC 1 RX)
//   CB2 = G persistent gamma [Kt] (loaded ONCE via BRISC NoC 0)
//   CB3 = scaler (1/D) [1] (synthesized directly in L1 — ZERO DRAM read!)
//   CB4 = sq / inv_rms [Kt] (L1 scratch: Y^2 [Kt] -> reused for inv_rms [1])
//   CB5 = gz [8] (L1 16KB scratch: G * SiLU(Z) for current BLOCK)
//   CB6 = Out stream [16] (double-buffered 2xBLOCK=8 -> DRAM via NCRISC NoC 1 TX)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t y_addr       = get_arg_val<uint32_t>(0);
    const uint32_t g_addr       = get_arg_val<uint32_t>(1);
    const uint32_t start_mt     = get_arg_val<uint32_t>(2);
    const uint32_t num_mt_core  = get_arg_val<uint32_t>(3);
    const uint32_t Kt           = get_arg_val<uint32_t>(4);
    const uint32_t inv_d_bf16   = get_arg_val<uint32_t>(5); // BF16 bits of (1.0f / D)

    constexpr uint32_t cb_y      = tt::CBIndex::c_0;
    constexpr uint32_t cb_g      = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;

    const uint32_t tile_bytes = get_tile_size(cb_y);
    const DataFormat df       = get_dataformat(cb_y);

    // 1. Synthesize 1/D reduction scaler tile directly in L1 CB3 (ZERO DRAM read!)
    cb_reserve_back(cb_scaler, 1);
    uint32_t* sc_w = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    const uint32_t packed_sc = (inv_d_bf16 & 0xFFFFu) | ((inv_d_bf16 & 0xFFFFu) << 16);
    for (uint32_t i = 0; i < 512u; ++i) sc_w[i] = packed_sc;
    cb_push_back(cb_scaler, 1);

    const InterleavedAddrGenFast<true> s_y = {y_addr, tile_bytes, df};
    const InterleavedAddrGenFast<true> s_g = {g_addr, tile_bytes, df};

    // 2. Load persistent RMSNorm gamma tiles [0..Kt-1] ONCE into L1 CB2!
    cb_reserve_back(cb_g, Kt);
    uint32_t l1_g = get_write_ptr(cb_g);
    for (uint32_t kt = 0; kt < Kt; ++kt) {
        noc_async_read_tile(kt, s_g, l1_g);
        l1_g += tile_bytes;
    }
    noc_async_read_barrier();
    cb_push_back(cb_g, Kt);

    // 3. Stream each full row of Y [0..Kt-1] ONCE into L1 CB0 over NoC 0!
    //    Because CB0 holds exactly Kt tiles (single-row L1 resident), pointers stay
    //    exact across all m even when Kt is not a multiple of BLOCK.
    for (uint32_t m = 0; m < num_mt_core; ++m) {
        const uint32_t row_base = (start_mt + m) * Kt;
        cb_reserve_back(cb_y, Kt);
        uint32_t l1_y = get_write_ptr(cb_y);
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            noc_async_read_tile(row_base + kt, s_y, l1_y);
            l1_y += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_y, Kt);
    }
}
