// ============================================================================
// Custom RISC-V Dataflow Kernel (BRISC / NOC_0):
//   Single-Pass Fused L1 QK-RMSNorm + RoPE Reader (Qwen3 / DeepSeek-V3 / FlashMLA)
//   Refactors RedFuser (arXiv:2603.10026) & FlashMLA QK-Norm+RoPE SRAM Fusion.
//
// Reads:
//   - Generates 1/D BF16 reduction scaler ONCE in L1 -> CB4 (ZERO DRAM read!)
//   - Loads persistent Gamma [Kt] ONCE -> CB3
//   - Streams X rows -> CB0 and Cos rows -> CB1 (supports head-broadcast cos_mod_mt!)
//   (NCRISC streams Sin -> CB2 and writes Out from CB8 for 50/50 Dual-NoC balance!)
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr        = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr      = get_arg_val<uint32_t>(1);
    const uint32_t gamma_addr    = get_arg_val<uint32_t>(2);
    const uint32_t start_mt      = get_arg_val<uint32_t>(3);
    const uint32_t num_mt        = get_arg_val<uint32_t>(4);
    const uint32_t Kt            = get_arg_val<uint32_t>(5);
    const uint32_t cos_mod_mt    = get_arg_val<uint32_t>(6);
    const uint32_t start_cos_m   = get_arg_val<uint32_t>(7);
    const uint32_t inv_d_bf16_u  = get_arg_val<uint32_t>(8); // packed (bf16 << 16) | bf16 of (1.0f / D)
    if (num_mt == 0u || Kt == 0u) return;

    constexpr uint32_t cb_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_cos    = tt::CBIndex::c_1;
    constexpr uint32_t cb_g      = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_4;

    const uint32_t tile_bytes = get_tile_size(cb_x);
    const DataFormat df = get_dataformat(cb_x);

    const InterleavedAddrGenFast<true> s_x   = {.bank_base_address = x_addr,     .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_cos = {.bank_base_address = cos_addr,   .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_g   = {.bank_base_address = gamma_addr, .page_size = tile_bytes, .data_format = df};

    // 1. Synthesize constant (1/D) reduction scaler tile ONCE in L1 (CB4)
    cb_reserve_back(cb_scaler, 1u);
    uint32_t* sc_ptr = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0u; i < 512u; ++i) sc_ptr[i] = inv_d_bf16_u;
    asm volatile("" ::: "memory");
    cb_push_back(cb_scaler, 1u);

    // 2. Load persistent Gamma [Kt] ONCE into L1 (CB3)
    cb_reserve_back(cb_g, Kt);
    uint32_t g_l1 = get_write_ptr(cb_g);
    for (uint32_t k = 0u; k < Kt; ++k) {
        noc_async_read_tile(k, s_g, g_l1 + k * tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_g, Kt);

    // 3. Stream X [Kt] and Cos [Kt] row-by-row with head-broadcast wrap
    uint32_t x_tile_base = 0u;
    for (uint32_t m = 0u; m < start_mt; ++m) x_tile_base += Kt;

    uint32_t cos_m = start_cos_m;
    uint32_t cos_tile_base = 0u;
    for (uint32_t m = 0u; m < start_cos_m; ++m) cos_tile_base += Kt;

    for (uint32_t m = 0u; m < num_mt; ++m) {
        cb_reserve_back(cb_x, Kt);
        cb_reserve_back(cb_cos, Kt);
        const uint32_t x_dst   = get_write_ptr(cb_x);
        const uint32_t cos_dst = get_write_ptr(cb_cos);
        for (uint32_t k = 0u; k < Kt; ++k) {
            noc_async_read_tile(x_tile_base + k, s_x, x_dst + k * tile_bytes);
            noc_async_read_tile(cos_tile_base + k, s_cos, cos_dst + k * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Kt);
        cb_push_back(cb_cos, Kt);

        x_tile_base += Kt;
        if (++cos_m == cos_mod_mt) {
            cos_m = 0u;
            cos_tile_base = 0u;
        } else {
            cos_tile_base += Kt;
        }
    }
}
