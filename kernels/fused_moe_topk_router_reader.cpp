// ============================================================================
// Custom RISC-V Dataflow Kernel (BRISC / NOC_0):
//   Hybrid TRISC+RV32I Sparse MoE Top-K Router Reader (DeepSeek-V3 / Qwen3-MoE)
//   Refactors RedFuser (arXiv:2603.10026) & Mega-Gate SRAM MoE Routing.
//
// Synthesizes 1.0f BF16 reduction scaler ONCE in L1 (CB1) and streams router
// logit tile-rows [Mt, Kt] into CB0 (double-buffered).
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t logits_addr = get_arg_val<uint32_t>(0);
    const uint32_t start_mt    = get_arg_val<uint32_t>(1);
    const uint32_t num_mt      = get_arg_val<uint32_t>(2);
    const uint32_t Kt          = get_arg_val<uint32_t>(3);
    if (num_mt == 0u || Kt == 0u) return;

    constexpr uint32_t cb_logits = tt::CBIndex::c_0;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_1;

    const uint32_t tile_bytes = get_tile_size(cb_logits);
    const DataFormat df = get_dataformat(cb_logits);
    const InterleavedAddrGenFast<true> s_in = {.bank_base_address = logits_addr, .page_size = tile_bytes, .data_format = df};

    // Synthesize 1.0f BF16 scaler tile ONCE in L1 (ZERO DRAM read!)
    cb_reserve_back(cb_scaler, 1u);
    uint32_t* sc_ptr = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0u; i < 512u; ++i) sc_ptr[i] = 0x3F803F80u;
    asm volatile("" ::: "memory");
    cb_push_back(cb_scaler, 1u);

    uint32_t tile_base = 0u;
    for (uint32_t m = 0u; m < start_mt; ++m) tile_base += Kt;

    for (uint32_t m = 0u; m < num_mt; ++m) {
        cb_reserve_back(cb_logits, Kt);
        const uint32_t dst = get_write_ptr(cb_logits);
        for (uint32_t k = 0u; k < Kt; ++k) {
            noc_async_read_tile(tile_base + k, s_in, dst + k * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_logits, Kt);
        tile_base += Kt;
    }
}
