// ============================================================================
// Custom RISC-V Dataflow Kernel (BRISC / NOC_0):
//   Single-Pass Fused L1 Hierarchical Muon (HiMuon) 5-Step Quintic Newton-Schulz
//   Polar Orthogonalizer Reader (arXiv:2606.27216, arXiv:2606.27153, arXiv:2611.07084)
//
// Synthesizes 1.0f BF16 reduction scaler ONCE in L1 (CB1) and streams 32x32
// tiled momentum-gradient blocks G -> CB0 (double-buffered).
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t g_addr     = get_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(2);
    if (num_tiles == 0u) return;

    constexpr uint32_t cb_g      = tt::CBIndex::c_0;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_1;

    const uint32_t tile_bytes = get_tile_size(cb_g);
    const DataFormat df = get_dataformat(cb_g);
    const InterleavedAddrGenFast<true> s_g = {.bank_base_address = g_addr, .page_size = tile_bytes, .data_format = df};

    // Synthesize constant 1.0f BF16 scaler tile ONCE in L1 (ZERO DRAM read!)
    cb_reserve_back(cb_scaler, 1u);
    uint32_t* sc = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0u; i < 512u; ++i) sc[i] = 0x3F803F80u;
    asm volatile("" ::: "memory");
    cb_push_back(cb_scaler, 1u);

    for (uint32_t i = 0u; i < num_tiles; ++i) {
        cb_reserve_back(cb_g, 1u);
        noc_async_read_tile(start_tile + i, s_g, get_write_ptr(cb_g));
        noc_async_read_barrier();
        cb_push_back(cb_g, 1u);
    }
}
