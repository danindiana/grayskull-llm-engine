// ============================================================================
// grayskull-llm-engine — Phase 2M: IO-Aware FlashSinkhorn (arXiv:2602.03067)
//   BRISC Dataflow (RISCV_0 / NOC_0): Synthesizes 1.0f scaler ONCE in L1 (CB3),
//   caches target point cloud K^T [Kt * Mt] ONCE in L1 (CB1), and streams
//   assigned source row-blocks Q_I [Kt] -> CB0!
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t q_addr   = get_arg_val<uint32_t>(0);
    const uint32_t kt_addr  = get_arg_val<uint32_t>(1);
    const uint32_t start_nt = get_arg_val<uint32_t>(2);
    const uint32_t num_nt   = get_arg_val<uint32_t>(3);
    const uint32_t Kt       = get_arg_val<uint32_t>(4);
    const uint32_t Mt       = get_arg_val<uint32_t>(5);
    if (num_nt == 0u || Kt == 0u || Mt == 0u) return;

    constexpr uint32_t cb_q      = tt::CBIndex::c_0;
    constexpr uint32_t cb_kt     = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;

    const uint32_t tile_bytes = get_tile_size(cb_q);
    const DataFormat df = get_dataformat(cb_q);

    const InterleavedAddrGenFast<true> s_q  = {.bank_base_address = q_addr,  .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_kt = {.bank_base_address = kt_addr, .page_size = tile_bytes, .data_format = df};

    // Synthesize constant 1.0f (BF16 0x3F80) reduction scaler ONCE in L1!
    cb_reserve_back(cb_scaler, 1u);
    uint32_t* sc = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0u; i < 512u; ++i) sc[i] = 0x3F803F80u;
    asm volatile("" ::: "memory");
    cb_push_back(cb_scaler, 1u);

    // Load persistent K^T [Kt x Mt] ONCE into L1 SRAM (reused across all source rows!)
    const uint32_t kt_tiles = Kt * Mt;
    cb_reserve_back(cb_kt, kt_tiles);
    const uint32_t kt_dst = get_write_ptr(cb_kt);
    for (uint32_t i = 0u; i < kt_tiles; ++i) {
        noc_async_read_tile(i, s_kt, kt_dst + i * tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_kt, kt_tiles);

    // Stream assigned source rows Q_I [Kt] -> CB0
    uint32_t q_base = start_nt * Kt;
    for (uint32_t r = 0u; r < num_nt; ++r) {
        cb_reserve_back(cb_q, Kt);
        const uint32_t q_dst = get_write_ptr(cb_q);
        for (uint32_t k = 0u; k < Kt; ++k) {
            noc_async_read_tile(q_base + k, s_q, q_dst + k * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, Kt);
        q_base += Kt;
    }
}
