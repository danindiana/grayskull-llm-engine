// ============================================================================
// grayskull-llm-engine — Phase 2M: IO-Aware FlashSinkhorn (arXiv:2602.03067)
//   NCRISC Dataflow (RISCV_1 / NOC_1): Caches key bias B [Mt] ONCE in L1 (CB2),
//   writes updated dual potentials f_hat_I from CB7 -> DRAM (Mt x compressed!)
// ============================================================================
#include <cstdint>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t bias_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_arg_val<uint32_t>(1);
    const uint32_t start_nt  = get_arg_val<uint32_t>(2);
    const uint32_t num_nt    = get_arg_val<uint32_t>(3);
    const uint32_t Mt        = get_arg_val<uint32_t>(4);
    if (num_nt == 0u || Mt == 0u) return;

    constexpr uint32_t cb_bias = tt::CBIndex::c_2;
    constexpr uint32_t cb_out  = tt::CBIndex::c_7;

    const uint32_t tile_bytes = get_tile_size(cb_bias);
    const DataFormat df = get_dataformat(cb_bias);

    const InterleavedAddrGenFast<true> s_bias = {.bank_base_address = bias_addr, .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_out  = {.bank_base_address = out_addr,  .page_size = tile_bytes, .data_format = df};

    // Cache key bias row-broadcast tiles B [Mt] ONCE in L1!
    cb_reserve_back(cb_bias, Mt);
    const uint32_t b_dst = get_write_ptr(cb_bias);
    for (uint32_t j = 0u; j < Mt; ++j) {
        noc_async_read_tile(j, s_bias, b_dst + j * tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_bias, Mt);

    // Write compressed dual potential tiles f_hat_I (1 tile per 32 source points!)
    for (uint32_t r = 0u; r < num_nt; ++r) {
        cb_wait_front(cb_out, 1u);
        noc_async_write_tile(start_nt + r, s_out, get_read_ptr(cb_out));
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1u);
    }
}
