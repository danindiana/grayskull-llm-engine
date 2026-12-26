// ============================================================================
// grayskull-llm-engine — Custom RISC-V Reader Kernel v2 (BRISC / NoC 0):
//   Phase 2G: Weight-Stationary BM-Amortized 1.58-Bit Ternary BitNet Linear
//   (SPARTA arXiv:2610.34824 + BITCOS arXiv:2609.16338 + BitPrefill 2611.26657)
//
// Streams bm activation tiles X[m0..m0+bm-1, kt] per kt into double-buffered
// CB0 (32 KB, works for arbitrary K!) so each unpacked ternary weight tile on
// NCRISC is reused across ALL bm rows (4x-8x unpack amortization on Prefill/Batch!)
// and drains the bm*bn (<= 8) output tiles from CB2 -> DRAM!
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr      = get_arg_val<uint32_t>(0);
    const uint32_t y_addr      = get_arg_val<uint32_t>(1);
    const uint32_t start_mt    = get_arg_val<uint32_t>(2);
    const uint32_t num_mt      = get_arg_val<uint32_t>(3);
    const uint32_t Kt          = get_arg_val<uint32_t>(4);
    const uint32_t Nt_total    = get_arg_val<uint32_t>(5);
    const uint32_t start_nt    = get_arg_val<uint32_t>(6);
    const uint32_t num_nt      = get_arg_val<uint32_t>(7);
    const uint32_t BM          = get_arg_val<uint32_t>(8); // BM * BN <= 8
    const uint32_t BN          = get_arg_val<uint32_t>(9);
    if (num_mt == 0u || Kt == 0u || num_nt == 0u || BM == 0u || BN == 0u) return;

    constexpr uint32_t cb_x   = tt::CBIndex::c_0; // 16 tiles, fixed stride 8
    constexpr uint32_t cb_y   = tt::CBIndex::c_2; // 16 tiles, fixed stride 8
    constexpr uint32_t STRIDE = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_x);
    const DataFormat df       = get_dataformat(cb_x);

    const InterleavedAddrGenFast<true> s_x = {.bank_base_address = x_addr, .page_size = tile_bytes, .data_format = df};
    const InterleavedAddrGenFast<true> s_y = {.bank_base_address = y_addr, .page_size = tile_bytes, .data_format = df};

    for (uint32_t m_off = 0; m_off < num_mt; m_off += BM) {
        const uint32_t bm = (num_mt - m_off < BM) ? (num_mt - m_off) : BM;
        const uint32_t mt0 = start_mt + m_off;

        for (uint32_t n_off = 0; n_off < num_nt; n_off += BN) {
            const uint32_t bn = (num_nt - n_off < BN) ? (num_nt - n_off) : BN;
            const uint32_t nt0 = start_nt + n_off;

            // Stream X[mt0..mt0+bm-1, kt] per kt in lockstep with NCRISC ternary W unpack
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                cb_reserve_back(cb_x, STRIDE);
                uint32_t l1_x = get_write_ptr(cb_x);
                for (uint32_t mi = 0; mi < bm; ++mi) {
                    noc_async_read_tile((mt0 + mi) * Kt + kt, s_x, l1_x);
                    l1_x += tile_bytes;
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, STRIDE);
            }

            // Drain bm * bn output tiles Y[mt0+mi, nt0+ni] -> DRAM
            cb_wait_front(cb_y, STRIDE);
            uint32_t l1_y = get_read_ptr(cb_y);
            for (uint32_t mi = 0; mi < bm; ++mi) {
                const uint32_t y_row = (mt0 + mi) * Nt_total + nt0;
                for (uint32_t ni = 0; ni < bn; ++ni) {
                    noc_async_write_tile(y_row + ni, s_y, l1_y);
                    l1_y += tile_bytes;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_y, STRIDE);
        }
    }
    noc_async_write_barrier();
}
