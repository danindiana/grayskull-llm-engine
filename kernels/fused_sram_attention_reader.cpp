// ============================================================================
// grayskull-llm-engine — Custom RISC-V Reader Kernel (BRISC / NoC 0):
//   Single-Pass Fused L1 Flash-Attention-in-SRAM
//   (arXiv:2407.13885 Attention in SRAM on Grayskull + arXiv:2507.11331)
//
// Computes full multi-head scaled dot-product attention ENTIRELY in L1 SRAM
// with ZERO O(S^2) intermediate DRAM traffic for QK^T or Softmax(QK^T):
//   Out[h, m] = Softmax((Q[h, m] @ K^T[h]) * scale) @ V[h]
//
// Contiguous CB0..CB7 (8 CBs):
//   CB0 = Q_row [Kt]            (BRISC NoC 0 RX)
//   CB1 = KT_head [Kt * St]     (BRISC NoC 0 RX, cached in L1 per head!)
//   CB2 = V_head [St * Kt]      (NCRISC NoC 1 RX, cached in L1 per head!)
//   CB3 = scaler (1.0f) [1]     (synthesized in L1 — ZERO DRAM read!)
//   CB4 = Scores / Probs [St]   (100% L1-resident!)
//   CB5 = RowMax / InvSum [1]   (100% L1-resident!)
//   CB6 = Exp(Scores-Max) [St]  (100% L1-resident!)
//   CB7 = Out_row [Kt]          (NCRISC NoC 1 TX -> DRAM)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t q_addr      = get_arg_val<uint32_t>(0);
    const uint32_t kt_addr     = get_arg_val<uint32_t>(1);
    const uint32_t start_work  = get_arg_val<uint32_t>(2); // global query-row-tile index in [0 .. H*St - 1]
    const uint32_t num_work    = get_arg_val<uint32_t>(3);
    const uint32_t St          = get_arg_val<uint32_t>(4); // S / 32
    const uint32_t Kt          = get_arg_val<uint32_t>(5); // D / 32
    if (num_work == 0u || St == 0u || Kt == 0u) return;

    constexpr uint32_t cb_q      = tt::CBIndex::c_0;
    constexpr uint32_t cb_kt     = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;

    const uint32_t tile_bytes = get_tile_size(cb_q);
    const DataFormat df       = get_dataformat(cb_q);

    // 1. Synthesize 1.0f reduction scaler tile directly in L1 CB3 (ZERO DRAM read!)
    cb_reserve_back(cb_scaler, 1);
    uint32_t* sc_w = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    constexpr uint32_t PACKED_ONE_BF16 = 0x3F803F80u;
    for (uint32_t i = 0; i < 512u; ++i) sc_w[i] = PACKED_ONE_BF16;
    cb_push_back(cb_scaler, 1);

    const InterleavedAddrGenFast<true> s_q  = {q_addr,  tile_bytes, df};
    const InterleavedAddrGenFast<true> s_kt = {kt_addr, tile_bytes, df};

    const uint32_t head_kt_tiles = Kt * St;
    uint32_t prev_head = 0xFFFFFFFFu;

    for (uint32_t w = 0; w < num_work; ++w) {
        const uint32_t g_row = start_work + w;
        const uint32_t head  = g_row / St;

        // Reload K^T[head] into L1 CB1 ONLY when transitioning to a new attention head!
        if (head != prev_head) {
            const uint32_t kt_base = head * head_kt_tiles;
            cb_reserve_back(cb_kt, head_kt_tiles);
            uint32_t l1_kt = get_write_ptr(cb_kt);
            for (uint32_t i = 0; i < head_kt_tiles; ++i) {
                noc_async_read_tile(kt_base + i, s_kt, l1_kt);
                l1_kt += tile_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_kt, head_kt_tiles);
            prev_head = head;
        }

        // Stream Q_row [0..Kt-1] into CB0
        const uint32_t q_base = g_row * Kt;
        cb_reserve_back(cb_q, Kt);
        uint32_t l1_q = get_write_ptr(cb_q);
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            noc_async_read_tile(q_base + kt, s_q, l1_q);
            l1_q += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, Kt);
    }
}
