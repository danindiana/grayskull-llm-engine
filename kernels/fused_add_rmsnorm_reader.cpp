// ============================================================================
// Custom RISC-V Tensix Reader Kernel (BRISC / NoC 0):
//   Single-Pass Fused L1 Residual-Add + RMSNorm (arXiv:2606.09879)
//
// Computes BOTH in ONE pass with ZERO intermediate DRAM round-trip for (X + R):
//   Z_out = X + R
//   Y_out = RMSNorm(X + R) * G
//
// Contiguous CB0..CB7 (ZERO non-contiguous CB dispatch warnings!):
//   CB0 = X (row stream), CB1 = R (residual stream), CB2 = G (persistent gamma),
//   CB3 = scaler (1/D constant tile generated directly in L1 — zero DRAM read!),
//   CB4 = Z (L1 row scratch), CB5 = Z^2 / inv_rms (reused L1 scratch),
//   CB6 = Z_out (X+R -> DRAM via NoC 0 TX), CB7 = Y_out (-> DRAM via NoC 1 TX)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr       = get_arg_val<uint32_t>(0);
    const uint32_t g_addr       = get_arg_val<uint32_t>(1);
    const uint32_t zout_addr    = get_arg_val<uint32_t>(2);
    const uint32_t start_mt     = get_arg_val<uint32_t>(3);
    const uint32_t num_mt_core  = get_arg_val<uint32_t>(4);
    const uint32_t Kt           = get_arg_val<uint32_t>(5);
    const uint32_t inv_d_bf16   = get_arg_val<uint32_t>(6); // BF16 bits of (1.0f / D)

    constexpr uint32_t cb_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_g      = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    constexpr uint32_t cb_zout   = tt::CBIndex::c_6;
    constexpr uint32_t BLOCK     = 8u;

    const uint32_t tile_bytes = get_tile_size(cb_x);
    const DataFormat df       = get_dataformat(cb_x);

    // 1. Synthesize 1/D reduction scaler tile directly in L1 CB3 (ZERO DRAM read!)
    cb_reserve_back(cb_scaler, 1);
    uint32_t* sc_w = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
    const uint32_t packed_sc = (inv_d_bf16 & 0xFFFFu) | ((inv_d_bf16 & 0xFFFFu) << 16);
    for (uint32_t i = 0; i < 512u; ++i) sc_w[i] = packed_sc;
    cb_push_back(cb_scaler, 1);

    const InterleavedAddrGenFast<true> s_x    = {x_addr,    tile_bytes, df};
    const InterleavedAddrGenFast<true> s_g    = {g_addr,    tile_bytes, df};
    const InterleavedAddrGenFast<true> s_zout = {zout_addr, tile_bytes, df};

    // 2. Load persistent RMSNorm gamma tiles [0..Kt-1] ONCE into L1 CB2!
    cb_reserve_back(cb_g, Kt);
    uint32_t l1_g = get_write_ptr(cb_g);
    for (uint32_t kt = 0; kt < Kt; ++kt) {
        noc_async_read_tile(kt, s_g, l1_g);
        l1_g += tile_bytes;
    }
    noc_async_read_barrier();
    cb_push_back(cb_g, Kt);

    // 3. Stream X tiles RX + drain Z_out tiles TX over full-duplex NoC 0!
    for (uint32_t m = 0; m < num_mt_core; ++m) {
        const uint32_t row_base = (start_mt + m) * Kt;
        uint32_t out_kt = 0;

        for (uint32_t kt = 0; kt < Kt; kt += BLOCK) {
            const uint32_t b = (Kt - kt < BLOCK) ? (Kt - kt) : BLOCK;
            cb_reserve_back(cb_x, BLOCK);
            uint32_t l1_x = get_write_ptr(cb_x);
            for (uint32_t j = 0; j < b; ++j) {
                noc_async_read_tile(row_base + kt + j, s_x, l1_x);
                l1_x += tile_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, BLOCK);

            if (kt > 0) {
                const uint32_t ob = (Kt - out_kt < BLOCK) ? (Kt - out_kt) : BLOCK;
                cb_wait_front(cb_zout, BLOCK);
                uint32_t l1_zo = get_read_ptr(cb_zout);
                for (uint32_t j = 0; j < ob; ++j) {
                    noc_async_write_tile(row_base + out_kt + j, s_zout, l1_zo);
                    l1_zo += tile_bytes;
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_zout, BLOCK);
                out_kt += ob;
            }
        }
        while (out_kt < Kt) {
            const uint32_t ob = (Kt - out_kt < BLOCK) ? (Kt - out_kt) : BLOCK;
            cb_wait_front(cb_zout, BLOCK);
            uint32_t l1_zo = get_read_ptr(cb_zout);
            for (uint32_t j = 0; j < ob; ++j) {
                noc_async_write_tile(row_base + out_kt + j, s_zout, l1_zo);
                l1_zo += tile_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_zout, BLOCK);
            out_kt += ob;
        }
    }
    noc_async_write_barrier();
}
