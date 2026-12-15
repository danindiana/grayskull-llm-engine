// ============================================================================
// Custom Bare-Metal RISC-V Kernel: Multi-Core KV-Cache Insert (1 core per KV head)
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

static inline uint32_t tile_elem_off(uint32_t tr, uint32_t tc) {
    uint32_t face = ((tr >> 4) << 1) | (tc >> 4);
    return (face << 8) | ((tr & 15u) << 4) | (tc & 15u);
}

void kernel_main() {
    const uint32_t k_new_addr   = get_arg_val<uint32_t>(0);
    const uint32_t v_new_addr   = get_arg_val<uint32_t>(1);
    const uint32_t k_cache_addr = get_arg_val<uint32_t>(2);
    const uint32_t v_cache_addr = get_arg_val<uint32_t>(3);
    const uint32_t start_pos    = get_arg_val<uint32_t>(4);
    const uint32_t S            = get_arg_val<uint32_t>(5);
    const uint32_t kvh          = get_arg_val<uint32_t>(6); // assigned KV head (0..n_kv-1)
    const uint32_t max_seq      = get_arg_val<uint32_t>(7);
    const uint32_t hd           = get_arg_val<uint32_t>(8);

    const uint32_t tile_bytes = 2048;
    const uint32_t hd_tiles   = hd / 32u;
    const uint32_t seq_tiles  = max_seq / 32u;

    const InterleavedAddrGenFast<true> s_kn = {k_new_addr,   tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_vn = {v_new_addr,   tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_kc = {k_cache_addr, tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_vc = {v_cache_addr, tile_bytes, DataFormat::Float16_b};

    const uint32_t l1_kn = get_write_ptr(tt::CBIndex::c_0); // hd_tiles
    const uint32_t l1_vn = get_write_ptr(tt::CBIndex::c_1); // hd_tiles
    const uint32_t l1_kc = get_write_ptr(tt::CBIndex::c_2); // 1 tile scratch
    const uint32_t l1_vc = get_write_ptr(tt::CBIndex::c_3); // 1 tile scratch

    for (uint32_t dt = 0; dt < hd_tiles; ++dt) {
        uint32_t in_tid = kvh * hd_tiles + dt;
        noc_async_read_tile(in_tid, s_kn, l1_kn + dt * tile_bytes);
        noc_async_read_tile(in_tid, s_vn, l1_vn + dt * tile_bytes);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* kn_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_kn);
    volatile tt_l1_ptr uint16_t* vn_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_vn);
    volatile tt_l1_ptr uint16_t* kc_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_kc);
    volatile tt_l1_ptr uint16_t* vc_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_vc);

    uint32_t tile_row_begin = start_pos >> 5;
    uint32_t tile_row_end   = (start_pos + S - 1u) >> 5;

    for (uint32_t tr_blk = tile_row_begin; tr_blk <= tile_row_end; ++tr_blk) {
        for (uint32_t dt = 0; dt < hd_tiles; ++dt) {
            uint32_t cache_tid = (kvh * seq_tiles + tr_blk) * hd_tiles + dt;
            noc_async_read_tile(cache_tid, s_kc, l1_kc);
            noc_async_read_tile(cache_tid, s_vc, l1_vc);
            noc_async_read_barrier();

            for (uint32_t s = 0; s < S; ++s) {
                uint32_t p = start_pos + s;
                if ((p >> 5) != tr_blk) continue;
                uint32_t dst_r = p & 31u;
                for (uint32_t c = 0; c < 32u; ++c) {
                    uint32_t src_off = (dt << 10) + tile_elem_off(s, c);
                    uint32_t dst_off = tile_elem_off(dst_r, c);
                    kc_p[dst_off] = kn_p[src_off];
                    vc_p[dst_off] = vn_p[src_off];
                }
            }

            noc_async_write_tile(cache_tid, s_kc, l1_kc);
            noc_async_write_tile(cache_tid, s_vc, l1_vc);
            noc_async_write_barrier();
        }
    }
}
