// ============================================================================
// Custom Bare-Metal RISC-V Kernel: Multi-Core QKV Split + Head Pack + BF16 Rotate-Half
// Runs in parallel across n_kv cores (1 core per KV group, 100% disjoint tiles!).
// Each core reads ONLY its own Q-group + K + V tiles and writes its own channel!
// ============================================================================
#include <stdint.h>
#include "dataflow_api.h"

static inline uint32_t tile_elem_off(uint32_t tr, uint32_t tc) {
    uint32_t face = ((tr >> 4) << 1) | (tc >> 4);
    return (face << 8) | ((tr & 15u) << 4) | (tc & 15u);
}

static inline uint16_t bf16_neg(uint16_t b) {
    return ((b & 0x7FFFu) == 0u) ? 0u : static_cast<uint16_t>(b ^ 0x8000u);
}

void kernel_main() {
    const uint32_t qkv_addr = get_arg_val<uint32_t>(0);
    const uint32_t q_addr   = get_arg_val<uint32_t>(1);
    const uint32_t qr_addr  = get_arg_val<uint32_t>(2);
    const uint32_t k_addr   = get_arg_val<uint32_t>(3);
    const uint32_t kr_addr  = get_arg_val<uint32_t>(4);
    const uint32_t v_addr   = get_arg_val<uint32_t>(5);
    const uint32_t S        = get_arg_val<uint32_t>(6);
    const uint32_t n_q      = get_arg_val<uint32_t>(7);
    const uint32_t n_kv     = get_arg_val<uint32_t>(8);
    const uint32_t hd       = get_arg_val<uint32_t>(9);
    const uint32_t kvh      = get_arg_val<uint32_t>(10); // assigned KV head (0..n_kv-1)

    const uint32_t tile_bytes = 2048;
    const uint32_t gqa        = n_q / n_kv;
    const uint32_t hd_tiles   = hd / 32u;
    const uint32_t half_hd    = hd / 2u;
    const uint32_t q_grp_tiles = gqa * hd_tiles;
    const uint32_t q_dim_tiles = n_q * hd_tiles;
    const uint32_t kv_dim_tiles = n_kv * hd_tiles;

    const InterleavedAddrGenFast<true> s_qkv = {qkv_addr, tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_q   = {q_addr,   tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_qr  = {qr_addr,  tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_k   = {k_addr,   tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_kr  = {kr_addr,  tile_bytes, DataFormat::Float16_b};
    const InterleavedAddrGenFast<true> s_v   = {v_addr,   tile_bytes, DataFormat::Float16_b};

    // CB0 holds ONLY this core's Q-group tiles + K tiles + V tiles (half the DRAM reads!)
    const uint32_t l1_q_in = get_write_ptr(tt::CBIndex::c_0);
    const uint32_t l1_k_in = l1_q_in + q_grp_tiles * tile_bytes;
    const uint32_t l1_v_in = l1_k_in + hd_tiles * tile_bytes;

    const uint32_t l1_q   = get_write_ptr(tt::CBIndex::c_1);
    const uint32_t l1_qr  = get_write_ptr(tt::CBIndex::c_2);
    const uint32_t l1_k   = get_write_ptr(tt::CBIndex::c_3);
    const uint32_t l1_kr  = get_write_ptr(tt::CBIndex::c_4);
    const uint32_t l1_v   = get_write_ptr(tt::CBIndex::c_5);

    const uint32_t q_tile_base = kvh * q_grp_tiles;
    const uint32_t k_tile_base = q_dim_tiles + kvh * hd_tiles;
    const uint32_t v_tile_base = q_dim_tiles + kv_dim_tiles + kvh * hd_tiles;

    for (uint32_t t = 0; t < q_grp_tiles; ++t)
        noc_async_read_tile(q_tile_base + t, s_qkv, l1_q_in + t * tile_bytes);
    for (uint32_t t = 0; t < hd_tiles; ++t) {
        noc_async_read_tile(k_tile_base + t, s_qkv, l1_k_in + t * tile_bytes);
        noc_async_read_tile(v_tile_base + t, s_qkv, l1_v_in + t * tile_bytes);
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* qin_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_q_in);
    volatile tt_l1_ptr uint16_t* kin_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_k_in);
    volatile tt_l1_ptr uint16_t* vin_p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_v_in);

    volatile tt_l1_ptr uint16_t* q_p   = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_q);
    volatile tt_l1_ptr uint16_t* qr_p  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_qr);
    volatile tt_l1_ptr uint16_t* k_p   = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_k);
    volatile tt_l1_ptr uint16_t* kr_p  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_kr);
    volatile tt_l1_ptr uint16_t* v_p   = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1_v);

    uint32_t out_u32 = (hd_tiles * tile_bytes) / 4u;
    volatile tt_l1_ptr uint32_t* zp1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_q);
    volatile tt_l1_ptr uint32_t* zp2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_qr);
    volatile tt_l1_ptr uint32_t* zp3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_k);
    volatile tt_l1_ptr uint32_t* zp4 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_kr);
    volatile tt_l1_ptr uint32_t* zp5 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_v);
    for (uint32_t i = 0; i < out_u32; ++i) {
        zp1[i] = 0; zp2[i] = 0; zp3[i] = 0; zp4[i] = 0; zp5[i] = 0;
    }

    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t gh = 0; gh < gqa; ++gh) {
            uint32_t dst_row = s * gqa + gh;
            uint32_t h_tile_base = gh * hd_tiles;
            for (uint32_t d = 0; d < half_hd; ++d) {
                uint32_t d2 = half_hd + d;
                uint32_t t1 = d >> 5, t2 = d2 >> 5;
                uint32_t c1 = d & 31u, c2 = d2 & 31u;
                uint16_t x1 = qin_p[((h_tile_base + t1) << 10) + tile_elem_off(s, c1)];
                uint16_t x2 = qin_p[((h_tile_base + t2) << 10) + tile_elem_off(s, c2)];
                uint32_t o1 = (t1 << 10) + tile_elem_off(dst_row, c1);
                uint32_t o2 = (t2 << 10) + tile_elem_off(dst_row, c2);
                q_p[o1]  = x1;
                q_p[o2]  = x2;
                qr_p[o1] = bf16_neg(x2);
                qr_p[o2] = x1;
            }
        }
        for (uint32_t d = 0; d < half_hd; ++d) {
            uint32_t d2 = half_hd + d;
            uint32_t t1 = d >> 5, t2 = d2 >> 5;
            uint32_t c1 = d & 31u, c2 = d2 & 31u;
            uint32_t o1 = (t1 << 10) + tile_elem_off(s, c1);
            uint32_t o2 = (t2 << 10) + tile_elem_off(s, c2);
            uint16_t k1 = kin_p[o1], k2 = kin_p[o2];
            k_p[o1]  = k1;           k_p[o2]  = k2;
            kr_p[o1] = bf16_neg(k2); kr_p[o2] = k1;
            v_p[o1]  = vin_p[o1];    v_p[o2]  = vin_p[o2];
        }
    }

    const uint32_t dst_tile_base = kvh * hd_tiles;
    for (uint32_t t = 0; t < hd_tiles; ++t) {
        noc_async_write_tile(dst_tile_base + t, s_q,  l1_q  + t * tile_bytes);
        noc_async_write_tile(dst_tile_base + t, s_qr, l1_qr + t * tile_bytes);
        noc_async_write_tile(dst_tile_base + t, s_k,  l1_k  + t * tile_bytes);
        noc_async_write_tile(dst_tile_base + t, s_kr, l1_kr + t * tile_bytes);
        noc_async_write_tile(dst_tile_base + t, s_v,  l1_v  + t * tile_bytes);
    }
    noc_async_write_barrier();
}
