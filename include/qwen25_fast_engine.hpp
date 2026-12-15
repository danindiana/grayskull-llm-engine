#pragma once
// ============================================================================
// grayskull-llm-engine — Milestone 2: Qwen25FastEngine (v2.0)
//
// Full-stack Grayskull LLM acceleration (ZERO PCIe roundtrips inside layers!):
//   1. 100% On-Device RoPE (exact Qwen2.5 rotate_half via BF16 XOR + FPU)
//      + Multi-Token On-Device KV-Cache Insert + Grouped GQA Attention (S = 1..4)
//   2. Custom Bare-Metal RISC-V Fused L1 SwiGLU (108/88 cores, zero DRAM bounce)
//   3. Optional 8-Bank WIDTH_SHARDED DRAM BFP4_B / BFP8_B Linear Projections
//      (MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig for Qwen2.5-3B!)
//   4. Custom Bare-Metal RISC-V Direct-TILE Row ArgMax (108/88 cores, 72-94 us/chunk
//      instead of 64-86 ms full-logits PCIe readback!)
// ============================================================================
#include "gllm_common.hpp"
#include "ttnn/operations/normalization/softmax/softmax.hpp"
#include <tt-metalium/work_split.hpp>

namespace gllm {

struct FastLayerWeights {
    Tensor in_ln;      // ROW_MAJOR {1, 1, D/32, 32}
    Tensor w_qkv;      // TILE {1, 1, D, qkv_dim} (DRAM Interleaved or 8-bank WIDTH_SHARDED)
    std::optional<Tensor> b_qkv_tile; // TILE {1, 1, 32, qkv_dim} (Qwen2.5 only; nullopt for Qwen3!)
    std::optional<Tensor> q_norm;     // ROW_MAJOR {1, 1, hd/32, 32} (Qwen3 per-head RMSNorm!)
    std::optional<Tensor> k_norm;     // ROW_MAJOR {1, 1, hd/32, 32} (Qwen3 per-head RMSNorm!)
    Tensor w_o;        // TILE {1, 1, q_dim, D} (q_dim == n_q * hd; != D in Qwen3!)
    Tensor post_ln;    // ROW_MAJOR {1, 1, D/32, 32}
    Tensor w_gate;     // TILE {1, 1, D, FFN}
    Tensor w_up;       // TILE {1, 1, D, FFN}
    Tensor w_down;     // TILE {1, 1, FFN, D}
};

struct DeviceKVCache {
    uint32_t num_layers = 0;
    uint32_t max_seq = 0;
    uint32_t n_kv = 0;
    uint32_t hd = 0;
    uint32_t cur_len = 0;
    std::vector<Tensor> k_dev;  // each [1, n_kv, max_seq, hd] BF16 TILE in DRAM (zero-centered by K_0!)
    std::vector<Tensor> v_dev;  // each [1, n_kv, max_seq, hd] BF16 TILE in DRAM
    std::vector<Tensor> k0_dev; // each [1, n_kv, 32, hd] BF16 TILE broadcast K_0 anchor (cancels ~384 Qwen2.5 DC offset!)

    void init(IDevice* dev, uint32_t n_layers, uint32_t max_s, uint32_t n_kv_h, uint32_t head_d) {
        num_layers = n_layers;
        max_seq = max_s;
        n_kv = n_kv_h;
        hd = head_d;
        cur_len = 0;
        k_dev.clear();
        v_dev.clear();
        k0_dev.clear();
        std::vector<float> zeros(static_cast<size_t>(n_kv) * max_seq * hd, 0.0f);
        std::vector<float> zeros_k0(static_cast<size_t>(n_kv) * 32 * hd, 0.0f);
        for (uint32_t l = 0; l < n_layers; ++l) {
            k_dev.push_back(to_dev_tile(dev, zeros, ttnn::SimpleShape({1, n_kv, max_seq, hd}), DataType::BFLOAT16));
            v_dev.push_back(to_dev_tile(dev, zeros, ttnn::SimpleShape({1, n_kv, max_seq, hd}), DataType::BFLOAT16));
            k0_dev.push_back(to_dev_tile(dev, zeros_k0, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16));
        }
        Synchronize(dev);
    }

    void reset() { cur_len = 0; }
    void truncate(uint32_t new_len) { if (new_len < cur_len) cur_len = new_len; }
};

class Qwen25FastEngine {
public:
    IDevice* dev = nullptr;
    Qwen25Config cfg;
    uint32_t layer_start = 0;
    uint32_t layer_end = 0;
    uint32_t max_seq = 256;
    bool has_lm_head = false;
    bool has_qk_norm = false;
    bool use_dram_sharded = false;
    bool use_fused_swiglu = true;
    DataType weight_dt = DataType::BFLOAT8_B;
    MathFidelity fidelity = MathFidelity::HiFi2;

    std::vector<FastLayerWeights> layers;
    std::optional<Tensor> final_norm;
    std::vector<Tensor> lm_head_chunks; // 4 chunks of [1, 1, D, vocab/4]
    uint32_t lm_chunk_vocab = 0;

    std::vector<uint16_t> embed_bf16;

    // Precomputed host RoPE cos/sin [max_seq * hd] (duplicated across two halves for rotate_half!)
    std::vector<float> cos_full_q; // pre-scaled by 1/sqrt(hd)!
    std::vector<float> sin_full_q;
    std::vector<float> cos_full_k;
    std::vector<float> sin_full_k;

    // Persistent scratch tensors on device (allocated ONCE, reused every layer/token!)
    std::optional<Tensor> s_q_heads, s_q_rot, s_k_toks, s_k_rot, s_v_toks;
    std::optional<Tensor> s_attn_hid, s_ffn_mid;
    std::optional<Tensor> s_cos_q, s_sin_q, s_cos_k, s_sin_k, s_mask;

    // Persistent bare-metal RISC-V Programs & Kernel handles (built ONCE!)
    Program prog_qkv_split_;
    KernelHandle kh_qkv_split_{};
    std::vector<CoreCoord> kv_cores_;

    Program prog_kv_insert_;
    KernelHandle kh_kv_insert_{};

    Program prog_bcast_k0_;
    KernelHandle kh_bcast_k0_{};

    Program prog_rot_half_;
    KernelHandle kh_rot_half_{};

    Program prog_attn_unpack_;
    KernelHandle kh_attn_unpack_{};
    std::vector<CoreCoord> q_cores_;

    Program prog_swiglu_;
    KernelHandle kh_sw_r_{}, kh_sw_c_{}, kh_sw_w_{};
    uint32_t sw_num_cores_ = 0;
    std::vector<CoreCoord> sw_cores_;
    std::vector<uint32_t> sw_tile_off_, sw_tile_cnt_;

    Program prog_argmax_;
    KernelHandle kh_argmax_{};
    uint32_t am_num_cores_ = 0;
    std::vector<CoreCoord> am_cores_;
    std::vector<uint32_t> am_tile_off_, am_tile_cnt_;
    std::shared_ptr<Buffer> am_out_buf_;

    // 8-bank worker grid for L1 WIDTH_SHARDED inputs to DRAM-sharded matmul
    CoreRangeSet sharded_act_grid_{CoreRange({0, 0}, {7, 0})};

    void init_rope_tables() {
        uint32_t hd = cfg.head_dim;
        uint32_t half = hd / 2;
        float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(hd));
        cos_full_q.resize(static_cast<size_t>(max_seq) * hd);
        sin_full_q.resize(static_cast<size_t>(max_seq) * hd);
        cos_full_k.resize(static_cast<size_t>(max_seq) * hd);
        sin_full_k.resize(static_cast<size_t>(max_seq) * hd);

        std::vector<double> inv_freq(half);
        for (uint32_t i = 0; i < half; ++i) {
            inv_freq[i] = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), (2.0 * i) / static_cast<double>(hd));
        }
        for (uint32_t p = 0; p < max_seq; ++p) {
            for (uint32_t i = 0; i < half; ++i) {
                double ang = static_cast<double>(p) * inv_freq[i];
                float c = static_cast<float>(std::cos(ang));
                float s = static_cast<float>(std::sin(ang));
                size_t base = static_cast<size_t>(p) * hd;
                cos_full_k[base + i]        = c;
                cos_full_k[base + half + i] = c;
                sin_full_k[base + i]        = s;
                sin_full_k[base + half + i] = s;
                // Fuse 1/sqrt(hd) scaling directly into Q RoPE cos/sin!
                cos_full_q[base + i]        = c * inv_sqrt_hd;
                cos_full_q[base + half + i] = c * inv_sqrt_hd;
                sin_full_q[base + i]        = s * inv_sqrt_hd;
                sin_full_q[base + half + i] = s * inv_sqrt_hd;
            }
        }
    }

    Tensor upload_linear_weight(const std::vector<float>& wt_f32, uint32_t K, uint32_t N, DataType dt, bool sharded) {
        if (sharded && ((K / 32) % 8 == 0) && ((N / 32) % 8 == 0)) {
            return to_dev_dram_width_sharded(dev, wt_f32, K, N, dt);
        }
        return to_dev_tile(dev, wt_f32, ttnn::SimpleShape({1, 1, K, N}), dt);
    }

    Tensor run_linear(const Tensor& x_inter, const Tensor& w, uint32_t K, uint32_t N, DataType w_dt) const {
        auto ccfg = gs_compute_cfg(fidelity);
        MemoryConfig dram_inter{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        if (w.is_sharded()) {
            uint32_t k_tiles = K / 32;
            uint32_t n_tiles = N / 32;
            ShardSpec in_spec(sharded_act_grid_, {32, K / 8}, ShardOrientation::ROW_MAJOR);
            MemoryConfig l1_sh_in(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, in_spec);
            MemoryConfig l1_sh_out(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1);

            Tensor x_sh = ttnn::interleaved_to_sharded(0, x_inter, l1_sh_in, DataType::BFLOAT16);
            uint32_t in0_block_w = (N > 4096 && w_dt == DataType::BFLOAT8_B) ? 2 : std::min<uint32_t>(k_tiles / 8, 8);
            while ((k_tiles / 8) % in0_block_w != 0 && in0_block_w > 1) --in0_block_w;
            ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig dcfg{
                .in0_block_w = in0_block_w,
                .per_core_M = 1,
                .per_core_N = n_tiles / 8,
                .fused_activation = std::nullopt,
            };
            Tensor y_sh = ttnn::matmul(x_sh, w, false, false, l1_sh_out, DataType::BFLOAT16, dcfg, std::nullopt, ccfg);
            x_sh.deallocate(true);
            Tensor y_inter = ttnn::sharded_to_interleaved(0, y_sh, dram_inter, DataType::BFLOAT16);
            y_sh.deallocate(true);
            return y_inter;
        }
        return ttnn::matmul(x_inter, w, false, false, dram_inter, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
    }

    // Fused Gate + Up sharing a single L1-sharded input copy when sharded!
    std::pair<Tensor, Tensor> run_gate_up(const Tensor& h2_inter, const Tensor& w_gate, const Tensor& w_up, uint32_t D, uint32_t FFN) const {
        auto ccfg = gs_compute_cfg(fidelity);
        MemoryConfig dram_inter{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        if (w_gate.is_sharded() && w_up.is_sharded()) {
            uint32_t k_tiles = D / 32;
            uint32_t n_tiles = FFN / 32;
            ShardSpec in_spec(sharded_act_grid_, {32, D / 8}, ShardOrientation::ROW_MAJOR);
            MemoryConfig l1_sh_in(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, in_spec);
            MemoryConfig l1_sh_out(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1);

            Tensor h2_sh = ttnn::interleaved_to_sharded(0, h2_inter, l1_sh_in, DataType::BFLOAT16);
            uint32_t in0_block_w = (FFN > 4096 && weight_dt == DataType::BFLOAT8_B) ? 2 : std::min<uint32_t>(k_tiles / 8, 8);
            while ((k_tiles / 8) % in0_block_w != 0 && in0_block_w > 1) --in0_block_w;
            ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig dcfg{
                .in0_block_w = in0_block_w,
                .per_core_M = 1,
                .per_core_N = n_tiles / 8,
                .fused_activation = std::nullopt,
            };
            Tensor g_sh = ttnn::matmul(h2_sh, w_gate, false, false, l1_sh_out, DataType::BFLOAT16, dcfg, std::nullopt, ccfg);
            Tensor u_sh = ttnn::matmul(h2_sh, w_up,   false, false, l1_sh_out, DataType::BFLOAT16, dcfg, std::nullopt, ccfg);
            h2_sh.deallocate(true);
            Tensor g_inter = ttnn::sharded_to_interleaved(0, g_sh, dram_inter, DataType::BFLOAT16);
            Tensor u_inter = ttnn::sharded_to_interleaved(0, u_sh, dram_inter, DataType::BFLOAT16);
            g_sh.deallocate(true);
            u_sh.deallocate(true);
            return {std::move(g_inter), std::move(u_inter)};
        }
        Tensor g = ttnn::matmul(h2_inter, w_gate, false, false, dram_inter, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
        Tensor u = ttnn::matmul(h2_inter, w_up,   false, false, dram_inter, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
        return {std::move(g), std::move(u)};
    }

    void build_persistent_kernels() {
        uint32_t D = cfg.hidden_size;
        uint32_t FFN = cfg.intermediate_size;
        uint32_t n_q = cfg.num_attention_heads;
        uint32_t n_kv = cfg.num_key_value_heads;
        uint32_t hd = cfg.head_dim;
        uint32_t q_dim = n_q * hd;
        uint32_t gqa = n_q / n_kv;
        uint32_t hd_tiles = hd / 32;
        uint32_t q_grp_in_tiles = (gqa + 2) * hd_tiles;
        uint32_t tile_bytes = 2048;

        // Allocate persistent device scratch tensors
        std::vector<float> z_g(static_cast<size_t>(n_kv) * 32 * hd, 0.0f);
        s_q_heads = to_dev_tile(dev, z_g, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);
        s_q_rot   = to_dev_tile(dev, z_g, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);
        s_k_toks  = to_dev_tile(dev, z_g, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);
        s_k_rot   = to_dev_tile(dev, z_g, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);
        s_v_toks  = to_dev_tile(dev, z_g, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);
        s_cos_q   = to_dev_tile(dev, z_g, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);
        s_sin_q   = to_dev_tile(dev, z_g, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);
        s_cos_k   = to_dev_tile(dev, z_g, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);
        s_sin_k   = to_dev_tile(dev, z_g, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);

        s_mask = to_dev_tile(dev, std::vector<float>(static_cast<size_t>(n_kv) * 32 * max_seq, 0.0f),
                             ttnn::SimpleShape({1, n_kv, 32, max_seq}), DataType::BFLOAT16);
        s_attn_hid = to_dev_tile(dev, std::vector<float>(32 * q_dim, 0.0f),
                                 ttnn::SimpleShape({1, 1, 32, q_dim}), DataType::BFLOAT16);
        s_ffn_mid  = to_dev_tile(dev, std::vector<float>(32 * FFN, 0.0f),
                                 ttnn::SimpleShape({1, 1, 32, FFN}), DataType::BFLOAT16);

        auto add_cb = [&](Program& p, CoreRangeSet crs, tt::CBIndex idx, uint32_t ntiles) {
            CircularBufferConfig cb = CircularBufferConfig(ntiles * tile_bytes, {{idx, tt::DataFormat::Float16_b}})
                                          .set_page_size(idx, tile_bytes);
            CreateCircularBuffer(p, crs, cb);
        };

        auto grid = dev->compute_with_storage_grid_size();
        // Multi-core sets: kv_cores_ (n_kv = 2 cores), q_cores_ (n_q = 14 or 16 cores!)
        kv_cores_.clear();
        for (uint32_t i = 0; i < n_kv; ++i) kv_cores_.push_back(CoreCoord{i, 0});
        CoreRangeSet kv_crs({CoreRange({0, 0}, {n_kv - 1, 0})});

        q_cores_.clear();
        std::vector<CoreRange> q_ranges;
        for (uint32_t i = 0; i < n_q; ++i) {
            CoreCoord c{i % grid.x, i / grid.x};
            q_cores_.push_back(c);
            q_ranges.emplace_back(c, c);
        }
        CoreRangeSet q_crs(q_ranges);

        // 1. prog_qkv_split_ (n_kv parallel cores: pure uint16_t split + BF16 rotate_half)
        prog_qkv_split_ = CreateProgram();
        add_cb(prog_qkv_split_, kv_crs, tt::CBIndex::c_0, q_grp_in_tiles);
        add_cb(prog_qkv_split_, kv_crs, tt::CBIndex::c_1, hd_tiles);
        add_cb(prog_qkv_split_, kv_crs, tt::CBIndex::c_2, hd_tiles);
        add_cb(prog_qkv_split_, kv_crs, tt::CBIndex::c_3, hd_tiles);
        add_cb(prog_qkv_split_, kv_crs, tt::CBIndex::c_4, hd_tiles);
        add_cb(prog_qkv_split_, kv_crs, tt::CBIndex::c_5, hd_tiles);
        kh_qkv_split_ = CreateKernel(
            prog_qkv_split_, std::filesystem::absolute("kernels/qkv_split_to_heads.cpp").string(), kv_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

        // 2. prog_kv_insert_ (n_kv parallel cores: pure uint16_t multi-token KV cache insert)
        prog_kv_insert_ = CreateProgram();
        add_cb(prog_kv_insert_, kv_crs, tt::CBIndex::c_0, hd_tiles);
        add_cb(prog_kv_insert_, kv_crs, tt::CBIndex::c_1, hd_tiles);
        add_cb(prog_kv_insert_, kv_crs, tt::CBIndex::c_2, 1);
        add_cb(prog_kv_insert_, kv_crs, tt::CBIndex::c_3, 1);
        kh_kv_insert_ = CreateKernel(
            prog_kv_insert_, std::filesystem::absolute("kernels/kv_cache_insert.cpp").string(), kv_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

        // 2b. prog_bcast_k0_ (n_kv parallel cores: broadcast K_rope row 0 -> k0_dev for exact Key-Zero-Centering)
        prog_bcast_k0_ = CreateProgram();
        add_cb(prog_bcast_k0_, kv_crs, tt::CBIndex::c_0, hd_tiles);
        add_cb(prog_bcast_k0_, kv_crs, tt::CBIndex::c_1, hd_tiles);
        kh_bcast_k0_ = CreateKernel(
            prog_bcast_k0_, std::filesystem::absolute("kernels/bcast_row0_tile.cpp").string(), kv_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

        // 2c. prog_rot_half_ (n_kv parallel cores: post-QK-Norm BF16 rotate_half for Qwen3!)
        if (has_qk_norm) {
            prog_rot_half_ = CreateProgram();
            add_cb(prog_rot_half_, kv_crs, tt::CBIndex::c_0, hd_tiles);
            add_cb(prog_rot_half_, kv_crs, tt::CBIndex::c_1, hd_tiles);
            kh_rot_half_ = CreateKernel(
                prog_rot_half_, std::filesystem::absolute("kernels/rotate_half_tile.cpp").string(), kv_crs,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        }

        // 3. prog_attn_unpack_ (n_q=14/16 head-parallel cores -> [1, 1, 32, D])
        prog_attn_unpack_ = CreateProgram();
        add_cb(prog_attn_unpack_, q_crs, tt::CBIndex::c_0, hd_tiles);
        add_cb(prog_attn_unpack_, q_crs, tt::CBIndex::c_1, hd_tiles);
        kh_attn_unpack_ = CreateKernel(
            prog_attn_unpack_, std::filesystem::absolute("kernels/attn_heads_to_hidden.cpp").string(), q_crs,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

        // 4. prog_swiglu_ (ALL 108/88 cores: Single-Pass Fused L1 SwiGLU!)
        uint32_t ffn_tiles = FFN / 32; // [32, FFN] -> 152 (0.5B) or 344 (3B) tiles
        auto [nc_sw, crs_sw, cg1_sw, cg2_sw, nt1_sw, nt2_sw] = split_work_to_cores(grid, ffn_tiles);
        sw_num_cores_ = nc_sw;
        prog_swiglu_ = CreateProgram();
        add_cb(prog_swiglu_, crs_sw, tt::CBIndex::c_0, 2);
        add_cb(prog_swiglu_, crs_sw, tt::CBIndex::c_1, 2);
        add_cb(prog_swiglu_, crs_sw, tt::CBIndex::c_2, 2);
        add_cb(prog_swiglu_, crs_sw, tt::CBIndex::c_16, 2);
        kh_sw_r_ = CreateKernel(prog_swiglu_, std::filesystem::absolute("kernels/fused_swiglu_reader.cpp").string(), crs_sw,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        kh_sw_w_ = CreateKernel(prog_swiglu_, std::filesystem::absolute("kernels/fused_swiglu_writer.cpp").string(), crs_sw,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        kh_sw_c_ = CreateKernel(prog_swiglu_, std::filesystem::absolute("kernels/fused_swiglu_compute.cpp").string(), crs_sw,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});
        sw_cores_.clear(); sw_tile_off_.clear(); sw_tile_cnt_.clear();
        uint32_t off = 0;
        for (uint32_t i = 0; i < sw_num_cores_; ++i) {
            CoreCoord c = {i / grid.y, i % grid.y};
            uint32_t nt = cg1_sw.contains(c) ? nt1_sw : nt2_sw;
            sw_cores_.push_back(c);
            sw_tile_off_.push_back(off);
            sw_tile_cnt_.push_back(nt);
            off += nt;
        }

        // 5. prog_argmax_ (ALL 108/88 cores: Direct TILE-Layout BF16 Row ArgMax!)
        if (has_lm_head) {
            uint32_t vocab_tiles = lm_chunk_vocab / 32; // 1187 tiles per chunk
            auto [nc_am, crs_am, cg1_am, cg2_am, nt1_am, nt2_am] = split_work_to_cores(grid, vocab_tiles);
            am_num_cores_ = nc_am;
            am_out_buf_ = Buffer::create(dev, am_num_cores_ * 128, 128, BufferType::DRAM);
            prog_argmax_ = CreateProgram();
            add_cb(prog_argmax_, crs_am, tt::CBIndex::c_0, 2);
            CircularBufferConfig cb_am_out = CircularBufferConfig(128, {{tt::CBIndex::c_1, tt::DataFormat::RawUInt32}})
                                                 .set_page_size(tt::CBIndex::c_1, 128);
            CreateCircularBuffer(prog_argmax_, crs_am, cb_am_out);
            kh_argmax_ = CreateKernel(prog_argmax_, std::filesystem::absolute("kernels/tile_row_argmax.cpp").string(), crs_am,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
            am_cores_.clear(); am_tile_off_.clear(); am_tile_cnt_.clear();
            uint32_t aoff = 0;
            for (uint32_t i = 0; i < am_num_cores_; ++i) {
                CoreCoord c = {i / grid.y, i % grid.y};
                uint32_t nt = cg1_am.contains(c) ? nt1_am : nt2_am;
                am_cores_.push_back(c);
                am_tile_off_.push_back(aoff);
                am_tile_cnt_.push_back(nt);
                aoff += nt;
            }
        }
        Synchronize(dev);
    }

    void load(
        IDevice* device,
        const GllmArchive& arch,
        uint32_t l_start,
        uint32_t l_end,
        bool load_lm_head,
        DataType w_dt = DataType::BFLOAT8_B,
        bool dram_sharded = false,
        bool fused_swiglu = true,
        MathFidelity fid = MathFidelity::HiFi2,
        uint32_t max_s = 256) {

        dev = device;
        cfg = arch.cfg;
        layer_start = l_start;
        layer_end = l_end;
        max_seq = max_s;
        has_lm_head = load_lm_head;
        use_dram_sharded = dram_sharded;
        use_fused_swiglu = fused_swiglu;
        weight_dt = w_dt;
        fidelity = fid;
        init_rope_tables();

        uint32_t D = cfg.hidden_size;
        uint32_t FFN = cfg.intermediate_size;
        uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
        uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        uint32_t qkv_dim = q_dim + 2 * kv_dim;
        has_qk_norm = arch.tensors.count("model.layers." + std::to_string(l_start) + ".self_attn.q_norm.weight") > 0;

        if (l_start == 0 || load_lm_head) {
            const uint16_t* emb_ptr = arch.bf16_ptr("model.embed_tokens.weight");
            embed_bf16.assign(emb_ptr, emb_ptr + static_cast<size_t>(cfg.vocab_size) * D);
        }

        layers.clear();
        layers.reserve(l_end - l_start);
        for (uint32_t l = l_start; l < l_end; ++l) {
            std::string pfx = "model.layers." + std::to_string(l) + ".";
            FastLayerWeights lw;
            lw.in_ln   = to_dev_rm_norm(dev, arch.bf16_ptr(pfx + "input_layernorm.weight"), D);
            lw.post_ln = to_dev_rm_norm(dev, arch.bf16_ptr(pfx + "post_attention_layernorm.weight"), D);

            // Fused W_qkv^T [D, qkv_dim]
            const uint16_t* wq = arch.bf16_ptr(pfx + "self_attn.q_proj.weight");
            const uint16_t* wk = arch.bf16_ptr(pfx + "self_attn.k_proj.weight");
            const uint16_t* wv = arch.bf16_ptr(pfx + "self_attn.v_proj.weight");
            std::vector<float> qkv_t(static_cast<size_t>(D) * qkv_dim);
            for (uint32_t d = 0; d < D; ++d) {
                float* row = qkv_t.data() + static_cast<size_t>(d) * qkv_dim;
                for (uint32_t c = 0; c < q_dim; ++c)  row[c] = bf16_to_f32(wq[static_cast<size_t>(c) * D + d]);
                for (uint32_t c = 0; c < kv_dim; ++c) row[q_dim + c] = bf16_to_f32(wk[static_cast<size_t>(c) * D + d]);
                for (uint32_t c = 0; c < kv_dim; ++c) row[q_dim + kv_dim + c] = bf16_to_f32(wv[static_cast<size_t>(c) * D + d]);
            }
            lw.w_qkv = upload_linear_weight(qkv_t, D, qkv_dim, weight_dt, use_dram_sharded);

            // Broadcast b_qkv across all 32 rows -> [1, 1, 32, qkv_dim] BF16 TILE (Qwen2.5 only; skipped for Qwen3!)
            if (arch.tensors.count(pfx + "self_attn.q_proj.bias") > 0) {
                const uint16_t* bq = arch.bf16_ptr(pfx + "self_attn.q_proj.bias");
                const uint16_t* bk = arch.bf16_ptr(pfx + "self_attn.k_proj.bias");
                const uint16_t* bv = arch.bf16_ptr(pfx + "self_attn.v_proj.bias");
                std::vector<float> b32(static_cast<size_t>(32) * qkv_dim);
                for (uint32_t r = 0; r < 32; ++r) {
                    float* row = b32.data() + static_cast<size_t>(r) * qkv_dim;
                    for (uint32_t c = 0; c < q_dim; ++c)  row[c] = bf16_to_f32(bq[c]);
                    for (uint32_t c = 0; c < kv_dim; ++c) row[q_dim + c] = bf16_to_f32(bk[c]);
                    for (uint32_t c = 0; c < kv_dim; ++c) row[q_dim + kv_dim + c] = bf16_to_f32(bv[c]);
                }
                lw.b_qkv_tile = to_dev_tile(dev, b32, ttnn::SimpleShape({1, 1, 32, qkv_dim}), DataType::BFLOAT16);
            }
            if (has_qk_norm) {
                lw.q_norm = to_dev_rm_norm(dev, arch.bf16_ptr(pfx + "self_attn.q_norm.weight"), cfg.head_dim);
                lw.k_norm = to_dev_rm_norm(dev, arch.bf16_ptr(pfx + "self_attn.k_norm.weight"), cfg.head_dim);
            }

            lw.w_o = upload_linear_weight(
                transpose_bf16_to_f32(arch.bf16_ptr(pfx + "self_attn.o_proj.weight"), D, q_dim),
                q_dim, D, weight_dt, use_dram_sharded);
            lw.w_gate = upload_linear_weight(
                transpose_bf16_to_f32(arch.bf16_ptr(pfx + "mlp.gate_proj.weight"), FFN, D),
                D, FFN, weight_dt, use_dram_sharded);
            lw.w_up = upload_linear_weight(
                transpose_bf16_to_f32(arch.bf16_ptr(pfx + "mlp.up_proj.weight"), FFN, D),
                D, FFN, weight_dt, use_dram_sharded);
            lw.w_down = upload_linear_weight(
                transpose_bf16_to_f32(arch.bf16_ptr(pfx + "mlp.down_proj.weight"), D, FFN),
                FFN, D, weight_dt, use_dram_sharded);

            layers.push_back(std::move(lw));
        }

        if (load_lm_head) {
            final_norm = to_dev_rm_norm(dev, arch.bf16_ptr("model.norm.weight"), D);
            uint32_t n_chunks = 4;
            lm_chunk_vocab = cfg.vocab_size / n_chunks; // 37,984 = 1187 * 32
            lm_head_chunks.clear();
            const uint16_t* emb_ptr = arch.bf16_ptr(
                arch.tensors.count("lm_head.weight") ? "lm_head.weight" : "model.embed_tokens.weight");
            for (uint32_t ch = 0; ch < n_chunks; ++ch) {
                const uint16_t* src = emb_ptr + static_cast<size_t>(ch) * lm_chunk_vocab * D;
                auto wt = transpose_bf16_to_f32(src, lm_chunk_vocab, D);
                lm_head_chunks.push_back(
                    to_dev_tile(dev, wt, ttnn::SimpleShape({1, 1, D, lm_chunk_vocab}), DataType::BFLOAT8_B));
            }
        }
        build_persistent_kernels();
    }

    // Prepare step-level RoPE cos/sin and causal mask ONCE per step (shared by all 24 or 36 layers!)
    void update_step_rope_and_mask(uint32_t start_pos, uint32_t S) {
        uint32_t n_kv = cfg.num_key_value_heads;
        uint32_t gqa  = cfg.num_attention_heads / n_kv;
        uint32_t hd   = cfg.head_dim;

        std::vector<float> cq(static_cast<size_t>(n_kv) * 32 * hd, 0.0f);
        std::vector<float> sq(static_cast<size_t>(n_kv) * 32 * hd, 0.0f);
        std::vector<float> ck(static_cast<size_t>(n_kv) * 32 * hd, 0.0f);
        std::vector<float> sk(static_cast<size_t>(n_kv) * 32 * hd, 0.0f);
        std::vector<float> mk(static_cast<size_t>(n_kv) * 32 * max_seq, -1e4f);

        for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
            size_t ch_off_hd = static_cast<size_t>(kvh) * 32 * hd;
            size_t ch_off_mk = static_cast<size_t>(kvh) * 32 * max_seq;
            for (uint32_t s = 0; s < S; ++s) {
                uint32_t pos = start_pos + s;
                const float* cqp = cos_full_q.data() + static_cast<size_t>(pos) * hd;
                const float* sqp = sin_full_q.data() + static_cast<size_t>(pos) * hd;
                const float* ckp = cos_full_k.data() + static_cast<size_t>(pos) * hd;
                const float* skp = sin_full_k.data() + static_cast<size_t>(pos) * hd;

                std::memcpy(ck.data() + ch_off_hd + static_cast<size_t>(s) * hd, ckp, hd * sizeof(float));
                std::memcpy(sk.data() + ch_off_hd + static_cast<size_t>(s) * hd, skp, hd * sizeof(float));

                for (uint32_t gh = 0; gh < gqa; ++gh) {
                    uint32_t r = s * gqa + gh;
                    std::memcpy(cq.data() + ch_off_hd + static_cast<size_t>(r) * hd, cqp, hd * sizeof(float));
                    std::memcpy(sq.data() + ch_off_hd + static_cast<size_t>(r) * hd, sqp, hd * sizeof(float));
                    float* mrow = mk.data() + ch_off_mk + static_cast<size_t>(r) * max_seq;
                    for (uint32_t t = 0; t <= pos; ++t) mrow[t] = 0.0f;
                }
            }
        }

        ttnn::operations::core::copy_host_to_device_tensor(
            make_host_tile_tensor(cq, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16), *s_cos_q, 0);
        ttnn::operations::core::copy_host_to_device_tensor(
            make_host_tile_tensor(sq, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16), *s_sin_q, 0);
        ttnn::operations::core::copy_host_to_device_tensor(
            make_host_tile_tensor(ck, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16), *s_cos_k, 0);
        ttnn::operations::core::copy_host_to_device_tensor(
            make_host_tile_tensor(sk, ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16), *s_sin_k, 0);
        ttnn::operations::core::copy_host_to_device_tensor(
            make_host_tile_tensor(mk, ttnn::SimpleShape({1, n_kv, 32, max_seq}), DataType::BFLOAT16), *s_mask, 0);
    }

    // 100% On-Device Forward Pass through all owned layers [layer_start, layer_end)!
    // ZERO PCIe roundtrips inside the layer loop! Supports S = 1..4 tokens in 1 tile!
    Tensor forward_layers_on_device(
        Tensor x,
        uint32_t S,
        uint32_t start_pos,
        DeviceKVCache& kv,
        DataType final_out_dt = DataType::BFLOAT16) {

        uint32_t n_q = cfg.num_attention_heads;
        uint32_t n_kv = cfg.num_key_value_heads;
        uint32_t gqa = n_q / n_kv;
        if (S == 0 || S * gqa > 32) {
            throw std::runtime_error("Qwen25FastEngine: invalid chunk size S=" + std::to_string(S) +
                                     " (must satisfy 1 <= S * gqa <= 32)");
        }
        if (start_pos + S > max_seq || start_pos + S > kv.max_seq) {
            throw std::runtime_error("Qwen25FastEngine: sequence length exceeds KV cache max_seq");
        }

        update_step_rope_and_mask(start_pos, S);

        uint32_t D = cfg.hidden_size;
        uint32_t FFN = cfg.intermediate_size;
        uint32_t hd = cfg.head_dim;
        uint32_t q_dim = n_q * hd;
        uint32_t qkv_dim = q_dim + 2 * n_kv * hd;
        auto ccfg = gs_compute_cfg(fidelity);
        auto exact_ccfg = ttnn::GrayskullComputeKernelConfig{.math_fidelity = MathFidelity::HiFi4, .math_approx_mode = false};
        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

        // Keep temporary buffers read by non-blocking custom RISC-V EnqueueProgram alive
        // until Synchronize(dev) so the host DRAM allocator can NEVER alias them prematurely!
        std::vector<Tensor> deferred_free;
        deferred_free.reserve(layers.size() * 8);

        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& lw = layers[i];
            // 1. Pre-Attention RMSNorm + Fused QKV Linear (+ optional Qwen2.5 On-Device QKV Bias)
            Tensor h1 = ttnn::rms_norm(x, cfg.rms_norm_eps, lw.in_ln, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            Tensor qkv_lin = run_linear(h1, lw.w_qkv, D, qkv_dim, weight_dt);
            h1.deallocate(true);
            Tensor qkv = lw.b_qkv_tile.has_value()
                ? ttnn::add(qkv_lin, *lw.b_qkv_tile, DataType::BFLOAT16, dram_cfg)
                : std::move(qkv_lin);
            if (lw.b_qkv_tile.has_value()) qkv_lin.deallocate(true);

            // 2. Multi-Core Custom RISC-V QKV Split + Grouped Head Pack (+ BF16 Rotate-Half when no QK-Norm)
            uint32_t qkv_a = qkv.buffer()->address();
            for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                SetRuntimeArgs(prog_qkv_split_, kh_qkv_split_, kv_cores_[kvh], {
                    qkv_a,
                    s_q_heads->buffer()->address(), s_q_rot->buffer()->address(),
                    s_k_toks->buffer()->address(),  s_k_rot->buffer()->address(),
                    s_v_toks->buffer()->address(),
                    S, n_q, n_kv, hd, kvh
                });
            }
            EnqueueProgram(dev->command_queue(), prog_qkv_split_, false);
            deferred_free.push_back(std::move(qkv));

            // 3. Optional Qwen3 On-Device Per-Head QK-RMSNorm + Exact Qwen2.5/Qwen3 RoPE (with 1/sqrt(hd) fused into Q!)
            Tensor q_rope, k_rope;
            if (has_qk_norm) {
                Tensor qn = ttnn::rms_norm(*s_q_heads, cfg.rms_norm_eps, *lw.q_norm, std::nullopt, std::nullopt, dram_cfg, std::nullopt, exact_ccfg);
                Tensor kn = ttnn::rms_norm(*s_k_toks,  cfg.rms_norm_eps, *lw.k_norm, std::nullopt, std::nullopt, dram_cfg, std::nullopt, exact_ccfg);
                uint32_t qn_a = qn.buffer()->address();
                uint32_t kn_a = kn.buffer()->address();
                uint32_t qr_a = s_q_rot->buffer()->address();
                uint32_t kr_a = s_k_rot->buffer()->address();
                for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                    SetRuntimeArgs(prog_rot_half_, kh_rot_half_, kv_cores_[kvh], {qn_a, qr_a, kn_a, kr_a, kvh, hd});
                }
                EnqueueProgram(dev->command_queue(), prog_rot_half_, false);
                Tensor q_c = ttnn::multiply(qn,       *s_cos_q, DataType::BFLOAT16, dram_cfg);
                Tensor q_s = ttnn::multiply(*s_q_rot, *s_sin_q, DataType::BFLOAT16, dram_cfg);
                q_rope = ttnn::add(q_c, q_s, DataType::BFLOAT16, dram_cfg);
                q_c.deallocate(true); q_s.deallocate(true);

                Tensor k_c = ttnn::multiply(kn,       *s_cos_k, DataType::BFLOAT16, dram_cfg);
                Tensor k_s = ttnn::multiply(*s_k_rot, *s_sin_k, DataType::BFLOAT16, dram_cfg);
                k_rope = ttnn::add(k_c, k_s, DataType::BFLOAT16, dram_cfg);
                k_c.deallocate(true); k_s.deallocate(true);
                deferred_free.push_back(std::move(qn));
                deferred_free.push_back(std::move(kn));
            } else {
                Tensor q_c = ttnn::multiply(*s_q_heads, *s_cos_q, DataType::BFLOAT16, dram_cfg);
                Tensor q_s = ttnn::multiply(*s_q_rot,   *s_sin_q, DataType::BFLOAT16, dram_cfg);
                q_rope = ttnn::add(q_c, q_s, DataType::BFLOAT16, dram_cfg);
                q_c.deallocate(true); q_s.deallocate(true);

                Tensor k_c = ttnn::multiply(*s_k_toks, *s_cos_k, DataType::BFLOAT16, dram_cfg);
                Tensor k_s = ttnn::multiply(*s_k_rot,  *s_sin_k, DataType::BFLOAT16, dram_cfg);
                k_rope = ttnn::add(k_c, k_s, DataType::BFLOAT16, dram_cfg);
                k_c.deallocate(true); k_s.deallocate(true);
            }

            // 3b. Exact Key-Zero-Centering (for Qwen2.5 bias models): K_centered = K_rope - K_0
            //     Mathematically invariant under softmax, eliminating Qwen2.5's ~384 BF16 ULP=2.0 distortion!
            Tensor k_for_cache;
            if (lw.b_qkv_tile.has_value()) {
                if (start_pos == 0) {
                    uint32_t kr_in_a = k_rope.buffer()->address();
                    uint32_t k0_a    = kv.k0_dev[i].buffer()->address();
                    for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                        SetRuntimeArgs(prog_bcast_k0_, kh_bcast_k0_, kv_cores_[kvh], {kr_in_a, k0_a, kvh, hd});
                    }
                    EnqueueProgram(dev->command_queue(), prog_bcast_k0_, false);
                }
                k_for_cache = ttnn::subtract(k_rope, kv.k0_dev[i], DataType::BFLOAT16, dram_cfg);
                deferred_free.push_back(std::move(k_rope));
            } else {
                k_for_cache = std::move(k_rope);
            }

            // 4. Multi-Core Custom RISC-V Multi-Token In-Place KV-Cache Insert (n_kv cores!)
            uint32_t kr_a = k_for_cache.buffer()->address();
            uint32_t vt_a = s_v_toks->buffer()->address();
            uint32_t kc_a = kv.k_dev[i].buffer()->address();
            uint32_t vc_a = kv.v_dev[i].buffer()->address();
            for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                SetRuntimeArgs(prog_kv_insert_, kh_kv_insert_, kv_cores_[kvh], {
                    kr_a, vt_a, kc_a, vc_a, start_pos, S, kvh, max_seq, hd
                });
            }
            EnqueueProgram(dev->command_queue(), prog_kv_insert_, false);
            deferred_free.push_back(std::move(k_for_cache));

            // 5. 100% On-Device GQA Attention: Q_rope @ K_cache^T + mask -> softmax -> @ V_cache
            //    Use exact HiFi4 + non-approx SFPU exp() for tiny GQA attention (zero latency cost, max PCC!)
            Tensor scores_raw = ttnn::matmul(q_rope, kv.k_dev[i], false, true, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, exact_ccfg);
            q_rope.deallocate(true);
            Tensor scores = ttnn::add(scores_raw, *s_mask, DataType::BFLOAT16, dram_cfg);
            scores_raw.deallocate(true);
            Tensor probs = ttnn::softmax(scores, -1, dram_cfg, exact_ccfg, true);
            scores.deallocate(true);
            Tensor attn_g = ttnn::matmul(probs, kv.v_dev[i], false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, exact_ccfg);
            probs.deallocate(true);

            // 6. Head-Parallel Custom RISC-V Grouped Attention Output -> Hidden (n_q cores!)
            uint32_t ag_a = attn_g.buffer()->address();
            uint32_t ah_a = s_attn_hid->buffer()->address();
            for (uint32_t qh = 0; qh < n_q; ++qh) {
                SetRuntimeArgs(prog_attn_unpack_, kh_attn_unpack_, q_cores_[qh], {
                    ag_a, ah_a, S, n_q, n_kv, hd, qh
                });
            }
            EnqueueProgram(dev->command_queue(), prog_attn_unpack_, false);
            deferred_free.push_back(std::move(attn_g));

            // 7. O_proj (q_dim -> D) + Residual
            Tensor o_out = run_linear(*s_attn_hid, lw.w_o, q_dim, D, weight_dt);
            Tensor x_mid = ttnn::add(x, o_out, DataType::BFLOAT16, dram_cfg);
            x.deallocate(true);
            o_out.deallocate(true);

            // 8. Post-Attention RMSNorm + Gate & Up + Custom RISC-V Fused L1 SwiGLU + Down + Residual
            Tensor h2 = ttnn::rms_norm(x_mid, cfg.rms_norm_eps, lw.post_ln, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            auto [gate, up] = run_gate_up(h2, lw.w_gate, lw.w_up, D, FFN);
            h2.deallocate(true);

            Tensor ffn_out;
            if (use_fused_swiglu) {
                uint32_t g_addr = gate.buffer()->address();
                uint32_t u_addr = up.buffer()->address();
                uint32_t m_addr = s_ffn_mid->buffer()->address();
                for (uint32_t ci = 0; ci < sw_num_cores_; ++ci) {
                    SetRuntimeArgs(prog_swiglu_, kh_sw_r_, sw_cores_[ci], {g_addr, u_addr, sw_tile_off_[ci], sw_tile_cnt_[ci]});
                    SetRuntimeArgs(prog_swiglu_, kh_sw_c_, sw_cores_[ci], {sw_tile_cnt_[ci]});
                    SetRuntimeArgs(prog_swiglu_, kh_sw_w_, sw_cores_[ci], {m_addr, sw_tile_off_[ci], sw_tile_cnt_[ci]});
                }
                EnqueueProgram(dev->command_queue(), prog_swiglu_, false);
                deferred_free.push_back(std::move(gate));
                deferred_free.push_back(std::move(up));
                ffn_out = run_linear(*s_ffn_mid, lw.w_down, FFN, D, weight_dt);
            } else {
                Tensor ga = ttnn::silu(gate, dram_cfg);
                gate.deallocate(true);
                Tensor fm = ttnn::multiply(ga, up, DataType::BFLOAT16, dram_cfg);
                ga.deallocate(true); up.deallocate(true);
                ffn_out = run_linear(fm, lw.w_down, FFN, D, weight_dt);
                fm.deallocate(true);
            }

            DataType add_dt = (i + 1 == layers.size()) ? final_out_dt : DataType::BFLOAT16;
            x = ttnn::add(x_mid, ffn_out, add_dt, dram_cfg);
            x_mid.deallocate(true);
            ffn_out.deallocate(true);
        }
        Synchronize(dev);
        for (auto& t : deferred_free) t.deallocate(true);
        deferred_free.clear();
        kv.cur_len = std::max(kv.cur_len, start_pos + S);
        return x;
    }

    // Ultra-Fast On-Device LM Head + Custom RISC-V Direct-TILE Row ArgMax!
    // Reads ONLY ~13.8 KiB (e150) / 11.2 KiB (e75) per chunk instead of 9.72 MB!
    std::vector<int32_t> lm_head_argmax_fast(const Tensor& x_last, uint32_t S) {
        if (S == 0 || S > 16) {
            throw std::runtime_error("lm_head_argmax_fast: S must be in [1, 16] (Faces 0 & 1)");
        }
        auto ccfg = gs_compute_cfg(fidelity);
        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

        Tensor h = ttnn::rms_norm(x_last, cfg.rms_norm_eps, *final_norm, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
        std::vector<int32_t> best_key(S, -2147483647);
        std::vector<int32_t> best_id(S, 0);
        std::vector<uint32_t> host_red(am_num_cores_ * 32, 0);

        for (uint32_t ch = 0; ch < lm_head_chunks.size(); ++ch) {
            Tensor logits = ttnn::matmul(h, lm_head_chunks[ch], false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            uint32_t l_addr = logits.buffer()->address();
            uint32_t o_addr = am_out_buf_->address();
            uint32_t col_base = ch * lm_chunk_vocab;
            for (uint32_t ci = 0; ci < am_num_cores_; ++ci) {
                SetRuntimeArgs(prog_argmax_, kh_argmax_, am_cores_[ci], {
                    l_addr, o_addr, am_tile_off_[ci], am_tile_cnt_[ci], S, ci, col_base
                });
            }
            EnqueueProgram(dev->command_queue(), prog_argmax_, false);
            EnqueueReadBuffer(dev->command_queue(), *am_out_buf_, host_red.data(), true);
            logits.deallocate(true);

            for (uint32_t r = 0; r < S; ++r) {
                for (uint32_t ci = 0; ci < am_num_cores_; ++ci) {
                    int32_t k = static_cast<int32_t>(host_red[ci * 32 + 2 * r]);
                    uint32_t col = host_red[ci * 32 + 2 * r + 1];
                    if (k > best_key[r]) {
                        best_key[r] = k;
                        best_id[r] = static_cast<int32_t>(col);
                    }
                }
            }
        }
        h.deallocate(true);
        return best_id;
    }

    Tensor embed_to_dev_tile(const std::vector<int32_t>& token_ids) const {
        uint32_t S = static_cast<uint32_t>(token_ids.size());
        if (S == 0 || S > 32) {
            throw std::runtime_error("embed_to_dev_tile: token_ids.size() must be in [1, 32]");
        }
        uint32_t D = cfg.hidden_size;
        std::vector<bfloat16> out(static_cast<size_t>(32) * D, bfloat16(0.0f));
        for (uint32_t s = 0; s < S; ++s) {
            int32_t id = std::clamp(token_ids[s], 0, static_cast<int32_t>(cfg.vocab_size - 1));
            const uint16_t* src = embed_bf16.data() + static_cast<size_t>(id) * D;
            bfloat16* dst = out.data() + static_cast<size_t>(s) * D;
            for (uint32_t d = 0; d < D; ++d) dst[d] = bfloat16(bf16_to_f32(src[d]));
        }
        return to_dev_tile(dev, out, ttnn::SimpleShape({1, 1, 32, D}), DataType::BFLOAT16);
    }

    // Forward 1..4 tokens on device (single-card full model)
    std::vector<int32_t> forward_tokens_chunk(const std::vector<int32_t>& toks, uint32_t start_pos, DeviceKVCache& kv) {
        uint32_t S = static_cast<uint32_t>(toks.size());
        Tensor x = embed_to_dev_tile(toks);
        Tensor out = forward_layers_on_device(std::move(x), S, start_pos, kv);
        auto ids = lm_head_argmax_fast(out, S);
        out.deallocate(true);
        return ids;
    }

    // Prefill arbitrary prompt length in max-tile on-device chunks (4 for Qwen2.5, 8 for Qwen3-4B, 16 for Qwen3-0.6B!)
    int32_t prefill_prompt(const std::vector<int32_t>& prompt_ids, DeviceKVCache& kv) {
        if (prompt_ids.empty()) {
            throw std::runtime_error("prefill_prompt: prompt_ids cannot be empty");
        }
        kv.reset();
        uint32_t gqa = cfg.num_attention_heads / cfg.num_key_value_heads;
        size_t chunk_sz = std::min<size_t>(16, 32 / gqa);
        int32_t last_pred = 0;
        for (size_t pos = 0; pos < prompt_ids.size(); pos += chunk_sz) {
            size_t len = std::min<size_t>(chunk_sz, prompt_ids.size() - pos);
            std::vector<int32_t> chunk(prompt_ids.begin() + pos, prompt_ids.begin() + pos + len);
            auto preds = forward_tokens_chunk(chunk, static_cast<uint32_t>(pos), kv);
            last_pred = preds.back();
        }
        return last_pred;
    }
};

} // namespace gllm
