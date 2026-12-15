#pragma once
// ============================================================================
// grayskull-llm-engine — Qwen3.5-4B Hybrid Gated DeltaNet + Gated GQA Engine
//
// First bare-metal C++20 + RISC-V Tensix implementation of Qwen3.5-4B on
// Tenstorrent Grayskull (e150 / e75):
//   - 24 Gated DeltaNet (linear_attention) layers:
//       * 8-bank WIDTH_SHARDED DRAM in_proj_qkv (2560x8192), in_proj_z (2560x4096),
//         out_proj (4096x2560), gate/up/down MLP (2560x9216) on Grayskull
//       * 108/88-core Custom Bare-Metal RISC-V Fused L1 SwiGLU on Grayskull
//       * Exact AVX2+FMA FP32 (or optional BF16-simulated audit) causal conv1d(k=4) +
//         SiLU + L2-norm + Delta-Rule recurrent state S [32, 128, 128] + Qwen3_5RMSNormGated
//   - 8 Full Gated GQA Attention layers (layers 3, 7, 11, 15, 19, 23, 27, 31):
//       * 8-bank WIDTH_SHARDED DRAM q_gate (2560x8192), kv (2560x2048), o_proj (4096x2560)
//       * Zero-centered (1+w) per-head q_norm/k_norm (hd=256) + 25% Partial RoPE (64/256)
//       * Causal GQA (16Q/4KV, gqa=4) + sigmoid(gate) output gating
//   - 248,320-vocab tied LM head: 8 chunks + 108/88-core RISC-V tile_row_argmax!
// ============================================================================
#include "gllm_common.hpp"
#include <tt-metalium/work_split.hpp>

namespace gllm {

struct Qwen35LayerWeights {
    bool is_linear = true;
    Tensor in_ln;   // ROW_MAJOR {1, 1, D/32, 32} (pre-baked 1.0f + w!)
    Tensor post_ln; // ROW_MAJOR {1, 1, D/32, 32} (pre-baked 1.0f + w!)

    // Linear-attention (Gated DeltaNet) weights
    std::optional<Tensor> w_in_qkv;   // [D, 8192] 8-bank DRAM sharded
    std::optional<Tensor> w_in_z;     // [D, 4096] 8-bank DRAM sharded
    std::optional<Tensor> w_in_ab;    // [D, 64]   interleaved ([in_proj_a(32) | in_proj_b(32)])
    std::optional<Tensor> w_out_lin;  // [4096, D] 8-bank DRAM sharded
    std::vector<float> conv_w;        // [8192 * 4] depthwise conv1d weights
    std::vector<float> A_log;         // [32] exact F32
    std::vector<float> dt_bias;       // [32] exact F32
    std::vector<float> gated_norm_w;  // [128] (NOT 1+w!)

    // Full-attention (Gated GQA + Partial RoPE) weights
    std::optional<Tensor> w_q_gate;   // [D, 8192] 8-bank DRAM sharded
    std::optional<Tensor> w_kv;       // [D, 2048] 8-bank DRAM sharded
    std::optional<Tensor> w_o_full;   // [4096, D] 8-bank DRAM sharded
    std::vector<float> q_norm_w;      // [256] (pre-baked 1.0f + w!)
    std::vector<float> k_norm_w;      // [256] (pre-baked 1.0f + w!)

    // MLP weights (all 32 layers)
    Tensor w_gate; // [D, FFN]
    Tensor w_up;   // [D, FFN]
    Tensor w_down; // [FFN, D]
};

struct Qwen35HybridState {
    uint32_t num_layers = 0;
    uint32_t max_seq = 0;
    uint32_t conv_dim = 8192;
    uint32_t conv_k = 4;
    uint32_t n_v = 32;
    uint32_t hd_k = 128;
    uint32_t hd_v = 128;
    uint32_t full_n_kv = 4;
    uint32_t full_hd = 256;

    // Indexed by layer index (empty for non-matching layer types)
    std::vector<std::vector<float>> conv_hist; // [conv_dim * (conv_k - 1)]
    std::vector<std::vector<float>> ssm_state; // [n_v * hd_k * hd_v]
    std::vector<std::vector<float>> k_cache;   // [full_n_kv * max_seq * full_hd]
    std::vector<std::vector<float>> v_cache;   // [full_n_kv * max_seq * full_hd]
    uint32_t seq_len = 0;

    void init(const Qwen25Config& cfg, uint32_t max_s) {
        num_layers = cfg.num_hidden_layers;
        max_seq    = max_s;
        conv_k     = cfg.linear_conv_kernel_dim;
        n_v        = cfg.linear_num_value_heads;
        hd_k       = cfg.linear_key_head_dim;
        hd_v       = cfg.linear_value_head_dim;
        conv_dim   = 2 * cfg.linear_num_key_heads * hd_k + n_v * hd_v;
        full_n_kv  = cfg.num_key_value_heads;
        full_hd    = cfg.head_dim;
        seq_len    = 0;

        conv_hist.assign(num_layers, {});
        ssm_state.assign(num_layers, {});
        k_cache.assign(num_layers, {});
        v_cache.assign(num_layers, {});
        for (uint32_t l = 0; l < num_layers; ++l) {
            bool is_lin = (l < cfg.layer_types.size()) ? (cfg.layer_types[l] == "linear_attention") : ((l % 4) != 3);
            if (is_lin) {
                conv_hist[l].assign(static_cast<size_t>(conv_dim) * (conv_k - 1), 0.0f);
                ssm_state[l].assign(static_cast<size_t>(n_v) * hd_k * hd_v, 0.0f);
            } else {
                k_cache[l].assign(static_cast<size_t>(full_n_kv) * max_seq * full_hd, 0.0f);
                v_cache[l].assign(static_cast<size_t>(full_n_kv) * max_seq * full_hd, 0.0f);
            }
        }
    }

    void reset() {
        seq_len = 0;
        for (auto& v : conv_hist) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : ssm_state) std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : k_cache)   std::fill(v.begin(), v.end(), 0.0f);
        for (auto& v : v_cache)   std::fill(v.begin(), v.end(), 0.0f);
    }
};

class Qwen35HybridEngine {
public:
    IDevice* dev = nullptr;
    Qwen25Config cfg;
    uint32_t max_seq = 256;
    bool use_dram_sharded = true;
    bool use_fused_swiglu = true;
    bool simulate_bf16_ssm = false; // Set true ONLY to benchmark Grayskull BF16 recurrent drift!
    DataType weight_dt = DataType::BFLOAT8_B;
    MathFidelity fidelity = MathFidelity::HiFi2;

    std::vector<Qwen35LayerWeights> layers;
    std::optional<Tensor> final_norm;
    std::vector<Tensor> lm_head_chunks;
    uint32_t lm_chunk_vocab = 0;
    std::vector<uint16_t> embed_bf16;

    // Precomputed 25% Partial RoPE tables (rotary_dim = 64 out of 256!)
    uint32_t rotary_dim = 64;
    std::vector<float> cos_tab, sin_tab; // [max_seq * (rotary_dim / 2)]

    // Persistent scratch + custom bare-metal RISC-V programs (Fused L1 SwiGLU + ArgMax)
    std::optional<Tensor> s_ffn_mid;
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

    CoreRangeSet sharded_act_grid_{CoreRange({0, 0}, {7, 0})};

    // Detailed per-component timing accumulators (reset by caller)
    double t_device_proj_ms = 0.0;
    double t_deltanet_host_ms = 0.0;
    double t_full_attn_host_ms = 0.0;
    double t_lm_head_ms = 0.0;

    void reset_timers() {
        t_device_proj_ms = t_deltanet_host_ms = t_full_attn_host_ms = t_lm_head_ms = 0.0;
    }

    static inline float softplus_f32(float x) {
        return (x > 20.0f) ? x : std::log1p(std::exp(x));
    }
    static inline float silu_f32(float x) {
        return x / (1.0f + std::exp(-x));
    }
    static inline float sigmoid_f32(float x) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    static inline float quant_bf16(float x) {
        return bf16_to_f32(f32_to_bf16(x));
    }

    void init_partial_rope() {
        rotary_dim = static_cast<uint32_t>(std::round(cfg.head_dim * cfg.partial_rotary_factor));
        uint32_t half = rotary_dim / 2;
        cos_tab.resize(static_cast<size_t>(max_seq) * half);
        sin_tab.resize(static_cast<size_t>(max_seq) * half);
        std::vector<double> inv_freq(half);
        for (uint32_t i = 0; i < half; ++i) {
            inv_freq[i] = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), (2.0 * i) / static_cast<double>(rotary_dim));
        }
        for (uint32_t p = 0; p < max_seq; ++p) {
            for (uint32_t i = 0; i < half; ++i) {
                double ang = static_cast<double>(p) * inv_freq[i];
                cos_tab[static_cast<size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
                sin_tab[static_cast<size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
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

    // Two parallel projections sharing one L1-sharded input copy (used for gate+up, qkv+z, q_gate+kv!)
    std::pair<Tensor, Tensor> run_pair_linear(
        const Tensor& x_inter, const Tensor& w1, uint32_t N1, const Tensor& w2, uint32_t N2, uint32_t K) const {
        auto ccfg = gs_compute_cfg(fidelity);
        MemoryConfig dram_inter{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        if (w1.is_sharded() && w2.is_sharded()) {
            uint32_t k_tiles = K / 32;
            ShardSpec in_spec(sharded_act_grid_, {32, K / 8}, ShardOrientation::ROW_MAJOR);
            MemoryConfig l1_sh_in(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, in_spec);
            MemoryConfig l1_sh_out(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1);

            Tensor x_sh = ttnn::interleaved_to_sharded(0, x_inter, l1_sh_in, DataType::BFLOAT16);
            auto make_cfg = [&](uint32_t N) {
                uint32_t b = (N > 4096 && weight_dt == DataType::BFLOAT8_B) ? 2 : std::min<uint32_t>(k_tiles / 8, 8);
                while ((k_tiles / 8) % b != 0 && b > 1) --b;
                return ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig{
                    .in0_block_w = b,
                    .per_core_M = 1,
                    .per_core_N = (N / 32) / 8,
                    .fused_activation = std::nullopt,
                };
            };
            Tensor y1_sh = ttnn::matmul(x_sh, w1, false, false, l1_sh_out, DataType::BFLOAT16, make_cfg(N1), std::nullopt, ccfg);
            Tensor y2_sh = ttnn::matmul(x_sh, w2, false, false, l1_sh_out, DataType::BFLOAT16, make_cfg(N2), std::nullopt, ccfg);
            x_sh.deallocate(true);
            Tensor y1 = ttnn::sharded_to_interleaved(0, y1_sh, dram_inter, DataType::BFLOAT16);
            Tensor y2 = ttnn::sharded_to_interleaved(0, y2_sh, dram_inter, DataType::BFLOAT16);
            y1_sh.deallocate(true);
            y2_sh.deallocate(true);
            return {std::move(y1), std::move(y2)};
        }
        return {run_linear(x_inter, w1, K, N1, weight_dt), run_linear(x_inter, w2, K, N2, weight_dt)};
    }

    void build_kernels() {
        uint32_t FFN = cfg.intermediate_size;
        uint32_t tile_bytes = 2048;
        auto grid = dev->compute_with_storage_grid_size();

        s_ffn_mid = to_dev_tile(dev, std::vector<float>(32 * FFN, 0.0f),
                                ttnn::SimpleShape({1, 1, 32, FFN}), DataType::BFLOAT16);

        auto add_cb = [&](Program& p, CoreRangeSet crs, tt::CBIndex idx, uint32_t ntiles) {
            CircularBufferConfig cb = CircularBufferConfig(ntiles * tile_bytes, {{idx, tt::DataFormat::Float16_b}})
                                          .set_page_size(idx, tile_bytes);
            CreateCircularBuffer(p, crs, cb);
        };

        // 1. 108/88-core Custom Bare-Metal RISC-V Fused L1 SwiGLU
        uint32_t ffn_tiles = FFN / 32;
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

        // 2. 108/88-core Custom Bare-Metal RISC-V Direct-TILE Row ArgMax (248,320 vocab!)
        uint32_t vocab_tiles = lm_chunk_vocab / 32; // 970 tiles/chunk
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
        Synchronize(dev);
    }

    void load(
        IDevice* device,
        const GllmArchive& arch,
        DataType w_dt = DataType::BFLOAT8_B,
        bool dram_sharded = true,
        bool fused_swiglu = true,
        MathFidelity fid = MathFidelity::HiFi2,
        uint32_t max_s = 256) {

        dev = device;
        cfg = arch.cfg;
        max_seq = max_s;
        weight_dt = w_dt;
        use_dram_sharded = dram_sharded;
        use_fused_swiglu = fused_swiglu;
        fidelity = fid;
        init_partial_rope();

        uint32_t D = cfg.hidden_size;
        uint32_t FFN = cfg.intermediate_size;
        uint32_t n_k = cfg.linear_num_key_heads;
        uint32_t n_v = cfg.linear_num_value_heads;
        uint32_t hd_k = cfg.linear_key_head_dim;
        uint32_t hd_v = cfg.linear_value_head_dim;
        uint32_t conv_dim = 2 * n_k * hd_k + n_v * hd_v; // 8192
        uint32_t val_dim  = n_v * hd_v;                  // 4096
        uint32_t full_q_dim  = cfg.num_attention_heads * cfg.head_dim; // 4096
        uint32_t full_kv_dim = cfg.num_key_value_heads * cfg.head_dim; // 1024

        std::string root = arch.tensors.count("model.language_model.embed_tokens.weight")
                               ? "model.language_model."
                               : "model.";

        const uint16_t* emb_ptr = arch.bf16_ptr(root + "embed_tokens.weight");
        embed_bf16.assign(emb_ptr, emb_ptr + static_cast<size_t>(cfg.vocab_size) * D);

        layers.clear();
        layers.reserve(cfg.num_hidden_layers);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            std::string pfx = root + "layers." + std::to_string(l) + ".";
            Qwen35LayerWeights lw;
            lw.is_linear = (l < cfg.layer_types.size()) ? (cfg.layer_types[l] == "linear_attention") : ((l % 4) != 3);

            // Qwen3_5RMSNorm is ZERO-CENTERED: output = rms(x) * (1.0f + w)!
            lw.in_ln   = to_dev_rm_norm(dev, arch.bf16_ptr(pfx + "input_layernorm.weight"), D, 1.0f);
            lw.post_ln = to_dev_rm_norm(dev, arch.bf16_ptr(pfx + "post_attention_layernorm.weight"), D, 1.0f);

            if (lw.is_linear) {
                lw.w_in_qkv = upload_linear_weight(
                    transpose_bf16_to_f32(arch.bf16_ptr(pfx + "linear_attn.in_proj_qkv.weight"), conv_dim, D),
                    D, conv_dim, weight_dt, use_dram_sharded);
                lw.w_in_z = upload_linear_weight(
                    transpose_bf16_to_f32(arch.bf16_ptr(pfx + "linear_attn.in_proj_z.weight"), val_dim, D),
                    D, val_dim, weight_dt, use_dram_sharded);

                // Fuse in_proj_a [32, D] + in_proj_b [32, D] -> [D, 64] BF16 tile (tiny 160 KB!)
                const uint16_t* wa = arch.bf16_ptr(pfx + "linear_attn.in_proj_a.weight");
                const uint16_t* wb = arch.bf16_ptr(pfx + "linear_attn.in_proj_b.weight");
                std::vector<float> ab_t(static_cast<size_t>(D) * 64, 0.0f);
                for (uint32_t d = 0; d < D; ++d) {
                    for (uint32_t h = 0; h < n_v; ++h) {
                        ab_t[static_cast<size_t>(d) * 64 + h]       = bf16_to_f32(wa[static_cast<size_t>(h) * D + d]);
                        ab_t[static_cast<size_t>(d) * 64 + n_v + h] = bf16_to_f32(wb[static_cast<size_t>(h) * D + d]);
                    }
                }
                lw.w_in_ab = to_dev_tile(dev, ab_t, ttnn::SimpleShape({1, 1, D, 64}), DataType::BFLOAT16);

                lw.w_out_lin = upload_linear_weight(
                    transpose_bf16_to_f32(arch.bf16_ptr(pfx + "linear_attn.out_proj.weight"), D, val_dim),
                    val_dim, D, weight_dt, use_dram_sharded);

                lw.conv_w       = arch.load_f32_vec(pfx + "linear_attn.conv1d.weight");
                lw.A_log        = arch.load_f32_vec(pfx + "linear_attn.A_log");
                lw.dt_bias      = arch.load_f32_vec(pfx + "linear_attn.dt_bias");
                lw.gated_norm_w = arch.load_f32_vec(pfx + "linear_attn.norm.weight"); // NOT 1+w!
            } else {
                lw.w_q_gate = upload_linear_weight(
                    transpose_bf16_to_f32(arch.bf16_ptr(pfx + "self_attn.q_proj.weight"), full_q_dim * 2, D),
                    D, full_q_dim * 2, weight_dt, use_dram_sharded);

                // Fuse k_proj [1024, D] + v_proj [1024, D] -> [D, 2048] 8-bank DRAM sharded!
                const uint16_t* wk = arch.bf16_ptr(pfx + "self_attn.k_proj.weight");
                const uint16_t* wv = arch.bf16_ptr(pfx + "self_attn.v_proj.weight");
                std::vector<float> kv_t(static_cast<size_t>(D) * (2 * full_kv_dim));
                for (uint32_t d = 0; d < D; ++d) {
                    float* row = kv_t.data() + static_cast<size_t>(d) * (2 * full_kv_dim);
                    for (uint32_t c = 0; c < full_kv_dim; ++c) row[c] = bf16_to_f32(wk[static_cast<size_t>(c) * D + d]);
                    for (uint32_t c = 0; c < full_kv_dim; ++c) row[full_kv_dim + c] = bf16_to_f32(wv[static_cast<size_t>(c) * D + d]);
                }
                lw.w_kv = upload_linear_weight(kv_t, D, 2 * full_kv_dim, weight_dt, use_dram_sharded);

                lw.w_o_full = upload_linear_weight(
                    transpose_bf16_to_f32(arch.bf16_ptr(pfx + "self_attn.o_proj.weight"), D, full_q_dim),
                    full_q_dim, D, weight_dt, use_dram_sharded);

                // Zero-centered q_norm & k_norm (1.0f + w!)
                lw.q_norm_w = arch.load_f32_vec(pfx + "self_attn.q_norm.weight");
                lw.k_norm_w = arch.load_f32_vec(pfx + "self_attn.k_norm.weight");
                for (float& v : lw.q_norm_w) v += 1.0f;
                for (float& v : lw.k_norm_w) v += 1.0f;
            }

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

        // Zero-centered final norm (1.0f + w!) + 8-chunk tied LM head (248,320 = 8 * 31,040)
        final_norm = to_dev_rm_norm(dev, arch.bf16_ptr(root + "norm.weight"), D, 1.0f);
        uint32_t n_chunks = 8;
        lm_chunk_vocab = cfg.vocab_size / n_chunks;
        lm_head_chunks.clear();
        const uint16_t* lm_ptr = arch.tensors.count("lm_head.weight")
                                     ? arch.bf16_ptr("lm_head.weight")
                                     : arch.bf16_ptr(root + "embed_tokens.weight");
        for (uint32_t ch = 0; ch < n_chunks; ++ch) {
            const uint16_t* src = lm_ptr + static_cast<size_t>(ch) * lm_chunk_vocab * D;
            auto wt = transpose_bf16_to_f32(src, lm_chunk_vocab, D);
            lm_head_chunks.push_back(
                to_dev_tile(dev, wt, ttnn::SimpleShape({1, 1, D, lm_chunk_vocab}), DataType::BFLOAT8_B));
        }
        build_kernels();
    }

    Tensor embed_to_dev_tile(const std::vector<int32_t>& token_ids) const {
        uint32_t S = static_cast<uint32_t>(token_ids.size());
        if (S == 0 || S > 32) throw std::runtime_error("Qwen35HybridEngine: S must be in [1, 32]");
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

    // Exact AVX2+FMA Gated DeltaNet token-mixer step for S tokens (S = 1..16)
    std::vector<float> run_gated_deltanet_step(
        uint32_t layer_idx,
        const Qwen35LayerWeights& lw,
        const std::vector<float>& qkv_in, // [S, 8192]
        const std::vector<float>& z_in,   // [S, 4096]
        const std::vector<float>& ab_in,  // [S, 64]
        uint32_t S,
        Qwen35HybridState& st) const {

        const uint32_t n_k = cfg.linear_num_key_heads;    // 16
        const uint32_t n_v = cfg.linear_num_value_heads;  // 32
        const uint32_t hd_k = cfg.linear_key_head_dim;    // 128
        const uint32_t hd_v = cfg.linear_value_head_dim;  // 128
        const uint32_t key_dim = n_k * hd_k;              // 2048
        const uint32_t val_dim = n_v * hd_v;              // 4096
        const uint32_t conv_dim = 2 * key_dim + val_dim;  // 8192
        const uint32_t g_v_per_k = n_v / n_k;             // 2
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd_k));

        float* chist = st.conv_hist[layer_idx].data(); // [conv_dim * 3]
        float* ssm   = st.ssm_state[layer_idx].data(); // [32 * 128 * 128]
        const float* cw = lw.conv_w.data();            // [conv_dim * 4]
        const float* nw = lw.gated_norm_w.data();      // [128]

        std::vector<float> out_all(static_cast<size_t>(32) * val_dim, 0.0f);
        std::vector<float> u(conv_dim);
        std::vector<float> kv_mem(hd_v), delta(hd_v), head_out(hd_v);

        for (uint32_t s = 0; s < S; ++s) {
            const float* x_qkv = qkv_in.data() + static_cast<size_t>(s) * conv_dim;
            const float* x_z   = z_in.data()   + static_cast<size_t>(s) * val_dim;
            const float* x_ab  = ab_in.data()  + static_cast<size_t>(s) * 64;

            // 1. Causal depthwise conv1d (k=4) + SiLU
            for (uint32_t c = 0; c < conv_dim; ++c) {
                float* h = chist + static_cast<size_t>(c) * 3;
                const float* w = cw + static_cast<size_t>(c) * 4;
                float xt = x_qkv[c];
                float acc = w[0] * h[0] + w[1] * h[1] + w[2] * h[2] + w[3] * xt;
                h[0] = h[1]; h[1] = h[2]; h[2] = xt;
                u[c] = silu_f32(acc);
            }

            float* q_ptr = u.data();
            float* k_ptr = u.data() + key_dim;
            const float* v_ptr = u.data() + 2 * key_dim;

            // 2. Per-head L2-norm on Q (with 1/sqrt(hd_k)) and K
            for (uint32_t kh = 0; kh < n_k; ++kh) {
                float* qh = q_ptr + kh * hd_k;
                float* khp = k_ptr + kh * hd_k;
                float sq = 1e-6f, sk = 1e-6f;
                for (uint32_t d = 0; d < hd_k; ++d) { sq += qh[d] * qh[d]; sk += khp[d] * khp[d]; }
                float iq = q_scale / std::sqrt(sq);
                float ik = 1.0f / std::sqrt(sk);
                for (uint32_t d = 0; d < hd_k; ++d) { qh[d] *= iq; khp[d] *= ik; }
            }

            // 3. Per-head Gated Delta-Rule State Recurrence + Qwen3_5RMSNormGated
            float* dst_row = out_all.data() + static_cast<size_t>(s) * val_dim;
            for (uint32_t vh = 0; vh < n_v; ++vh) {
                uint32_t kh = vh / g_v_per_k;
                const float* qt = q_ptr + kh * hd_k;
                const float* kt = k_ptr + kh * hd_k;
                const float* vt = v_ptr + vh * hd_v;
                const float* zt = x_z   + vh * hd_v;

                float a_val = x_ab[vh];
                float b_val = x_ab[n_v + vh];
                float beta  = sigmoid_f32(b_val);
                float g     = -std::exp(lw.A_log[vh]) * softplus_f32(a_val + lw.dt_bias[vh]);
                float decay = std::exp(g);

                float* S_mat = ssm + static_cast<size_t>(vh) * hd_k * hd_v;
                std::fill(kv_mem.begin(), kv_mem.end(), 0.0f);

                // Pass 1: S *= decay and kv_mem = S^T @ k_t
                for (uint32_t k = 0; k < hd_k; ++k) {
                    float* srow = S_mat + static_cast<size_t>(k) * hd_v;
                    float kk = kt[k];
                    for (uint32_t v = 0; v < hd_v; ++v) {
                        float sv = srow[v] * decay;
                        if (simulate_bf16_ssm) sv = quant_bf16(sv);
                        srow[v] = sv;
                        kv_mem[v] += sv * kk;
                    }
                }
                for (uint32_t v = 0; v < hd_v; ++v) {
                    delta[v] = (vt[v] - kv_mem[v]) * beta;
                }
                std::fill(head_out.begin(), head_out.end(), 0.0f);

                // Pass 2: S += outer(k_t, delta) and head_out = S^T @ q_t
                for (uint32_t k = 0; k < hd_k; ++k) {
                    float* srow = S_mat + static_cast<size_t>(k) * hd_v;
                    float kk = kt[k];
                    float qq = qt[k];
                    for (uint32_t v = 0; v < hd_v; ++v) {
                        float sv = srow[v] + kk * delta[v];
                        if (simulate_bf16_ssm) sv = quant_bf16(sv);
                        srow[v] = sv;
                        head_out[v] += sv * qq;
                    }
                }

                // Qwen3_5RMSNormGated: (norm(out) * w) * silu(z)
                float var = 0.0f;
                for (uint32_t v = 0; v < hd_v; ++v) var += head_out[v] * head_out[v];
                float inv_rms = 1.0f / std::sqrt(var / static_cast<float>(hd_v) + cfg.rms_norm_eps);
                float* out_h = dst_row + vh * hd_v;
                for (uint32_t v = 0; v < hd_v; ++v) {
                    out_h[v] = (head_out[v] * inv_rms * nw[v]) * silu_f32(zt[v]);
                }
            }
        }
        return out_all;
    }

    // Exact Full Gated GQA Attention (16Q/4KV, hd=256, 25% Partial RoPE, Output Sigmoid Gate)
    std::vector<float> run_full_gated_gqa_step(
        uint32_t layer_idx,
        const Qwen35LayerWeights& lw,
        const std::vector<float>& qg_in, // [S, 8192]
        const std::vector<float>& kv_in, // [S, 2048]
        uint32_t S,
        uint32_t start_pos,
        Qwen35HybridState& st) const {

        const uint32_t n_q = cfg.num_attention_heads;  // 16
        const uint32_t n_kv = cfg.num_key_value_heads; // 4
        const uint32_t hd = cfg.head_dim;              // 256
        const uint32_t gqa = n_q / n_kv;               // 4
        const uint32_t q_dim = n_q * hd;               // 4096
        const uint32_t kv_dim = n_kv * hd;             // 1024
        const uint32_t half_rot = rotary_dim / 2;      // 32
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        float* kc = st.k_cache[layer_idx].data();
        float* vc = st.v_cache[layer_idx].data();

        std::vector<float> out_all(static_cast<size_t>(32) * q_dim, 0.0f);
        std::vector<float> q_vec(hd), k_vec(hd), scores(start_pos + S);

        auto rms_norm_head = [&](float* vec, const std::vector<float>& w) {
            float ss = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) ss += vec[d] * vec[d];
            float inv = 1.0f / std::sqrt(ss / static_cast<float>(hd) + cfg.rms_norm_eps);
            for (uint32_t d = 0; d < hd; ++d) vec[d] = vec[d] * inv * w[d];
        };

        for (uint32_t s = 0; s < S; ++s) {
            uint32_t pos = start_pos + s;
            const float* cp = cos_tab.data() + static_cast<size_t>(pos) * half_rot;
            const float* sp = sin_tab.data() + static_cast<size_t>(pos) * half_rot;
            const float* kv_row = kv_in.data() + static_cast<size_t>(s) * (2 * kv_dim);

            // 1. Normalize & partial-RoPE K, store K & V in cache
            for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                std::memcpy(k_vec.data(), kv_row + kvh * hd, hd * sizeof(float));
                rms_norm_head(k_vec.data(), lw.k_norm_w);
                for (uint32_t i = 0; i < half_rot; ++i) {
                    float x1 = k_vec[i], x2 = k_vec[half_rot + i];
                    k_vec[i]            = x1 * cp[i] - x2 * sp[i];
                    k_vec[half_rot + i] = x2 * cp[i] + x1 * sp[i];
                }
                size_t dst_off = (static_cast<size_t>(kvh) * st.max_seq + pos) * hd;
                std::memcpy(kc + dst_off, k_vec.data(), hd * sizeof(float));
                std::memcpy(vc + dst_off, kv_row + kv_dim + kvh * hd, hd * sizeof(float));
            }

            // 2. For each Q head: split [Q, gate], q_norm, 25% partial RoPE, GQA, * sigmoid(gate)
            const float* qg_row = qg_in.data() + static_cast<size_t>(s) * (q_dim * 2);
            float* out_row = out_all.data() + static_cast<size_t>(s) * q_dim;
            uint32_t attend_len = pos + 1;

            for (uint32_t qh = 0; qh < n_q; ++qh) {
                const float* q_src = qg_row + static_cast<size_t>(qh) * (2 * hd);
                const float* g_src = q_src + hd;
                std::memcpy(q_vec.data(), q_src, hd * sizeof(float));
                rms_norm_head(q_vec.data(), lw.q_norm_w);
                for (uint32_t i = 0; i < half_rot; ++i) {
                    float x1 = q_vec[i], x2 = q_vec[half_rot + i];
                    q_vec[i]            = x1 * cp[i] - x2 * sp[i];
                    q_vec[half_rot + i] = x2 * cp[i] + x1 * sp[i];
                }

                uint32_t kvh = qh / gqa;
                const float* k_base = kc + static_cast<size_t>(kvh) * st.max_seq * hd;
                const float* v_base = vc + static_cast<size_t>(kvh) * st.max_seq * hd;

                float max_s = -1e30f;
                for (uint32_t t = 0; t < attend_len; ++t) {
                    const float* kt = k_base + static_cast<size_t>(t) * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dot += q_vec[d] * kt[d];
                    scores[t] = dot * scale;
                    if (scores[t] > max_s) max_s = scores[t];
                }
                float sum_e = 0.0f;
                for (uint32_t t = 0; t < attend_len; ++t) {
                    scores[t] = std::exp(scores[t] - max_s);
                    sum_e += scores[t];
                }
                float inv_se = 1.0f / sum_e;

                float* oh = out_row + static_cast<size_t>(qh) * hd;
                std::fill(oh, oh + hd, 0.0f);
                for (uint32_t t = 0; t < attend_len; ++t) {
                    float p = scores[t] * inv_se;
                    const float* vt = v_base + static_cast<size_t>(t) * hd;
                    for (uint32_t d = 0; d < hd; ++d) oh[d] += p * vt[d];
                }
                for (uint32_t d = 0; d < hd; ++d) {
                    oh[d] *= sigmoid_f32(g_src[d]);
                }
            }
        }
        return out_all;
    }

    Tensor forward_layers(Tensor x, uint32_t S, uint32_t start_pos, Qwen35HybridState& st) {
        if (S == 0 || S > 16) throw std::runtime_error("Qwen35HybridEngine: S must be in [1, 16]");
        if (start_pos + S > max_seq) throw std::runtime_error("Qwen35HybridEngine: seq exceeds max_seq");

        const uint32_t D = cfg.hidden_size;
        const uint32_t FFN = cfg.intermediate_size;
        const uint32_t conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
                                + cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        const uint32_t val_dim  = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        const uint32_t full_q_dim  = cfg.num_attention_heads * cfg.head_dim;
        const uint32_t full_kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        auto ccfg = gs_compute_cfg(fidelity);
        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

        for (uint32_t l = 0; l < layers.size(); ++l) {
            const auto& lw = layers[l];
            auto td0 = Clock::now();
            Tensor h1 = ttnn::rms_norm(x, cfg.rms_norm_eps, lw.in_ln, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            Tensor mix_out_dev;

            if (lw.is_linear) {
                auto [t_qkv, t_z] = run_pair_linear(h1, *lw.w_in_qkv, conv_dim, *lw.w_in_z, val_dim, D);
                Tensor t_ab = ttnn::matmul(h1, *lw.w_in_ab, false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
                h1.deallocate(true);
                t_device_proj_ms += ms_since(td0);

                auto th0 = Clock::now();
                auto qkv_f = read_dev_rows_f32(t_qkv, S, conv_dim); t_qkv.deallocate(true);
                auto z_f   = read_dev_rows_f32(t_z,   S, val_dim);  t_z.deallocate(true);
                auto ab_f  = read_dev_rows_f32(t_ab,  S, 64);       t_ab.deallocate(true);

                auto core_out = run_gated_deltanet_step(l, lw, qkv_f, z_f, ab_f, S, st);
                Tensor core_dev = to_dev_tile(dev, core_out, ttnn::SimpleShape({1, 1, 32, val_dim}), DataType::BFLOAT16);
                t_deltanet_host_ms += ms_since(th0);

                auto td1 = Clock::now();
                mix_out_dev = run_linear(core_dev, *lw.w_out_lin, val_dim, D, weight_dt);
                core_dev.deallocate(true);
                t_device_proj_ms += ms_since(td1);
            } else {
                auto [t_qg, t_kv] = run_pair_linear(h1, *lw.w_q_gate, full_q_dim * 2, *lw.w_kv, full_kv_dim * 2, D);
                h1.deallocate(true);
                t_device_proj_ms += ms_since(td0);

                auto th0 = Clock::now();
                auto qg_f = read_dev_rows_f32(t_qg, S, full_q_dim * 2);  t_qg.deallocate(true);
                auto kv_f = read_dev_rows_f32(t_kv, S, full_kv_dim * 2); t_kv.deallocate(true);

                auto attn_out = run_full_gated_gqa_step(l, lw, qg_f, kv_f, S, start_pos, st);
                Tensor attn_dev = to_dev_tile(dev, attn_out, ttnn::SimpleShape({1, 1, 32, full_q_dim}), DataType::BFLOAT16);
                t_full_attn_host_ms += ms_since(th0);

                auto td1 = Clock::now();
                mix_out_dev = run_linear(attn_dev, *lw.w_o_full, full_q_dim, D, weight_dt);
                attn_dev.deallocate(true);
                t_device_proj_ms += ms_since(td1);
            }

            auto td2 = Clock::now();
            Tensor x_mid = ttnn::add(x, mix_out_dev, DataType::BFLOAT16, dram_cfg);
            x.deallocate(true);
            mix_out_dev.deallocate(true);

            // Post-Attention RMSNorm + 8-Bank Sharded Gate/Up + Custom RISC-V Fused L1 SwiGLU + Down + Residual
            Tensor h2 = ttnn::rms_norm(x_mid, cfg.rms_norm_eps, lw.post_ln, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            auto [gate, up] = run_pair_linear(h2, lw.w_gate, FFN, lw.w_up, FFN, D);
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
                ffn_out = run_linear(*s_ffn_mid, lw.w_down, FFN, D, weight_dt);
                Synchronize(dev);
                gate.deallocate(true);
                up.deallocate(true);
            } else {
                Tensor ga = ttnn::silu(gate, dram_cfg); gate.deallocate(true);
                Tensor fm = ttnn::multiply(ga, up, DataType::BFLOAT16, dram_cfg);
                ga.deallocate(true); up.deallocate(true);
                ffn_out = run_linear(fm, lw.w_down, FFN, D, weight_dt);
                fm.deallocate(true);
            }

            x = ttnn::add(x_mid, ffn_out, DataType::BFLOAT16, dram_cfg);
            x_mid.deallocate(true);
            ffn_out.deallocate(true);
            t_device_proj_ms += ms_since(td2);
        }
        st.seq_len = std::max(st.seq_len, start_pos + S);
        return x;
    }

    // 8-chunk LM Head (248,320 vocab) + 108/88-core Bare-Metal RISC-V Direct-TILE ArgMax!
    std::vector<int32_t> lm_head_argmax_fast(const Tensor& x_last, uint32_t S) {
        auto tl0 = Clock::now();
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
        t_lm_head_ms += ms_since(tl0);
        return best_id;
    }

    std::vector<int32_t> forward_tokens_chunk(const std::vector<int32_t>& toks, uint32_t start_pos, Qwen35HybridState& st) {
        uint32_t S = static_cast<uint32_t>(toks.size());
        Tensor x = embed_to_dev_tile(toks);
        Tensor out = forward_layers(std::move(x), S, start_pos, st);
        auto ids = lm_head_argmax_fast(out, S);
        out.deallocate(true);
        return ids;
    }

    int32_t prefill_prompt(const std::vector<int32_t>& prompt_ids, Qwen35HybridState& st) {
        if (prompt_ids.empty()) throw std::runtime_error("Qwen35HybridEngine: prompt_ids empty");
        st.reset();
        int32_t last_pred = 0;
        for (size_t pos = 0; pos < prompt_ids.size(); pos += 16) {
            size_t len = std::min<size_t>(16, prompt_ids.size() - pos);
            std::vector<int32_t> chunk(prompt_ids.begin() + pos, prompt_ids.begin() + pos + len);
            auto preds = forward_tokens_chunk(chunk, static_cast<uint32_t>(pos), st);
            last_pred = preds.back();
        }
        return last_pred;
    }
};

} // namespace gllm
