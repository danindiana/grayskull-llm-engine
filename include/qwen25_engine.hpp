#pragma once
// ============================================================================
// grayskull-llm-engine — Real Qwen2.5-0.5B / Qwen2.5-3B Inference Engine
// Supports:
//   - BF16 / BFP8_B / native hardware BFP4_B weights on Grayskull silicon
//   - Fused QKV projection + QKV bias + SwiGLU + RMSNorm + Chunked Device LM Head
//   - Exact Qwen2.5 RoPE (theta=1e6, rotate_half) + GQA KV-Cache (14:2 & 16:2)
//   - Single-card, Dual-card e75->e150 Pipeline Parallelism ([l0, l1)),
//     and Dual-card Speculative Decoding (batched K+1 token verification)
//   - Metal Trace Capture / Replay (BeginTraceCapture -> ReplayTrace)
// ============================================================================
#include "gllm_common.hpp"

namespace gllm {

struct Qwen25LayerWeights {
    Tensor in_ln;              // ROW_MAJOR {1, 1, D/32, 32}
    Tensor w_qkv;              // TILE {1, 1, D, q_dim + 2*kv_dim}
    std::vector<float> b_qkv;  // FP32 host bias [q_dim + 2*kv_dim] (zero extra kernel launch!)
    Tensor w_o;                // TILE {1, 1, D, D}
    Tensor post_ln;            // ROW_MAJOR {1, 1, D/32, 32}
    Tensor w_gate;             // TILE {1, 1, D, FFN}
    Tensor w_up;               // TILE {1, 1, D, FFN}
    Tensor w_down;             // TILE {1, 1, FFN, D}
};

struct Qwen25KVCache {
    uint32_t num_layers = 0;
    uint32_t max_seq = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t cur_len = 0;
    // [layer][pos * kv_dim + h * head_dim + d]
    std::vector<std::vector<float>> k;
    std::vector<std::vector<float>> v;

    void init(uint32_t n_layers, uint32_t max_s, uint32_t n_kv, uint32_t hd) {
        num_layers = n_layers;
        max_seq = max_s;
        n_kv_heads = n_kv;
        head_dim = hd;
        cur_len = 0;
        size_t sz = static_cast<size_t>(max_s) * n_kv * hd;
        k.assign(n_layers, std::vector<float>(sz, 0.0f));
        v.assign(n_layers, std::vector<float>(sz, 0.0f));
    }

    void reset() { cur_len = 0; }
    void truncate(uint32_t new_len) { if (new_len < cur_len) cur_len = new_len; }
};

struct RoPETable {
    uint32_t max_seq = 0;
    uint32_t half_dim = 0;
    std::vector<float> cos_tab; // [max_seq * half_dim]
    std::vector<float> sin_tab; // [max_seq * half_dim]

    void init(uint32_t max_s, uint32_t head_dim, float theta) {
        max_seq = max_s;
        half_dim = head_dim / 2;
        cos_tab.resize(static_cast<size_t>(max_s) * half_dim);
        sin_tab.resize(static_cast<size_t>(max_s) * half_dim);
        std::vector<double> inv_freq(half_dim);
        for (uint32_t i = 0; i < half_dim; ++i) {
            inv_freq[i] = 1.0 / std::pow(static_cast<double>(theta), (2.0 * i) / static_cast<double>(head_dim));
        }
        for (uint32_t p = 0; p < max_s; ++p) {
            for (uint32_t i = 0; i < half_dim; ++i) {
                double ang = static_cast<double>(p) * inv_freq[i];
                cos_tab[static_cast<size_t>(p) * half_dim + i] = static_cast<float>(std::cos(ang));
                sin_tab[static_cast<size_t>(p) * half_dim + i] = static_cast<float>(std::sin(ang));
            }
        }
    }

    void apply_inplace(float* vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos) const {
        const float* cp = cos_tab.data() + static_cast<size_t>(pos) * half_dim;
        const float* sp = sin_tab.data() + static_cast<size_t>(pos) * half_dim;
        for (uint32_t h = 0; h < n_heads; ++h) {
            float* vh = vec + static_cast<size_t>(h) * head_dim;
            for (uint32_t i = 0; i < half_dim; ++i) {
                float x1 = vh[i];
                float x2 = vh[i + half_dim];
                vh[i]            = x1 * cp[i] - x2 * sp[i];
                vh[i + half_dim] = x2 * cp[i] + x1 * sp[i];
            }
        }
    }
};

class Qwen25Engine {
public:
    IDevice* dev = nullptr;
    Qwen25Config cfg;
    uint32_t layer_start = 0;
    uint32_t layer_end = 0;
    bool has_lm_head = false;
    DataType weight_dt = DataType::BFLOAT8_B;
    MathFidelity fidelity = MathFidelity::HiFi2;

    std::vector<Qwen25LayerWeights> layers;
    std::optional<Tensor> final_norm;
    std::vector<Tensor> lm_head_chunks; // 4 chunks of [D, vocab/4] on device (BFP8_B)
    uint32_t lm_chunk_vocab = 0;

    // Host embedding table copy (BF16) for O(1) token lookup
    std::vector<uint16_t> embed_bf16;
    RoPETable rope;

    void load(
        IDevice* device,
        const GllmArchive& arch,
        uint32_t l_start,
        uint32_t l_end,
        bool load_lm_head,
        DataType w_dt = DataType::BFLOAT8_B,
        MathFidelity fid = MathFidelity::HiFi2,
        uint32_t max_seq = 512) {

        dev = device;
        cfg = arch.cfg;
        layer_start = l_start;
        layer_end = l_end;
        has_lm_head = load_lm_head;
        weight_dt = w_dt;
        fidelity = fid;
        rope.init(max_seq, cfg.head_dim, cfg.rope_theta);

        uint32_t D = cfg.hidden_size;
        uint32_t FFN = cfg.intermediate_size;
        uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
        uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        uint32_t qkv_dim = q_dim + 2 * kv_dim;

        // Keep host BF16 embedding table if we own layer 0 (or lm_head)
        if (l_start == 0 || load_lm_head) {
            const uint16_t* emb_ptr = arch.bf16_ptr("model.embed_tokens.weight");
            embed_bf16.assign(emb_ptr, emb_ptr + static_cast<size_t>(cfg.vocab_size) * D);
        }

        layers.clear();
        layers.reserve(l_end - l_start);
        for (uint32_t l = l_start; l < l_end; ++l) {
            std::string pfx = "model.layers." + std::to_string(l) + ".";
            Qwen25LayerWeights lw;

            lw.in_ln = to_dev_rm_norm(dev, arch.bf16_ptr(pfx + "input_layernorm.weight"), D);
            lw.post_ln = to_dev_rm_norm(dev, arch.bf16_ptr(pfx + "post_attention_layernorm.weight"), D);

            // Fuse W_q [q_dim, D], W_k [kv_dim, D], W_v [kv_dim, D] -> W_qkv^T [D, qkv_dim]
            const uint16_t* wq = arch.bf16_ptr(pfx + "self_attn.q_proj.weight");
            const uint16_t* wk = arch.bf16_ptr(pfx + "self_attn.k_proj.weight");
            const uint16_t* wv = arch.bf16_ptr(pfx + "self_attn.v_proj.weight");
            std::vector<float> qkv_t(static_cast<size_t>(D) * qkv_dim);
            for (uint32_t d = 0; d < D; ++d) {
                float* row = qkv_t.data() + static_cast<size_t>(d) * qkv_dim;
                for (uint32_t c = 0; c < q_dim; ++c)
                    row[c] = bf16_to_f32(wq[static_cast<size_t>(c) * D + d]);
                for (uint32_t c = 0; c < kv_dim; ++c)
                    row[q_dim + c] = bf16_to_f32(wk[static_cast<size_t>(c) * D + d]);
                for (uint32_t c = 0; c < kv_dim; ++c)
                    row[q_dim + kv_dim + c] = bf16_to_f32(wv[static_cast<size_t>(c) * D + d]);
            }
            lw.w_qkv = to_dev_tile(dev, qkv_t, ttnn::SimpleShape({1, 1, D, qkv_dim}), weight_dt);

            // Fuse b_q, b_k, b_v -> FP32 host bias [qkv_dim]
            const uint16_t* bq = arch.bf16_ptr(pfx + "self_attn.q_proj.bias");
            const uint16_t* bk = arch.bf16_ptr(pfx + "self_attn.k_proj.bias");
            const uint16_t* bv = arch.bf16_ptr(pfx + "self_attn.v_proj.bias");
            lw.b_qkv.resize(qkv_dim);
            for (uint32_t c = 0; c < q_dim; ++c) lw.b_qkv[c] = bf16_to_f32(bq[c]);
            for (uint32_t c = 0; c < kv_dim; ++c) lw.b_qkv[q_dim + c] = bf16_to_f32(bk[c]);
            for (uint32_t c = 0; c < kv_dim; ++c) lw.b_qkv[q_dim + kv_dim + c] = bf16_to_f32(bv[c]);

            lw.w_o = to_dev_tile(
                dev, transpose_bf16_to_f32(arch.bf16_ptr(pfx + "self_attn.o_proj.weight"), D, D),
                ttnn::SimpleShape({1, 1, D, D}), weight_dt);
            lw.w_gate = to_dev_tile(
                dev, transpose_bf16_to_f32(arch.bf16_ptr(pfx + "mlp.gate_proj.weight"), FFN, D),
                ttnn::SimpleShape({1, 1, D, FFN}), weight_dt);
            lw.w_up = to_dev_tile(
                dev, transpose_bf16_to_f32(arch.bf16_ptr(pfx + "mlp.up_proj.weight"), FFN, D),
                ttnn::SimpleShape({1, 1, D, FFN}), weight_dt);
            lw.w_down = to_dev_tile(
                dev, transpose_bf16_to_f32(arch.bf16_ptr(pfx + "mlp.down_proj.weight"), D, FFN),
                ttnn::SimpleShape({1, 1, FFN, D}), weight_dt);

            layers.push_back(std::move(lw));
        }

        if (load_lm_head) {
            final_norm = to_dev_rm_norm(dev, arch.bf16_ptr("model.norm.weight"), D);
            // Upload LM head (tied embed_tokens) in 4 BFP8_B chunks of [D, vocab/4]
            // 151936 / 4 = 37984 = 1187 * 32 (exact Grayskull tile multiple!)
            uint32_t n_chunks = 4;
            lm_chunk_vocab = cfg.vocab_size / n_chunks;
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
        Synchronize(dev);
    }

    // Lookup token embeddings -> BF16 [M_pad, D]
    std::vector<bfloat16> embed_tokens_padded(const std::vector<int32_t>& token_ids, uint32_t& m_pad_out) const {
        uint32_t S = static_cast<uint32_t>(token_ids.size());
        m_pad_out = ((S + 31) / 32) * 32;
        uint32_t D = cfg.hidden_size;
        std::vector<bfloat16> out(static_cast<size_t>(m_pad_out) * D, bfloat16(0.0f));
        for (uint32_t s = 0; s < S; ++s) {
            int32_t id = std::clamp(token_ids[s], 0, static_cast<int32_t>(cfg.vocab_size - 1));
            const uint16_t* src = embed_bf16.data() + static_cast<size_t>(id) * D;
            bfloat16* dst = out.data() + static_cast<size_t>(s) * D;
            for (uint32_t d = 0; d < D; ++d) dst[d] = bfloat16(bf16_to_f32(src[d]));
        }
        return out;
    }

    // Exact Qwen2.5 RoPE + GQA Attention + KV-Cache update for `S` contiguous tokens at `[start_pos, start_pos + S)`
    void run_gqa_attention(
        uint32_t local_layer_idx,
        const std::vector<float>& qkv_f32, // [S, qkv_dim]
        uint32_t S,
        uint32_t start_pos,
        Qwen25KVCache& kv,
        std::vector<bfloat16>& attn_out_padded, // [M_pad, D]
        uint32_t m_pad) const {

        uint32_t D = cfg.hidden_size;
        uint32_t n_q = cfg.num_attention_heads;
        uint32_t n_kv = cfg.num_key_value_heads;
        uint32_t hd = cfg.head_dim;
        uint32_t gqa = n_q / n_kv;
        uint32_t q_dim = n_q * hd;
        uint32_t kv_dim = n_kv * hd;
        uint32_t qkv_dim = q_dim + 2 * kv_dim;
        float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(hd));

        std::vector<float> q_buf(q_dim);
        std::vector<float> k_buf(kv_dim);
        std::vector<float> scores;
        attn_out_padded.assign(static_cast<size_t>(m_pad) * D, bfloat16(0.0f));

        float* k_cache = kv.k[local_layer_idx].data();
        float* v_cache = kv.v[local_layer_idx].data();

        for (uint32_t s = 0; s < S; ++s) {
            uint32_t pos = start_pos + s;
            const float* row = qkv_f32.data() + static_cast<size_t>(s) * qkv_dim;
            std::memcpy(q_buf.data(), row, q_dim * sizeof(float));
            std::memcpy(k_buf.data(), row + q_dim, kv_dim * sizeof(float));
            const float* v_cur = row + q_dim + kv_dim;

            rope.apply_inplace(q_buf.data(), n_q, hd, pos);
            rope.apply_inplace(k_buf.data(), n_kv, hd, pos);

            // Store K, V at `pos`
            std::memcpy(k_cache + static_cast<size_t>(pos) * kv_dim, k_buf.data(), kv_dim * sizeof(float));
            std::memcpy(v_cache + static_cast<size_t>(pos) * kv_dim, v_cur, kv_dim * sizeof(float));

            uint32_t ctx_len = pos + 1;
            scores.resize(ctx_len);
            bfloat16* out_row = attn_out_padded.data() + static_cast<size_t>(s) * D;

            for (uint32_t h = 0; h < n_q; ++h) {
                uint32_t kvh = h / gqa;
                const float* qh = q_buf.data() + static_cast<size_t>(h) * hd;
                float max_s = -1e30f;
                for (uint32_t t = 0; t < ctx_len; ++t) {
                    const float* kh = k_cache + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
                    float sc = dot * inv_sqrt_hd;
                    scores[t] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_exp = 0.0f;
                for (uint32_t t = 0; t < ctx_len; ++t) {
                    scores[t] = std::exp(scores[t] - max_s);
                    sum_exp += scores[t];
                }
                float inv_sum = 1.0f / sum_exp;
                for (uint32_t t = 0; t < ctx_len; ++t) scores[t] *= inv_sum;

                float acc[128] = {0.0f}; // head_dim <= 128 for Qwen2.5-0.5B (64) & 3B (128)
                for (uint32_t t = 0; t < ctx_len; ++t) {
                    float w = scores[t];
                    const float* vh = v_cache + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * hd;
                    for (uint32_t d = 0; d < hd; ++d) acc[d] += w * vh[d];
                }
                for (uint32_t d = 0; d < hd; ++d) {
                    out_row[static_cast<size_t>(h) * hd + d] = bfloat16(acc[d]);
                }
            }
        }
    }

    // Forward pass through owned layers `[layer_start, layer_end)` on Grayskull silicon!
    // Accepts device hidden state `x` of shape `{1, 1, M_pad, D}` (BF16 TILE).
    // Returns output device hidden state `{1, 1, M_pad, D}` (BF16 TILE, or `out_dt` if specified for boundary pack).
    Tensor forward_layers_device(
        Tensor x,
        uint32_t S,
        uint32_t start_pos,
        Qwen25KVCache& kv,
        DataType final_out_dt = DataType::BFLOAT16) const {

        uint32_t D = cfg.hidden_size;
        uint32_t qkv_dim = cfg.num_attention_heads * cfg.head_dim + 2 * cfg.num_key_value_heads * cfg.head_dim;
        uint32_t m_pad = ((S + 31) / 32) * 32;
        auto ccfg = gs_compute_cfg(fidelity);
        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

        std::vector<bfloat16> attn_bf16;
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& lw = layers[i];
            // 1. Pre-Attention RMSNorm (Grayskull)
            Tensor h = ttnn::rms_norm(x, cfg.rms_norm_eps, lw.in_ln, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            // 2. Fused QKV Linear (Grayskull) + FP32 QKV bias
            Tensor qkv = ttnn::matmul(h, lw.w_qkv, false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            h.deallocate(true);

            // 3. Exact Qwen2.5 RoPE + GQA Attention + KV-Cache
            auto qkv_f32 = read_dev_rows_f32(qkv, S, qkv_dim);
            qkv.deallocate(true);
            for (uint32_t s = 0; s < S; ++s) {
                float* row = qkv_f32.data() + static_cast<size_t>(s) * qkv_dim;
                for (uint32_t c = 0; c < qkv_dim; ++c) row[c] += lw.b_qkv[c];
            }
            run_gqa_attention(static_cast<uint32_t>(i), qkv_f32, S, start_pos, kv, attn_bf16, m_pad);
            Tensor attn_dev = to_dev_tile(dev, attn_bf16, ttnn::SimpleShape({1, 1, m_pad, D}), DataType::BFLOAT16, dram_cfg);

            // 4. O_proj + Residual (Grayskull)
            Tensor o_out = ttnn::matmul(attn_dev, lw.w_o, false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            attn_dev.deallocate(true);
            Tensor x_mid = ttnn::add(x, o_out, DataType::BFLOAT16, dram_cfg);
            x.deallocate(true);
            o_out.deallocate(true);

            // 5. Post-Attention RMSNorm + SwiGLU MLP (Grayskull)
            Tensor h2 = ttnn::rms_norm(x_mid, cfg.rms_norm_eps, lw.post_ln, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            Tensor gate = ttnn::matmul(h2, lw.w_gate, false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            Tensor up   = ttnn::matmul(h2, lw.w_up,   false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            h2.deallocate(true);
            Tensor gate_act = ttnn::silu(gate, dram_cfg);
            gate.deallocate(true);
            Tensor ffn_mid = ttnn::multiply(gate_act, up, DataType::BFLOAT16, dram_cfg);
            gate_act.deallocate(true);
            up.deallocate(true);
            Tensor ffn_out = ttnn::matmul(ffn_mid, lw.w_down, false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            ffn_mid.deallocate(true);

            DataType add_dt = (i + 1 == layers.size()) ? final_out_dt : DataType::BFLOAT16;
            x = ttnn::add(x_mid, ffn_out, add_dt, dram_cfg);
            x_mid.deallocate(true);
            ffn_out.deallocate(true);
        }
        kv.cur_len = std::max(kv.cur_len, start_pos + S);
        return x;
    }

    // Compute greedy argmax token IDs for all `S` rows using Grayskull final RMSNorm + 4-chunk LM head!
    std::vector<int32_t> lm_head_argmax(const Tensor& x_last, uint32_t S) const {
        if (!has_lm_head) throw std::runtime_error("Engine has no LM head loaded");
        auto ccfg = gs_compute_cfg(fidelity);
        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

        Tensor h = ttnn::rms_norm(x_last, cfg.rms_norm_eps, *final_norm, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
        std::vector<float> best_val(S, -1e30f);
        std::vector<int32_t> best_id(S, 0);

        for (uint32_t ch = 0; ch < lm_head_chunks.size(); ++ch) {
            Tensor logits = ttnn::matmul(h, lm_head_chunks[ch], false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            auto vals = read_dev_rows_f32(logits, S, lm_chunk_vocab);
            logits.deallocate(true);
            uint32_t base_id = ch * lm_chunk_vocab;
            for (uint32_t s = 0; s < S; ++s) {
                const float* row = vals.data() + static_cast<size_t>(s) * lm_chunk_vocab;
                for (uint32_t v = 0; v < lm_chunk_vocab; ++v) {
                    if (row[v] > best_val[s]) {
                        best_val[s] = row[v];
                        best_id[s] = static_cast<int32_t>(base_id + v);
                    }
                }
            }
        }
        h.deallocate(true);
        return best_id;
    }

    // Convenience: full single-card step for `token_ids` at `start_pos` -> returns argmax token for each input position
    std::vector<int32_t> forward_tokens(const std::vector<int32_t>& token_ids, uint32_t start_pos, Qwen25KVCache& kv) const {
        uint32_t S = static_cast<uint32_t>(token_ids.size());
        uint32_t m_pad = 0;
        auto emb = embed_tokens_padded(token_ids, m_pad);
        Tensor x = to_dev_tile(dev, emb, ttnn::SimpleShape({1, 1, m_pad, cfg.hidden_size}), DataType::BFLOAT16);
        Tensor out = forward_layers_device(std::move(x), S, start_pos, kv);
        auto ids = lm_head_argmax(out, S);
        out.deallocate(true);
        return ids;
    }
};

} // namespace gllm
