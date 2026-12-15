// ============================================================================
// Milestone 3B: Qwen3.5-4B Hybrid Gated DeltaNet + Partial-RoPE Gated GQA
// Live-Silicon Benchmark & BF16-vs-FP32 Recurrent State Quantization Audit
//   - 24 Gated DeltaNet (linear_attention) + 8 Full Gated GQA Attention layers
//   - 100% 8-Bank WIDTH_SHARDED DRAM (BFP8 & BFP4) on e150 + Fused L1 SwiGLU
//   - 248,320-vocab tied LM head via 8-chunk 108-core RISC-V tile_row_argmax
//   - Empirical BF16 vs FP32 DeltaNet recurrent state drift audit (hidden PCC!)
// ============================================================================
#include "qwen35_engine.hpp"

using namespace gllm;
using namespace tt::tt_metal;

static std::string dt_str(DataType dt) {
    if (dt == DataType::BFLOAT4_B) return "BFP4";
    if (dt == DataType::BFLOAT8_B) return "BFP8";
    return "BF16";
}

static bool is_qwen35_eos(int32_t tok, int32_t cfg_eos) {
    return tok == cfg_eos || tok == 248044 || tok == 248046;
}

static void run_qwen35_mode(
    IDevice* e150,
    const GllmArchive& arch35,
    const GllmVocab& vocab,
    const std::vector<int32_t>& prompt_ids,
    DataType w_dt,
    bool dram_sharded,
    bool run_bf16_audit,
    std::ofstream& csv,
    std::ofstream& csv_audit,
    std::ofstream& txt_out) {

    std::string mode_lbl = dt_str(w_dt) + (dram_sharded ? "_8BankSharded" : "_Interleaved");
    std::cout << "\n[Qwen3.5-4B Hybrid] (" << mode_lbl << ") on e150...\n";

    Qwen35HybridEngine eng;
    eng.load(e150, arch35, w_dt, dram_sharded, true, MathFidelity::HiFi2, 256);

    Qwen35HybridState st;
    st.init(arch35.cfg, 256);

    // Warmup 1 step so every sharded matmul, Fused L1 SwiGLU, and 248K ArgMax kernel is cached
    (void)eng.forward_tokens_chunk({prompt_ids[0]}, 0, st);
    st.reset();
    eng.reset_timers();

    auto t_pre = Clock::now();
    int32_t next_tok = eng.prefill_prompt(prompt_ids, st);
    double pre_ms = ms_since(t_pre);

    eng.reset_timers();
    std::vector<int32_t> gen = {next_tok};
    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t max_new = 48;

    auto t_dec = Clock::now();
    for (uint32_t step = 1; step < max_new; ++step) {
        if (is_qwen35_eos(next_tok, arch35.cfg.eos_token_id)) break;
        auto out = eng.forward_tokens_chunk({next_tok}, pos, st);
        next_tok = out[0];
        gen.push_back(next_tok);
        ++pos;
    }
    double dec_ms = ms_since(t_dec);
    uint32_t n_dec = (gen.size() > 1) ? static_cast<uint32_t>(gen.size() - 1) : 1;
    double dec_tps = (n_dec * 1000.0) / std::max(dec_ms, 0.001);
    double pre_tps = (prompt_ids.size() * 1000.0) / std::max(pre_ms, 0.001);
    auto tel = read_card_telemetry(0);
    std::string text = vocab.decode_ids(gen);

    double proj_per_tok = eng.t_device_proj_ms / n_dec;
    double dn_per_tok   = eng.t_deltanet_host_ms / n_dec;
    double fa_per_tok   = eng.t_full_attn_host_ms / n_dec;
    double lm_per_tok   = eng.t_lm_head_ms / n_dec;

    std::cout << "  Prefill(" << prompt_ids.size() << " tok)=" << std::fixed << std::setprecision(1) << pre_ms
              << " ms (" << pre_tps << " tok/s) | Decode(" << n_dec << " tok)=" << dec_ms << " ms -> "
              << std::setprecision(2) << dec_tps << " tok/s (" << (dec_ms / n_dec) << " ms/tok) | "
              << std::setprecision(1) << tel.power_w << " W\n";
    std::cout << "  Breakdown/tok: Grayskull Proj+SwiGLU=" << std::setprecision(2) << proj_per_tok
              << " ms | DeltaNet(24L)=" << dn_per_tok << " ms | FullGQA(8L)=" << fa_per_tok
              << " ms | LMHead(248K)=" << lm_per_tok << " ms\n";
    std::cout << "  >>> QWEN3.5-4B OUTPUT: " << text << "\n";

    csv << "e150,Qwen3.5-4B," << mode_lbl << "," << prompt_ids.size() << "," << n_dec << ","
        << std::fixed << std::setprecision(2) << pre_ms << "," << pre_tps << ","
        << dec_ms << "," << dec_tps << "," << (dec_ms / n_dec) << ","
        << proj_per_tok << "," << dn_per_tok << "," << fa_per_tok << "," << lm_per_tok << ","
        << std::setprecision(1) << tel.power_w << "\n";

    txt_out << "=== Qwen3.5-4B (" << mode_lbl << ") on e150 [" << dec_tps << " tok/s, " << tel.power_w << " W] ===\n"
            << text << "\n\n";

    // Empirical Grayskull BF16 vs FP32 Gated DeltaNet Recurrent State Audit!
    if (run_bf16_audit) {
        std::cout << "\n[Qwen3.5-4B Audit] FP32 vs Simulated Grayskull BF16 Gated DeltaNet Recurrent State Drift...\n";
        Qwen35HybridState st_fp32, st_bf16;
        st_fp32.init(arch35.cfg, 256);
        st_bf16.init(arch35.cfg, 256);

        // Prefill prompt with FP32 state vs BF16-quantized recurrent state and compare final hidden state + 32 generated tokens
        eng.simulate_bf16_ssm = false;
        std::vector<float> h_fp32_last;
        int32_t tok_fp32 = 0;
        for (size_t p = 0; p < prompt_ids.size(); p += 16) {
            size_t len = std::min<size_t>(16, prompt_ids.size() - p);
            std::vector<int32_t> ch(prompt_ids.begin() + p, prompt_ids.begin() + p + len);
            Tensor x = eng.embed_to_dev_tile(ch);
            Tensor o = eng.forward_layers(std::move(x), static_cast<uint32_t>(len), static_cast<uint32_t>(p), st_fp32);
            if (p + len == prompt_ids.size()) {
                auto rows = read_dev_rows_f32(o, static_cast<uint32_t>(len), arch35.cfg.hidden_size);
                h_fp32_last.assign(rows.begin() + (len - 1) * arch35.cfg.hidden_size, rows.end());
                tok_fp32 = eng.lm_head_argmax_fast(o, static_cast<uint32_t>(len)).back();
            }
            o.deallocate(true);
        }

        eng.simulate_bf16_ssm = true;
        std::vector<float> h_bf16_last;
        int32_t tok_bf16 = 0;
        for (size_t p = 0; p < prompt_ids.size(); p += 16) {
            size_t len = std::min<size_t>(16, prompt_ids.size() - p);
            std::vector<int32_t> ch(prompt_ids.begin() + p, prompt_ids.begin() + p + len);
            Tensor x = eng.embed_to_dev_tile(ch);
            Tensor o = eng.forward_layers(std::move(x), static_cast<uint32_t>(len), static_cast<uint32_t>(p), st_bf16);
            if (p + len == prompt_ids.size()) {
                auto rows = read_dev_rows_f32(o, static_cast<uint32_t>(len), arch35.cfg.hidden_size);
                h_bf16_last.assign(rows.begin() + (len - 1) * arch35.cfg.hidden_size, rows.end());
                tok_bf16 = eng.lm_head_argmax_fast(o, static_cast<uint32_t>(len)).back();
            }
            o.deallocate(true);
        }

        double prefill_pcc = compute_pcc(h_fp32_last, h_bf16_last);
        std::vector<int32_t> seq_fp32 = {tok_fp32}, seq_bf16 = {tok_bf16};
        uint32_t p32 = static_cast<uint32_t>(prompt_ids.size()), p16 = p32;
        uint32_t matched_prefix = (tok_fp32 == tok_bf16) ? 1 : 0;
        bool still_matching = (tok_fp32 == tok_bf16);

        eng.simulate_bf16_ssm = false;
        for (int s = 1; s < 32; ++s) {
            if (is_qwen35_eos(tok_fp32, arch35.cfg.eos_token_id)) break;
            tok_fp32 = eng.forward_tokens_chunk({tok_fp32}, p32++, st_fp32)[0];
            seq_fp32.push_back(tok_fp32);
        }
        eng.simulate_bf16_ssm = true;
        for (int s = 1; s < 32; ++s) {
            if (is_qwen35_eos(tok_bf16, arch35.cfg.eos_token_id)) break;
            tok_bf16 = eng.forward_tokens_chunk({tok_bf16}, p16++, st_bf16)[0];
            seq_bf16.push_back(tok_bf16);
        }
        eng.simulate_bf16_ssm = false;

        size_t cmp_n = std::min(seq_fp32.size(), seq_bf16.size());
        uint32_t exact_agree = 0;
        for (size_t i = 0; i < cmp_n; ++i) {
            if (seq_fp32[i] == seq_bf16[i]) {
                ++exact_agree;
                if (i > 0 && still_matching) ++matched_prefix;
            } else {
                still_matching = false;
            }
        }
        std::cout << "  Prefill Last-Token Hidden PCC (BF16 vs FP32 DeltaNet State) = "
                  << std::fixed << std::setprecision(6) << prefill_pcc
                  << " | Top1 Match=" << (seq_fp32[0] == seq_bf16[0] ? "YES" : "NO")
                  << " | Exact Prefix=" << matched_prefix << "/" << cmp_n
                  << " | Token Agreement=" << exact_agree << "/" << cmp_n << "\n";
        std::cout << "  >>> BF16-STATE OUTPUT: " << vocab.decode_ids(seq_bf16) << "\n";

        csv_audit << mode_lbl << "," << prompt_ids.size() << "," << std::fixed << std::setprecision(6)
                  << prefill_pcc << "," << (seq_fp32[0] == seq_bf16[0] ? 1 : 0) << ","
                  << matched_prefix << "," << exact_agree << "," << cmp_n << "\n";
        txt_out << "=== Qwen3.5-4B Simulated BF16 DeltaNet State (PCC=" << prefill_pcc
                << ", prefix=" << matched_prefix << "/" << cmp_n << ") ===\n"
                << vocab.decode_ids(seq_bf16) << "\n\n";
    }
}

int main(int argc, char** argv) {
    UmdProcessLock lock;
    std::string out_dir = "data";
    std::string prompt_file = "data/prompt_ids_qwen35.txt";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--out" && i + 1 < argc) out_dir = argv[++i];
        if (std::string(argv[i]) == "--prompt-ids" && i + 1 < argc) prompt_file = argv[++i];
    }
    std::filesystem::create_directories(out_dir);

    std::vector<int32_t> prompt_ids;
    {
        std::ifstream pf(prompt_file);
        int32_t id;
        while (pf >> id) prompt_ids.push_back(id);
    }

    std::cout << "===========================================================================\n";
    std::cout << " MILESTONE 3B: Qwen3.5-4B Hybrid Gated DeltaNet + Gated GQA on Grayskull\n";
    std::cout << "   (24L Gated DeltaNet + 8L Partial-RoPE GQA + 8-Bank Sharded + 248K ArgMax)\n";
    std::cout << "===========================================================================\n";

    GllmArchive arch35("weights/qwen3.5-4b/qwen3.5-4b.gllm");
    GllmVocab vocab("weights/qwen3.5-4b/vocab.bin");

    auto devs = tt::tt_metal::detail::CreateDevices({0});
    IDevice* e150 = devs.at(0);
    e150->enable_program_cache();

    std::ofstream csv(out_dir + "/m3_qwen35_hybrid_bench.csv");
    csv << "card,model,mode,prompt_tokens,decode_tokens,prefill_ms,prefill_tps,decode_ms,decode_tps,ms_per_tok,proj_ms_per_tok,deltanet_ms_per_tok,full_attn_ms_per_tok,lm_head_ms_per_tok,power_w\n";
    std::ofstream csv_audit(out_dir + "/m3_qwen35_bf16_vs_fp32_audit.csv");
    csv_audit << "mode,prompt_tokens,prefill_hidden_pcc,top1_match,matched_prefix,exact_agree,total_tokens\n";
    std::ofstream txt_out(out_dir + "/m3_qwen35_samples.txt");

    // 1. Qwen3.5-4B BFP8 8-Bank DRAM-Sharded (+ FP32 vs BF16 DeltaNet state drift audit!)
    run_qwen35_mode(e150, arch35, vocab, prompt_ids, DataType::BFLOAT8_B, true, true, csv, csv_audit, txt_out);
    // 2. Qwen3.5-4B BFP4 8-Bank DRAM-Sharded (native 4.5-bit weights!)
    run_qwen35_mode(e150, arch35, vocab, prompt_ids, DataType::BFLOAT4_B, true, false, csv, csv_audit, txt_out);

    csv.close();
    csv_audit.close();
    txt_out.close();

    tt::tt_metal::detail::CloseDevices(devs);
    std::cout << "\n=== MILESTONE 3B (QWEN3.5-4B) COMPLETE ===\n";
    return 0;
}
