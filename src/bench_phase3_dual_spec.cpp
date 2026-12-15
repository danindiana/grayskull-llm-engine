// ============================================================================
// Phase 3: Dual-Card Heterogeneous LLM Inference on e75 + e150 (196 Cores, 16 GB)
//   3A. Real Qwen2.5-3B-Instruct Dual-Card Pipeline Parallelism:
//       e75 -> e150 (15+21L, BFP8 boundary) vs e150 -> e75 (21+15L) vs Solo e150 (36L)
//   3B. Real Lossless Dual-Card Speculative Decoding:
//       Qwen2.5-0.5B-Instruct (Draft on e75) -> Qwen2.5-3B-Instruct (Batched Verifier on e150)
//       Sweeping draft lookahead K = 3, 4, 5, 6 and verifying 100% exact token match!
// ============================================================================
#include "qwen25_engine.hpp"

using namespace gllm;
using namespace tt::tt_metal;

// ============================================================================
// Part 3A: Dual-Card Qwen2.5-3B Pipeline Parallelism (15L on e75 + 21L on e150)
// ============================================================================
static void run_part3a_dual_pipeline(
    IDevice* e150, IDevice* e75,
    const GllmArchive& arch3b, const GllmVocab& vocab,
    const std::vector<int32_t>& prompt_ids,
    std::ofstream& csv, std::ofstream& txt_out) {

    std::cout << "\n[Phase 3A] Real Qwen2.5-3B-Instruct Dual-Card Pipeline (e75->e150 vs e150->e75)...\n";

    struct PipeCase {
        std::string name;
        IDevice* s1_dev;
        IDevice* s2_dev;
        uint32_t s1_layers;
        uint32_t s2_layers;
    };
    std::vector<PipeCase> cases = {
        {"e75_to_e150_15p21L", e75,  e150, 15, 21},
        {"e150_to_e75_21p15L", e150, e75,  21, 15},
    };

    const uint32_t max_new = 32;
    for (const auto& pc : cases) {
        Qwen25Engine st1, st2;
        st1.load(pc.s1_dev, arch3b, 0, pc.s1_layers, false, DataType::BFLOAT8_B, MathFidelity::HiFi2, 256);
        st2.load(pc.s2_dev, arch3b, pc.s1_layers, 36, true, DataType::BFLOAT8_B, MathFidelity::HiFi2, 256);

        Qwen25KVCache kv1, kv2;
        kv1.init(pc.s1_layers, 256, arch3b.cfg.num_key_value_heads, arch3b.cfg.head_dim);
        kv2.init(pc.s2_layers, 256, arch3b.cfg.num_key_value_heads, arch3b.cfg.head_dim);

        auto run_pipe_step = [&](const std::vector<int32_t>& toks, uint32_t pos, double& handoff_ms_out) -> std::vector<int32_t> {
            uint32_t S = static_cast<uint32_t>(toks.size());
            uint32_t m_pad = 0;
            auto emb = st1.embed_tokens_padded(toks, m_pad);
            Tensor x1 = to_dev_tile(pc.s1_dev, emb, ttnn::SimpleShape({1, 1, m_pad, arch3b.cfg.hidden_size}), DataType::BFLOAT16);
            // Stage 1 outputs BFP8_B directly at boundary (fused into final residual add!)
            Tensor h1 = st1.forward_layers_device(std::move(x1), S, pos, kv1, DataType::BFLOAT8_B);
            Synchronize(pc.s1_dev);

            // Inter-card PCIe Handoff (D2H + H2D in BFP8_B!)
            auto th0 = Clock::now();
            Tensor h_cpu = h1.cpu(true);
            h1.deallocate(true);
            // Convert boundary back to BF16 on host for Stage 2 rms_norm input
            auto h_f32 = h_cpu.to_vector<float>();
            Tensor x2 = to_dev_tile(pc.s2_dev, h_f32, ttnn::SimpleShape({1, 1, m_pad, arch3b.cfg.hidden_size}), DataType::BFLOAT16);
            Synchronize(pc.s2_dev);
            handoff_ms_out = ms_since(th0);

            Tensor h2 = st2.forward_layers_device(std::move(x2), S, pos, kv2, DataType::BFLOAT16);
            auto ids = st2.lm_head_argmax(h2, S);
            h2.deallocate(true);
            return ids;
        };

        double pre_ho = 0.0;
        auto t_pre = Clock::now();
        auto pre_ids = run_pipe_step(prompt_ids, 0, pre_ho);
        double pre_ms = ms_since(t_pre);

        int32_t next_tok = pre_ids.back();
        std::vector<int32_t> gen = {next_tok};
        double dec_ho_sum = 0.0;
        uint32_t pos = static_cast<uint32_t>(prompt_ids.size());

        auto t_dec = Clock::now();
        for (uint32_t step = 1; step < max_new; ++step) {
            if (next_tok == arch3b.cfg.eos_token_id || next_tok == 151645) break;
            double ho = 0.0;
            auto ids = run_pipe_step({next_tok}, pos, ho);
            dec_ho_sum += ho;
            next_tok = ids[0];
            gen.push_back(next_tok);
            ++pos;
        }
        double dec_ms = ms_since(t_dec);
        uint32_t dec_n = (gen.size() > 1) ? static_cast<uint32_t>(gen.size() - 1) : 1;
        double avg_dec_ho = dec_ho_sum / dec_n;
        double dec_tps = (dec_n * 1000.0) / std::max(dec_ms, 0.001);
        double pre_tps = (prompt_ids.size() * 1000.0) / std::max(pre_ms, 0.001);

        auto t_e150 = read_card_telemetry(0);
        auto t_e75  = read_card_telemetry(1);
        double tot_w = t_e150.power_w + t_e75.power_w;

        std::string text = vocab.decode_ids(gen);
        std::cout << "  [" << pc.name << "] Prefill=" << std::fixed << std::setprecision(1) << pre_ms
                  << " ms (" << pre_tps << " tok/s, ho=" << std::setprecision(2) << pre_ho << " ms)"
                  << " | Decode=" << std::setprecision(2) << dec_tps << " tok/s (avg ho=" << avg_dec_ho << " ms)"
                  << " | Power=" << std::setprecision(1) << tot_w << " W\n";
        std::cout << "  >>> PIPE OUTPUT: " << text << "\n";

        csv << pc.name << "," << pc.s1_layers << "+" << pc.s2_layers << ",BFP8,"
            << prompt_ids.size() << "," << dec_n << ","
            << std::fixed << std::setprecision(2) << pre_ms << "," << pre_tps << "," << pre_ho << ","
            << dec_ms << "," << dec_tps << "," << avg_dec_ho << ","
            << std::setprecision(1) << tot_w << "\n";

        txt_out << "=== Pipeline " << pc.name << " ===\n"
                << "Prefill: " << pre_tps << " tok/s | Decode: " << dec_tps << " tok/s | Avg Handoff: " << avg_dec_ho << " ms\n"
                << "Output: " << text << "\n\n";
    }
}

// ============================================================================
// Part 3B: Dual-Card Lossless Speculative Decoding
//   Draft:    Qwen2.5-0.5B-Instruct (24L, BFP4_B) on e75 (88 cores)
//   Verifier: Qwen2.5-3B-Instruct   (36L, BFP8_B) on e150 (108 cores)
// ============================================================================
static void run_part3b_speculative_decoding(
    IDevice* e150, IDevice* e75,
    const GllmArchive& arch05, const GllmArchive& arch3b,
    const GllmVocab& vocab,
    const std::vector<int32_t>& prompt_ids,
    std::ofstream& csv, std::ofstream& txt_out) {

    std::cout << "\n[Phase 3B] Dual-Card Speculative Decoding: Qwen2.5-0.5B (e75) -> Qwen2.5-3B (e150)...\n";

    Qwen25Engine draft_eng, verify_eng;
    draft_eng.load(e75,  arch05, 0, arch05.cfg.num_hidden_layers, true, DataType::BFLOAT8_B, MathFidelity::HiFi2, 256);
    verify_eng.load(e150, arch3b, 0, arch3b.cfg.num_hidden_layers, true, DataType::BFLOAT8_B, MathFidelity::HiFi2, 256);

    const uint32_t target_gen_tokens = 48;

    // 1. Baseline: Solo e150 Qwen2.5-3B-Instruct Greedy Autoregressive Decode
    std::vector<int32_t> golden_tokens;
    double solo_decode_ms = 0.0;
    double solo_tps = 0.0;
    {
        Qwen25KVCache kv_v;
        kv_v.init(arch3b.cfg.num_hidden_layers, 256, arch3b.cfg.num_key_value_heads, arch3b.cfg.head_dim);

        auto pre_ids = verify_eng.forward_tokens(prompt_ids, 0, kv_v);
        int32_t cur_tok = pre_ids.back();
        golden_tokens.push_back(cur_tok);
        uint32_t pos = static_cast<uint32_t>(prompt_ids.size());

        auto t0 = Clock::now();
        while (golden_tokens.size() < target_gen_tokens) {
            if (cur_tok == arch3b.cfg.eos_token_id || cur_tok == 151645) break;
            auto out = verify_eng.forward_tokens({cur_tok}, pos, kv_v);
            cur_tok = out[0];
            golden_tokens.push_back(cur_tok);
            ++pos;
        }
        solo_decode_ms = ms_since(t0);
        uint32_t n_dec = static_cast<uint32_t>(golden_tokens.size() - 1);
        solo_tps = (n_dec * 1000.0) / std::max(solo_decode_ms, 0.001);

        auto tel0 = read_card_telemetry(0);
        std::string gtxt = vocab.decode_ids(golden_tokens);
        std::cout << "  [Solo e150 Qwen2.5-3B Baseline] " << n_dec << " tok in "
                  << std::fixed << std::setprecision(1) << solo_decode_ms << " ms -> "
                  << std::setprecision(2) << solo_tps << " tok/s (" << tel0.power_w << " W)\n";
        std::cout << "  >>> GOLDEN 3B: " << gtxt << "\n";

        csv << "solo_e150_3B,0," << n_dec << "," << n_dec << ",1.000,1.00,"
            << std::fixed << std::setprecision(2) << 0.0 << "," << solo_decode_ms << ","
            << solo_decode_ms << "," << solo_tps << ",1.000,1," << std::setprecision(1) << tel0.power_w << "\n";
        txt_out << "=== Solo e150 Qwen2.5-3B-Instruct Baseline (" << solo_tps << " tok/s) ===\n"
                << gtxt << "\n\n";
    }

    // 2. Dual-Card Lossless Speculative Decoding Sweep: K = 3, 4, 5, 6
    for (uint32_t K : {3u, 4u, 5u, 6u}) {
        Qwen25KVCache kv_d, kv_v;
        kv_d.init(arch05.cfg.num_hidden_layers, 256, arch05.cfg.num_key_value_heads, arch05.cfg.head_dim);
        kv_v.init(arch3b.cfg.num_hidden_layers, 256, arch3b.cfg.num_key_value_heads, arch3b.cfg.head_dim);

        // Parallel prompt prefill on BOTH cards!
        std::vector<int32_t> pre_d, pre_v;
        std::thread th_d([&]() { pre_d = draft_eng.forward_tokens(prompt_ids, 0, kv_d); });
        std::thread th_v([&]() { pre_v = verify_eng.forward_tokens(prompt_ids, 0, kv_v); });
        th_d.join();
        th_v.join();

        int32_t last_verified = pre_v.back();
        std::vector<int32_t> spec_tokens = {last_verified};
        uint32_t verified_pos = static_cast<uint32_t>(prompt_ids.size());

        uint32_t total_drafted = 0;
        uint32_t total_draft_accepted = 0;
        uint32_t total_rounds = 0;
        double draft_ms_sum = 0.0;
        double verify_ms_sum = 0.0;

        auto t_wall = Clock::now();
        while (spec_tokens.size() < golden_tokens.size()) {
            if (last_verified == arch3b.cfg.eos_token_id || last_verified == 151645) break;
            ++total_rounds;

            // Step 1: e75 (Qwen2.5-0.5B) drafts K candidate tokens
            auto td0 = Clock::now();
            std::vector<int32_t> draft_cands;
            draft_cands.reserve(K);
            int32_t d_in = last_verified;
            uint32_t d_pos = verified_pos;
            kv_d.truncate(verified_pos);
            for (uint32_t k = 0; k < K; ++k) {
                auto dout = draft_eng.forward_tokens({d_in}, d_pos, kv_d);
                int32_t cand = dout[0];
                draft_cands.push_back(cand);
                d_in = cand;
                ++d_pos;
                if (cand == arch3b.cfg.eos_token_id || cand == 151645) break;
            }
            draft_ms_sum += ms_since(td0);
            uint32_t actual_k = static_cast<uint32_t>(draft_cands.size());
            total_drafted += actual_k;

            // Step 2: e150 (Qwen2.5-3B) verifies ALL (actual_k + 1) tokens in ONE batched tile pass!
            std::vector<int32_t> v_batch;
            v_batch.reserve(actual_k + 1);
            v_batch.push_back(last_verified);
            for (int32_t c : draft_cands) v_batch.push_back(c);

            auto tv0 = Clock::now();
            kv_v.truncate(verified_pos);
            auto v_preds = verify_eng.forward_tokens(v_batch, verified_pos, kv_v);
            verify_ms_sum += ms_since(tv0);

            // Step 3: Exact lossless greedy verification
            uint32_t n_matched = 0;
            bool hit_eos = false;
            for (uint32_t k = 0; k < actual_k; ++k) {
                if (v_preds[k] == draft_cands[k]) {
                    spec_tokens.push_back(draft_cands[k]);
                    ++n_matched;
                    ++verified_pos;
                    last_verified = draft_cands[k];
                    if (last_verified == arch3b.cfg.eos_token_id || last_verified == 151645 ||
                        spec_tokens.size() >= golden_tokens.size()) {
                        hit_eos = true;
                        break;
                    }
                } else {
                    // Reject draft_cands[k], emit verifier's exact corrected token v_preds[k]!
                    spec_tokens.push_back(v_preds[k]);
                    ++verified_pos;
                    last_verified = v_preds[k];
                    hit_eos = (last_verified == arch3b.cfg.eos_token_id || last_verified == 151645 ||
                               spec_tokens.size() >= golden_tokens.size());
                    goto round_done;
                }
            }
            // All K drafts matched! Emit bonus token v_preds[actual_k] from verifier!
            if (!hit_eos && spec_tokens.size() < golden_tokens.size()) {
                int32_t bonus = v_preds[actual_k];
                spec_tokens.push_back(bonus);
                ++verified_pos;
                last_verified = bonus;
                // Sync draft KV cache with bonus token on next round's prefix (verified_pos - 1)
                kv_d.truncate(verified_pos - 1);
                // Feed the K-th draft token into kv_d so kv_d has length verified_pos
                (void)draft_eng.forward_tokens({draft_cands.back()}, verified_pos - 1, kv_d);
            }
        round_done:
            total_draft_accepted += n_matched;
            kv_v.truncate(verified_pos);
            kv_d.truncate(verified_pos);
        }
        double total_ms = ms_since(t_wall);
        uint32_t n_dec = static_cast<uint32_t>(spec_tokens.size() - 1);
        double spec_tps = (n_dec * 1000.0) / std::max(total_ms, 0.001);
        double speedup = spec_tps / solo_tps;
        double accept_rate = (total_drafted > 0) ? static_cast<double>(total_draft_accepted) / total_drafted : 0.0;
        double toks_per_round = (total_rounds > 0) ? static_cast<double>(n_dec) / total_rounds : 0.0;

        // Verify 100% exact token match against Solo e150 Qwen2.5-3B golden!
        int exact_match = 1;
        size_t cmp_len = std::min(spec_tokens.size(), golden_tokens.size());
        for (size_t i = 0; i < cmp_len; ++i) {
            if (spec_tokens[i] != golden_tokens[i]) { exact_match = 0; break; }
        }
        if (spec_tokens.size() != golden_tokens.size()) exact_match = 0;

        auto tel0 = read_card_telemetry(0);
        auto tel1 = read_card_telemetry(1);
        double tot_w = tel0.power_w + tel1.power_w;

        std::cout << "  [SpecDecode K=" << K << "] " << n_dec << " tok in " << total_rounds << " rounds ("
                  << std::fixed << std::setprecision(2) << toks_per_round << " tok/rd, alpha="
                  << std::setprecision(1) << (accept_rate * 100.0) << "%) | draft="
                  << draft_ms_sum << "ms verify=" << verify_ms_sum << "ms | "
                  << std::setprecision(2) << spec_tps << " tok/s (" << speedup << "x vs solo 3B) | "
                  << "ExactMatch=" << (exact_match ? "YES" : "NO") << " | " << std::setprecision(1) << tot_w << " W\n";

        csv << "spec_e75_0.5B_to_e150_3B," << K << "," << n_dec << "," << total_rounds << ","
            << std::fixed << std::setprecision(4) << accept_rate << ","
            << std::setprecision(2) << toks_per_round << ","
            << draft_ms_sum << "," << verify_ms_sum << "," << total_ms << ","
            << spec_tps << "," << std::setprecision(3) << speedup << ","
            << exact_match << "," << std::setprecision(1) << tot_w << "\n";

        if (K == 4) {
            txt_out << "=== Dual-Card Speculative Decoding K=4 (" << spec_tps << " tok/s, " << speedup
                    << "x, ExactMatch=" << (exact_match ? "YES" : "NO") << ") ===\n"
                    << vocab.decode_ids(spec_tokens) << "\n\n";
        }
    }
}

int main(int argc, char** argv) {
    UmdProcessLock lock;
    std::string out_dir = "data";
    std::string prompt_file = "data/prompt_ids.txt";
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
    std::cout << " PHASE 3: Dual-Card Qwen2.5-3B Pipeline + Speculative Decoding (196 Cores)\n";
    std::cout << "===========================================================================\n";

    GllmArchive arch05("weights/qwen2.5-0.5b/qwen2.5-0.5b.gllm");
    GllmArchive arch3b("weights/qwen2.5-3b/qwen2.5-3b.gllm");
    GllmVocab vocab("weights/qwen2.5-0.5b/vocab.bin");

    auto devs = tt::tt_metal::detail::CreateDevices({0, 1});
    IDevice* e150 = devs.at(0);
    IDevice* e75  = devs.at(1);
    e150->enable_program_cache();
    e75->enable_program_cache();

    std::ofstream csv3a(out_dir + "/phase3a_dual_qwen3b_pipeline.csv");
    csv3a << "config,split,boundary_dtype,prompt_tokens,decode_tokens,prefill_ms,prefill_tps,prefill_ho_ms,decode_ms,decode_tps,avg_decode_ho_ms,total_power_w\n";
    std::ofstream txt3(out_dir + "/phase3_dual_generated_samples.txt");
    run_part3a_dual_pipeline(e150, e75, arch3b, vocab, prompt_ids, csv3a, txt3);
    csv3a.close();

    std::ofstream csv3b(out_dir + "/phase3b_speculative_decoding.csv");
    csv3b << "mode,draft_K,verified_tokens,rounds,accept_rate,toks_per_round,draft_ms,verify_ms,total_ms,verified_tps,speedup_vs_solo_3b,exact_match,total_power_w\n";
    run_part3b_speculative_decoding(e150, e75, arch05, arch3b, vocab, prompt_ids, csv3b, txt3);
    csv3b.close();
    txt3.close();

    tt::tt_metal::detail::CloseDevices(devs);
    std::cout << "\n=== PHASE 3 COMPLETE ===\n";
    return 0;
}
