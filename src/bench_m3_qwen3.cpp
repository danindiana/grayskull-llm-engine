// ============================================================================
// Milestone 3A: Qwen3 Live-Silicon Benchmark Suite (Pure C++20 + RISC-V)
//   - Qwen3-0.6B (e75 & e150, 100% 8-Bank WIDTH_SHARDED BFP8 & BFP4!)
//   - Qwen3-4B   (e150, 100% 8-Bank WIDTH_SHARDED BFP8 & BFP4!)
//   - Dual-Card Lossless Speculative Decoding: Qwen3-0.6B (e75) -> Qwen3-4B (e150)
//     (K = 2, 3, 4; gqa=4 packs up to 8 tokens into ONE exact Grayskull tile!)
//   - Dual-Card Qwen3-4B Pipeline Parallelism (e75 -> e150, 15+21L, 16 GB DRAM)
//   - On-Device Per-Head QK-RMSNorm + RISC-V rotate_half_tile + HiFi4 GQA
// ============================================================================
#include "qwen25_fast_engine.hpp"

using namespace gllm;
using namespace tt::tt_metal;

static std::string dt_str(DataType dt) {
    if (dt == DataType::BFLOAT4_B) return "BFP4";
    if (dt == DataType::BFLOAT8_B) return "BFP8";
    return "BF16";
}

static bool is_qwen3_eos(int32_t tok, int32_t cfg_eos) {
    return tok == cfg_eos || tok == 151645 || tok == 151643;
}

static void run_qwen3_single(
    IDevice* dev, const std::string& card_name,
    const std::string& model_tag, const GllmArchive& arch, const GllmVocab& vocab,
    const std::vector<int32_t>& prompt_ids,
    DataType w_dt, bool dram_sharded,
    std::ofstream& csv, std::ofstream& txt_out) {

    std::string mode_lbl = dt_str(w_dt) + (dram_sharded ? "_8BankSharded" : "_Interleaved");
    std::cout << "\n[Qwen3 Single-Card] " << model_tag << " (" << mode_lbl << ") on " << card_name << "...\n";

    Qwen25FastEngine eng;
    eng.load(dev, arch, 0, arch.cfg.num_hidden_layers, true, w_dt, dram_sharded, true, MathFidelity::HiFi2, 256);

    DeviceKVCache kv;
    kv.init(dev, arch.cfg.num_hidden_layers, 256, arch.cfg.num_key_value_heads, arch.cfg.head_dim);

    // Warmup 1 step so all custom RISC-V + ttnn programs are cached
    (void)eng.forward_tokens_chunk({prompt_ids[0]}, 0, kv);
    kv.reset();

    auto t_pre = Clock::now();
    int32_t next_tok = eng.prefill_prompt(prompt_ids, kv);
    double pre_ms = ms_since(t_pre);

    std::vector<int32_t> gen = {next_tok};
    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
    const uint32_t max_new = 48;

    auto t_dec = Clock::now();
    for (uint32_t step = 1; step < max_new; ++step) {
        if (is_qwen3_eos(next_tok, arch.cfg.eos_token_id)) break;
        auto out = eng.forward_tokens_chunk({next_tok}, pos, kv);
        next_tok = out[0];
        gen.push_back(next_tok);
        ++pos;
    }
    double dec_ms = ms_since(t_dec);
    uint32_t n_dec = (gen.size() > 1) ? static_cast<uint32_t>(gen.size() - 1) : 1;
    double dec_tps = (n_dec * 1000.0) / std::max(dec_ms, 0.001);
    double pre_tps = (prompt_ids.size() * 1000.0) / std::max(pre_ms, 0.001);

    auto tel = read_card_telemetry(card_name == "e150" ? 0 : 1);
    std::string text = vocab.decode_ids(gen);

    std::cout << "  Prefill(" << prompt_ids.size() << " tok)=" << std::fixed << std::setprecision(1) << pre_ms
              << " ms (" << pre_tps << " tok/s) | Decode(" << n_dec << " tok)=" << dec_ms << " ms -> "
              << std::setprecision(2) << dec_tps << " tok/s (" << (dec_ms / n_dec) << " ms/tok) | "
              << std::setprecision(1) << tel.power_w << " W (" << std::setprecision(2) << (dec_tps / std::max(tel.power_w, 1.0)) << " tok/J)\n";
    std::cout << "  >>> QWEN3 OUTPUT: " << text << "\n";

    csv << card_name << "," << model_tag << "," << mode_lbl << "," << prompt_ids.size() << "," << n_dec << ","
        << std::fixed << std::setprecision(2) << pre_ms << "," << pre_tps << ","
        << dec_ms << "," << dec_tps << "," << (dec_ms / n_dec) << ","
        << std::setprecision(1) << tel.power_w << "\n";

    txt_out << "=== " << model_tag << " (" << mode_lbl << ") on " << card_name
            << " [" << dec_tps << " tok/s, " << tel.power_w << " W] ===\n"
            << text << "\n\n";
}

static void run_qwen3_dual_speculative(
    IDevice* e150, IDevice* e75,
    const GllmArchive& arch06, const GllmArchive& arch4b,
    const GllmVocab& vocab,
    const std::vector<int32_t>& prompt_ids,
    std::ofstream& csv, std::ofstream& txt_out) {

    std::cout << "\n[Qwen3 Dual SpecDecode] Qwen3-0.6B (e75, 8-Bank Sharded) -> Qwen3-4B (e150, 8-Bank Sharded)...\n";

    Qwen25FastEngine draft_eng, verify_eng;
    draft_eng.load(e75,  arch06, 0, arch06.cfg.num_hidden_layers, true, DataType::BFLOAT8_B, true, true, MathFidelity::HiFi2, 256);
    verify_eng.load(e150, arch4b, 0, arch4b.cfg.num_hidden_layers, true, DataType::BFLOAT8_B, true, true, MathFidelity::HiFi2, 256);

    DeviceKVCache kv_d, kv_v;
    kv_d.init(e75,  arch06.cfg.num_hidden_layers, 256, arch06.cfg.num_key_value_heads, arch06.cfg.head_dim);
    kv_v.init(e150, arch4b.cfg.num_hidden_layers, 256, arch4b.cfg.num_key_value_heads, arch4b.cfg.head_dim);

    (void)draft_eng.forward_tokens_chunk({prompt_ids[0]}, 0, kv_d);
    (void)verify_eng.forward_tokens_chunk({prompt_ids[0]}, 0, kv_v);
    kv_d.reset(); kv_v.reset();

    const uint32_t target_gen = 48;

    // 1. Solo e150 Qwen3-4B Golden Baseline
    std::vector<int32_t> golden;
    double solo_ms = 0.0, solo_tps = 0.0;
    {
        int32_t cur = verify_eng.prefill_prompt(prompt_ids, kv_v);
        golden.push_back(cur);
        uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
        auto t0 = Clock::now();
        while (golden.size() < target_gen) {
            if (is_qwen3_eos(cur, arch4b.cfg.eos_token_id)) break;
            auto out = verify_eng.forward_tokens_chunk({cur}, pos, kv_v);
            cur = out[0];
            golden.push_back(cur);
            ++pos;
        }
        solo_ms = ms_since(t0);
        uint32_t n_dec = static_cast<uint32_t>(golden.size() - 1);
        solo_tps = (n_dec * 1000.0) / std::max(solo_ms, 0.001);
        auto tel0 = read_card_telemetry(0);
        std::string gtxt = vocab.decode_ids(golden);

        std::cout << "  [Solo e150 Qwen3-4B Sharded] " << n_dec << " tok in " << std::fixed << std::setprecision(1)
                  << solo_ms << " ms -> " << std::setprecision(2) << solo_tps << " tok/s ("
                  << (solo_ms / n_dec) << " ms/tok, " << std::setprecision(1) << tel0.power_w << " W)\n";
        std::cout << "  >>> GOLDEN QWEN3-4B: " << gtxt << "\n";

        csv << "solo_e150_Qwen3_4B,0," << n_dec << "," << n_dec << ",1.000,1.00,0.00,"
            << std::fixed << std::setprecision(2) << solo_ms << "," << solo_ms << ","
            << solo_tps << ",1.000,1," << std::setprecision(1) << tel0.power_w << "\n";
        txt_out << "=== Solo e150 Qwen3-4B (" << solo_tps << " tok/s) ===\n" << gtxt << "\n\n";
    }

    // 2. Dual-Card Lossless Speculative Decoding: K = 2, 3, 4 (all fit in ONE 32-row tile since gqa=4!)
    for (uint32_t K : {2u, 3u, 4u}) {
        int32_t pre_d_last = 0, pre_v_last = 0;
        std::thread th_d([&]() { pre_d_last = draft_eng.prefill_prompt(prompt_ids, kv_d); });
        std::thread th_v([&]() { pre_v_last = verify_eng.prefill_prompt(prompt_ids, kv_v); });
        th_d.join(); th_v.join();
        (void)pre_d_last;

        int32_t last_ver = pre_v_last;
        std::vector<int32_t> spec = {last_ver};
        uint32_t v_pos = static_cast<uint32_t>(prompt_ids.size());
        std::optional<int32_t> pending_draft_prev = std::nullopt;

        uint32_t tot_drafted = 0, tot_acc = 0, rounds = 0;
        double draft_ms_sum = 0.0, verify_ms_sum = 0.0;

        auto t_wall = Clock::now();
        while (spec.size() < golden.size()) {
            if (is_qwen3_eos(last_ver, arch4b.cfg.eos_token_id)) break;
            ++rounds;

            auto td0 = Clock::now();
            std::vector<int32_t> cands;
            cands.reserve(K);
            int32_t d_in = last_ver;
            uint32_t d_pos = v_pos;
            for (uint32_t k = 0; k < K; ++k) {
                int32_t cand = 0;
                if (k == 0 && pending_draft_prev.has_value()) {
                    kv_d.truncate(v_pos - 1);
                    auto dout = draft_eng.forward_tokens_chunk({*pending_draft_prev, d_in}, v_pos - 1, kv_d);
                    cand = dout[1];
                    pending_draft_prev = std::nullopt;
                } else {
                    if (k == 0) kv_d.truncate(v_pos);
                    auto dout = draft_eng.forward_tokens_chunk({d_in}, d_pos, kv_d);
                    cand = dout[0];
                }
                cands.push_back(cand);
                d_in = cand;
                ++d_pos;
                if (is_qwen3_eos(cand, arch4b.cfg.eos_token_id)) break;
            }
            draft_ms_sum += ms_since(td0);
            uint32_t ak = static_cast<uint32_t>(cands.size());
            tot_drafted += ak;

            std::vector<int32_t> v_batch;
            v_batch.reserve(ak + 1);
            v_batch.push_back(last_ver);
            for (int32_t c : cands) v_batch.push_back(c);

            auto tv0 = Clock::now();
            kv_v.truncate(v_pos);
            auto v_preds = verify_eng.forward_tokens_chunk(v_batch, v_pos, kv_v);
            verify_ms_sum += ms_since(tv0);

            uint32_t n_matched = 0;
            bool stop_now = false;
            for (uint32_t k = 0; k < ak; ++k) {
                if (v_preds[k] == cands[k]) {
                    spec.push_back(cands[k]);
                    ++n_matched;
                    ++v_pos;
                    last_ver = cands[k];
                    if (is_qwen3_eos(last_ver, arch4b.cfg.eos_token_id) || spec.size() >= golden.size()) {
                        stop_now = true;
                        break;
                    }
                } else {
                    spec.push_back(v_preds[k]);
                    ++v_pos;
                    last_ver = v_preds[k];
                    stop_now = true;
                    goto q3_round_done;
                }
            }
            if (!stop_now && spec.size() < golden.size()) {
                int32_t bonus = v_preds[ak];
                spec.push_back(bonus);
                ++v_pos;
                last_ver = bonus;
                pending_draft_prev = cands.back();
            }
        q3_round_done:
            tot_acc += n_matched;
            kv_v.truncate(v_pos);
        }
        double total_ms = ms_since(t_wall);
        uint32_t n_dec = static_cast<uint32_t>(spec.size() - 1);
        double spec_tps = (n_dec * 1000.0) / std::max(total_ms, 0.001);
        double speedup = spec_tps / solo_tps;
        double alpha = (tot_drafted > 0) ? static_cast<double>(tot_acc) / tot_drafted : 0.0;
        double tok_rd = (rounds > 0) ? static_cast<double>(n_dec) / rounds : 0.0;

        int exact = (spec == golden) ? 1 : 0;
        auto tel0 = read_card_telemetry(0);
        auto tel1 = read_card_telemetry(1);
        double tot_w = tel0.power_w + tel1.power_w;

        std::cout << "  [Qwen3 SpecDecode K=" << K << "] " << n_dec << " tok in " << rounds << " rds ("
                  << std::fixed << std::setprecision(2) << tok_rd << " tok/rd, alpha="
                  << std::setprecision(1) << (alpha * 100.0) << "%) | draft=" << draft_ms_sum
                  << "ms verify=" << verify_ms_sum << "ms | " << std::setprecision(2) << spec_tps
                  << " tok/s (" << speedup << "x vs solo 4B!) | ExactMatch=" << (exact ? "YES" : "NO")
                  << " | " << std::setprecision(1) << tot_w << " W\n";

        csv << "spec_Qwen3_0.6B_to_4B," << K << "," << n_dec << "," << rounds << ","
            << std::fixed << std::setprecision(4) << alpha << "," << std::setprecision(2) << tok_rd << ","
            << draft_ms_sum << "," << verify_ms_sum << "," << total_ms << ","
            << spec_tps << "," << std::setprecision(3) << speedup << "," << exact << ","
            << std::setprecision(1) << tot_w << "\n";

        if (K == 3) {
            txt_out << "=== Qwen3 Dual SpecDecode K=3 (" << spec_tps << " tok/s, " << speedup
                    << "x vs solo 4B, ExactMatch=" << (exact ? "YES" : "NO") << ") ===\n"
                    << vocab.decode_ids(spec) << "\n\n";
        }
    }
}

static void run_qwen3_dual_pipeline(
    IDevice* e150, IDevice* e75,
    const GllmArchive& arch4b, const GllmVocab& vocab,
    const std::vector<int32_t>& prompt_ids,
    std::ofstream& csv, std::ofstream& txt_out) {

    std::cout << "\n[Qwen3 Dual Pipeline] Qwen3-4B (e75->e150, 15+21L, 8-Bank Sharded BFP8)...\n";

    Qwen25FastEngine st1, st2;
    st1.load(e75,  arch4b, 0,  15, false, DataType::BFLOAT8_B, true, true, MathFidelity::HiFi2, 256);
    st2.load(e150, arch4b, 15, 36, true,  DataType::BFLOAT8_B, true, true, MathFidelity::HiFi2, 256);

    DeviceKVCache kv1, kv2;
    kv1.init(e75,  15, 256, arch4b.cfg.num_key_value_heads, arch4b.cfg.head_dim);
    kv2.init(e150, 21, 256, arch4b.cfg.num_key_value_heads, arch4b.cfg.head_dim);

    auto pipe_chunk = [&](const std::vector<int32_t>& toks, uint32_t pos, double& ho_ms) -> std::vector<int32_t> {
        uint32_t S = static_cast<uint32_t>(toks.size());
        Tensor x1 = st1.embed_to_dev_tile(toks);
        Tensor h1 = st1.forward_layers_on_device(std::move(x1), S, pos, kv1, DataType::BFLOAT8_B);
        Synchronize(e75);

        auto th0 = Clock::now();
        Tensor h_cpu = h1.cpu(true);
        h1.deallocate(true);
        auto h_f32 = h_cpu.to_vector<float>();
        Tensor x2 = to_dev_tile(e150, h_f32, ttnn::SimpleShape({1, 1, 32, arch4b.cfg.hidden_size}), DataType::BFLOAT16);
        Synchronize(e150);
        ho_ms = ms_since(th0);

        Tensor h2 = st2.forward_layers_on_device(std::move(x2), S, pos, kv2, DataType::BFLOAT16);
        auto ids = st2.lm_head_argmax_fast(h2, S);
        h2.deallocate(true);
        return ids;
    };

    double dummy_ho = 0.0;
    (void)pipe_chunk({prompt_ids[0]}, 0, dummy_ho);
    kv1.reset(); kv2.reset();

    auto t_pre = Clock::now();
    int32_t next_tok = 0;
    double pre_ho = 0.0;
    for (size_t pos = 0; pos < prompt_ids.size(); pos += 8) {
        size_t len = std::min<size_t>(8, prompt_ids.size() - pos);
        std::vector<int32_t> ch(prompt_ids.begin() + pos, prompt_ids.begin() + pos + len);
        double h = 0.0;
        auto preds = pipe_chunk(ch, static_cast<uint32_t>(pos), h);
        pre_ho += h;
        next_tok = preds.back();
    }
    double pre_ms = ms_since(t_pre);

    std::vector<int32_t> gen = {next_tok};
    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
    double dec_ho_sum = 0.0;
    auto t_dec = Clock::now();
    for (uint32_t step = 1; step < 48; ++step) {
        if (is_qwen3_eos(next_tok, arch4b.cfg.eos_token_id)) break;
        double h = 0.0;
        auto ids = pipe_chunk({next_tok}, pos, h);
        dec_ho_sum += h;
        next_tok = ids[0];
        gen.push_back(next_tok);
        ++pos;
    }
    double dec_ms = ms_since(t_dec);
    uint32_t n_dec = (gen.size() > 1) ? static_cast<uint32_t>(gen.size() - 1) : 1;
    double dec_tps = (n_dec * 1000.0) / std::max(dec_ms, 0.001);
    double pre_tps = (prompt_ids.size() * 1000.0) / std::max(pre_ms, 0.001);
    double avg_ho  = dec_ho_sum / n_dec;
    auto t0 = read_card_telemetry(0), t1 = read_card_telemetry(1);
    double tot_w = t0.power_w + t1.power_w;
    std::string text = vocab.decode_ids(gen);

    std::cout << "  [Qwen3-4B Pipeline e75->e150 15+21L] Prefill=" << std::fixed << std::setprecision(1) << pre_ms
              << " ms (" << pre_tps << " tok/s) | Decode=" << std::setprecision(2) << dec_tps
              << " tok/s (" << (dec_ms / n_dec) << " ms/tok, ho=" << avg_ho << " ms) | "
              << std::setprecision(1) << tot_w << " W\n";
    std::cout << "  >>> QWEN3 PIPE OUTPUT: " << text << "\n";

    csv << "e75_to_e150_15p21L_Qwen3_4B,15+21,BFP8_8BankSharded," << prompt_ids.size() << "," << n_dec << ","
        << std::fixed << std::setprecision(2) << pre_ms << "," << pre_tps << "," << pre_ho << ","
        << dec_ms << "," << dec_tps << "," << avg_ho << "," << std::setprecision(1) << tot_w << "\n";
    txt_out << "=== Qwen3-4B Dual Pipeline (" << dec_tps << " tok/s, ho=" << avg_ho << " ms) ===\n"
            << text << "\n\n";
}

int main(int argc, char** argv) {
    UmdProcessLock lock;
    std::string out_dir = "data";
    std::string prompt_file = "data/prompt_ids_qwen3.txt";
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
    std::cout << " MILESTONE 3A: Qwen3 (0.6B + 4B) Full-Stack On-Device Grayskull Engine\n";
    std::cout << "   (100% 8-Bank Sharded + Per-Head QK-Norm + RISC-V RoPE/SwiGLU/ArgMax)\n";
    std::cout << "===========================================================================\n";

    GllmArchive arch06("weights/qwen3-0.6b/qwen3-0.6b.gllm");
    GllmArchive arch4b("weights/qwen3-4b/qwen3-4b.gllm");
    GllmVocab vocab("weights/qwen3-4b/vocab.bin");

    auto devs = tt::tt_metal::detail::CreateDevices({0, 1});
    IDevice* e150 = devs.at(0);
    IDevice* e75  = devs.at(1);
    e150->enable_program_cache();
    e75->enable_program_cache();

    std::ofstream csv_sc(out_dir + "/m3_qwen3_single_card.csv");
    csv_sc << "card,model,mode,prompt_tokens,decode_tokens,prefill_ms,prefill_tps,decode_ms,decode_tps,ms_per_tok,power_w\n";
    std::ofstream txt_out(out_dir + "/m3_qwen3_samples.txt");

    // Single-Card Qwen3-0.6B (100% 8-bank sharded!) on e75 & e150
    run_qwen3_single(e75,  "e75",  "Qwen3-0.6B", arch06, vocab, prompt_ids, DataType::BFLOAT8_B, true, csv_sc, txt_out);
    run_qwen3_single(e75,  "e75",  "Qwen3-0.6B", arch06, vocab, prompt_ids, DataType::BFLOAT4_B, true, csv_sc, txt_out);
    run_qwen3_single(e150, "e150", "Qwen3-0.6B", arch06, vocab, prompt_ids, DataType::BFLOAT8_B, true, csv_sc, txt_out);

    // Single-Card Qwen3-4B (100% 8-bank sharded!) on e150
    run_qwen3_single(e150, "e150", "Qwen3-4B",   arch4b, vocab, prompt_ids, DataType::BFLOAT8_B, true, csv_sc, txt_out);
    run_qwen3_single(e150, "e150", "Qwen3-4B",   arch4b, vocab, prompt_ids, DataType::BFLOAT4_B, true, csv_sc, txt_out);
    csv_sc.close();

    // Dual-Card Lossless Speculative Decoding: Qwen3-0.6B (e75) -> Qwen3-4B (e150)
    std::ofstream csv_sp(out_dir + "/m3_qwen3_dual_speculative.csv");
    csv_sp << "mode,draft_K,verified_tokens,rounds,accept_rate,toks_per_round,draft_ms,verify_ms,total_ms,verified_tps,speedup_vs_solo,exact_match,total_power_w\n";
    run_qwen3_dual_speculative(e150, e75, arch06, arch4b, vocab, prompt_ids, csv_sp, txt_out);
    csv_sp.close();

    // Dual-Card Qwen3-4B Pipeline Parallelism (15+21L, 16 GB Pooled DRAM)
    std::ofstream csv_pp(out_dir + "/m3_qwen3_dual_pipeline.csv");
    csv_pp << "config,split,mode,prompt_tokens,decode_tokens,prefill_ms,prefill_tps,prefill_ho_ms,decode_ms,decode_tps,avg_decode_ho_ms,total_power_w\n";
    run_qwen3_dual_pipeline(e150, e75, arch4b, vocab, prompt_ids, csv_pp, txt_out);
    csv_pp.close();
    txt_out.close();

    tt::tt_metal::detail::CloseDevices(devs);
    std::cout << "\n=== MILESTONE 3A (QWEN3) COMPLETE ===\n";
    return 0;
}
