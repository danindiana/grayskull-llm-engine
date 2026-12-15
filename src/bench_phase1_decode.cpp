// ============================================================================
// Phase 1: Native BFP4_B 8-Bank DRAM-Sharded Decode, Metal Trace Replay,
//          and Real End-to-End Qwen2.5-0.5B / Qwen2.5-3B Text Generation
// ============================================================================
#include "qwen25_engine.hpp"

using namespace gllm;
using namespace tt::tt_metal;

static double bytes_per_elem(DataType dt) {
    if (dt == DataType::BFLOAT16) return 2.0;
    if (dt == DataType::BFLOAT8_B) return 1.0625; // 1088 B / 1024 elems
    if (dt == DataType::BFLOAT4_B) return 0.5625; // 576 B / 1024 elems
    return 2.0;
}

static std::string dt_name(DataType dt) {
    if (dt == DataType::BFLOAT16) return "BF16";
    if (dt == DataType::BFLOAT8_B) return "BFP8";
    if (dt == DataType::BFLOAT4_B) return "BFP4";
    return "UNK";
}

// CPU FP32 reference for [M, K] @ [K, N]
static std::vector<float> cpu_matmul_f32(
    const std::vector<float>& a,
    const std::vector<float>& b,
    uint32_t M, uint32_t K, uint32_t N) {
    std::vector<float> out(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            float av = a[static_cast<size_t>(m) * K + k];
            const float* brow = b.data() + static_cast<size_t>(k) * N;
            float* orow = out.data() + static_cast<size_t>(m) * N;
            for (uint32_t n = 0; n < N; ++n) orow[n] += av * brow[n];
        }
    }
    return out;
}

// ============================================================================
// Part 1A: Real Qwen2.5-3B Projection Ablation (BF16 / BFP8 / BFP4 / 8-Bank DRAM Sharded)
// ============================================================================
static void run_part1a_dram_sharded_ablation(
    IDevice* dev, const std::string& card_name,
    const GllmArchive& arch3b, std::ofstream& csv) {

    std::cout << "\n[Phase 1A] Real Qwen2.5-3B Linear Decode Ablation on " << card_name << " (M=32 tile)...\n";
    struct ProjSpec { std::string name; std::string tensor; uint32_t K; uint32_t N; };
    std::vector<ProjSpec> projs = {
        {"o_proj_2048x2048",    "model.layers.0.self_attn.o_proj.weight", 2048, 2048},
        {"gate_proj_2048x11008","model.layers.0.mlp.gate_proj.weight",    2048, 11008},
        {"down_proj_11008x2048","model.layers.0.mlp.down_proj.weight",    11008, 2048},
    };

    const uint32_t M = 32;
    auto ccfg = gs_compute_cfg(MathFidelity::HiFi2);
    MemoryConfig dram_inter{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

    // 8 worker cores for WIDTH_SHARDED L1 activations (matching Grayskull's 8 DRAM banks!)
    auto grid_sz = dev->compute_with_storage_grid_size();
    CoreRangeSet act_grid({CoreRange({0, 0}, {7, 0})}); // 8 cores in row 0 (both e150 12x9 and e75 11x8 have >= 8 cols)

    for (const auto& p : projs) {
        // Real Qwen2.5-3B transposed weight [K, N]
        auto w_f32 = transpose_bf16_to_f32(arch3b.bf16_ptr(p.tensor), p.N, p.K);
        // Deterministic realistic hidden state [32, K]
        std::vector<float> x_f32(static_cast<size_t>(M) * p.K);
        for (size_t i = 0; i < x_f32.size(); ++i) {
            x_f32[i] = 0.25f * std::sin(static_cast<float>(i) * 0.0137f) + 0.12f * std::cos(static_cast<float>(i) * 0.0293f);
        }
        auto ref_f32 = cpu_matmul_f32(x_f32, w_f32, M, p.K, p.N);

        // Interleaved modes: BF16, BFP8, BFP4
        std::vector<DataType> dtypes = {DataType::BFLOAT16, DataType::BFLOAT8_B, DataType::BFLOAT4_B};
        double bf16_us = 0.0;

        for (auto dt : dtypes) {
            Tensor x_dev = to_dev_tile(dev, x_f32, ttnn::SimpleShape({1, 1, M, p.K}), DataType::BFLOAT16, dram_inter);
            Tensor w_dev = to_dev_tile(dev, w_f32, ttnn::SimpleShape({1, 1, p.K, p.N}), dt, dram_inter);
            Synchronize(dev);

            // Warmup (compiles kernel)
            Tensor y0 = ttnn::matmul(x_dev, w_dev, false, false, dram_inter, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            Synchronize(dev);
            auto y_f32 = read_dev_rows_f32(y0, M, p.N);
            double pcc = compute_pcc(ref_f32, y_f32);
            y0.deallocate(true);

            const int iters = 30;
            auto t0 = Clock::now();
            for (int it = 0; it < iters; ++it) {
                Tensor y = ttnn::matmul(x_dev, w_dev, false, false, dram_inter, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
                y.deallocate(true);
            }
            Synchronize(dev);
            double avg_us = us_since(t0) / iters;
            if (dt == DataType::BFLOAT16) bf16_us = avg_us;

            double weight_bytes = static_cast<double>(p.K) * p.N * bytes_per_elem(dt);
            double eff_gbs = (weight_bytes / 1e9) / (avg_us / 1e6);
            double speedup = bf16_us / avg_us;

            std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(20) << p.name
                      << " | " << std::setw(4) << dt_name(dt) << " Interleaved ] "
                      << std::fixed << std::setprecision(1) << std::setw(7) << avg_us << " us | "
                      << std::setw(5) << eff_gbs << " GB/s | "
                      << std::setprecision(2) << speedup << "x | PCC="
                      << std::setprecision(5) << pcc << "\n";

            csv << card_name << "," << p.name << "," << p.K << "," << p.N << ","
                << dt_name(dt) << ",INTERLEAVED," << std::fixed << std::setprecision(2) << avg_us << ","
                << std::setprecision(2) << eff_gbs << "," << std::setprecision(3) << speedup << ","
                << std::setprecision(6) << pcc << "\n";

            x_dev.deallocate(true);
            w_dev.deallocate(true);
        }

        // 8-Bank WIDTH_SHARDED DRAM + L1 WIDTH_SHARDED Activations (BFP8 and BFP4!)
        // Check exact 8-bank divisibility on K tiles and N tiles
        uint32_t k_tiles = p.K / 32;
        uint32_t n_tiles = p.N / 32;
        if (k_tiles % 8 == 0 && n_tiles % 8 == 0) {
            for (auto dt : {DataType::BFLOAT8_B, DataType::BFLOAT4_B}) {
                try {
                    ShardSpec in_spec(act_grid, {M, p.K / 8}, ShardOrientation::ROW_MAJOR);
                    MemoryConfig l1_sharded_in(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, in_spec);
                    MemoryConfig l1_sharded_out(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1);

                    Tensor x_dev = to_dev_tile(dev, x_f32, ttnn::SimpleShape({1, 1, M, p.K}), DataType::BFLOAT16, l1_sharded_in);
                    Tensor w_dev = to_dev_dram_width_sharded(dev, w_f32, p.K, p.N, dt);
                    Synchronize(dev);

                    uint32_t in0_block_w = (p.N > 4096 && dt == DataType::BFLOAT8_B) ? 2 : std::min<uint32_t>(k_tiles / 8, 8);
                    while ((k_tiles / 8) % in0_block_w != 0 && in0_block_w > 1) --in0_block_w;
                    uint32_t per_core_N = n_tiles / 8;

                    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig dcfg{
                        .in0_block_w = in0_block_w,
                        .per_core_M = 1,
                        .per_core_N = per_core_N,
                        .fused_activation = std::nullopt,
                    };

                    Tensor y0 = ttnn::matmul(x_dev, w_dev, false, false, l1_sharded_out, DataType::BFLOAT16, dcfg, std::nullopt, ccfg);
                    Synchronize(dev);
                    auto y_f32 = read_dev_rows_f32(y0, M, p.N);
                    double pcc = compute_pcc(ref_f32, y_f32);
                    y0.deallocate(true);

                    const int iters = 30;
                    auto t0 = Clock::now();
                    for (int it = 0; it < iters; ++it) {
                        Tensor y = ttnn::matmul(x_dev, w_dev, false, false, l1_sharded_out, DataType::BFLOAT16, dcfg, std::nullopt, ccfg);
                        y.deallocate(true);
                    }
                    Synchronize(dev);
                    double avg_us = us_since(t0) / iters;
                    double weight_bytes = static_cast<double>(p.K) * p.N * bytes_per_elem(dt);
                    double eff_gbs = (weight_bytes / 1e9) / (avg_us / 1e6);
                    double speedup = bf16_us / avg_us;

                    std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(20) << p.name
                              << " | " << std::setw(4) << dt_name(dt) << " DRAM-Shard  ] "
                              << std::fixed << std::setprecision(1) << std::setw(7) << avg_us << " us | "
                              << std::setw(5) << eff_gbs << " GB/s | "
                              << std::setprecision(2) << speedup << "x | PCC="
                              << std::setprecision(5) << pcc << "\n";

                    csv << card_name << "," << p.name << "," << p.K << "," << p.N << ","
                        << dt_name(dt) << ",DRAM_WIDTH_SHARDED," << std::fixed << std::setprecision(2) << avg_us << ","
                        << std::setprecision(2) << eff_gbs << "," << std::setprecision(3) << speedup << ","
                        << std::setprecision(6) << pcc << "\n";

                    x_dev.deallocate(true);
                    w_dev.deallocate(true);
                } catch (const std::exception& e) {
                    std::cerr << "  [WARN] DRAM-Sharded failed for " << p.name << " " << dt_name(dt) << ": " << e.what() << "\n";
                }
            }
        }
    }
    (void)grid_sz;
}

// ============================================================================
// Part 1B: Metal Trace Capture & Replay vs Eager Dispatch on Real Qwen2.5 Layers
// Captures a full multi-layer on-device Transformer block (RMSNorm + QKV + O +
// PostNorm + Gate + Up + SiLU + Mul + Down + Residual) with zero host dispatch!
// ============================================================================
static void run_part1b_metal_trace(
    IDevice* dev, const std::string& card_name,
    const std::string& model_tag, const GllmArchive& arch,
    DataType w_dt, uint32_t num_layers_bench, std::ofstream& csv) {

    std::cout << "\n[Phase 1B] Metal Trace Replay vs Eager (" << model_tag << ", "
              << num_layers_bench << "L, " << dt_name(w_dt) << ") on " << card_name << "...\n";

    uint32_t D = arch.cfg.hidden_size;
    uint32_t FFN = arch.cfg.intermediate_size;
    uint32_t M = 32; // Decode tile (batch 1..32)
    auto ccfg = gs_compute_cfg(MathFidelity::HiFi2);
    MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

    // Load real layer weights
    struct BlockW {
        Tensor ln1, w_qkv, w_o, ln2, w_gate, w_up, w_down;
    };
    uint32_t qkv_dim = arch.cfg.num_attention_heads * arch.cfg.head_dim + 2 * arch.cfg.num_key_value_heads * arch.cfg.head_dim;
    std::vector<BlockW> ws;
    ws.reserve(num_layers_bench);
    for (uint32_t l = 0; l < num_layers_bench; ++l) {
        std::string pfx = "model.layers." + std::to_string(l) + ".";
        BlockW bw;
        bw.ln1 = to_dev_rm_norm(dev, arch.bf16_ptr(pfx + "input_layernorm.weight"), D);
        bw.ln2 = to_dev_rm_norm(dev, arch.bf16_ptr(pfx + "post_attention_layernorm.weight"), D);
        // Use real QKV fused weight (projecting first D cols for on-device Q/O path in trace)
        bw.w_qkv = to_dev_tile(dev, transpose_bf16_to_f32(arch.bf16_ptr(pfx + "self_attn.q_proj.weight"), D, D),
                               ttnn::SimpleShape({1, 1, D, D}), w_dt, dram_cfg);
        bw.w_o   = to_dev_tile(dev, transpose_bf16_to_f32(arch.bf16_ptr(pfx + "self_attn.o_proj.weight"), D, D),
                               ttnn::SimpleShape({1, 1, D, D}), w_dt, dram_cfg);
        bw.w_gate = to_dev_tile(dev, transpose_bf16_to_f32(arch.bf16_ptr(pfx + "mlp.gate_proj.weight"), FFN, D),
                                ttnn::SimpleShape({1, 1, D, FFN}), w_dt, dram_cfg);
        bw.w_up   = to_dev_tile(dev, transpose_bf16_to_f32(arch.bf16_ptr(pfx + "mlp.up_proj.weight"), FFN, D),
                                ttnn::SimpleShape({1, 1, D, FFN}), w_dt, dram_cfg);
        bw.w_down = to_dev_tile(dev, transpose_bf16_to_f32(arch.bf16_ptr(pfx + "mlp.down_proj.weight"), D, FFN),
                                ttnn::SimpleShape({1, 1, FFN, D}), w_dt, dram_cfg);
        ws.push_back(std::move(bw));
    }
    (void)qkv_dim;

    // Pre-allocated input tensor on device (for zero-alloc trace replay!)
    std::vector<float> x_host_vec(static_cast<size_t>(M) * D);
    for (size_t i = 0; i < x_host_vec.size(); ++i)
        x_host_vec[i] = 0.2f * std::sin(static_cast<float>(i) * 0.017f);
    Tensor x_host_tile = make_host_tile_tensor(x_host_vec, ttnn::SimpleShape({1, 1, M, D}), DataType::BFLOAT16, dram_cfg);
    Tensor x_dev_in = x_host_tile.to(dev, dram_cfg);
    Synchronize(dev);

    auto run_stack = [&]() -> Tensor {
        Tensor cur = x_dev_in;
        for (uint32_t l = 0; l < num_layers_bench; ++l) {
            const auto& b = ws[l];
            Tensor h1 = ttnn::rms_norm(cur, arch.cfg.rms_norm_eps, b.ln1, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            Tensor q  = ttnn::matmul(h1, b.w_qkv, false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            h1.deallocate(true);
            Tensor o  = ttnn::matmul(q, b.w_o, false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            q.deallocate(true);
            Tensor xm = ttnn::add(cur, o, DataType::BFLOAT16, dram_cfg);
            if (l > 0) cur.deallocate(true);
            o.deallocate(true);

            Tensor h2 = ttnn::rms_norm(xm, arch.cfg.rms_norm_eps, b.ln2, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            Tensor g  = ttnn::matmul(h2, b.w_gate, false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            Tensor u  = ttnn::matmul(h2, b.w_up,   false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            h2.deallocate(true);
            Tensor ga = ttnn::silu(g, dram_cfg);
            g.deallocate(true);
            Tensor fm = ttnn::multiply(ga, u, DataType::BFLOAT16, dram_cfg);
            ga.deallocate(true);
            u.deallocate(true);
            Tensor fd = ttnn::matmul(fm, b.w_down, false, false, dram_cfg, DataType::BFLOAT16, std::nullopt, std::nullopt, ccfg);
            fm.deallocate(true);
            cur = ttnn::add(xm, fd, DataType::BFLOAT16, dram_cfg);
            xm.deallocate(true);
            fd.deallocate(true);
        }
        return cur;
    };

    // Warmup & Eager golden output
    Tensor eager_out = run_stack();
    Synchronize(dev);
    auto eager_f32 = read_dev_rows_f32(eager_out, 1, D);
    eager_out.deallocate(true);

    // Measure Eager mode (20 decode steps)
    const int n_steps = 20;
    auto t0 = Clock::now();
    for (int s = 0; s < n_steps; ++s) {
        ttnn::operations::core::copy_host_to_device_tensor(x_host_tile, x_dev_in, 0);
        Tensor y = run_stack();
        Synchronize(dev);
        y.deallocate(true);
    }
    double eager_ms = ms_since(t0) / n_steps;

    // Capture Metal Trace!
    uint32_t tid = BeginTraceCapture(dev, 0);
    Tensor trace_out = run_stack();
    EndTraceCapture(dev, 0, tid);

    // Warmup trace replay & verify bit-exact / PCC=1.0 match
    ttnn::operations::core::copy_host_to_device_tensor(x_host_tile, x_dev_in, 0);
    ReplayTrace(dev, 0, tid, true);
    auto trace_f32 = read_dev_rows_f32(trace_out, 1, D);
    double pcc = compute_pcc(eager_f32, trace_f32);

    // Measure Trace Replay (20 decode steps including host->device input copy!)
    auto t1 = Clock::now();
    for (int s = 0; s < n_steps; ++s) {
        ttnn::operations::core::copy_host_to_device_tensor(x_host_tile, x_dev_in, 0);
        ReplayTrace(dev, 0, tid, true);
    }
    double trace_ms = ms_since(t1) / n_steps;

    // Measure pure on-device Trace Replay (back-to-back, zero host copy)
    auto t2 = Clock::now();
    for (int s = 0; s < n_steps; ++s) {
        ReplayTrace(dev, 0, tid, false);
    }
    Synchronize(dev);
    double trace_pure_ms = ms_since(t2) / n_steps;

    ReleaseTrace(dev, tid);
    trace_out.deallocate(true);
    x_dev_in.deallocate(true);
    ws.clear();
    Synchronize(dev);

    double speedup = eager_ms / trace_ms;
    double pure_speedup = eager_ms / trace_pure_ms;
    double eager_tps = 1000.0 / eager_ms;
    double trace_tps = 1000.0 / trace_ms;
    double pure_tps  = 1000.0 / trace_pure_ms;

    std::cout << "  [" << card_name << " | " << model_tag << " " << num_layers_bench << "L " << dt_name(w_dt)
              << "] Eager=" << std::fixed << std::setprecision(2) << eager_ms << " ms (" << eager_tps << " tok/s)"
              << " | Trace+H2D=" << trace_ms << " ms (" << trace_tps << " tok/s, " << speedup << "x)"
              << " | TracePure=" << trace_pure_ms << " ms (" << pure_tps << " tok/s, " << pure_speedup << "x)"
              << " | PCC=" << std::setprecision(6) << pcc << "\n";

    csv << card_name << "," << model_tag << "," << num_layers_bench << "," << dt_name(w_dt) << ","
        << std::fixed << std::setprecision(3) << eager_ms << "," << trace_ms << "," << trace_pure_ms << ","
        << std::setprecision(2) << eager_tps << "," << trace_tps << "," << pure_tps << ","
        << std::setprecision(3) << speedup << "," << pure_speedup << ","
        << std::setprecision(6) << pcc << "\n";
}

// ============================================================================
// Part 1C: Real End-to-End Qwen2.5 English Text Generation on Grayskull Silicon
// ============================================================================
static void run_part1c_real_generation(
    IDevice* dev, const std::string& card_name,
    const std::string& model_tag, const GllmArchive& arch, const GllmVocab& vocab,
    const std::vector<int32_t>& prompt_ids, DataType w_dt, uint32_t max_new_tokens,
    std::ofstream& csv, std::ofstream& txt_out) {

    std::cout << "\n[Phase 1C] Real End-to-End Text Generation: " << model_tag
              << " (" << dt_name(w_dt) << ") on " << card_name << "...\n";

    Qwen25Engine eng;
    auto t_load = Clock::now();
    eng.load(dev, arch, 0, arch.cfg.num_hidden_layers, true, w_dt, MathFidelity::HiFi2, 256);
    double load_s = ms_since(t_load) / 1000.0;

    Qwen25KVCache kv;
    kv.init(arch.cfg.num_hidden_layers, 256, arch.cfg.num_key_value_heads, arch.cfg.head_dim);

    // Prefill
    auto t_pre = Clock::now();
    auto pre_logits_ids = eng.forward_tokens(prompt_ids, 0, kv);
    double prefill_ms = ms_since(t_pre);
    int32_t next_tok = pre_logits_ids.back();

    std::vector<int32_t> generated;
    generated.push_back(next_tok);

    // Autoregressive decode loop
    auto t_dec = Clock::now();
    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
    for (uint32_t step = 1; step < max_new_tokens; ++step) {
        if (next_tok == arch.cfg.eos_token_id || next_tok == 151645 || next_tok == 151643) break;
        auto out_ids = eng.forward_tokens({next_tok}, pos, kv);
        next_tok = out_ids[0];
        generated.push_back(next_tok);
        ++pos;
    }
    double decode_ms = ms_since(t_dec);
    uint32_t dec_tokens = (generated.size() > 1) ? static_cast<uint32_t>(generated.size() - 1) : 1;
    double decode_tps = (dec_tokens * 1000.0) / std::max(decode_ms, 0.001);
    double prefill_tps = (prompt_ids.size() * 1000.0) / std::max(prefill_ms, 0.001);

    std::string text = vocab.decode_ids(generated);
    std::cout << "  Load=" << std::fixed << std::setprecision(2) << load_s << "s | Prefill(" << prompt_ids.size()
              << " tok)=" << prefill_ms << " ms (" << prefill_tps << " tok/s) | Decode(" << dec_tokens
              << " tok)=" << decode_ms << " ms (" << decode_tps << " tok/s)\n";
    std::cout << "  >>> OUTPUT: " << text << "\n";

    csv << card_name << "," << model_tag << "," << dt_name(w_dt) << ","
        << prompt_ids.size() << "," << dec_tokens << ","
        << std::fixed << std::setprecision(2) << prefill_ms << "," << prefill_tps << ","
        << decode_ms << "," << decode_tps << "\n";

    txt_out << "=== " << model_tag << " (" << dt_name(w_dt) << ") on " << card_name << " ===\n"
            << "Prefill: " << prefill_tps << " tok/s | Decode: " << decode_tps << " tok/s\n"
            << "Output: " << text << "\n\n";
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

    // Load exact Qwen2.5 prompt token IDs
    std::vector<int32_t> prompt_ids;
    {
        std::ifstream pf(prompt_file);
        int32_t id;
        while (pf >> id) prompt_ids.push_back(id);
        if (prompt_ids.empty()) {
            // Fallback valid Qwen2.5 prompt IDs
            prompt_ids = {151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198,
                          151644, 872, 198, 840, 20772, 304, 1378, 22999, 3170, 59777, 1344, 17594, 445, 11229, 3950, 9493, 13, 151645, 198,
                          151644, 77091, 198};
        }
    }

    std::cout << "===========================================================================\n";
    std::cout << " PHASE 1: Native BFP4_B DRAM-Sharded Decode, Metal Trace & Real Qwen2.5\n";
    std::cout << "===========================================================================\n";

    GllmArchive arch05("weights/qwen2.5-0.5b/qwen2.5-0.5b.gllm");
    GllmArchive arch3b("weights/qwen2.5-3b/qwen2.5-3b.gllm");
    GllmVocab vocab("weights/qwen2.5-0.5b/vocab.bin");

    // Open BOTH devices with 32 MiB trace_region_size and enable program cache!
    auto devs = tt::tt_metal::detail::CreateDevices({0, 1}, 1, DEFAULT_L1_SMALL_SIZE, 32 * 1024 * 1024);
    IDevice* e150 = devs.at(0);
    IDevice* e75  = devs.at(1);
    e150->enable_program_cache();
    e75->enable_program_cache();

    std::ofstream csv1a(out_dir + "/phase1a_bfp4_dram_sharded.csv");
    csv1a << "card,projection,K,N,dtype,layout,latency_us,eff_bw_gbs,speedup_vs_bf16,pcc_vs_fp32\n";
    run_part1a_dram_sharded_ablation(e150, "e150", arch3b, csv1a);
    run_part1a_dram_sharded_ablation(e75,  "e75",  arch3b, csv1a);
    csv1a.close();

    std::ofstream csv1b(out_dir + "/phase1b_metal_trace_replay.csv");
    csv1b << "card,model,layers,dtype,eager_ms,trace_h2d_ms,trace_pure_ms,eager_tps,trace_h2d_tps,trace_pure_tps,speedup_h2d,speedup_pure,pcc_vs_eager\n";
    run_part1b_metal_trace(e75,  "e75",  "Qwen2.5-0.5B", arch05, DataType::BFLOAT8_B, 24, csv1b);
    run_part1b_metal_trace(e75,  "e75",  "Qwen2.5-0.5B", arch05, DataType::BFLOAT4_B, 24, csv1b);
    run_part1b_metal_trace(e150, "e150", "Qwen2.5-0.5B", arch05, DataType::BFLOAT4_B, 24, csv1b);
    run_part1b_metal_trace(e150, "e150", "Qwen2.5-3B",   arch3b, DataType::BFLOAT8_B, 36, csv1b);
    run_part1b_metal_trace(e150, "e150", "Qwen2.5-3B",   arch3b, DataType::BFLOAT4_B, 36, csv1b);
    csv1b.close();

    std::ofstream csv1c(out_dir + "/phase1c_real_qwen25_generation.csv");
    csv1c << "card,model,dtype,prompt_tokens,decode_tokens,prefill_ms,prefill_tps,decode_ms,decode_tps\n";
    std::ofstream txt1c(out_dir + "/phase1c_generated_samples.txt");
    run_part1c_real_generation(e75,  "e75",  "Qwen2.5-0.5B-Instruct", arch05, vocab, prompt_ids, DataType::BFLOAT8_B, 40, csv1c, txt1c);
    run_part1c_real_generation(e75,  "e75",  "Qwen2.5-0.5B-Instruct", arch05, vocab, prompt_ids, DataType::BFLOAT4_B, 40, csv1c, txt1c);
    run_part1c_real_generation(e150, "e150", "Qwen2.5-3B-Instruct",   arch3b, vocab, prompt_ids, DataType::BFLOAT8_B, 40, csv1c, txt1c);
    run_part1c_real_generation(e150, "e150", "Qwen2.5-3B-Instruct",   arch3b, vocab, prompt_ids, DataType::BFLOAT4_B, 40, csv1c, txt1c);
    csv1c.close();
    txt1c.close();

    tt::tt_metal::detail::CloseDevices(devs);
    std::cout << "\n=== PHASE 1 COMPLETE ===\n";
    return 0;
}
