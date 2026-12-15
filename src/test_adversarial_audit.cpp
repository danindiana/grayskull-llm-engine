// ============================================================================
// Adversarial Live-Silicon Audit Suite for grayskull-llm-engine
// Tests:
//   A. tile_row_argmax edge cases (all-negative, NaN poisoning, -0.0, col bounds, S=16)
//   B. Layer-0 & Full-24L Hidden-State PCC: Qwen25FastEngine (v2.2) vs Qwen25Engine (v1.0 FP32 GQA)
//   C. KV-Cache 32-Row Tile Boundary Crossing (pos = 30..33) vs FP32 golden
//   D. 5x Repeat Determinism Check on Qwen2.5-0.5B v2.2 (e75)
//   E. Runtime Bounds Guards (empty prompt, S=0/33, S*gqa>32, max_seq overflow)
// ============================================================================
#include "qwen25_engine.hpp"
#include "qwen25_fast_engine.hpp"

using namespace gllm;
using namespace tt::tt_metal;

static bool test_argmax_edge_cases(IDevice* dev) {
    std::cout << "\n[Test A] Adversarial tile_row_argmax Edge Cases (All-Neg, NaN, -0.0, Boundaries, S=16)...\n";
    const uint32_t V = 37984;
    const uint32_t S = 16;
    std::vector<bfloat16> logits_bf16(32 * V, bfloat16(-100.0f));
    std::vector<uint32_t> expected(S, 0);

    // Row 0: All negative logits, winner at col 0 (-0.25f > -100.0f)
    for (uint32_t c = 0; c < V; ++c) logits_bf16[0 * V + c] = bfloat16(-10.0f - 0.001f * (c % 500));
    logits_bf16[0 * V + 0] = bfloat16(-0.25f);
    expected[0] = 0;

    // Row 1: All negative + NaN poisoning at col 500, winner at col 37983 (-0.5f)
    for (uint32_t c = 0; c < V; ++c) logits_bf16[1 * V + c] = bfloat16(-20.0f);
    uint16_t nan_bits = 0x7FC0u;
    float nan_f = bf16_to_f32(nan_bits);
    logits_bf16[1 * V + 500] = bfloat16(nan_f);
    logits_bf16[1 * V + 37983] = bfloat16(-0.5f);
    expected[1] = 37983;

    // Row 2: Face boundary col 15 vs col 16 vs col 31
    for (uint32_t c = 0; c < V; ++c) logits_bf16[2 * V + c] = bfloat16(-5.0f);
    logits_bf16[2 * V + 15] = bfloat16(1.0f);
    logits_bf16[2 * V + 16] = bfloat16(2.5f);
    logits_bf16[2 * V + 31] = bfloat16(2.0f);
    expected[2] = 16;

    // Row 3: -0.0 vs -1.0 vs +0.00390625
    for (uint32_t c = 0; c < V; ++c) logits_bf16[3 * V + c] = bfloat16(-1.0f);
    logits_bf16[3 * V + 100] = bfloat16(-0.0f);
    logits_bf16[3 * V + 31]  = bfloat16(0.00390625f);
    expected[3] = 31;

    // Rows 4..15: spread winners across Face 0 & Face 1 across all tiles
    for (uint32_t r = 4; r < S; ++r) {
        for (uint32_t c = 0; c < V; ++c) logits_bf16[r * V + c] = bfloat16(-3.0f);
        uint32_t col = (r * 3137u + 15u) % V;
        logits_bf16[r * V + col] = bfloat16(4.0f + static_cast<float>(r));
        expected[r] = col;
    }

    Tensor logits_dev = to_dev_tile(dev, logits_bf16, ttnn::SimpleShape({1, 1, 32, V}), DataType::BFLOAT16);
    Synchronize(dev);

    auto grid = dev->compute_with_storage_grid_size();
    uint32_t num_tiles = V / 32;
    auto [nc, crs, cg1, cg2, nt1, nt2] = split_work_to_cores(grid, num_tiles);
    auto out_buf = Buffer::create(dev, nc * 128, 128, BufferType::DRAM);

    Program prog = CreateProgram();
    CircularBufferConfig cb0 = CircularBufferConfig(2 * 2048, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
                                   .set_page_size(tt::CBIndex::c_0, 2048);
    CircularBufferConfig cb1 = CircularBufferConfig(128, {{tt::CBIndex::c_1, tt::DataFormat::RawUInt32}})
                                   .set_page_size(tt::CBIndex::c_1, 128);
    CreateCircularBuffer(prog, crs, cb0);
    CreateCircularBuffer(prog, crs, cb1);
    auto kid = CreateKernel(prog, std::filesystem::absolute("kernels/tile_row_argmax.cpp").string(), crs,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

    uint32_t off = 0;
    for (uint32_t i = 0; i < nc; ++i) {
        CoreCoord c = {i / grid.y, i % grid.y};
        uint32_t nt = cg1.contains(c) ? nt1 : nt2;
        SetRuntimeArgs(prog, kid, c, {logits_dev.buffer()->address(), out_buf->address(), off, nt, S, i, 0u});
        off += nt;
    }
    EnqueueProgram(dev->command_queue(), prog, false);
    std::vector<uint32_t> host_out(nc * 32, 0);
    EnqueueReadBuffer(dev->command_queue(), *out_buf, host_out.data(), true);
    logits_dev.deallocate(true);

    bool pass = true;
    for (uint32_t r = 0; r < S; ++r) {
        int32_t bk = -2147483647;
        uint32_t bc = 0;
        for (uint32_t i = 0; i < nc; ++i) {
            int32_t k = static_cast<int32_t>(host_out[i * 32 + 2 * r]);
            uint32_t col = host_out[i * 32 + 2 * r + 1];
            if (k > bk) { bk = k; bc = col; }
        }
        if (bc != expected[r]) {
            std::cout << "  [FAIL] Row " << r << ": got col=" << bc << " (key=" << bk << "), expected=" << expected[r] << "\n";
            pass = false;
        }
    }
    std::cout << "  Result: " << (pass ? "PASS (16/16 adversarial edge cases exact!)" : "FAIL") << "\n";
    return pass;
}

static bool test_v2_vs_v1_numerical_audit(IDevice* dev, const GllmArchive& arch05) {
    std::cout << "\n[Test B & C] Layer-0, Full-24L & Tile-Boundary (pos=30..33) PCC: v2.2 vs v1.0 FP32 GQA...\n";
    uint32_t D = arch05.cfg.hidden_size;

    // Load 1-layer v1 vs v2 to check exact single-layer PCC first!
    Qwen25Engine v1_1L;
    Qwen25FastEngine v2_1L;
    v1_1L.load(dev, arch05, 0, 1, false, DataType::BFLOAT8_B, MathFidelity::HiFi2, 256);
    v2_1L.load(dev, arch05, 0, 1, false, DataType::BFLOAT8_B, false, true, MathFidelity::HiFi2, 256);

    Qwen25KVCache kv1;
    kv1.init(1, 256, arch05.cfg.num_key_value_heads, arch05.cfg.head_dim);
    DeviceKVCache kv2;
    kv2.init(dev, 1, 256, arch05.cfg.num_key_value_heads, arch05.cfg.head_dim);

    // Feed 36 real prompt tokens across tile boundary (pos 0..35, crossing 31 -> 32!)
    std::vector<int32_t> toks = {
        151644, 8948, 198, 2610, 525, 264, 63594, 6366, 17646, 6203, 13, 151645,
        198, 151644, 872, 198, 840, 20772, 304, 1378, 22870, 3170, 14309, 1402,
        33394, 13388, 444, 10994, 3950, 9471, 13, 151645, 198, 151644, 77091, 198
    };

    // Feed 0..29 in 4-token chunks, then 30..33 (STRADDLING tile boundary 31->32!), then 34..35, then decode 36!
    std::vector<std::pair<uint32_t, uint32_t>> chunks = {
        {0, 4}, {4, 4}, {8, 4}, {12, 4}, {16, 4}, {20, 4}, {24, 4}, {28, 2},
        {30, 4}, // CRITICAL: straddles tile 0 (rows 30,31) and tile 1 (rows 32,33)!
        {34, 2}
    };

    double min_pcc = 1.0;
    for (auto [start, len] : chunks) {
        std::vector<int32_t> sub(toks.begin() + start, toks.begin() + start + len);
        uint32_t m_pad = 0;
        auto emb = v1_1L.embed_tokens_padded(sub, m_pad);
        Tensor x1 = to_dev_tile(dev, emb, ttnn::SimpleShape({1, 1, m_pad, D}), DataType::BFLOAT16);
        Tensor o1 = v1_1L.forward_layers_device(std::move(x1), len, start, kv1);
        auto f1 = read_dev_rows_f32(o1, len, D);
        o1.deallocate(true);

        Tensor x2 = v2_1L.embed_to_dev_tile(sub);
        Tensor o2 = v2_1L.forward_layers_on_device(std::move(x2), len, start, kv2);
        auto f2 = read_dev_rows_f32(o2, len, D);
        o2.deallocate(true);

        double pcc = compute_pcc(f1, f2);
        if (pcc < min_pcc) min_pcc = pcc;
        if (start == 0 || start == 30 || start == 34) {
            std::cout << "  [Layer-0 pos=" << start << ".." << (start + len - 1) << "] PCC(v2.2 vs v1.0 FP32 GQA) = "
                      << std::fixed << std::setprecision(6) << pcc << "\n";
        }
    }
    std::cout << "  [Layer-0 All-Chunks Min PCC (pos=0..35)] = " << std::fixed << std::setprecision(6) << min_pcc << "\n";

    // Now test FULL 24-layer Qwen2.5-0.5B PCC & Determinism (5x repeat!)
    Qwen25Engine v1_24;
    Qwen25FastEngine v2_24;
    v1_24.load(dev, arch05, 0, 24, true, DataType::BFLOAT8_B, MathFidelity::HiFi2, 256);
    v2_24.load(dev, arch05, 0, 24, true, DataType::BFLOAT8_B, false, true, MathFidelity::HiFi2, 256);

    Qwen25KVCache kv1_24;
    kv1_24.init(24, 256, arch05.cfg.num_key_value_heads, arch05.cfg.head_dim);
    DeviceKVCache kv2_24;
    kv2_24.init(dev, 24, 256, arch05.cfg.num_key_value_heads, arch05.cfg.head_dim);

    uint32_t m_pad = 0;
    auto emb_all = v1_24.embed_tokens_padded(toks, m_pad);
    Tensor x1 = to_dev_tile(dev, emb_all, ttnn::SimpleShape({1, 1, m_pad, D}), DataType::BFLOAT16);
    Tensor h1 = v1_24.forward_layers_device(std::move(x1), static_cast<uint32_t>(toks.size()), 0, kv1_24);
    auto h1_all = read_dev_rows_f32(h1, static_cast<uint32_t>(toks.size()), D);
    std::vector<float> h1_last(h1_all.begin() + (toks.size() - 1) * D, h1_all.end());
    auto id1 = v1_24.lm_head_argmax(h1, static_cast<uint32_t>(toks.size())).back();
    h1.deallocate(true);

    std::vector<float> h2_last;
    int32_t id2 = -1;
    for (size_t pos = 0; pos < toks.size(); pos += 4) {
        size_t len = std::min<size_t>(4, toks.size() - pos);
        std::vector<int32_t> ch(toks.begin() + pos, toks.begin() + pos + len);
        Tensor x2 = v2_24.embed_to_dev_tile(ch);
        Tensor h2 = v2_24.forward_layers_on_device(std::move(x2), static_cast<uint32_t>(len), static_cast<uint32_t>(pos), kv2_24);
        if (pos + len == toks.size()) {
            auto h2_rows = read_dev_rows_f32(h2, static_cast<uint32_t>(len), D);
            h2_last.assign(h2_rows.begin() + (len - 1) * D, h2_rows.end());
            id2 = v2_24.lm_head_argmax_fast(h2, static_cast<uint32_t>(len)).back();
        }
        h2.deallocate(true);
    }
    double pcc_24 = compute_pcc(h1_last, h2_last);
    std::cout << "  [Full 24-Layer Prefill Last-Token] PCC(v2.2 vs v1.0) = " << std::fixed << std::setprecision(6) << pcc_24
              << " | top1 v1=" << id1 << " vs v2=" << id2 << "\n";

    // Test D: 5x Repeat Determinism Check (16 tokens)
    std::vector<std::vector<int32_t>> runs;
    for (int rep = 0; rep < 5; ++rep) {
        int32_t tok = v2_24.prefill_prompt(toks, kv2_24);
        std::vector<int32_t> seq = {tok};
        uint32_t pos = static_cast<uint32_t>(toks.size());
        for (int s = 1; s < 16; ++s) {
            tok = v2_24.forward_tokens_chunk({tok}, pos, kv2_24)[0];
            seq.push_back(tok);
            ++pos;
        }
        runs.push_back(seq);
    }
    bool det_ok = true;
    for (int rep = 1; rep < 5; ++rep) {
        if (runs[rep] != runs[0]) {
            det_ok = false;
            std::cout << "  [FAIL] Non-deterministic run " << rep << " diverged from run 0!\n";
        }
    }
    std::cout << "  [5x Repeat Determinism Check] " << (det_ok ? "PASS (5/5 bit-identical!)" : "FAIL (DRIFT DETECTED!)") << "\n";

    // Test E: Runtime Bounds Guards (must throw cleanly rather than corrupting memory)
    bool guards_ok = true;
    auto expect_throw = [&](const char* label, auto&& fn) {
        try {
            fn();
            std::cout << "  [FAIL] Bounds guard did NOT throw for: " << label << "\n";
            guards_ok = false;
        } catch (const std::runtime_error&) {
            // Expected!
        }
    };
    expect_throw("empty prompt_ids", [&]() { (void)v2_24.prefill_prompt({}, kv2_24); });
    expect_throw("embed S=0", [&]() { (void)v2_24.embed_to_dev_tile({}); });
    expect_throw("embed S=33", [&]() { std::vector<int32_t> big(33, 1); (void)v2_24.embed_to_dev_tile(big); });
    expect_throw("S*gqa > 32 (S=5 for gqa=7)", [&]() { (void)v2_24.forward_tokens_chunk({1, 2, 3, 4, 5}, 0, kv2_24); });
    expect_throw("start_pos+S > max_seq", [&]() { (void)v2_24.forward_tokens_chunk({1, 2}, 255, kv2_24); });
    std::cout << "  [Runtime Bounds Guards (5/5)] " << (guards_ok ? "PASS (5/5 caught cleanly!)" : "FAIL") << "\n";

    return (min_pcc > 0.995) && (pcc_24 > 0.990) && (id1 == id2) && det_ok && guards_ok;
}

int main() {
    UmdProcessLock lock;
    auto devs = tt::tt_metal::detail::CreateDevices({0, 1});
    IDevice* e150 = devs.at(0);
    IDevice* e75  = devs.at(1);
    e150->enable_program_cache();
    e75->enable_program_cache();

    GllmArchive arch05("weights/qwen2.5-0.5b/qwen2.5-0.5b.gllm");

    bool okA = test_argmax_edge_cases(e150);
    bool okBC = test_v2_vs_v1_numerical_audit(e75, arch05);

    tt::tt_metal::detail::CloseDevices(devs);
    std::cout << "\n=== ADVERSARIAL AUDIT SUMMARY: " << ((okA && okBC) ? "ALL PASS" : "ISSUES FOUND") << " ===\n";
    return (okA && okBC) ? 0 : 1;
}
