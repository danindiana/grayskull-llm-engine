// Quick live-silicon verification probe for Milestone 2 building blocks:
//   1. Custom RISC-V tile_row_argmax on [1, 1, 32, 37984] BF16 TILE logits (exact match & us)
//   2. On-device ttnn::experimental::rotary_embedding + ttnn::update_cache_for_token_
//      + ttnn::transformer::scaled_dot_product_attention_decode on Grayskull!
#include "gllm_common.hpp"
#include "ttnn/operations/kv_cache/kv_cache.hpp"
#include "ttnn/operations/experimental/transformer/rotary_embedding/rotary_embedding.hpp"
#include "ttnn/operations/transformer/sdpa_decode/sdpa_decode.hpp"
#include <tt-metalium/work_split.hpp>

using namespace gllm;
using namespace tt::tt_metal;

int main() {
    UmdProcessLock lock;
    auto devs = tt::tt_metal::detail::CreateDevices({0, 1});
    IDevice* e150 = devs.at(0);
    IDevice* e75  = devs.at(1);
    e150->enable_program_cache();
    e75->enable_program_cache();

    // ------------------------------------------------------------------------
    // Probe 1: Custom RISC-V tile_row_argmax on [1, 1, 32, 37984] (1/4 Qwen2.5 vocab)
    // ------------------------------------------------------------------------
    std::cout << "=== Probe 1: Custom RISC-V tile_row_argmax (32 x 37984 BF16 TILE) ===\n";
    const uint32_t V_chunk = 37984;
    const uint32_t S = 4; // test 4 active rows simultaneously (speculative K=3!)
    std::vector<float> logits_f32(32 * V_chunk, -3.5f);
    std::vector<uint32_t> expected_col = {17, 12345, 37983, 20001};
    for (uint32_t r = 0; r < S; ++r) {
        for (uint32_t c = 0; c < V_chunk; ++c) {
            logits_f32[r * V_chunk + c] = -5.0f + 0.0001f * static_cast<float>((c * 13 + r * 7) % 10000);
        }
        logits_f32[r * V_chunk + expected_col[r]] = 12.75f + static_cast<float>(r);
    }

    for (auto [dev, name] : std::vector<std::pair<IDevice*, std::string>>{{e150, "e150"}, {e75, "e75"}}) {
        Tensor logits_dev = to_dev_tile(dev, logits_f32, ttnn::SimpleShape({1, 1, 32, V_chunk}), DataType::BFLOAT16);
        Synchronize(dev);

        auto grid = dev->compute_with_storage_grid_size();
        uint32_t num_tiles = V_chunk / 32; // 1187 tiles
        auto [num_cores, all_cores, cg1, cg2, nt1, nt2] = split_work_to_cores(grid, num_tiles);

        // Tiny output buffer: num_cores * 128 bytes (~13.8 KiB on e150, ~11.2 KiB on e75)
        auto out_buf = Buffer::create(dev, num_cores * 128, 128, BufferType::DRAM);

        Program prog = CreateProgram();
        CircularBufferConfig cb0 = CircularBufferConfig(2 * 2048, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
                                       .set_page_size(tt::CBIndex::c_0, 2048);
        CircularBufferConfig cb1 = CircularBufferConfig(128, {{tt::CBIndex::c_1, tt::DataFormat::RawUInt32}})
                                       .set_page_size(tt::CBIndex::c_1, 128);
        CreateCircularBuffer(prog, all_cores, cb0);
        CreateCircularBuffer(prog, all_cores, cb1);

        std::string kpath = std::filesystem::absolute("kernels/tile_row_argmax.cpp").string();
        auto kid = CreateKernel(prog, kpath, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

        uint32_t off = 0;
        for (uint32_t i = 0; i < num_cores; ++i) {
            CoreCoord c = {i / grid.y, i % grid.y};
            uint32_t nt = cg1.contains(c) ? nt1 : nt2;
            SetRuntimeArgs(prog, kid, c, {
                logits_dev.buffer()->address(), out_buf->address(), off, nt, S, i, 0u
            });
            off += nt;
        }

        // Warmup
        EnqueueProgram(dev->command_queue(), prog, true);
        std::vector<uint32_t> host_out(num_cores * 32, 0);
        EnqueueReadBuffer(dev->command_queue(), *out_buf, host_out.data(), true);

        // Timed 30 iters (kernel + tiny 13 KiB D2H + host core-reduce!)
        auto t0 = Clock::now();
        for (int it = 0; it < 30; ++it) {
            EnqueueProgram(dev->command_queue(), prog, false);
            EnqueueReadBuffer(dev->command_queue(), *out_buf, host_out.data(), true);
        }
        double avg_us = us_since(t0) / 30.0;

        bool ok = true;
        for (uint32_t r = 0; r < S; ++r) {
            int32_t bk = -2147483647;
            uint32_t bc = 0;
            for (uint32_t i = 0; i < num_cores; ++i) {
                int32_t k = static_cast<int32_t>(host_out[i * 32 + 2 * r]);
                uint32_t col = host_out[i * 32 + 2 * r + 1];
                if (k > bk) { bk = k; bc = col; }
            }
            if (bc != expected_col[r]) { ok = false; std::cout << "  MISMATCH row " << r << ": got " << bc << " exp " << expected_col[r] << "\n"; }
        }
        std::cout << "  [" << name << "] tile_row_argmax (" << num_cores << "c, " << S << " rows x " << V_chunk
                  << " vocab): " << std::fixed << std::setprecision(1) << avg_us
                  << " us | ExactMatch=" << (ok ? "YES" : "NO") << "\n";
        logits_dev.deallocate(true);
    }

    // ------------------------------------------------------------------------
    // Probe 2: On-device rotary_embedding + update_cache_for_token_ + sdpa_decode
    // ------------------------------------------------------------------------
    std::cout << "\n=== Probe 2: On-Device RoPE + KV-Cache + SDPA_Decode on Grayskull e150 ===\n";
    try {
        uint32_t max_seq = 256, n_q = 16, n_kv = 2, hd = 128;
        // K/V cache: [B=1, n_kv=2, max_seq=256, hd=128] BF16
        Tensor k_cache = to_dev_tile(e150, std::vector<float>(1 * n_kv * max_seq * hd, 0.05f),
                                     ttnn::SimpleShape({1, n_kv, max_seq, hd}), DataType::BFLOAT16);
        Tensor v_cache = to_dev_tile(e150, std::vector<float>(1 * n_kv * max_seq * hd, 0.05f),
                                     ttnn::SimpleShape({1, n_kv, max_seq, hd}), DataType::BFLOAT16);
        // New K/V token for update_cache: [1, n_kv, 32, hd] BF16
        Tensor k_new = to_dev_tile(e150, std::vector<float>(1 * n_kv * 32 * hd, 0.1f),
                                   ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);
        Tensor v_new = to_dev_tile(e150, std::vector<float>(1 * n_kv * 32 * hd, 0.1f),
                                   ttnn::SimpleShape({1, n_kv, 32, hd}), DataType::BFLOAT16);
        // Cos/Sin tables: [1, 1, max_seq, hd] BF16
        Tensor cos_t = to_dev_tile(e150, std::vector<float>(max_seq * hd, 1.0f),
                                   ttnn::SimpleShape({1, 1, max_seq, hd}), DataType::BFLOAT16);
        Tensor sin_t = to_dev_tile(e150, std::vector<float>(max_seq * hd, 0.0f),
                                   ttnn::SimpleShape({1, 1, max_seq, hd}), DataType::BFLOAT16);
        // Q decode: [1, B=1, nh_padded=32 (16 heads padded to tile), hd=128] or [1, 1, 16, 128]
        Tensor q_in = to_dev_tile(e150, std::vector<float>(1 * 1 * 32 * hd, 0.2f),
                                  ttnn::SimpleShape({1, 1, 32, hd}), DataType::BFLOAT16);
        auto ccfg = gs_compute_cfg(MathFidelity::HiFi2);
        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

        // Test RoPE
        Tensor k_rot = ttnn::experimental::rotary_embedding(k_new, cos_t, sin_t, 5u, dram_cfg, ccfg);
        Synchronize(e150);
        std::cout << "  [OK] ttnn::experimental::rotary_embedding works natively on Grayskull!\n";

        // Test update_cache
        ttnn::update_cache_for_token_(k_cache, k_rot, 5u, 0u, ccfg);
        ttnn::update_cache_for_token_(v_cache, v_new, 5u, 0u, ccfg);
        Synchronize(e150);
        std::cout << "  [OK] ttnn::update_cache_for_token_ works natively on Grayskull!\n";

        // Test sdpa_decode with tile-aligned Q [1, B=1, NH_pad=32, D=128]
        Tensor q_sdpa = q_in;
        ttnn::operations::transformer::SDPAProgramConfig sdpa_pcfg{
            .compute_with_storage_grid_size = e150->compute_with_storage_grid_size(),
            .q_chunk_size = 32,
            .k_chunk_size = 32,
        };
        Tensor attn_out = ttnn::transformer::scaled_dot_product_attention_decode(
            q_sdpa, k_cache, v_cache, true, std::nullopt, std::vector<uint32_t>{5u}, std::nullopt,
            1.0f / std::sqrt(static_cast<float>(hd)), dram_cfg, sdpa_pcfg, ccfg);
        Synchronize(e150);
        std::cout << "  [OK] ttnn::transformer::scaled_dot_product_attention_decode works natively on Grayskull!\n";

        // Time the full on-device attention micro-step (RoPE + update_cache K/V + SDPA_decode)!
        auto t0 = Clock::now();
        for (int it = 0; it < 30; ++it) {
            Tensor kr = ttnn::experimental::rotary_embedding(k_new, cos_t, sin_t, 5u, dram_cfg, ccfg);
            ttnn::update_cache_for_token_(k_cache, kr, 5u, 0u, ccfg);
            ttnn::update_cache_for_token_(v_cache, v_new, 5u, 0u, ccfg);
            Tensor ao = ttnn::transformer::scaled_dot_product_attention_decode(
                q_sdpa, k_cache, v_cache, true, std::nullopt, std::vector<uint32_t>{5u}, std::nullopt,
                1.0f / std::sqrt(static_cast<float>(hd)), dram_cfg, sdpa_pcfg, ccfg);
            kr.deallocate(true);
            ao.deallocate(true);
        }
        Synchronize(e150);
        std::cout << "  [BENCH] Full On-Device RoPE + KV-Update + SDPA_Decode = "
                  << std::fixed << std::setprecision(1) << (us_since(t0) / 30.0) << " us/layer!\n";
    } catch (const std::exception& e) {
        std::cout << "  [INFO] Probe 2 exception: " << e.what() << "\n";
    }

    tt::tt_metal::detail::CloseDevices(devs);
    return 0;
}
