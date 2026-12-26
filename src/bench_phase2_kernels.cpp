// ============================================================================
// Phase 2: Custom Bare-Metal RISC-V Tensix L1 Fused Kernels on Grayskull
//   2A. Single-Pass Fused L1 SwiGLU (SiLU(gate) * up) vs Unfused ttnn::silu + mul
//       across ALL 108 cores (e150) & 88 cores (e75) — zero intermediate DRAM!
//   2B. 2D-Torus Hardware Multicast Activation Broadcast (1 DRAM read -> 99/80 cores)
//       vs Naive All-Cores Unicast DRAM Read across Qwen2.5-0.5B/3B & Llama-7B dims!
// ============================================================================
#include "gllm_common.hpp"
#include <tt-metalium/work_split.hpp>
#include "ttnn/operations/normalization/softmax/softmax.hpp"
#include "ttnn/operations/reduction/generic/generic_reductions.hpp"

using namespace gllm;
using namespace tt::tt_metal;

static void run_phase2a_fused_swiglu(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    std::cout << "\n[Phase 2A] Custom RISC-V Fused L1 SwiGLU vs Unfused ttnn on " << card_name << "...\n";

    auto grid = dev->compute_with_storage_grid_size();
    uint32_t total_cores = grid.x * grid.y;
    MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

    std::string k_reader  = std::filesystem::absolute("kernels/fused_swiglu_reader.cpp").string();
    std::string k_compute = std::filesystem::absolute("kernels/fused_swiglu_compute.cpp").string();
    std::string k_writer  = std::filesystem::absolute("kernels/fused_swiglu_writer.cpp").string();

    struct ShapeCase { std::string label; uint32_t M; uint32_t N; };
    std::vector<ShapeCase> cases = {
        {"Qwen2.5-0.5B_Decode_32x4864",   32,   4864},
        {"Qwen2.5-3B_Decode_32x11008",    32,  11008},
        {"Qwen2.5-3B_Prefill_256x11008", 256,  11008},
        {"Qwen2.5-3B_Batch_1024x11008", 1024,  11008},
    };

    for (const auto& sc : cases) {
        size_t nelem = static_cast<size_t>(sc.M) * sc.N;
        uint32_t num_tiles = (sc.M / 32) * (sc.N / 32);

        std::vector<bfloat16> gate_v(nelem), up_v(nelem);
        std::vector<float> ref_f32(nelem);
        for (size_t i = 0; i < nelem; ++i) {
            float g = 1.6f * std::sin(static_cast<float>(i) * 0.0113f);
            float u = 0.8f * std::cos(static_cast<float>(i) * 0.0191f);
            gate_v[i] = bfloat16(g);
            up_v[i]   = bfloat16(u);
            float sg = g / (1.0f + std::exp(-g));
            ref_f32[i] = sg * u;
        }

        Tensor gate_dev = to_dev_tile(dev, gate_v, ttnn::SimpleShape({1, 1, sc.M, sc.N}), DataType::BFLOAT16, dram_cfg);
        Tensor up_dev   = to_dev_tile(dev, up_v,   ttnn::SimpleShape({1, 1, sc.M, sc.N}), DataType::BFLOAT16, dram_cfg);
        Tensor out_dev  = to_dev_tile(dev, std::vector<bfloat16>(nelem, bfloat16(0.0f)),
                                      ttnn::SimpleShape({1, 1, sc.M, sc.N}), DataType::BFLOAT16, dram_cfg);
        Synchronize(dev);

        // 1. Baseline: Unfused ttnn::silu(gate) + ttnn::multiply(silu_out, up)
        {
            Tensor s0 = ttnn::silu(gate_dev, dram_cfg);
            Tensor m0 = ttnn::multiply(s0, up_dev, DataType::BFLOAT16, dram_cfg);
            Synchronize(dev);
            s0.deallocate(true);
            m0.deallocate(true);
        }
        const int iters = 40;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) {
            Tensor s = ttnn::silu(gate_dev, dram_cfg);
            Tensor m = ttnn::multiply(s, up_dev, DataType::BFLOAT16, dram_cfg);
            s.deallocate(true);
            m.deallocate(true);
        }
        Synchronize(dev);
        double unfused_us = us_since(t0) / iters;

        // 2. Custom Bare-Metal RISC-V Single-Pass Fused L1 SwiGLU Program
        Program prog = CreateProgram();
        auto [num_cores_used, all_cores, core_group_1, core_group_2, ntiles_g1, ntiles_g2] =
            split_work_to_cores(grid, num_tiles);

        uint32_t tile_bytes = 2048; // BF16 32x32
        auto make_cb = [&](tt::CBIndex idx, uint32_t n_tiles_cb) {
            CircularBufferConfig cb = CircularBufferConfig(n_tiles_cb * tile_bytes, {{idx, tt::DataFormat::Float16_b}})
                                          .set_page_size(idx, tile_bytes);
            CreateCircularBuffer(prog, all_cores, cb);
        };
        // 3 contiguous 16-tile double-buffered CBs (CB0=gate, CB1=up, CB2=out — ZERO scratch CB!)
        make_cb(tt::CBIndex::c_0, 16); // gate double-buffered (2 x BLOCK=8)
        make_cb(tt::CBIndex::c_1, 16); // up double-buffered   (2 x BLOCK=8)
        make_cb(tt::CBIndex::c_2, 16); // output double-buffered (2 x BLOCK=8)

        auto r_id = CreateKernel(prog, k_reader, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, k_writer, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, k_compute, all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        uint32_t gate_addr = gate_dev.buffer()->address();
        uint32_t up_addr   = up_dev.buffer()->address();
        uint32_t out_addr  = out_dev.buffer()->address();

        uint32_t tile_offset = 0;
        for (uint32_t idx = 0; idx < num_cores_used; ++idx) {
            CoreCoord c = {idx / grid.y, idx % grid.y};
            uint32_t nt = core_group_1.contains(c) ? ntiles_g1 : ntiles_g2;
            SetRuntimeArgs(prog, r_id, c, {gate_addr, tile_offset, nt});
            SetRuntimeArgs(prog, c_id, c, {nt});
            SetRuntimeArgs(prog, w_id, c, {up_addr, out_addr, tile_offset, nt});
            tile_offset += nt;
        }

        // Warmup & numerical accuracy check (PCC vs FP32 golden)
        EnqueueProgram(dev->command_queue(), prog, true);
        auto fused_f32 = read_dev_rows_f32(out_dev, sc.M, sc.N);
        double pcc = compute_pcc(ref_f32, fused_f32);

        // Timed fused runs
        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) {
            EnqueueProgram(dev->command_queue(), prog, false);
        }
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        // Effective DRAM traffic: unfused reads 3 tensors + writes 2 = 5x; fused reads 2 + writes 1 = 3x
        double tensor_bytes = static_cast<double>(nelem) * 2.0;
        double fused_bw_gbs   = (3.0 * tensor_bytes / 1e9) / (fused_us / 1e6);
        double unfused_bw_gbs = (5.0 * tensor_bytes / 1e9) / (unfused_us / 1e6);
        double speedup = unfused_us / fused_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(28) << sc.label
                  << " | " << std::setw(3) << num_cores_used << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(7) << unfused_us << " us"
                  << " | FusedL1=" << std::setw(7) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | BW=" << std::setprecision(1) << fused_bw_gbs << " GB/s"
                  << " | PCC=" << std::setprecision(6) << pcc << "\n";

        csv << card_name << "," << sc.label << "," << sc.M << "," << sc.N << ","
            << num_cores_used << "," << std::fixed << std::setprecision(2) << unfused_us << ","
            << fused_us << "," << std::setprecision(3) << speedup << ","
            << std::setprecision(2) << unfused_bw_gbs << "," << fused_bw_gbs << ","
            << std::setprecision(6) << pcc << "\n";

        gate_dev.deallocate(true);
        up_dev.deallocate(true);
        out_dev.deallocate(true);
    }
}

static void run_phase2b_noc_multicast_broadcast(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    std::cout << "\n[Phase 2B] Custom 2D-Torus NOC0 Multicast vs All-Core DRAM Unicast on " << card_name << "...\n";

    auto grid = dev->compute_with_storage_grid_size();
    CoreCoord sender_core{0, 0};
    CoreRange recv_range({1, 0}, {grid.x - 1, grid.y - 1});
    CoreRange all_range({0, 0}, {grid.x - 1, grid.y - 1});
    uint32_t num_dests = (grid.x - 1) * grid.y; // 99 on e150 (12x9), 80 on e75 (11x8)
    uint32_t all_cores_n = grid.x * grid.y;

    auto p_start = dev->worker_core_from_logical_core(CoreCoord{1, 0});
    auto p_end   = dev->worker_core_from_logical_core(CoreCoord{grid.x - 1, grid.y - 1});

    std::string k_sender   = std::filesystem::absolute("kernels/mcast_vec_sender.cpp").string();
    std::string k_receiver = std::filesystem::absolute("kernels/mcast_vec_receiver.cpp").string();
    std::string k_unicast  = std::filesystem::absolute("kernels/unicast_vec_reader.cpp").string();

    struct VecCase { std::string label; uint32_t D; };
    std::vector<VecCase> cases = {
        {"Qwen2.5-0.5B_D896",  896},
        {"Qwen2.5-3B_D2048",  2048},
        {"Llama-7B_D4096",    4096},
    };

    MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    const uint32_t iters = 200;

    for (const auto& vc : cases) {
        uint32_t num_tiles = vc.D / 32; // [32, D] decode tile vector
        uint32_t tile_bytes = 2048;
        uint32_t vec_bytes = num_tiles * tile_bytes;

        Tensor vec_dev = to_dev_tile(
            dev, std::vector<bfloat16>(static_cast<size_t>(32) * vc.D, bfloat16(1.0f)),
            ttnn::SimpleShape({1, 1, 32, vc.D}), DataType::BFLOAT16, dram_cfg);
        Synchronize(dev);
        uint32_t dram_addr = vec_dev.buffer()->address();

        // 1. Baseline: Every core independently reads [32, D] from DRAM (unicast fan-in storm)
        Program prog_uni = CreateProgram();
        CircularBufferConfig cb_u = CircularBufferConfig(vec_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
                                        .set_page_size(tt::CBIndex::c_0, tile_bytes);
        CreateCircularBuffer(prog_uni, all_range, cb_u);
        auto uk = CreateKernel(prog_uni, k_unicast, all_range,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        for (uint32_t x = 0; x < grid.x; ++x)
            for (uint32_t y = 0; y < grid.y; ++y)
                SetRuntimeArgs(prog_uni, uk, CoreCoord{x, y}, {dram_addr, num_tiles, iters});

        EnqueueProgram(dev->command_queue(), prog_uni, true); // warmup compile
        auto t0 = Clock::now();
        EnqueueProgram(dev->command_queue(), prog_uni, true);
        double uni_us = us_since(t0) / iters;

        // 2. Custom Hardware 2D-Torus NOC0 Multicast (1 DRAM read -> 99/80 cores simultaneously!)
        auto build_mcast_prog = [&](uint32_t n_it) -> Program {
            Program p = CreateProgram();
            CircularBufferConfig cb_m = CircularBufferConfig(vec_bytes, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
                                            .set_page_size(tt::CBIndex::c_0, tile_bytes);
            CreateCircularBuffer(p, all_range, cb_m);
            uint32_t sem_id = CreateSemaphore(p, all_range, 0);

            auto sk = CreateKernel(p, k_sender, sender_core,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
            auto rk = CreateKernel(p, k_receiver, recv_range,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

            SetRuntimeArgs(p, sk, sender_core, {
                dram_addr, num_tiles,
                static_cast<uint32_t>(p_start.x), static_cast<uint32_t>(p_start.y),
                static_cast<uint32_t>(p_end.x), static_cast<uint32_t>(p_end.y),
                num_dests, sem_id, n_it
            });
            for (uint32_t x = 1; x < grid.x; ++x)
                for (uint32_t y = 0; y < grid.y; ++y)
                    SetRuntimeArgs(p, rk, CoreCoord{x, y}, {sem_id, n_it});
            return p;
        };

        Program prog_mc_warm = build_mcast_prog(2);
        EnqueueProgram(dev->command_queue(), prog_mc_warm, true); // warmup kernel compile cache
        Program prog_mc = build_mcast_prog(iters);
        auto t1 = Clock::now();
        EnqueueProgram(dev->command_queue(), prog_mc, true);
        double mcast_us = us_since(t1) / iters;

        double eff_mcast_gbs = (static_cast<double>(vec_bytes) * num_dests / 1e9) / (mcast_us / 1e6);
        double eff_uni_gbs   = (static_cast<double>(vec_bytes) * all_cores_n / 1e9) / (uni_us / 1e6);
        double speedup = uni_us / mcast_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(18) << vc.label
                  << " (" << vec_bytes / 1024 << " KiB)] "
                  << "Unicast(" << all_cores_n << "c)=" << std::fixed << std::setprecision(1) << std::setw(6) << uni_us << " us"
                  << " | HW-Mcast(1->" << num_dests << "c)=" << std::setw(6) << mcast_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | EffBW=" << std::setprecision(1) << eff_mcast_gbs << " GB/s\n";

        csv << card_name << "," << vc.label << "," << vc.D << "," << (vec_bytes / 1024) << ","
            << num_dests << "," << std::fixed << std::setprecision(2) << uni_us << ","
            << mcast_us << "," << std::setprecision(3) << speedup << ","
            << std::setprecision(1) << eff_uni_gbs << "," << eff_mcast_gbs << "\n";

        vec_dev.deallocate(true);
    }
}

static void run_phase2c_fused_add_rmsnorm(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    std::cout << "\n[Phase 2C] Custom RISC-V Fused L1 Residual-Add + RMSNorm (arXiv:2606.09879) vs Unfused ttnn on "
              << card_name << "...\n";

    auto grid = dev->compute_with_storage_grid_size();
    uint32_t total_cores = grid.x * grid.y;
    MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

    std::string k_reader  = std::filesystem::absolute("kernels/fused_add_rmsnorm_reader.cpp").string();
    std::string k_compute = std::filesystem::absolute("kernels/fused_add_rmsnorm_compute.cpp").string();
    std::string k_writer  = std::filesystem::absolute("kernels/fused_add_rmsnorm_writer.cpp").string();

    struct ShapeCase { std::string label; uint32_t M; uint32_t D; };
    std::vector<ShapeCase> cases = {
        {"Qwen2.5-0.5B_Prefill_256x896",   256,  896},
        {"Qwen3-0.6B_Prefill_512x1024",    512, 1024},
        {"Qwen2.5-3B_Prefill_512x2048",    512, 2048},
        {"Qwen2.5-3B_Batch_1024x2048",    1024, 2048},
    };

    const float eps = 1e-6f;
    const uint32_t eps_bits = std::bit_cast<uint32_t>(eps);

    for (const auto& sc : cases) {
        const size_t nelem = static_cast<size_t>(sc.M) * sc.D;
        const uint32_t Mt = sc.M / 32u;
        const uint32_t Kt = sc.D / 32u;

        std::vector<bfloat16> x_v(nelem), r_v(nelem), g_tile_v(static_cast<size_t>(32) * sc.D);
        std::vector<float> g_f32(sc.D), ref_z(nelem), ref_y(nelem);

        for (uint32_t c = 0; c < sc.D; ++c) {
            g_f32[c] = 0.75f + 0.5f * std::sin(static_cast<float>(c) * 0.037f);
            bfloat16 gb(g_f32[c]);
            for (uint32_t rr = 0; rr < 32u; ++rr) g_tile_v[static_cast<size_t>(rr) * sc.D + c] = gb;
        }
        for (uint32_t row = 0; row < sc.M; ++row) {
            double sq_sum = 0.0;
            for (uint32_t c = 0; c < sc.D; ++c) {
                size_t idx = static_cast<size_t>(row) * sc.D + c;
                float xv = 0.9f * std::sin(static_cast<float>(idx) * 0.013f);
                float rv = 0.6f * std::cos(static_cast<float>(idx) * 0.021f);
                x_v[idx] = bfloat16(xv);
                r_v[idx] = bfloat16(rv);
                float zv = x_v[idx].to_float() + r_v[idx].to_float();
                ref_z[idx] = zv;
                sq_sum += static_cast<double>(zv) * zv;
            }
            float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq_sum / sc.D) + eps);
            for (uint32_t c = 0; c < sc.D; ++c) {
                size_t idx = static_cast<size_t>(row) * sc.D + c;
                ref_y[idx] = ref_z[idx] * inv_rms * g_f32[c];
            }
        }

        Tensor x_dev    = to_dev_tile(dev, x_v, ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor r_dev    = to_dev_tile(dev, r_v, ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor g_dev    = to_dev_tile(dev, g_tile_v, ttnn::SimpleShape({1, 1, 32, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor zout_dev = to_dev_tile(dev, std::vector<bfloat16>(nelem, bfloat16(0.0f)),
                                      ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor yout_dev = to_dev_tile(dev, std::vector<bfloat16>(nelem, bfloat16(0.0f)),
                                      ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        // Unfused ttnn::rms_norm expects ROW_MAJOR weight [1, 1, D/32, 32]
        std::vector<uint16_t> g_u16(sc.D);
        for (uint32_t c = 0; c < sc.D; ++c) g_u16[c] = bfloat16(g_f32[c]).to_uint16();
        Tensor g_rm = to_dev_rm_norm(dev, g_u16.data(), sc.D);
        auto ccfg = ttnn::GrayskullComputeKernelConfig{
            .math_fidelity = MathFidelity::HiFi4, .math_approx_mode = false};
        Synchronize(dev);

        // 1. Baseline: Unfused ttnn::add + ttnn::rms_norm
        {
            Tensor z0 = ttnn::add(x_dev, r_dev, DataType::BFLOAT16, dram_cfg);
            Tensor y0 = ttnn::rms_norm(z0, eps, g_rm, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            Synchronize(dev);
            z0.deallocate(true); y0.deallocate(true);
        }
        const int iters = 30;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) {
            Tensor z = ttnn::add(x_dev, r_dev, DataType::BFLOAT16, dram_cfg);
            Tensor y = ttnn::rms_norm(z, eps, g_rm, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            z.deallocate(true); y.deallocate(true);
        }
        Synchronize(dev);
        double unfused_us = us_since(t0) / iters;

        // 2. Custom Bare-Metal RISC-V Single-Pass Fused L1 Residual-Add + RMSNorm
        Program prog = CreateProgram();
        auto [num_cores_used, all_cores, cg1, cg2, nmt1, nmt2] = split_work_to_cores(grid, Mt);

        const uint32_t tile_bytes = 2048u;
        auto make_cb = [&](tt::CBIndex idx, uint32_t n_tiles_cb) {
            CircularBufferConfig cb = CircularBufferConfig(n_tiles_cb * tile_bytes, {{idx, tt::DataFormat::Float16_b}})
                                          .set_page_size(idx, tile_bytes);
            CreateCircularBuffer(prog, all_cores, cb);
        };
        make_cb(tt::CBIndex::c_0, 16);      // X stream (2 x BLOCK=8)
        make_cb(tt::CBIndex::c_1, 16);      // R stream (2 x BLOCK=8)
        make_cb(tt::CBIndex::c_2, Kt);      // Persistent gamma [Kt]
        make_cb(tt::CBIndex::c_3, 1);       // Constant 1/D scaler
        make_cb(tt::CBIndex::c_4, Kt);      // L1 Z = X + R [Kt]
        make_cb(tt::CBIndex::c_5, Kt + 1u); // L1 Z^2 [Kt] + inv_rms [1]
        make_cb(tt::CBIndex::c_6, 16);      // Z_out stream (2 x BLOCK=8)
        make_cb(tt::CBIndex::c_7, 16);      // Y_out stream (2 x BLOCK=8)

        auto r_id = CreateKernel(prog, k_reader, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, k_writer, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, k_compute, all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        const uint32_t inv_d_bf16 = static_cast<uint32_t>(bfloat16(1.0f / static_cast<float>(sc.D)).to_uint16());
        uint32_t mt_off = 0;
        for (uint32_t idx = 0; idx < num_cores_used; ++idx) {
            CoreCoord c = {idx / grid.y, idx % grid.y};
            uint32_t nmt = cg1.contains(c) ? nmt1 : nmt2;
            SetRuntimeArgs(prog, r_id, c, {x_dev.buffer()->address(), g_dev.buffer()->address(),
                                           zout_dev.buffer()->address(), mt_off, nmt, Kt, inv_d_bf16});
            SetRuntimeArgs(prog, c_id, c, {nmt, Kt, eps_bits});
            SetRuntimeArgs(prog, w_id, c, {r_dev.buffer()->address(), yout_dev.buffer()->address(),
                                           mt_off, nmt, Kt});
            mt_off += nmt;
        }

        EnqueueProgram(dev->command_queue(), prog, true);
        auto got_z = read_dev_rows_f32(zout_dev, sc.M, sc.D);
        auto got_y = read_dev_rows_f32(yout_dev, sc.M, sc.D);
        double pcc_z = compute_pcc(ref_z, got_z);
        double pcc_y = compute_pcc(ref_y, got_y);

        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(dev->command_queue(), prog, false);
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        // Effective DRAM traffic: 2 reads (X,R) + 2 writes (Z_out,Y_out) = 4x (vs 6x unfused)
        double tensor_bytes = static_cast<double>(nelem) * 2.0;
        double fused_bw_gbs = (4.0 * tensor_bytes / 1e9) / (fused_us / 1e6);
        double speedup = unfused_us / fused_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(28) << sc.label
                  << " | " << std::setw(3) << num_cores_used << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(7) << unfused_us << " us"
                  << " | FusedL1=" << std::setw(7) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | BW=" << std::setprecision(1) << fused_bw_gbs << " GB/s"
                  << " | PCC_Z=" << std::setprecision(6) << pcc_z
                  << " | PCC_Y=" << pcc_y << "\n";

        csv << card_name << "," << sc.label << "," << sc.M << "," << sc.D << ","
            << num_cores_used << "," << std::fixed << std::setprecision(2) << unfused_us << ","
            << fused_us << "," << std::setprecision(3) << speedup << ","
            << std::setprecision(2) << fused_bw_gbs << "," << std::setprecision(6) << pcc_z << "," << pcc_y << "\n";

        x_dev.deallocate(true); r_dev.deallocate(true); g_dev.deallocate(true);
        zout_dev.deallocate(true); yout_dev.deallocate(true); g_rm.deallocate(true);
    }
}

static void run_phase2d_fused_rmsnorm_gated(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    std::cout << "\n[Phase 2D] Custom RISC-V Fused L1 RMSNormGated (Qwen3.5/Gated DeltaNet, arXiv:2412.06464) on "
              << card_name << "...\n";

    auto grid = dev->compute_with_storage_grid_size();
    uint32_t total_cores = grid.x * grid.y;
    MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

    std::string k_reader  = std::filesystem::absolute("kernels/fused_rmsnorm_gated_reader.cpp").string();
    std::string k_compute = std::filesystem::absolute("kernels/fused_rmsnorm_gated_compute.cpp").string();
    std::string k_writer  = std::filesystem::absolute("kernels/fused_rmsnorm_gated_writer.cpp").string();

    struct ShapeCase { std::string label; uint32_t M; uint32_t D; };
    std::vector<ShapeCase> cases = {
        {"Qwen3.5-4B_HeadNorm_1024x128",  1024,  128}, // 32 heads x 32 seq tokens, hd=128
        {"Qwen3.5-4B_Batch_2048x128",     2048,  128}, // 32 heads x 64 seq tokens, hd=128
        {"DeltaNet_Hidden_512x1024",       512, 1024},
        {"DeltaNet_Hidden_1024x2048",     1024, 2048},
    };

    const float eps = 1e-6f;
    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &eps, sizeof(float));

    for (const auto& sc : cases) {
        const size_t nelem = static_cast<size_t>(sc.M) * sc.D;
        const uint32_t Mt = sc.M / 32u;
        const uint32_t Kt = sc.D / 32u;

        std::vector<bfloat16> y_v(nelem), z_v(nelem), g_tile_v(static_cast<size_t>(32) * sc.D);
        std::vector<float> g_f32(sc.D), ref_out(nelem);
        for (uint32_t c = 0; c < sc.D; ++c) {
            g_f32[c] = 0.85f + 0.3f * std::sin(static_cast<float>(c) * 0.037f);
            bfloat16 gb(g_f32[c]);
            for (uint32_t r = 0; r < 32; ++r) g_tile_v[static_cast<size_t>(r) * sc.D + c] = gb;
        }
        for (uint32_t r = 0; r < sc.M; ++r) {
            double sum_sq = 0.0;
            for (uint32_t c = 0; c < sc.D; ++c) {
                size_t i = static_cast<size_t>(r) * sc.D + c;
                float yv = 0.9f * std::sin(static_cast<float>(i) * 0.0137f + 0.2f);
                float zv = 1.4f * std::cos(static_cast<float>(i) * 0.0193f - 0.1f);
                y_v[i] = bfloat16(yv);
                z_v[i] = bfloat16(zv);
                double yd = static_cast<double>(y_v[i].to_float());
                sum_sq += yd * yd;
            }
            double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(sc.D) + static_cast<double>(eps));
            for (uint32_t c = 0; c < sc.D; ++c) {
                size_t i = static_cast<size_t>(r) * sc.D + c;
                double yd = static_cast<double>(y_v[i].to_float());
                double zd = static_cast<double>(z_v[i].to_float());
                double silu_z = zd / (1.0 + std::exp(-zd));
                ref_out[i] = static_cast<float>(yd * inv_rms * static_cast<double>(g_f32[c]) * silu_z);
            }
        }

        Tensor y_dev   = to_dev_tile(dev, y_v, ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor z_dev   = to_dev_tile(dev, z_v, ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor g_dev   = to_dev_tile(dev, g_tile_v, ttnn::SimpleShape({1, 1, 32, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor out_dev = to_dev_tile(dev, std::vector<bfloat16>(nelem, bfloat16(0.0f)),
                                     ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        std::vector<uint16_t> g_u16(sc.D);
        for (uint32_t c = 0; c < sc.D; ++c) g_u16[c] = bfloat16(g_f32[c]).to_uint16();
        Tensor g_rm = to_dev_rm_norm(dev, g_u16.data(), sc.D);
        auto ccfg = ttnn::GrayskullComputeKernelConfig{
            .math_fidelity = MathFidelity::HiFi4, .math_approx_mode = false};
        Synchronize(dev);

        // 1. Baseline: Unfused ttnn::rms_norm(y, g) + ttnn::silu(z) + ttnn::multiply
        {
            Tensor rn0 = ttnn::rms_norm(y_dev, eps, g_rm, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            Tensor sz0 = ttnn::silu(z_dev, dram_cfg);
            Tensor o0  = ttnn::multiply(rn0, sz0, DataType::BFLOAT16, dram_cfg);
            Synchronize(dev);
            rn0.deallocate(true); sz0.deallocate(true); o0.deallocate(true);
        }
        const int iters = 30;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) {
            Tensor rn = ttnn::rms_norm(y_dev, eps, g_rm, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            Tensor sz = ttnn::silu(z_dev, dram_cfg);
            Tensor o  = ttnn::multiply(rn, sz, DataType::BFLOAT16, dram_cfg);
            rn.deallocate(true); sz.deallocate(true); o.deallocate(true);
        }
        Synchronize(dev);
        double unfused_us = us_since(t0) / iters;

        // 2. Custom Bare-Metal RISC-V Single-Pass Fused L1 RMSNormGated
        Program prog = CreateProgram();
        auto [num_cores_used, all_cores, cg1, cg2, nmt1, nmt2] = split_work_to_cores(grid, Mt);

        const uint32_t tile_bytes = 2048u;
        auto make_cb = [&](tt::CBIndex idx, uint32_t n_tiles_cb) {
            CircularBufferConfig cb = CircularBufferConfig(n_tiles_cb * tile_bytes, {{idx, tt::DataFormat::Float16_b}})
                                          .set_page_size(idx, tile_bytes);
            CreateCircularBuffer(prog, all_cores, cb);
        };
        make_cb(tt::CBIndex::c_0, Kt);      // Y full row [Kt]
        make_cb(tt::CBIndex::c_1, 16);      // Z gate stream (2 x BLOCK=8)
        make_cb(tt::CBIndex::c_2, Kt);      // Persistent gamma [Kt]
        make_cb(tt::CBIndex::c_3, 1);       // Constant 1/D scaler
        make_cb(tt::CBIndex::c_4, Kt);      // Reused L1 row buffer: Y^2 [Kt] -> G*SiLU(Z) [Kt]
        make_cb(tt::CBIndex::c_5, 1);       // Single inv_rms tile [1]
        make_cb(tt::CBIndex::c_6, 16);      // Out stream (2 x BLOCK=8)

        auto r_id = CreateKernel(prog, k_reader, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, k_writer, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, k_compute, all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        const uint32_t inv_d_bf16 = static_cast<uint32_t>(bfloat16(1.0f / static_cast<float>(sc.D)).to_uint16());
        uint32_t mt_off = 0;
        for (uint32_t idx = 0; idx < num_cores_used; ++idx) {
            CoreCoord c = {idx / grid.y, idx % grid.y};
            uint32_t nmt = cg1.contains(c) ? nmt1 : nmt2;
            SetRuntimeArgs(prog, r_id, c, {y_dev.buffer()->address(), g_dev.buffer()->address(),
                                           mt_off, nmt, Kt, inv_d_bf16});
            SetRuntimeArgs(prog, c_id, c, {nmt, Kt, eps_bits});
            SetRuntimeArgs(prog, w_id, c, {z_dev.buffer()->address(), out_dev.buffer()->address(),
                                           mt_off, nmt, Kt});
            mt_off += nmt;
        }

        EnqueueProgram(dev->command_queue(), prog, true);
        auto got_out = read_dev_rows_f32(out_dev, sc.M, sc.D);
        double pcc = compute_pcc(ref_out, got_out);

        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(dev->command_queue(), prog, false);
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        // Effective DRAM traffic: 2 reads (Y, Z) + 1 write (Out) = 3x (vs 7x unfused!)
        double tensor_bytes = static_cast<double>(nelem) * 2.0;
        double fused_bw_gbs = (3.0 * tensor_bytes / 1e9) / (fused_us / 1e6);
        double speedup = unfused_us / fused_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(28) << sc.label
                  << " | " << std::setw(3) << num_cores_used << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(7) << unfused_us << " us"
                  << " | FusedL1=" << std::setw(7) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | BW=" << std::setprecision(1) << fused_bw_gbs << " GB/s"
                  << " | PCC=" << std::setprecision(6) << pcc << "\n";

        csv << card_name << "," << sc.label << "," << sc.M << "," << sc.D << ","
            << num_cores_used << "," << std::fixed << std::setprecision(2) << unfused_us << ","
            << fused_us << "," << std::setprecision(3) << speedup << ","
            << std::setprecision(2) << fused_bw_gbs << "," << std::setprecision(6) << pcc << "\n";

        y_dev.deallocate(true); z_dev.deallocate(true); g_dev.deallocate(true);
        out_dev.deallocate(true); g_rm.deallocate(true);
    }
}

static void run_phase2e_fused_selective_plif(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    std::cout << "\n[Phase 2E] Custom RISC-V Fused L1 SelectivePLIF (NeuronSpark SSM, arXiv:2603.16148) on "
              << card_name << "...\n";

    auto grid = dev->compute_with_storage_grid_size();
    uint32_t total_cores = grid.x * grid.y;
    MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

    std::string k_reader  = std::filesystem::absolute("kernels/fused_selective_plif_reader.cpp").string();
    std::string k_compute = std::filesystem::absolute("kernels/fused_selective_plif_compute.cpp").string();
    std::string k_writer  = std::filesystem::absolute("kernels/fused_selective_plif_writer.cpp").string();

    struct ShapeCase { std::string label; uint32_t M; uint32_t D; };
    std::vector<ShapeCase> cases = {
        {"NeuronSpark-1B_Decode_32x2048",    32, 2048},
        {"NeuronSpark-1B_Prefill_256x2048", 256, 2048},
        {"NeuronSpark-1B_Batch_512x2048",   512, 2048},
    };

    for (const auto& sc : cases) {
        const size_t nelem = static_cast<size_t>(sc.M) * sc.D;
        const uint32_t num_tiles = (sc.M / 32u) * (sc.D / 32u);

        std::vector<bfloat16> vp_v(nelem), it_v(nelem), beta_v(nelem), gain_v(nelem), th_v(nelem);
        std::vector<float> ref_s(nelem), ref_v(nelem);
        for (size_t i = 0; i < nelem; ++i) {
            float vp = 0.6f * std::sin(static_cast<float>(i) * 0.017f) + 0.5f;
            float it = 1.1f * std::cos(static_cast<float>(i) * 0.023f) + 0.4f;
            float bt = 0.75f + 0.20f * std::sin(static_cast<float>(i) * 0.011f);
            float gn = 0.25f + 0.20f * std::cos(static_cast<float>(i) * 0.013f);
            float th = 0.85f + 0.25f * std::sin(static_cast<float>(i) * 0.029f);
            vp_v[i] = bfloat16(vp); it_v[i] = bfloat16(it);
            beta_v[i] = bfloat16(bt); gain_v[i] = bfloat16(gn); th_v[i] = bfloat16(th);
            float vpre = beta_v[i].to_float() * vp_v[i].to_float() + gain_v[i].to_float() * it_v[i].to_float();
            float spk  = (vpre >= th_v[i].to_float()) ? 1.0f : 0.0f;
            ref_s[i] = spk;
            ref_v[i] = vpre - spk * th_v[i].to_float();
        }

        Tensor d_vp   = to_dev_tile(dev, vp_v,   ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor d_it   = to_dev_tile(dev, it_v,   ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor d_beta = to_dev_tile(dev, beta_v, ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor d_gain = to_dev_tile(dev, gain_v, ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor d_th   = to_dev_tile(dev, th_v,   ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor d_sout = to_dev_tile(dev, std::vector<bfloat16>(nelem, bfloat16(0.0f)),
                                    ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor d_vout = to_dev_tile(dev, std::vector<bfloat16>(nelem, bfloat16(0.0f)),
                                    ttnn::SimpleShape({1, 1, sc.M, sc.D}), DataType::BFLOAT16, dram_cfg);
        Synchronize(dev);

        auto run_unf = [&]() {
            Tensor bv = ttnn::multiply(d_beta, d_vp, DataType::BFLOAT16, dram_cfg);
            Tensor gi = ttnn::multiply(d_gain, d_it, DataType::BFLOAT16, dram_cfg);
            Tensor vp = ttnn::add(bv, gi, DataType::BFLOAT16, dram_cfg); bv.deallocate(true); gi.deallocate(true);
            Tensor df = ttnn::subtract(vp, d_th, DataType::BFLOAT16, dram_cfg);
            Tensor sp = ttnn::gez(df, dram_cfg); df.deallocate(true);
            Tensor rs = ttnn::multiply(sp, d_th, DataType::BFLOAT16, dram_cfg);
            Tensor vn = ttnn::subtract(vp, rs, DataType::BFLOAT16, dram_cfg);
            vp.deallocate(true); sp.deallocate(true); rs.deallocate(true); vn.deallocate(true);
        };
        run_unf(); Synchronize(dev);
        const int iters = 30;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) run_unf();
        Synchronize(dev);
        double unfused_us = us_since(t0) / iters;

        Program prog = CreateProgram();
        auto [num_cores_used, all_cores, cg1, cg2, nt1, nt2] = split_work_to_cores(grid, num_tiles);
        const uint32_t tb = 2048u;
        for (uint32_t ci = 0; ci < 8u; ++ci) {
            auto idx = static_cast<tt::CBIndex>(ci);
            CreateCircularBuffer(prog, all_cores,
                CircularBufferConfig(16u * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb));
        }

        auto r_id = CreateKernel(prog, k_reader, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, k_writer, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, k_compute, all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        uint32_t toff = 0;
        for (uint32_t idx = 0; idx < num_cores_used; ++idx) {
            CoreCoord c = {idx / grid.y, idx % grid.y};
            uint32_t nt = cg1.contains(c) ? nt1 : nt2;
            SetRuntimeArgs(prog, r_id, c, {d_vp.buffer()->address(), d_beta.buffer()->address(),
                                           d_gain.buffer()->address(), d_sout.buffer()->address(), toff, nt});
            SetRuntimeArgs(prog, c_id, c, {nt});
            SetRuntimeArgs(prog, w_id, c, {d_it.buffer()->address(), d_th.buffer()->address(),
                                           d_vout.buffer()->address(), toff, nt});
            toff += nt;
        }

        EnqueueProgram(dev->command_queue(), prog, true);
        auto got_s = read_dev_rows_f32(d_sout, sc.M, sc.D);
        auto got_v = read_dev_rows_f32(d_vout, sc.M, sc.D);
        double pcc_s = compute_pcc(ref_s, got_s);
        double pcc_v = compute_pcc(ref_v, got_v);

        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(dev->command_queue(), prog, false);
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        // 5 input + 2 output = 7 BF16 tensors (14 B/elem)
        double fused_bw_gbs = (14.0 * static_cast<double>(nelem) / 1e9) / (fused_us / 1e6);
        double speedup = unfused_us / fused_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(28) << sc.label
                  << " | " << std::setw(3) << num_cores_used << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(7) << unfused_us << " us"
                  << " | FusedL1=" << std::setw(7) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | BW=" << std::setprecision(1) << fused_bw_gbs << " GB/s"
                  << " | PCC_S=" << std::setprecision(6) << pcc_s
                  << " | PCC_V=" << pcc_v << "\n";

        csv << card_name << "," << sc.label << "," << sc.M << "," << sc.D << ","
            << num_cores_used << "," << std::fixed << std::setprecision(2) << unfused_us << ","
            << fused_us << "," << std::setprecision(3) << speedup << ","
            << std::setprecision(2) << fused_bw_gbs << "," << std::setprecision(6) << pcc_s << "," << pcc_v << "\n";

        d_vp.deallocate(true); d_it.deallocate(true); d_beta.deallocate(true);
        d_gain.deallocate(true); d_th.deallocate(true); d_sout.deallocate(true); d_vout.deallocate(true);
    }
}

static void run_phase2f_fused_sram_attention(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    std::cout << "\n[Phase 2F] Custom RISC-V Single-Pass Fused L1 Flash-Attention-in-SRAM (arXiv:2407.13885) on "
              << card_name << "...\n";

    auto grid = dev->compute_with_storage_grid_size();
    uint32_t total_cores = grid.x * grid.y;
    MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

    std::string k_reader  = std::filesystem::absolute("kernels/fused_sram_attention_reader.cpp").string();
    std::string k_compute = std::filesystem::absolute("kernels/fused_sram_attention_compute.cpp").string();
    std::string k_writer  = std::filesystem::absolute("kernels/fused_sram_attention_writer.cpp").string();

    struct AttnCase { std::string label; uint32_t H; uint32_t S; uint32_t D; };
    std::vector<AttnCase> cases = {
        {"Qwen2.5-0.5B_14H_S256_D64",  14, 256,  64},
        {"Qwen3-0.6B_16H_S256_D128",   16, 256, 128},
        {"Qwen2.5-3B_16H_S512_D64",    16, 512,  64},
        {"Llama-7B_32H_S256_D128",     32, 256, 128},
    };

    auto ccfg = ttnn::GrayskullComputeKernelConfig{
        .math_fidelity = MathFidelity::HiFi4, .math_approx_mode = false};

    for (const auto& sc : cases) {
        const uint32_t St = sc.S / 32u;
        const uint32_t Kt = sc.D / 32u;
        const uint32_t total_work = sc.H * St;
        const size_t q_nelem  = static_cast<size_t>(sc.H) * sc.S * sc.D;
        const size_t kt_nelem = static_cast<size_t>(sc.H) * sc.D * sc.S;
        const float scale = 1.0f / std::sqrt(static_cast<float>(sc.D));
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &scale, sizeof(float));

        std::vector<bfloat16> q_v(q_nelem), kt_v(kt_nelem), v_v(q_nelem);
        std::vector<float> ref_out(q_nelem, 0.0f);
        for (uint32_t h = 0; h < sc.H; ++h) {
            const size_t q_off  = static_cast<size_t>(h) * sc.S * sc.D;
            const size_t kt_off = static_cast<size_t>(h) * sc.D * sc.S;
            for (uint32_t i = 0; i < sc.S; ++i) {
                for (uint32_t d = 0; d < sc.D; ++d) {
                    float qx = 0.8f * std::sin(static_cast<float>(h * 13 + i * 7 + d * 3) * 0.031f);
                    float kx = 0.8f * std::cos(static_cast<float>(h * 11 + i * 5 + d * 7) * 0.029f);
                    float vx = 0.7f * std::sin(static_cast<float>(h * 17 + i * 3 + d * 11) * 0.023f);
                    q_v[q_off + i * sc.D + d]  = bfloat16(qx);
                    kt_v[kt_off + d * sc.S + i] = bfloat16(kx);
                    v_v[q_off + i * sc.D + d]  = bfloat16(vx);
                }
            }
            // Exact FP64/FP32 attention golden reference per head
            std::vector<double> sc_row(sc.S);
            for (uint32_t i = 0; i < sc.S; ++i) {
                double rmax = -1e30;
                for (uint32_t j = 0; j < sc.S; ++j) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < sc.D; ++d) {
                        dot += static_cast<double>(q_v[q_off + i * sc.D + d].to_float()) *
                               static_cast<double>(kt_v[kt_off + d * sc.S + j].to_float());
                    }
                    sc_row[j] = dot * static_cast<double>(scale);
                    if (sc_row[j] > rmax) rmax = sc_row[j];
                }
                double sum_e = 0.0;
                for (uint32_t j = 0; j < sc.S; ++j) { sc_row[j] = std::exp(sc_row[j] - rmax); sum_e += sc_row[j]; }
                for (uint32_t d = 0; d < sc.D; ++d) {
                    double acc = 0.0;
                    for (uint32_t j = 0; j < sc.S; ++j) {
                        acc += (sc_row[j] / sum_e) * static_cast<double>(v_v[q_off + j * sc.D + d].to_float());
                    }
                    ref_out[q_off + i * sc.D + d] = static_cast<float>(acc);
                }
            }
        }

        // 4D [1, H, S, D] for unfused ttnn baseline (shares identical tile order with [1, 1, H*S, D]!)
        Tensor d_q_4d  = to_dev_tile(dev, q_v,  ttnn::SimpleShape({1, sc.H, sc.S, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor d_kt_4d = to_dev_tile(dev, kt_v, ttnn::SimpleShape({1, sc.H, sc.D, sc.S}), DataType::BFLOAT16, dram_cfg);
        Tensor d_v_4d  = to_dev_tile(dev, v_v,  ttnn::SimpleShape({1, sc.H, sc.S, sc.D}), DataType::BFLOAT16, dram_cfg);
        Tensor d_out   = to_dev_tile(dev, std::vector<bfloat16>(q_nelem, bfloat16(0.0f)),
                                     ttnn::SimpleShape({1, sc.H, sc.S, sc.D}), DataType::BFLOAT16, dram_cfg);
        Synchronize(dev);

        // 1. Baseline: Unfused ttnn::matmul(Q, K^T) -> scale -> ttnn::softmax -> ttnn::matmul(P, V)
        auto run_unf = [&]() {
            Tensor s1 = ttnn::matmul(d_q_4d, d_kt_4d, false, false, dram_cfg, DataType::BFLOAT16,
                                     std::nullopt, std::nullopt, ccfg);
            Tensor s2 = ttnn::multiply(s1, scale, std::nullopt, dram_cfg); s1.deallocate(true);
            Tensor p  = ttnn::softmax(s2, -1, dram_cfg, ccfg); s2.deallocate(true);
            Tensor o  = ttnn::matmul(p, d_v_4d, false, false, dram_cfg, DataType::BFLOAT16,
                                     std::nullopt, std::nullopt, ccfg); p.deallocate(true);
            o.deallocate(true);
        };
        run_unf(); Synchronize(dev);
        const int iters = 20;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) run_unf();
        Synchronize(dev);
        double unfused_us = us_since(t0) / iters;

        // 2. Custom Bare-Metal RISC-V Single-Pass Fused L1 Flash-Attention-in-SRAM
        Program prog = CreateProgram();
        auto [num_cores_used, all_cores, cg1, cg2, nw1, nw2] = split_work_to_cores(grid, total_work);
        const uint32_t tb = 2048u;
        auto make_cb = [&](tt::CBIndex idx, uint32_t nt) {
            CreateCircularBuffer(prog, all_cores,
                CircularBufferConfig(nt * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb));
        };
        make_cb(tt::CBIndex::c_0, 2 * Kt);   // Q_row [2*Kt] double-buffered (NoC 0 prefetch!)
        make_cb(tt::CBIndex::c_1, Kt * St);  // K^T[head] cached in L1!
        make_cb(tt::CBIndex::c_2, St * Kt);  // V[head] cached in L1!
        make_cb(tt::CBIndex::c_3, 1);        // 1.0f reduction scaler
        make_cb(tt::CBIndex::c_4, St);       // Scores / Probs [St] (100% L1!)
        make_cb(tt::CBIndex::c_5, 1);        // RowMax / InvSum [1]
        make_cb(tt::CBIndex::c_6, St);       // Exp [St]
        make_cb(tt::CBIndex::c_7, 2 * Kt);   // Out_row [2*Kt] double-buffered (NoC 1 drain!)

        auto r_id = CreateKernel(prog, k_reader, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, k_writer, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, k_compute, all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        uint32_t w_off = 0;
        for (uint32_t idx = 0; idx < num_cores_used; ++idx) {
            CoreCoord c = {idx / grid.y, idx % grid.y};
            uint32_t nw = cg1.contains(c) ? nw1 : nw2;
            SetRuntimeArgs(prog, r_id, c, {d_q_4d.buffer()->address(), d_kt_4d.buffer()->address(),
                                           w_off, nw, St, Kt});
            SetRuntimeArgs(prog, c_id, c, {w_off, nw, St, Kt, scale_bits});
            SetRuntimeArgs(prog, w_id, c, {d_v_4d.buffer()->address(), d_out.buffer()->address(),
                                           w_off, nw, St, Kt});
            w_off += nw;
        }

        EnqueueProgram(dev->command_queue(), prog, true);
        auto got_out = read_dev_rows_f32(d_out, sc.H * sc.S, sc.D);
        double pcc = compute_pcc(ref_out, got_out);

        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(dev->command_queue(), prog, false);
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        // Effective FLOPs: 2 * H * S * S * D (QK^T) + 2 * H * S * S * D (P@V) = 4 * H * S^2 * D
        double gflops = (4.0 * sc.H * sc.S * sc.S * sc.D / 1e9) / (fused_us / 1e6);
        double speedup = unfused_us / fused_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(26) << sc.label
                  << " | " << std::setw(3) << num_cores_used << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(7) << unfused_us << " us"
                  << " | FusedSRAM=" << std::setw(7) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | " << std::setprecision(0) << gflops << " GF/s"
                  << " | PCC=" << std::setprecision(6) << pcc << "\n";

        csv << card_name << "," << sc.label << "," << sc.H << "," << sc.S << "," << sc.D << ","
            << num_cores_used << "," << std::fixed << std::setprecision(2) << unfused_us << ","
            << fused_us << "," << std::setprecision(3) << speedup << ","
            << std::setprecision(1) << gflops << "," << std::setprecision(6) << pcc << "\n";

        d_q_4d.deallocate(true); d_kt_4d.deallocate(true); d_v_4d.deallocate(true); d_out.deallocate(true);
    }
}

static void run_phase2g_fused_bitnet158_linear(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    std::cout << "\n[Phase 2G] Custom RISC-V Fused L1 1.58-Bit Ternary BitNet Linear (8x Weight Compression, arXiv:2610.34824 / 2609.16338) on " << card_name << "...\n";

    auto grid = dev->compute_with_storage_grid_size();
    uint32_t total_cores = grid.x * grid.y;
    MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    auto ccfg_bf16 = gs_compute_cfg(MathFidelity::HiFi2);

    std::string k_reader  = std::filesystem::absolute("kernels/fused_bitnet158_linear_reader.cpp").string();
    std::string k_compute = std::filesystem::absolute("kernels/fused_bitnet158_linear_compute.cpp").string();
    std::string k_writer  = std::filesystem::absolute("kernels/fused_bitnet158_linear_writer.cpp").string();

    struct ShapeCase { std::string label; uint32_t M; uint32_t K; uint32_t N; };
    std::vector<ShapeCase> cases = {
        {"BitNet-2B4T_Decode_32x2048x2048",   32, 2048, 2048},
        {"BitNet-2B4T_FFN_32x2048x5632",      32, 2048, 5632},
        {"BitNet-2B4T_Prefill_128x2048x2048", 128, 2048, 2048},
        {"BitNet-2B4T_Batch_256x2048x4096",   256, 2048, 4096},
    };

    const float gamma = 0.0625f; // Per-tensor BitNet b1.58 dequant scale
    const uint32_t gamma_bits = std::bit_cast<uint32_t>(gamma);

    for (const auto& sc : cases) {
        const uint32_t Mt = sc.M / 32u;
        const uint32_t Kt = sc.K / 32u;
        const uint32_t Nt = sc.N / 32u;

        // Deterministic activation X and ternary weight matrix W in {-1, 0, +1} (~50% zeros like BITCOS!)
        std::vector<bfloat16> x_v(static_cast<size_t>(sc.M) * sc.K);
        std::vector<bfloat16> w_bf16(static_cast<size_t>(sc.K) * sc.N);
        std::vector<int8_t>   w_tern(static_cast<size_t>(sc.K) * sc.N);
        for (size_t i = 0; i < x_v.size(); ++i) {
            x_v[i] = bfloat16(0.75f * std::sin(static_cast<float>(i % 4099u) * 0.0173f));
        }
        for (size_t i = 0; i < w_tern.size(); ++i) {
            uint32_t h = static_cast<uint32_t>((i * 2654435761u) >> 30);
            int8_t tw = (h == 1u) ? 1 : ((h == 2u) ? -1 : 0); // 50% zeros, 25% +1, 25% -1
            w_tern[i] = tw;
            w_bf16[i] = bfloat16(static_cast<float>(tw));
        }

        // Pack ternary W into exact Grayskull 4-face 32x32 tiles (256 B/tile = 8.0x DRAM compression!)
        constexpr uint32_t PACKED_WORDS = 64u;
        constexpr uint32_t PACKED_TILE_BYTES = 256u;
        const uint32_t num_w_tiles = Kt * Nt;
        std::vector<uint32_t> w_packed(static_cast<size_t>(num_w_tiles) * PACKED_WORDS, 0u);
        for (uint32_t kt = 0; kt < Kt; ++kt) {
            for (uint32_t nt = 0; nt < Nt; ++nt) {
                uint32_t* dst_tile = w_packed.data() + static_cast<size_t>(kt * Nt + nt) * PACKED_WORDS;
                for (uint32_t r = 0; r < 32u; ++r) {
                    const size_t row_off = static_cast<size_t>(kt * 32u + r) * sc.N + nt * 32u;
                    for (uint32_t c = 0; c < 32u; ++c) {
                        int8_t tw = w_tern[row_off + c];
                        uint32_t code = (tw > 0) ? 1u : ((tw < 0) ? 2u : 0u);
                        uint32_t face = ((r >= 16u) ? 2u : 0u) + ((c >= 16u) ? 1u : 0u);
                        uint32_t flat = face * 256u + (r & 15u) * 16u + (c & 15u);
                        dst_tile[flat >> 4] |= (code << ((flat & 15u) * 2u));
                    }
                }
            }
        }

        // Exact FP32 golden reference for first min(M, 32) rows (exact check) + full matrix for PCC
        std::vector<float> ref_y(static_cast<size_t>(sc.M) * sc.N, 0.0f);
        for (uint32_t m = 0; m < sc.M; ++m) {
            const bfloat16* xr = x_v.data() + static_cast<size_t>(m) * sc.K;
            float* yr = ref_y.data() + static_cast<size_t>(m) * sc.N;
            for (uint32_t k = 0; k < sc.K; ++k) {
                float xv = xr[k].to_float();
                const int8_t* wr = w_tern.data() + static_cast<size_t>(k) * sc.N;
                for (uint32_t n = 0; n < sc.N; ++n) {
                    if (wr[n] > 0) yr[n] += xv;
                    else if (wr[n] < 0) yr[n] -= xv;
                }
            }
            for (uint32_t n = 0; n < sc.N; ++n) yr[n] *= gamma;
        }

        Tensor d_x      = to_dev_tile(dev, x_v,    ttnn::SimpleShape({1, 1, sc.M, sc.K}), DataType::BFLOAT16, dram_cfg);
        Tensor d_w_bf16 = to_dev_tile(dev, w_bf16, ttnn::SimpleShape({1, 1, sc.K, sc.N}), DataType::BFLOAT16, dram_cfg);
        Tensor d_y      = to_dev_tile(dev, std::vector<bfloat16>(static_cast<size_t>(sc.M) * sc.N, bfloat16(0.0f)),
                                      ttnn::SimpleShape({1, 1, sc.M, sc.N}), DataType::BFLOAT16, dram_cfg);

        // Allocate raw DRAM buffer for 2-bit packed ternary tiles (256B page = 8.0x smaller than BF16!)
        auto b_wpack = CreateBuffer(InterleavedBufferConfig{
            .device = dev,
            .size = static_cast<uint64_t>(num_w_tiles) * PACKED_TILE_BYTES,
            .page_size = PACKED_TILE_BYTES,
            .buffer_type = BufferType::DRAM
        });
        EnqueueWriteBuffer(dev->command_queue(), b_wpack, w_packed.data(), true);
        Synchronize(dev);

        // 1. Baseline: Unfused BF16 ttnn::matmul + gamma multiply
        auto run_unf = [&]() {
            Tensor o1 = ttnn::matmul(d_x, d_w_bf16, false, false, dram_cfg, DataType::BFLOAT16,
                                     std::nullopt, std::nullopt, ccfg_bf16);
            Tensor o2 = ttnn::multiply(o1, gamma, std::nullopt, dram_cfg);
            o1.deallocate(true); o2.deallocate(true);
        };
        run_unf(); Synchronize(dev);
        const int iters = 20;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) run_unf();
        Synchronize(dev);
        double unfused_us = us_since(t0) / iters;

        // 2. Custom Bare-Metal RISC-V Fused 1.58-Bit Ternary Linear v2:
        //    Weight-Stationary BM-Amortized Partitioning!
        //    Maximizes N-parallelism across all 108/88 cores and keeps up to BM=8 rows
        //    per core so every unpacked ternary weight tile is reused across ALL BM rows!
        struct Work2D { uint32_t cx, cy, s_mt, n_mt, s_nt, n_nt; };
        std::vector<Work2D> work;
        uint32_t n_groups = std::min(Nt, total_cores);
        uint32_t m_groups = std::min(Mt, std::max(1u, total_cores / n_groups));
        uint32_t max_mt_core = (Mt + m_groups - 1u) / m_groups;
        uint32_t BM = std::min(max_mt_core, 8u);
        uint32_t BN = std::max(1u, 8u / BM);
        uint32_t core_idx = 0;
        for (uint32_t mg = 0; mg < m_groups; ++mg) {
            uint32_t s_mt = (mg * Mt) / m_groups;
            uint32_t e_mt = ((mg + 1u) * Mt) / m_groups;
            if (e_mt <= s_mt) continue;
            for (uint32_t ng = 0; ng < n_groups; ++ng) {
                uint32_t s_nt = (ng * Nt) / n_groups;
                uint32_t e_nt = ((ng + 1u) * Nt) / n_groups;
                if (e_nt <= s_nt || core_idx >= total_cores) continue;
                const uint32_t gy = static_cast<uint32_t>(grid.y);
                work.push_back({core_idx / gy, core_idx % gy, s_mt, e_mt - s_mt, s_nt, e_nt - s_nt});
                ++core_idx;
            }
        }

        Program prog = CreateProgram();
        std::vector<CoreRange> crs;
        crs.reserve(work.size());
        for (const auto& w : work) crs.emplace_back(CoreCoord{w.cx, w.cy}, CoreCoord{w.cx, w.cy});
        CoreRangeSet all_cores(crs);

        // Total L1 SRAM = ONLY 100 KB / 1024 KB (works for arbitrary K & M!)
        const uint32_t tb = 2048u;
        CreateCircularBuffer(prog, all_cores,
            CircularBufferConfig(16u * tb, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_0, tb));
        CreateCircularBuffer(prog, all_cores,
            CircularBufferConfig(16u * tb, {{tt::CBIndex::c_1, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_1, tb));
        CreateCircularBuffer(prog, all_cores,
            CircularBufferConfig(16u * tb, {{tt::CBIndex::c_2, tt::DataFormat::Float16_b}}).set_page_size(tt::CBIndex::c_2, tb));
        CreateCircularBuffer(prog, all_cores,
            CircularBufferConfig(16u * PACKED_TILE_BYTES, {{tt::CBIndex::c_3, tt::DataFormat::RawUInt32}}).set_page_size(tt::CBIndex::c_3, PACKED_TILE_BYTES));

        auto r_id = CreateKernel(prog, k_reader, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, k_writer, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        // LoFi is 100% exact on ternary weights {-1, 0, +1} (exact 1-bit BF16 mantissa!)
        auto c_id = CreateKernel(prog, k_compute, all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::LoFi, .fp32_dest_acc_en = false, .math_approx_mode = false});

        for (const auto& w : work) {
            CoreCoord c{w.cx, w.cy};
            SetRuntimeArgs(prog, r_id, c, {d_x.buffer()->address(), d_y.buffer()->address(),
                                           w.s_mt, w.n_mt, Kt, Nt, w.s_nt, w.n_nt, BM, BN});
            SetRuntimeArgs(prog, w_id, c, {b_wpack->address(), w.n_mt, Kt, Nt, w.s_nt, w.n_nt, BM, BN});
            SetRuntimeArgs(prog, c_id, c, {w.n_mt, Kt, w.n_nt, BM, BN, gamma_bits});
        }

        EnqueueProgram(dev->command_queue(), prog, true);
        auto got_y = read_dev_rows_f32(d_y, sc.M, sc.N);
        double pcc = compute_pcc(ref_y, got_y);

        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(dev->command_queue(), prog, false);
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        double gflops = (2.0 * sc.M * sc.K * sc.N / 1e9) / (fused_us / 1e6);
        double speedup = unfused_us / fused_us;
        double w_bf16_mb = (2.0 * sc.K * sc.N) / (1024.0 * 1024.0);
        double w_pack_mb = (0.25 * sc.K * sc.N) / (1024.0 * 1024.0);

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(31) << sc.label
                  << " | " << std::setw(3) << work.size() << "/" << total_cores << "c] "
                  << "BF16=" << std::fixed << std::setprecision(1) << std::setw(7) << unfused_us << " us"
                  << " | BitNet1.58=" << std::setw(7) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | W=" << std::setprecision(2) << w_pack_mb << "/" << w_bf16_mb << "MB (8x)"
                  << " | " << std::setprecision(0) << gflops << " GF/s"
                  << " | PCC=" << std::setprecision(6) << pcc << "\n";

        csv << card_name << "," << sc.label << "," << sc.M << "," << sc.K << "," << sc.N << ","
            << work.size() << "," << std::fixed << std::setprecision(2) << unfused_us << ","
            << fused_us << "," << std::setprecision(3) << speedup << ","
            << std::setprecision(1) << gflops << "," << std::setprecision(6) << pcc << "\n";

        d_x.deallocate(true); d_w_bf16.deallocate(true); d_y.deallocate(true);
    }
}

static void run_phase2h_fused_mamba2_ssd(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    std::cout << "\n[Phase 2H] Custom RISC-V Fused L1 Mamba-2 / Gated-DeltaNet SSD Recurrent Step (arXiv:2612.39043 / 2608.21952) on " << card_name << "...\n";

    auto grid = dev->compute_with_storage_grid_size();
    uint32_t total_cores = grid.x * grid.y;
    MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

    std::string k_reader  = std::filesystem::absolute("kernels/fused_mamba2_ssd_reader.cpp").string();
    std::string k_compute = std::filesystem::absolute("kernels/fused_mamba2_ssd_compute.cpp").string();
    std::string k_writer  = std::filesystem::absolute("kernels/fused_mamba2_ssd_writer.cpp").string();

    struct ShapeCase { std::string label; uint32_t M; uint32_t N; };
    std::vector<ShapeCase> cases = {
        {"Mamba2-2.7B_Decode_64x2048",    64, 2048},
        {"Mamba2-2.7B_State_256x2048",   256, 2048},
        {"DeltaNet-4B_State_512x2048",   512, 2048},
        {"Mamba2-8B_Batch_1024x2048",   1024, 2048},
    };

    const float d_skip = 0.25f;
    const uint32_t d_skip_bits = std::bit_cast<uint32_t>(d_skip);

    for (const auto& sc : cases) {
        size_t nelem = static_cast<size_t>(sc.M) * sc.N;
        uint32_t num_tiles = (sc.M / 32u) * (sc.N / 32u);

        std::vector<bfloat16> hp_v(nelem), g_v(nelem), bx_v(nelem), c_v(nelem), x_v(nelem), z_v(nelem);
        std::vector<float> ref_h(nelem), ref_y(nelem);
        for (size_t i = 0; i < nelem; ++i) {
            float hp = 0.6f * std::sin(static_cast<float>(i % 4099u) * 0.013f);
            float g  = -0.5f - 0.45f * std::cos(static_cast<float>(i % 3571u) * 0.017f); // g in [-0.95, -0.05]
            float bx = 0.5f * std::cos(static_cast<float>(i % 2999u) * 0.019f);
            float cv = 0.7f * std::sin(static_cast<float>(i % 2657u) * 0.023f);
            float xv = 0.8f * std::cos(static_cast<float>(i % 2203u) * 0.011f);
            float zv = 1.2f * std::sin(static_cast<float>(i % 1997u) * 0.029f);
            hp_v[i] = bfloat16(hp); g_v[i] = bfloat16(g); bx_v[i] = bfloat16(bx);
            c_v[i]  = bfloat16(cv); x_v[i] = bfloat16(xv); z_v[i] = bfloat16(zv);

            float hn = std::exp(g) * hp + bx;
            float sz = zv / (1.0f + std::exp(-zv));
            ref_h[i] = hn;
            ref_y[i] = sz * (cv * hn + d_skip * xv);
        }

        ttnn::SimpleShape sh({1, 1, sc.M, sc.N});
        Tensor d_hp = to_dev_tile(dev, hp_v, sh, DataType::BFLOAT16, dram_cfg);
        Tensor d_g  = to_dev_tile(dev, g_v,  sh, DataType::BFLOAT16, dram_cfg);
        Tensor d_bx = to_dev_tile(dev, bx_v, sh, DataType::BFLOAT16, dram_cfg);
        Tensor d_c  = to_dev_tile(dev, c_v,  sh, DataType::BFLOAT16, dram_cfg);
        Tensor d_x  = to_dev_tile(dev, x_v,  sh, DataType::BFLOAT16, dram_cfg);
        Tensor d_z  = to_dev_tile(dev, z_v,  sh, DataType::BFLOAT16, dram_cfg);
        Tensor d_hn = to_dev_tile(dev, std::vector<bfloat16>(nelem, bfloat16(0.0f)), sh, DataType::BFLOAT16, dram_cfg);
        Tensor d_y  = to_dev_tile(dev, std::vector<bfloat16>(nelem, bfloat16(0.0f)), sh, DataType::BFLOAT16, dram_cfg);
        Synchronize(dev);

        // 1. Baseline: Unfused 9-op ttnn Mamba-2 SSD recurrence + gated readout
        auto run_unf = [&]() {
            Tensor a   = ttnn::exp(d_g, false, dram_cfg);
            Tensor ah  = ttnn::multiply(a, d_hp, std::nullopt, dram_cfg); a.deallocate(true);
            Tensor hn  = ttnn::add(ah, d_bx, std::nullopt, dram_cfg); ah.deallocate(true);
            Tensor ch  = ttnn::multiply(d_c, hn, std::nullopt, dram_cfg); hn.deallocate(true);
            Tensor dx  = ttnn::multiply(d_x, d_skip, std::nullopt, dram_cfg);
            Tensor rd  = ttnn::add(ch, dx, std::nullopt, dram_cfg); ch.deallocate(true); dx.deallocate(true);
            Tensor sz  = ttnn::silu(d_z, dram_cfg);
            Tensor yo  = ttnn::multiply(sz, rd, std::nullopt, dram_cfg); sz.deallocate(true); rd.deallocate(true);
            yo.deallocate(true);
        };
        run_unf(); Synchronize(dev);
        const int iters = 20;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) run_unf();
        Synchronize(dev);
        double unfused_us = us_since(t0) / iters;

        // 2. Custom Bare-Metal RISC-V Single-Pass Fused L1 Mamba-2 SSD (9 contiguous CBs!)
        Program prog = CreateProgram();
        auto [nc, all_cores, cg1, cg2, nt1, nt2] = split_work_to_cores(grid, num_tiles);
        const uint32_t tb = 2048u;
        for (uint32_t ci = 0; ci < 9u; ++ci) {
            auto idx = static_cast<tt::CBIndex>(ci);
            CreateCircularBuffer(prog, all_cores,
                CircularBufferConfig(16u * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb));
        }
        auto r_id = CreateKernel(prog, k_reader, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, k_writer, all_cores,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, k_compute, all_cores,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        uint32_t toff = 0;
        const uint32_t gy = static_cast<uint32_t>(grid.y);
        for (uint32_t i = 0; i < nc; ++i) {
            CoreCoord c{i / gy, i % gy};
            uint32_t nt = cg1.contains(c) ? nt1 : nt2;
            SetRuntimeArgs(prog, r_id, c, {d_hp.buffer()->address(), d_g.buffer()->address(),
                                           d_bx.buffer()->address(), d_hn.buffer()->address(), toff, nt});
            SetRuntimeArgs(prog, c_id, c, {nt, d_skip_bits});
            SetRuntimeArgs(prog, w_id, c, {d_c.buffer()->address(), d_x.buffer()->address(),
                                           d_z.buffer()->address(), d_y.buffer()->address(), toff, nt});
            toff += nt;
        }

        EnqueueProgram(dev->command_queue(), prog, true);
        auto got_h = read_dev_rows_f32(d_hn, sc.M, sc.N);
        auto got_y = read_dev_rows_f32(d_y,  sc.M, sc.N);
        double pcc_h = compute_pcc(ref_h, got_h);
        double pcc_y = compute_pcc(ref_y, got_y);

        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(dev->command_queue(), prog, false);
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        // 6 inputs + 2 outputs = 8 BF16 tensors (16 bytes/elem)
        double bw_gbs = (16.0 * nelem / 1e9) / (fused_us / 1e6);
        double speedup = unfused_us / fused_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(26) << sc.label
                  << " | " << std::setw(3) << nc << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(7) << unfused_us << " us"
                  << " | FusedL1=" << std::setw(7) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | BW=" << std::setprecision(1) << bw_gbs << " GB/s"
                  << " | PCC_H=" << std::setprecision(6) << pcc_h
                  << " | PCC_Y=" << pcc_y << "\n";

        csv << card_name << "," << sc.label << "," << sc.M << "," << sc.N << "," << nc << ","
            << std::fixed << std::setprecision(2) << unfused_us << "," << fused_us << ","
            << std::setprecision(3) << speedup << "," << std::setprecision(1) << bw_gbs << ","
            << std::setprecision(6) << pcc_h << "," << pcc_y << "\n";

        d_hp.deallocate(true); d_g.deallocate(true); d_bx.deallocate(true); d_c.deallocate(true);
        d_x.deallocate(true);  d_z.deallocate(true); d_hn.deallocate(true); d_y.deallocate(true);
    }
}

// ============================================================================
// PHASE 2I: Single-Pass Fused L1 QK-RMSNorm + RoPE (Qwen3 / DeepSeek-V3 / FlashMLA)
// Refactors RedFuser (arXiv:2603.10026) & FlashMLA QK-Norm+RoPE SRAM Fusion.
// Eliminates rotate_half DRAM round-trip & RV32I sign-XOR loops by fusing all 9 ops
// (RMSNorm + zero-copy cross-half RoPE) inside L1 SRAM across 9 contiguous CBs!
// ============================================================================
static void run_phase2i_fused_qknorm_rope(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    auto grid = dev->compute_with_storage_grid_size();
    const uint32_t gx = static_cast<uint32_t>(grid.x);
    const uint32_t gy = static_cast<uint32_t>(grid.y);
    const uint32_t total_cores = gx * gy;

    std::cout << "\n--- Phase 2I: Fused L1 QK-RMSNorm + RoPE (arXiv:2603.10026 / FlashMLA) ["
              << card_name << ", " << total_cores << " cores] ---\n";

    struct ShapeCfg { const char* label; uint32_t M; uint32_t D; uint32_t seq_S; };
    const ShapeCfg shapes[] = {
        {"Qwen3-0.6B QK 16H S64 D64",   1024,  64,  64},
        {"Qwen3-8B QK 32H S128 D128",   4096, 128, 128},
        {"Qwen3-8B QK 32H S256 D128",   8192, 128, 256},
        {"DeepSeek-MLA 16H S256 D256",  4096, 256, 256},
    };

    const float eps = 1e-6f;
    const uint32_t eps_bits = std::bit_cast<uint32_t>(eps);

    for (const auto& sc : shapes) {
        const uint32_t Mt = sc.M / 32u;
        const uint32_t Kt = sc.D / 32u;
        const uint32_t cos_mod_mt = sc.seq_S / 32u;
        const size_t nelem = static_cast<size_t>(sc.M) * sc.D;
        const size_t cos_elem = static_cast<size_t>(sc.seq_S) * sc.D;

        std::mt19937 rng(700u + sc.M + sc.D);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> X(nelem), G(sc.D), Cos(cos_elem), Sin(cos_elem), ref_out(nelem);
        for (float& v : X) v = nd(rng);
        for (uint32_t c = 0; c < sc.D; ++c) G[c] = 0.85f + 0.30f * std::sin(static_cast<float>(c) * 0.13f);
        for (uint32_t s = 0; s < sc.seq_S; ++s) {
            for (uint32_t c = 0; c < sc.D / 2u; ++c) {
                double freq = 1.0 / std::pow(10000.0, (2.0 * c) / static_cast<double>(sc.D));
                double ang  = static_cast<double>(s) * freq;
                float cv = static_cast<float>(std::cos(ang));
                float sv = static_cast<float>(std::sin(ang));
                Cos[static_cast<size_t>(s) * sc.D + c]              = cv;
                Cos[static_cast<size_t>(s) * sc.D + c + sc.D / 2u]  = cv;
                Sin[static_cast<size_t>(s) * sc.D + c]              = sv;
                Sin[static_cast<size_t>(s) * sc.D + c + sc.D / 2u]  = sv;
            }
        }
        // Exact FP32 reference: RMSNorm(X, G, eps) -> RoPE(X_norm, Cos, Sin)
        std::vector<float> xn(sc.D);
        for (uint32_t r = 0; r < sc.M; ++r) {
            const float* xr = X.data() + static_cast<size_t>(r) * sc.D;
            double sq = 0.0;
            for (uint32_t c = 0; c < sc.D; ++c) sq += static_cast<double>(xr[c]) * xr[c];
            float inv = static_cast<float>(1.0 / std::sqrt(sq / sc.D + eps));
            for (uint32_t c = 0; c < sc.D; ++c) xn[c] = xr[c] * inv * G[c];
            const uint32_t sr = r % sc.seq_S;
            const float* cr = Cos.data() + static_cast<size_t>(sr) * sc.D;
            const float* srp = Sin.data() + static_cast<size_t>(sr) * sc.D;
            float* orow = ref_out.data() + static_cast<size_t>(r) * sc.D;
            const uint32_t h = sc.D / 2u;
            for (uint32_t c = 0; c < h; ++c) {
                orow[c]     = xn[c] * cr[c] - xn[c + h] * srp[c];
                orow[c + h] = xn[c + h] * cr[c + h] + xn[c] * srp[c + h];
            }
        }

        // Tile-replicated gamma [32, D] and full-M Cos/Sin for unfused baseline
        std::vector<float> G_tile(32u * sc.D, 0.0f);
        for (uint32_t r = 0; r < 32u; ++r)
            for (uint32_t c = 0; c < sc.D; ++c) G_tile[r * sc.D + c] = G[c];

        std::vector<float> Cos_full(nelem), Sin_full(nelem), X_rot_dummy(nelem, 0.0f);
        for (uint32_t r = 0; r < sc.M; ++r) {
            const uint32_t sr = r % sc.seq_S;
            std::memcpy(Cos_full.data() + static_cast<size_t>(r) * sc.D,
                        Cos.data() + static_cast<size_t>(sr) * sc.D, sc.D * sizeof(float));
            std::memcpy(Sin_full.data() + static_cast<size_t>(r) * sc.D,
                        Sin.data() + static_cast<size_t>(sr) * sc.D, sc.D * sizeof(float));
        }

        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        auto mk_dev = [&](const std::vector<float>& vals, uint32_t R, uint32_t C) {
            std::vector<bfloat16> bv(vals.size());
            for (size_t i = 0; i < vals.size(); ++i) bv[i] = bfloat16(vals[i]);
            return to_dev_tile(dev, bv, ttnn::SimpleShape({1, 1, R, C}), DataType::BFLOAT16, dram_cfg);
        };
        std::vector<uint16_t> g_u16(sc.D);
        for (uint32_t c = 0; c < sc.D; ++c) g_u16[c] = bfloat16(G[c]).to_uint16();

        Tensor d_x        = mk_dev(X, sc.M, sc.D);
        Tensor d_g        = mk_dev(G_tile, 32u, sc.D);
        Tensor d_cos_s    = mk_dev(Cos, sc.seq_S, sc.D);
        Tensor d_sin_s    = mk_dev(Sin, sc.seq_S, sc.D);
        Tensor d_cos_full = mk_dev(Cos_full, sc.M, sc.D);
        Tensor d_sin_full = mk_dev(Sin_full, sc.M, sc.D);
        Tensor d_out      = mk_dev(std::vector<float>(nelem, 0.0f), sc.M, sc.D);
        Tensor d_g_rm     = to_dev_rm_norm(dev, g_u16.data(), sc.D);
        auto ccfg = ttnn::GrayskullComputeKernelConfig{
            .math_fidelity = MathFidelity::HiFi4, .math_approx_mode = false};
        Synchronize(dev);

        // Unfused TTNN baseline: rms_norm + 2 muls + neg + add (even EXCLUDING rotate_half slice/concat!)
        auto run_unfused = [&]() {
            auto xn_t = ttnn::rms_norm(d_x, eps, d_g_rm, std::nullopt, std::nullopt, dram_cfg, std::nullopt, ccfg);
            auto t1   = ttnn::multiply(xn_t, d_cos_full, DataType::BFLOAT16, dram_cfg);
            auto t2   = ttnn::neg(xn_t, dram_cfg);
            auto t3   = ttnn::multiply(t2, d_sin_full, DataType::BFLOAT16, dram_cfg);
            auto t4   = ttnn::add(t1, t3, DataType::BFLOAT16, dram_cfg);
            xn_t.deallocate(true); t1.deallocate(true); t2.deallocate(true);
            t3.deallocate(true); t4.deallocate(true);
        };
        run_unfused();
        Finish(dev->command_queue());
        const int iters = 20;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) run_unfused();
        Finish(dev->command_queue());
        double unfused_us = us_since(t0) / iters;

        // Build Custom Fused L1 QK-RMSNorm + RoPE Program (9 contiguous CBs: CB0..CB8)
        auto [nc, all_c, cg1, cg2, mt1, mt2] = split_work_to_cores(grid, Mt);
        Program prog = CreateProgram();
        const uint32_t tb = 2048u;
        const uint32_t cb_tiles[9] = {2u * Kt, 2u * Kt, 2u * Kt, Kt, 1u, 2u * Kt, 2u, 2u * Kt, 2u * Kt};
        for (uint32_t ci = 0; ci < 9u; ++ci) {
            auto idx = static_cast<tt::CBIndex>(ci);
            CreateCircularBuffer(prog, all_c,
                CircularBufferConfig(cb_tiles[ci] * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb));
        }

        auto r_id = CreateKernel(prog, "kernels/fused_qknorm_rope_reader.cpp", all_c,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, "kernels/fused_qknorm_rope_writer.cpp", all_c,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, "kernels/fused_qknorm_rope_compute.cpp", all_c,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        const uint16_t inv_d_bf16 = bfloat16(1.0f / static_cast<float>(sc.D)).to_uint16();
        const uint32_t inv_d_packed = (static_cast<uint32_t>(inv_d_bf16) << 16) | inv_d_bf16;

        uint32_t moff = 0;
        for (uint32_t i = 0; i < nc; ++i) {
            CoreCoord c{i / gy, i % gy};
            uint32_t nm = cg1.contains(c) ? mt1 : mt2;
            uint32_t start_cos_m = moff % cos_mod_mt;
            SetRuntimeArgs(prog, r_id, c, {d_x.buffer()->address(), d_cos_s.buffer()->address(),
                                           d_g.buffer()->address(), moff, nm, Kt, cos_mod_mt, start_cos_m, inv_d_packed});
            SetRuntimeArgs(prog, w_id, c, {d_sin_s.buffer()->address(), d_out.buffer()->address(),
                                           moff, nm, Kt, cos_mod_mt, start_cos_m});
            SetRuntimeArgs(prog, c_id, c, {nm, Kt, eps_bits});
            moff += nm;
        }

        EnqueueProgram(dev->command_queue(), prog, true);
        auto got = read_dev_rows_f32(d_out, sc.M, sc.D);
        double pcc = compute_pcc(ref_out, got);

        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(dev->command_queue(), prog, false);
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        // Effective DRAM bytes: read X + Cos + Sin + write Out = 8 bytes/elem (Gamma/Scaler amortized)
        double bw_gbs = (8.0 * nelem / 1e9) / (fused_us / 1e6);
        double speedup = unfused_us / fused_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(28) << sc.label
                  << " | " << std::setw(3) << nc << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(7) << unfused_us << " us"
                  << " | FusedL1=" << std::setw(7) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | BW=" << std::setprecision(1) << bw_gbs << " GB/s"
                  << " | PCC=" << std::setprecision(6) << pcc << "\n";

        csv << card_name << "," << sc.label << "," << sc.M << "," << sc.D << "," << sc.seq_S << ","
            << nc << "," << std::fixed << std::setprecision(2) << unfused_us << "," << fused_us << ","
            << std::setprecision(3) << speedup << "," << std::setprecision(1) << bw_gbs << ","
            << std::setprecision(6) << pcc << "\n";

        d_x.deallocate(true); d_g.deallocate(true); d_cos_s.deallocate(true); d_sin_s.deallocate(true);
        d_cos_full.deallocate(true); d_sin_full.deallocate(true); d_out.deallocate(true); d_g_rm.deallocate(true);
    }
}

// ============================================================================
// PHASE 2J: Hybrid TRISC (Softmax) + NCRISC RV32I (Exact BF16 Top-8) MoE Router
// Refactors RedFuser (arXiv:2603.10026) & Mega-Gate SRAM MoE Routing.
// Eliminates full [M, E] Softmax DRAM write + host sort completely: TRISC computes
// stable Softmax in L1 CB4 and hands directly to NCRISC RV32I in L1 SRAM to select
// exact Top-8 (bf16_prob, expert_id) via 32-bit packed uint16 compares!
// ============================================================================
static void run_phase2j_fused_moe_router(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    auto grid = dev->compute_with_storage_grid_size();
    const uint32_t gx = static_cast<uint32_t>(grid.x);
    const uint32_t gy = static_cast<uint32_t>(grid.y);
    const uint32_t total_cores = gx * gy;

    std::cout << "\n--- Phase 2J: Hybrid TRISC+RV32I Sparse MoE Top-8 Router (arXiv:2603.10026 / Mega-Gate) ["
              << card_name << ", " << total_cores << " cores] ---\n";

    struct ShapeCfg { const char* label; uint32_t M; uint32_t E; };
    const ShapeCfg shapes[] = {
        {"OLMoE/Mixtral-64E  M256  E64",   256,  64},
        {"Qwen3-MoE-128E     M512  E128",  512, 128},
        {"Qwen3-MoE-128E     M2048 E128", 2048, 128},
        {"DeepSeek-V3-256E   M1024 E256", 1024, 256},
    };
    constexpr uint32_t TOPK_K = 8u;
    constexpr uint32_t OUT_PAGE_BYTES = 1024u; // 32 tokens x 8 experts x 4 B

    for (const auto& sc : shapes) {
        const uint32_t Mt = sc.M / 32u;
        const uint32_t Kt = sc.E / 32u;
        const size_t nelem = static_cast<size_t>(sc.M) * sc.E;

        std::mt19937 rng(900u + sc.M + sc.E);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<float> L(nelem);
        for (float& v : L) v = nd(rng);

        // Exact FP32 Softmax + Top-8 reference (tracking expert_id set & top-8 weights)
        std::vector<std::array<uint32_t, TOPK_K>> ref_ids(sc.M);
        std::vector<std::array<float, TOPK_K>>    ref_wts(sc.M);
        auto compute_cpu_topk = [&](const std::vector<float>& probs_flat) {
            std::vector<std::pair<float, uint32_t>> row(sc.E);
            for (uint32_t r = 0; r < sc.M; ++r) {
                for (uint32_t e = 0; e < sc.E; ++e) row[e] = {probs_flat[static_cast<size_t>(r) * sc.E + e], e};
                std::partial_sort(row.begin(), row.begin() + TOPK_K, row.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                  });
                for (uint32_t k = 0; k < TOPK_K; ++k) {
                    ref_wts[r][k] = row[k].first;
                    ref_ids[r][k] = row[k].second;
                }
            }
        };
        std::vector<float> ref_probs(nelem);
        for (uint32_t r = 0; r < sc.M; ++r) {
            float mx = -1e30f;
            for (uint32_t e = 0; e < sc.E; ++e) mx = std::max(mx, L[static_cast<size_t>(r) * sc.E + e]);
            double s = 0.0;
            for (uint32_t e = 0; e < sc.E; ++e) {
                float ex = std::exp(L[static_cast<size_t>(r) * sc.E + e] - mx);
                ref_probs[static_cast<size_t>(r) * sc.E + e] = ex;
                s += ex;
            }
            for (uint32_t e = 0; e < sc.E; ++e) ref_probs[static_cast<size_t>(r) * sc.E + e] /= static_cast<float>(s);
        }
        compute_cpu_topk(ref_probs);

        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        std::vector<bfloat16> l_bf16(nelem);
        for (size_t i = 0; i < nelem; ++i) l_bf16[i] = bfloat16(L[i]);
        Tensor d_logits = to_dev_tile(dev, l_bf16, ttnn::SimpleShape({1, 1, sc.M, sc.E}), DataType::BFLOAT16, dram_cfg);
        auto out_buf = CreateBuffer(InterleavedBufferConfig{
            dev, static_cast<uint64_t>(Mt) * OUT_PAGE_BYTES, OUT_PAGE_BYTES, BufferType::DRAM});

        // Unfused baseline: ttnn::softmax on device + readback full [M, E] probs + host Top-8 selection!
        auto run_unfused = [&]() {
            auto sm = ttnn::softmax(d_logits, -1, dram_cfg);
            auto host_sm = read_dev_rows_f32(sm, sc.M, sc.E);
            sm.deallocate(true);
            std::vector<std::pair<float, uint32_t>> row(sc.E);
            volatile uint32_t sink = 0;
            for (uint32_t r = 0; r < sc.M; ++r) {
                for (uint32_t e = 0; e < sc.E; ++e) row[e] = {host_sm[static_cast<size_t>(r) * sc.E + e], e};
                std::partial_sort(row.begin(), row.begin() + TOPK_K, row.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                sink += row[0].second;
            }
            (void)sink;
        };
        run_unfused();
        const int iters = 15;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) run_unfused();
        double unfused_us = us_since(t0) / iters;

        // Build Hybrid TRISC+RV32I Sparse MoE Top-8 Router Program (6 contiguous CBs: CB0..CB5)
        auto [nc, all_c, cg1, cg2, mt1, mt2] = split_work_to_cores(grid, Mt);
        Program prog = CreateProgram();
        const uint32_t tb = 2048u;
        const uint32_t bf16_cb_tiles[5] = {2u * Kt, 1u, 2u, 2u * Kt, 2u * Kt};
        for (uint32_t ci = 0; ci < 5u; ++ci) {
            auto idx = static_cast<tt::CBIndex>(ci);
            CreateCircularBuffer(prog, all_c,
                CircularBufferConfig(bf16_cb_tiles[ci] * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb));
        }
        // CB5: NCRISC 2 x 1024 B ping-pong packed output buffer
        CreateCircularBuffer(prog, all_c,
            CircularBufferConfig(2u * OUT_PAGE_BYTES, {{tt::CBIndex::c_5, tt::DataFormat::RawUInt32}})
                .set_page_size(tt::CBIndex::c_5, OUT_PAGE_BYTES));

        auto r_id = CreateKernel(prog, "kernels/fused_moe_topk_router_reader.cpp", all_c,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, "kernels/fused_moe_topk_router_writer.cpp", all_c,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, "kernels/fused_moe_topk_router_compute.cpp", all_c,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        uint32_t moff = 0u;
        for (uint32_t i = 0; i < nc; ++i) {
            CoreCoord c{i / gy, i % gy};
            uint32_t nm = cg1.contains(c) ? mt1 : mt2;
            SetRuntimeArgs(prog, r_id, c, {d_logits.buffer()->address(), moff, nm, Kt});
            SetRuntimeArgs(prog, c_id, c, {nm, Kt});
            SetRuntimeArgs(prog, w_id, c, {out_buf->address(), moff, nm, Kt});
            moff += nm;
        }

        auto& cq = dev->command_queue();
        EnqueueProgram(cq, prog, false);
        Finish(cq);

        std::vector<uint32_t> packed_out(static_cast<size_t>(sc.M) * TOPK_K, 0u);
        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) {
            EnqueueProgram(cq, prog, false);
            EnqueueReadBuffer(cq, out_buf, packed_out.data(), true);
        }
        double fused_e2e_us = us_since(t1) / iters;

        auto t2 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(cq, prog, false);
        Finish(cq);
        double fused_dev_us = us_since(t2) / iters;

        // Verify Top-1 exact agreement, Top-8 set recall, and weight PCC vs FP32 reference!
        uint32_t top1_ok = 0u, top8_hits = 0u;
        std::vector<float> flat_ref_w, flat_got_w;
        flat_ref_w.reserve(static_cast<size_t>(sc.M) * TOPK_K);
        flat_got_w.reserve(static_cast<size_t>(sc.M) * TOPK_K);
        for (uint32_t r = 0; r < sc.M; ++r) {
            const uint32_t* row_p = packed_out.data() + static_cast<size_t>(r) * TOPK_K;
            if ((row_p[0] & 0xFFFFu) == ref_ids[r][0]) ++top1_ok;
            for (uint32_t k = 0; k < TOPK_K; ++k) {
                uint32_t eid = row_p[k] & 0xFFFFu;
                uint16_t p16 = static_cast<uint16_t>(row_p[k] >> 16);
                uint32_t fbits = static_cast<uint32_t>(p16) << 16;
                float pf = 0.0f;
                std::memcpy(&pf, &fbits, sizeof(float));
                flat_ref_w.push_back(ref_wts[r][k]);
                flat_got_w.push_back(pf);
                for (uint32_t j = 0; j < TOPK_K; ++j) {
                    if (ref_ids[r][j] == eid) { ++top8_hits; break; }
                }
            }
        }
        double top1_pct = 100.0 * top1_ok / sc.M;
        double recall8  = 100.0 * top8_hits / (static_cast<double>(sc.M) * TOPK_K);
        double pcc_w    = compute_pcc(flat_ref_w, flat_got_w);
        double speedup_e2e = unfused_us / fused_e2e_us;
        double speedup_dev = unfused_us / fused_dev_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(28) << sc.label
                  << " | " << std::setw(3) << nc << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(7) << unfused_us << " us"
                  << " | Dev=" << std::setw(6) << fused_dev_us << " us (" << std::setprecision(2) << speedup_dev << "x)"
                  << " | E2E=" << std::setprecision(1) << std::setw(6) << fused_e2e_us << " us (" << std::setprecision(2) << speedup_e2e << "x)"
                  << " | Top1=" << std::setprecision(1) << top1_pct << "%"
                  << " | R@8=" << recall8 << "%"
                  << " | PCC_W=" << std::setprecision(6) << pcc_w << "\n";

        csv << card_name << "," << sc.label << "," << sc.M << "," << sc.E << "," << nc << ","
            << std::fixed << std::setprecision(2) << unfused_us << "," << fused_dev_us << "," << fused_e2e_us << ","
            << std::setprecision(3) << speedup_dev << "," << speedup_e2e << ","
            << std::setprecision(2) << top1_pct << "," << recall8 << ","
            << std::setprecision(6) << pcc_w << "\n";

        d_logits.deallocate(true);
    }
}

// ============================================================================
// PHASE 2K: Single-Pass Fused L1 Hierarchical Muon (HiMuon) 5-Step Newton-Schulz
// Refactors HiMuon (arXiv:2606.27216), DMuon (arXiv:2606.27153) & DMuon-2 (2611.07084).
// Fuses Frobenius norm + 5 quintic Newton-Schulz iterations (15 FPU 32x32 MatMuls,
// 44 ops total!) completely inside L1 SRAM across 8 contiguous CBs (CB0..CB7, HiFi4)!
// ============================================================================
static void run_phase2k_fused_himuon_ns5(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    auto grid = dev->compute_with_storage_grid_size();
    const uint32_t gx = static_cast<uint32_t>(grid.x);
    const uint32_t gy = static_cast<uint32_t>(grid.y);
    const uint32_t total_cores = gx * gy;

    std::cout << "\n--- Phase 2K: Fused L1 HiMuon 5-Step Quintic Newton-Schulz (arXiv:2606.27216 / DMuon) ["
              << card_name << ", " << total_cores << " cores] ---\n";

    struct ShapeCfg { const char* label; uint32_t num_blocks; };
    const ShapeCfg shapes[] = {
        {"HiMuon-32x32  256 blocks (256K)",   256},
        {"HiMuon-32x32  512 blocks (512K)",   512},
        {"HiMuon-32x32 1024 blocks (1.0M)",  1024},
        {"HiMuon-32x32 2048 blocks (2.1M)",  2048},
    };

    constexpr uint32_t NS_STEPS = 5u;
    constexpr float A_COEF = 3.4445f;
    constexpr float B_COEF = -4.7750f;
    constexpr float C_COEF = 2.0315f;
    constexpr float EPS    = 1e-7f;

    const uint32_t eps_bits   = std::bit_cast<uint32_t>(EPS);
    const uint32_t a_bits     = std::bit_cast<uint32_t>(A_COEF);
    const uint32_t inv_a_bits = std::bit_cast<uint32_t>(1.0f / A_COEF);
    const uint32_t b_bits     = std::bit_cast<uint32_t>(B_COEF);
    const uint32_t c_div_b    = std::bit_cast<uint32_t>(C_COEF / B_COEF);

    for (const auto& sc : shapes) {
        const uint32_t B_cnt = sc.num_blocks;
        const uint32_t rows  = B_cnt * 32u;
        const size_t nelem   = static_cast<size_t>(B_cnt) * 1024u;

        std::mt19937 rng(260627216u + B_cnt);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> G(nelem), ref_X5(nelem);
        for (float& v : G) v = nd(rng);

        // Exact FP64 5-step quintic Newton-Schulz reference per 32x32 block
        for (uint32_t blk = 0; blk < B_cnt; ++blk) {
            const float* g = G.data() + static_cast<size_t>(blk) * 1024u;
            double X[32][32], A[32][32], A2[32][32], Bm[32][32], Xn[32][32];
            double sq = 0.0;
            for (int i = 0; i < 1024; ++i) sq += static_cast<double>(g[i]) * g[i];
            double invf = 1.0 / std::sqrt(sq + EPS);
            for (int r = 0; r < 32; ++r)
                for (int c = 0; c < 32; ++c) X[r][c] = static_cast<double>(g[r * 32 + c]) * invf;

            for (uint32_t s = 0; s < NS_STEPS; ++s) {
                for (int r = 0; r < 32; ++r)
                    for (int c = 0; c < 32; ++c) {
                        double acc = 0.0;
                        for (int k = 0; k < 32; ++k) acc += X[r][k] * X[c][k];
                        A[r][c] = acc;
                    }
                for (int r = 0; r < 32; ++r)
                    for (int c = 0; c < 32; ++c) {
                        double acc = 0.0;
                        for (int k = 0; k < 32; ++k) acc += A[r][k] * A[k][c];
                        A2[r][c] = acc;
                        Bm[r][c] = B_COEF * A[r][c] + C_COEF * A2[r][c];
                    }
                for (int r = 0; r < 32; ++r)
                    for (int c = 0; c < 32; ++c) {
                        double acc = 0.0;
                        for (int k = 0; k < 32; ++k) acc += Bm[r][k] * X[k][c];
                        Xn[r][c] = A_COEF * X[r][c] + acc;
                    }
                std::memcpy(X, Xn, sizeof(X));
            }
            float* outp = ref_X5.data() + static_cast<size_t>(blk) * 1024u;
            for (int r = 0; r < 32; ++r)
                for (int c = 0; c < 32; ++c) outp[r * 32 + c] = static_cast<float>(X[r][c]);
        }

        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        std::vector<bfloat16> g_bf16(nelem);
        for (size_t i = 0; i < nelem; ++i) g_bf16[i] = bfloat16(G[i]);

        Tensor d_g   = to_dev_tile(dev, g_bf16, ttnn::SimpleShape({1, 1, rows, 32u}), DataType::BFLOAT16, dram_cfg);
        Tensor d_out = to_dev_tile(dev, std::vector<bfloat16>(nelem, bfloat16(0.0f)),
                                   ttnn::SimpleShape({1, 1, rows, 32u}), DataType::BFLOAT16, dram_cfg);

        // Unfused TTNN 5-Step Newton-Schulz baseline (batched [B_cnt, 1, 32, 32] in DRAM!)
        Tensor b_g = to_dev_tile(dev, g_bf16, ttnn::SimpleShape({B_cnt, 1u, 32u, 32u}), DataType::BFLOAT16, dram_cfg);
        auto run_unfused = [&]() {
            // Even EXCLUDING Frobenius norm (lower bound on unfused latency!): 5 NS steps in DRAM
            Tensor xk = b_g;
            for (uint32_t s = 0; s < NS_STEPS; ++s) {
                Tensor a   = ttnn::matmul(xk, xk, false, true);
                Tensor a2  = ttnn::matmul(a, a);
                Tensor ba  = ttnn::multiply(a, B_COEF);
                Tensor ca2 = ttnn::multiply(a2, C_COEF); a.deallocate(true); a2.deallocate(true);
                Tensor bm  = ttnn::add(ba, ca2); ba.deallocate(true); ca2.deallocate(true);
                Tensor bx  = ttnn::matmul(bm, xk); bm.deallocate(true);
                Tensor ax  = ttnn::multiply(xk, A_COEF);
                Tensor xn  = ttnn::add(ax, bx); ax.deallocate(true); bx.deallocate(true);
                if (s > 0) xk.deallocate(true);
                xk = std::move(xn);
            }
            xk.deallocate(true);
        };
        run_unfused();
        Finish(dev->command_queue());
        const int iters = 15;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) run_unfused();
        Finish(dev->command_queue());
        double unfused_us = us_since(t0) / iters;
        b_g.deallocate(true);

        // Build Single-Pass Fused L1 HiMuon 5-Step Newton-Schulz Program (8 contiguous CBs CB0..CB7)
        auto [nc, all_c, cg1, cg2, nt1, nt2] = split_work_to_cores(grid, B_cnt);
        Program prog = CreateProgram();
        const uint32_t tb = 2048u;
        const uint32_t cb_tiles[8] = {4u, 1u, 2u, 2u, 2u, 2u, 2u, 4u};
        for (uint32_t ci = 0; ci < 8u; ++ci) {
            auto idx = static_cast<tt::CBIndex>(ci);
            CreateCircularBuffer(prog, all_c,
                CircularBufferConfig(cb_tiles[ci] * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb));
        }

        auto r_id = CreateKernel(prog, "kernels/fused_himuon_ns5_reader.cpp", all_c,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, "kernels/fused_himuon_ns5_writer.cpp", all_c,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, "kernels/fused_himuon_ns5_compute.cpp", all_c,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        uint32_t toff = 0u;
        for (uint32_t i = 0; i < nc; ++i) {
            CoreCoord c{i / gy, i % gy};
            uint32_t nt = cg1.contains(c) ? nt1 : nt2;
            SetRuntimeArgs(prog, r_id, c, {d_g.buffer()->address(), toff, nt});
            SetRuntimeArgs(prog, w_id, c, {d_out.buffer()->address(), toff, nt});
            SetRuntimeArgs(prog, c_id, c, {nt, NS_STEPS, eps_bits, a_bits, inv_a_bits, b_bits, c_div_b});
            toff += nt;
        }

        EnqueueProgram(dev->command_queue(), prog, true);
        auto got = read_dev_rows_f32(d_out, rows, 32u);
        double pcc = compute_pcc(ref_X5, got);

        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(dev->command_queue(), prog, false);
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        // 15 FPU 32x32 MatMuls (15 * 2 * 32^3 = 983,040 FLOPs) + 29*1024 eltwise = ~1.013 MFLOPs/block
        double gflops  = (1012736.0 * B_cnt) / (fused_us * 1e3);
        double speedup = unfused_us / fused_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(31) << sc.label
                  << " | " << std::setw(3) << nc << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(8) << unfused_us << " us"
                  << " | FusedL1=" << std::setw(6) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | " << std::setprecision(0) << gflops << " GF/s"
                  << " | PCC=" << std::setprecision(6) << pcc << "\n";

        csv << card_name << "," << sc.label << "," << B_cnt << "," << nc << ","
            << std::fixed << std::setprecision(2) << unfused_us << "," << fused_us << ","
            << std::setprecision(3) << speedup << "," << std::setprecision(1) << gflops << ","
            << std::setprecision(6) << pcc << "\n";

        d_g.deallocate(true); d_out.deallocate(true);
    }
}

// ============================================================================
// PHASE 2L: Single-Pass Fused L1 DeepSeek mHC 20-Step Sinkhorn-Knopp Projection
// Refactors DeepSeek-AI mHC (arXiv:2512.24880): projects unconstrained mixing
// matrices onto the Birkhoff polytope (doubly stochastic: row sums = col sums = 1)
// by fusing 163 operations (stable exp + 20 row/col normalizations) in L1 SRAM!
// ============================================================================
static void run_phase2l_fused_mhc_sinkhorn(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    auto grid = dev->compute_with_storage_grid_size();
    const uint32_t gx = static_cast<uint32_t>(grid.x);
    const uint32_t gy = static_cast<uint32_t>(grid.y);
    const uint32_t total_cores = gx * gy;

    std::cout << "\n--- Phase 2L: Fused L1 DeepSeek mHC 20-Step Sinkhorn-Knopp (arXiv:2512.24880) ["
              << card_name << ", " << total_cores << " cores] ---\n";

    struct ShapeCfg { const char* label; uint32_t num_mats; };
    const ShapeCfg shapes[] = {
        {"mHC-Sinkhorn20  256 mats (256K)",   256},
        {"mHC-Sinkhorn20  512 mats (512K)",   512},
        {"mHC-Sinkhorn20 1024 mats (1.0M)",  1024},
        {"mHC-Sinkhorn20 2048 mats (2.1M)",  2048},
    };

    constexpr uint32_t SK_ITERS = 20u;
    constexpr float EPS = 1e-6f;
    const uint32_t eps_bits = std::bit_cast<uint32_t>(EPS);

    for (const auto& sc : shapes) {
        const uint32_t B_cnt = sc.num_mats;
        const uint32_t rows  = B_cnt * 32u;
        const size_t nelem   = static_cast<size_t>(B_cnt) * 1024u;

        std::mt19937 rng(251224880u + B_cnt);
        std::normal_distribution<float> nd(0.0f, 1.2f);
        std::vector<float> H(nelem), ref_M(nelem);
        for (float& v : H) v = nd(rng);

        // Exact FP64 20-step Sinkhorn-Knopp Birkhoff projection reference
        for (uint32_t blk = 0; blk < B_cnt; ++blk) {
            const float* h = H.data() + static_cast<size_t>(blk) * 1024u;
            double M[32][32];
            double mx = -1e30;
            for (int i = 0; i < 1024; ++i) mx = std::max(mx, static_cast<double>(h[i]));
            for (int r = 0; r < 32; ++r)
                for (int c = 0; c < 32; ++c) M[r][c] = std::exp(static_cast<double>(h[r * 32 + c]) - mx);
            for (uint32_t s = 0; s < SK_ITERS; ++s) {
                for (int r = 0; r < 32; ++r) {
                    double rs = EPS;
                    for (int c = 0; c < 32; ++c) rs += M[r][c];
                    for (int c = 0; c < 32; ++c) M[r][c] /= rs;
                }
                for (int c = 0; c < 32; ++c) {
                    double cs = EPS;
                    for (int r = 0; r < 32; ++r) cs += M[r][c];
                    for (int r = 0; r < 32; ++r) M[r][c] /= cs;
                }
            }
            float* outp = ref_M.data() + static_cast<size_t>(blk) * 1024u;
            for (int r = 0; r < 32; ++r)
                for (int c = 0; c < 32; ++c) outp[r * 32 + c] = static_cast<float>(M[r][c]);
        }

        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        std::vector<bfloat16> h_bf16(nelem);
        for (size_t i = 0; i < nelem; ++i) h_bf16[i] = bfloat16(H[i]);

        Tensor d_h   = to_dev_tile(dev, h_bf16, ttnn::SimpleShape({1, 1, rows, 32u}), DataType::BFLOAT16, dram_cfg);
        Tensor d_out = to_dev_tile(dev, std::vector<bfloat16>(nelem, bfloat16(0.0f)),
                                   ttnn::SimpleShape({1, 1, rows, 32u}), DataType::BFLOAT16, dram_cfg);

        // Unfused TTNN 20-Step Sinkhorn-Knopp baseline in DRAM (batched [B_cnt, 1, 32, 32])
        Tensor b_h = to_dev_tile(dev, h_bf16, ttnn::SimpleShape({B_cnt, 1u, 32u, 32u}), DataType::BFLOAT16, dram_cfg);
        auto run_unfused = [&]() {
            // 20 alternating row-softmax + col-norm proxy (using ttnn::softmax(-1) + ttnn::exp/sum/recip)
            Tensor cur = ttnn::exp(b_h, false, dram_cfg);
            for (uint32_t s = 0; s < SK_ITERS; ++s) {
                Tensor rs  = ttnn::sum(cur, -1, true, dram_cfg);
                Tensor rse = ttnn::add(rs, EPS, std::nullopt, dram_cfg); rs.deallocate(true);
                Tensor rinv = ttnn::reciprocal(rse, dram_cfg); rse.deallocate(true);
                Tensor mh  = ttnn::multiply(cur, rinv, DataType::BFLOAT16, dram_cfg); cur.deallocate(true); rinv.deallocate(true);

                Tensor cs  = ttnn::sum(mh, -2, true, dram_cfg);
                Tensor cse = ttnn::add(cs, EPS, std::nullopt, dram_cfg); cs.deallocate(true);
                Tensor cinv = ttnn::reciprocal(cse, dram_cfg); cse.deallocate(true);
                cur = ttnn::multiply(mh, cinv, DataType::BFLOAT16, dram_cfg); mh.deallocate(true); cinv.deallocate(true);
            }
            cur.deallocate(true);
        };
        run_unfused();
        Finish(dev->command_queue());
        const int iters_unf = 5;
        auto t0 = Clock::now();
        for (int it = 0; it < iters_unf; ++it) run_unfused();
        Finish(dev->command_queue());
        double unfused_us = us_since(t0) / iters_unf;
        b_h.deallocate(true);

        // Build Single-Pass Fused L1 DeepSeek mHC Sinkhorn-Knopp Program (6 contiguous CBs CB0..CB5)
        auto [nc, all_c, cg1, cg2, nt1, nt2] = split_work_to_cores(grid, B_cnt);
        Program prog = CreateProgram();
        const uint32_t tb = 2048u;
        const uint32_t cb_tiles[6] = {4u, 1u, 2u, 2u, 2u, 4u};
        for (uint32_t ci = 0; ci < 6u; ++ci) {
            auto idx = static_cast<tt::CBIndex>(ci);
            CreateCircularBuffer(prog, all_c,
                CircularBufferConfig(cb_tiles[ci] * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb));
        }

        auto r_id = CreateKernel(prog, "kernels/fused_himuon_ns5_reader.cpp", all_c,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, "kernels/fused_mhc_sinkhorn_writer.cpp", all_c,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, "kernels/fused_mhc_sinkhorn_compute.cpp", all_c,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        uint32_t toff = 0u;
        for (uint32_t i = 0; i < nc; ++i) {
            CoreCoord c{i / gy, i % gy};
            uint32_t nt = cg1.contains(c) ? nt1 : nt2;
            SetRuntimeArgs(prog, r_id, c, {d_h.buffer()->address(), toff, nt});
            SetRuntimeArgs(prog, w_id, c, {d_out.buffer()->address(), toff, nt});
            SetRuntimeArgs(prog, c_id, c, {nt, SK_ITERS, eps_bits});
            toff += nt;
        }

        EnqueueProgram(dev->command_queue(), prog, true);
        auto got = read_dev_rows_f32(d_out, rows, 32u);
        double pcc = compute_pcc(ref_M, got);

        // Verify Birkhoff Polytope doubly-stochastic invariant: max |row_sum - 1| & |col_sum - 1|
        double max_ds_err = 0.0;
        for (uint32_t blk = 0; blk < std::min<uint32_t>(B_cnt, 32u); ++blk) {
            const float* m = got.data() + static_cast<size_t>(blk) * 1024u;
            for (int r = 0; r < 32; ++r) {
                double rs = 0.0;
                for (int c = 0; c < 32; ++c) rs += m[r * 32 + c];
                max_ds_err = std::max(max_ds_err, std::abs(rs - 1.0));
            }
            for (int c = 0; c < 32; ++c) {
                double cs = 0.0;
                for (int r = 0; r < 32; ++r) cs += m[r * 32 + c];
                max_ds_err = std::max(max_ds_err, std::abs(cs - 1.0));
            }
        }

        const int iters = 20;
        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(dev->command_queue(), prog, false);
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        double mats_per_ms = static_cast<double>(B_cnt) / (fused_us / 1000.0);
        double speedup = unfused_us / fused_us;

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(31) << sc.label
                  << " | " << std::setw(3) << nc << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(8) << unfused_us << " us"
                  << " | FusedL1=" << std::setw(6) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | " << std::setprecision(1) << mats_per_ms << " kmats/s"
                  << " | DS_err=" << std::setprecision(4) << max_ds_err
                  << " | PCC=" << std::setprecision(6) << pcc << "\n";

        csv << card_name << "," << sc.label << "," << B_cnt << "," << nc << ","
            << std::fixed << std::setprecision(2) << unfused_us << "," << fused_us << ","
            << std::setprecision(3) << speedup << "," << std::setprecision(2) << mats_per_ms << ","
            << std::setprecision(5) << max_ds_err << "," << std::setprecision(6) << pcc << "\n";

        d_h.deallocate(true); d_out.deallocate(true);
    }
}

// ============================================================================
// PHASE 2M: IO-Aware Stabilized Log-Domain FlashSinkhorn (arXiv:2602.03067)
//   Streams Q_I [32, D] against L1-cached K^T [D, M] + key bias B [1, M],
//   computing exact stabilized f_hat_I = -eps * LSE_row((Q_I @ K^T)/eps + B)
//   with ZERO O(N*M) DRAM score/cost matrix materialization!
// ============================================================================
static void run_phase2m_flash_sinkhorn(IDevice* dev, const std::string& card_name, std::ofstream& csv) {
    std::cout << "\n--- Phase 2M: IO-Aware Stabilized Log-Domain FlashSinkhorn (" << card_name << ") ---\n";
    auto grid = dev->compute_with_storage_grid_size();
    const uint32_t gy = grid.y;
    const uint32_t total_cores = grid.x * grid.y;

    struct Shape { std::string label; uint32_t N; uint32_t M; uint32_t D; };
    std::vector<Shape> shapes = {
        {"OT_N512_M256_D64",    512,  256, 64},
        {"OT_N1024_M512_D64",  1024,  512, 64},
        {"OT_N2048_M512_D64",  2048,  512, 64},
        {"OT_N2048_M512_D128", 2048,  512, 128},
    };

    constexpr float EPS = 0.25f;
    const float inv_eps = 1.0f / EPS;
    const float neg_eps = -EPS;
    const uint32_t inv_eps_bits = std::bit_cast<uint32_t>(inv_eps);
    const uint32_t neg_eps_bits = std::bit_cast<uint32_t>(neg_eps);

    for (const auto& sc : shapes) {
        const uint32_t N = sc.N, M = sc.M, D = sc.D;
        const uint32_t Nt = N / 32u, Mt = M / 32u, Kt = D / 32u;

        std::mt19937 rng(260203067u + N + M + D);
        std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(D)));
        std::vector<float> Q(static_cast<size_t>(N) * D), K(static_cast<size_t>(M) * D), Bvec(M);
        for (float& v : Q) v = nd(rng);
        for (float& v : K) v = nd(rng);
        for (uint32_t j = 0; j < M; ++j) Bvec[j] = 0.2f * std::sin(static_cast<float>(j) * 0.13f) - std::log(static_cast<float>(M));

        // Exact FP64 stabilized log-domain Sinkhorn dual potential reference:
        // f_hat[i] = -eps * (max_j S[i,j] + log(sum_j exp(S[i,j] - max_j S[i,j])))
        std::vector<float> ref_f(N, 0.0f);
        for (uint32_t i = 0; i < N; ++i) {
            std::vector<double> scores(M);
            double mx = -1e30;
            for (uint32_t j = 0; j < M; ++j) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += static_cast<double>(Q[static_cast<size_t>(i) * D + d])
                         * static_cast<double>(K[static_cast<size_t>(j) * D + d]);
                }
                double s = dot * static_cast<double>(inv_eps) + static_cast<double>(Bvec[j]);
                scores[j] = s;
                if (s > mx) mx = s;
            }
            double sum_e = 0.0;
            for (uint32_t j = 0; j < M; ++j) sum_e += std::exp(scores[j] - mx);
            ref_f[i] = static_cast<float>(-static_cast<double>(EPS) * (mx + std::log(sum_e)));
        }

        // Pack Q [N, D], K^T [D, M], Bias [32, M] (row-broadcast), and Bias_full [N, M] for unfused DRAM baseline
        std::vector<bfloat16> q_bf16(static_cast<size_t>(N) * D), kt_bf16(static_cast<size_t>(D) * M);
        std::vector<bfloat16> b_row_bf16(32u * M), b_full_bf16(static_cast<size_t>(N) * M);
        for (size_t i = 0; i < q_bf16.size(); ++i) q_bf16[i] = bfloat16(Q[i]);
        for (uint32_t j = 0; j < M; ++j)
            for (uint32_t d = 0; d < D; ++d)
                kt_bf16[static_cast<size_t>(d) * M + j] = bfloat16(K[static_cast<size_t>(j) * D + d]);
        for (uint32_t r = 0; r < 32u; ++r)
            for (uint32_t j = 0; j < M; ++j)
                b_row_bf16[static_cast<size_t>(r) * M + j] = bfloat16(Bvec[j]);
        for (uint32_t r = 0; r < N; ++r)
            for (uint32_t j = 0; j < M; ++j)
                b_full_bf16[static_cast<size_t>(r) * M + j] = bfloat16(Bvec[j]);

        MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
        Tensor d_q     = to_dev_tile(dev, q_bf16,      ttnn::SimpleShape({1, 1, N, D}),   DataType::BFLOAT16, dram_cfg);
        Tensor d_kt    = to_dev_tile(dev, kt_bf16,     ttnn::SimpleShape({1, 1, D, M}),   DataType::BFLOAT16, dram_cfg);
        Tensor d_bias  = to_dev_tile(dev, b_row_bf16,  ttnn::SimpleShape({1, 1, 32u, M}), DataType::BFLOAT16, dram_cfg);
        Tensor d_bfull = to_dev_tile(dev, b_full_bf16, ttnn::SimpleShape({1, 1, N, M}),   DataType::BFLOAT16, dram_cfg);
        Tensor d_out   = to_dev_tile(dev, std::vector<bfloat16>(static_cast<size_t>(N) * 32u, bfloat16(0.0f)),
                                     ttnn::SimpleShape({1, 1, N, 32u}), DataType::BFLOAT16, dram_cfg);

        // Unfused TTNN baseline (materializes full N x M score & exp matrices in DRAM!)
        auto run_unfused = [&]() {
            Tensor qk  = ttnn::matmul(d_q, d_kt, false, false, dram_cfg, DataType::BFLOAT16);
            Tensor sc  = ttnn::multiply(qk, inv_eps, std::nullopt, dram_cfg); qk.deallocate(true);
            Tensor sb  = ttnn::add(sc, d_bfull, DataType::BFLOAT16, dram_cfg); sc.deallocate(true);
            Tensor mx  = ttnn::max(sb, -1, true, dram_cfg);
            Tensor sh  = ttnn::subtract(sb, mx, DataType::BFLOAT16, dram_cfg); sb.deallocate(true);
            Tensor ex  = ttnn::exp(sh, false, dram_cfg); sh.deallocate(true);
            Tensor sm  = ttnn::sum(ex, -1, true, dram_cfg); ex.deallocate(true);
            Tensor lg  = ttnn::log(sm, dram_cfg); sm.deallocate(true);
            Tensor lse = ttnn::add(mx, lg, DataType::BFLOAT16, dram_cfg); mx.deallocate(true); lg.deallocate(true);
            Tensor fh  = ttnn::multiply(lse, neg_eps, std::nullopt, dram_cfg); lse.deallocate(true);
            fh.deallocate(true);
        };
        run_unfused();
        Finish(dev->command_queue());
        const int iters = 15;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) run_unfused();
        Finish(dev->command_queue());
        double unfused_us = us_since(t0) / iters;
        d_bfull.deallocate(true);

        // Build Single-Pass IO-Aware FlashSinkhorn Program (8 contiguous CBs CB0..CB7)
        auto [nc, all_c, cg1, cg2, nt1, nt2] = split_work_to_cores(grid, Nt);
        Program prog = CreateProgram();
        const uint32_t tb = 2048u;
        const uint32_t cb_tiles[8] = {2u * Kt, Kt * Mt, Mt, 1u, Mt, 2u, Mt, 2u};
        for (uint32_t ci = 0; ci < 8u; ++ci) {
            auto idx = static_cast<tt::CBIndex>(ci);
            CreateCircularBuffer(prog, all_c,
                CircularBufferConfig(cb_tiles[ci] * tb, {{idx, tt::DataFormat::Float16_b}}).set_page_size(idx, tb));
        }

        auto r_id = CreateKernel(prog, "kernels/fused_flash_sinkhorn_reader.cpp", all_c,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
        auto w_id = CreateKernel(prog, "kernels/fused_flash_sinkhorn_writer.cpp", all_c,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
        auto c_id = CreateKernel(prog, "kernels/fused_flash_sinkhorn_compute.cpp", all_c,
            ComputeConfig{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = false, .math_approx_mode = false});

        uint32_t nt_off = 0u;
        for (uint32_t i = 0; i < nc; ++i) {
            CoreCoord c{i / gy, i % gy};
            uint32_t nnt = cg1.contains(c) ? nt1 : nt2;
            SetRuntimeArgs(prog, r_id, c, {d_q.buffer()->address(), d_kt.buffer()->address(), nt_off, nnt, Kt, Mt});
            SetRuntimeArgs(prog, w_id, c, {d_bias.buffer()->address(), d_out.buffer()->address(), nt_off, nnt, Mt});
            SetRuntimeArgs(prog, c_id, c, {nnt, Kt, Mt, inv_eps_bits, neg_eps_bits});
            nt_off += nnt;
        }

        EnqueueProgram(dev->command_queue(), prog, true);
        auto got_tile = read_dev_rows_f32(d_out, N, 32u);
        std::vector<float> got_f(N);
        double max_abs_err = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            got_f[i] = got_tile[static_cast<size_t>(i) * 32u]; // col 0 holds row-reduced dual potential!
            max_abs_err = std::max(max_abs_err, std::abs(static_cast<double>(got_f[i]) - static_cast<double>(ref_f[i])));
        }
        double pcc = compute_pcc(ref_f, got_f);

        auto t1 = Clock::now();
        for (int it = 0; it < iters; ++it) EnqueueProgram(dev->command_queue(), prog, false);
        Finish(dev->command_queue());
        double fused_us = us_since(t1) / iters;

        double speedup = unfused_us / fused_us;
        // 2*N*M*D MatMul FLOPs + 5*N*M LSE ops
        double gflops = ((2.0 * N * M * D + 5.0 * N * M) / (fused_us * 1e3));

        std::cout << "  [" << std::setw(4) << card_name << " | " << std::setw(20) << sc.label
                  << " | " << std::setw(3) << nc << "/" << total_cores << "c] "
                  << "Unfused=" << std::fixed << std::setprecision(1) << std::setw(7) << unfused_us << " us"
                  << " | FlashL1=" << std::setw(6) << fused_us << " us"
                  << " | Speedup=" << std::setprecision(2) << speedup << "x"
                  << " | " << std::setprecision(0) << gflops << " GF/s"
                  << " | MaxErr=" << std::setprecision(4) << max_abs_err
                  << " | PCC=" << std::setprecision(6) << pcc << "\n";

        csv << card_name << "," << sc.label << "," << N << "," << M << "," << D << "," << nc << ","
            << std::fixed << std::setprecision(2) << unfused_us << "," << fused_us << ","
            << std::setprecision(3) << speedup << "," << std::setprecision(1) << gflops << ","
            << std::setprecision(5) << max_abs_err << "," << std::setprecision(6) << pcc << "\n";

        d_q.deallocate(true); d_kt.deallocate(true); d_bias.deallocate(true); d_out.deallocate(true);
    }
}

int main(int argc, char** argv) {
    UmdProcessLock lock;
    std::string out_dir = "data";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--out" && i + 1 < argc) out_dir = argv[++i];
    std::filesystem::create_directories(out_dir);

    std::cout << "===========================================================================\n";
    std::cout << " PHASE 2: Custom Bare-Metal RISC-V Tensix L1 Fused & 2D-NoC Multicast Kernels\n";
    std::cout << "===========================================================================\n";

    auto devs = tt::tt_metal::detail::CreateDevices({0, 1});
    IDevice* e150 = devs.at(0);
    IDevice* e75  = devs.at(1);

    std::ofstream csv2a(out_dir + "/phase2a_fused_swiglu.csv");
    csv2a << "card,shape_label,M,N,cores_used,unfused_us,fused_l1_us,speedup,unfused_bw_gbs,fused_bw_gbs,pcc_vs_fp32\n";
    run_phase2a_fused_swiglu(e150, "e150", csv2a);
    run_phase2a_fused_swiglu(e75,  "e75",  csv2a);
    csv2a.close();

    std::ofstream csv2b(out_dir + "/phase2b_noc_multicast.csv");
    csv2b << "card,model_dim,D,vec_kib,mcast_dests,unicast_dram_us,mcast_noc_us,speedup,unicast_eff_gbs,mcast_eff_gbs\n";
    run_phase2b_noc_multicast_broadcast(e150, "e150", csv2b);
    run_phase2b_noc_multicast_broadcast(e75,  "e75",  csv2b);
    csv2b.close();

    std::ofstream csv2c(out_dir + "/phase2c_fused_add_rmsnorm.csv");
    csv2c << "card,shape_label,M,D,cores_used,unfused_us,fused_l1_us,speedup,fused_bw_gbs,pcc_z,pcc_y\n";
    run_phase2c_fused_add_rmsnorm(e150, "e150", csv2c);
    run_phase2c_fused_add_rmsnorm(e75,  "e75",  csv2c);
    csv2c.close();

    std::ofstream csv2d(out_dir + "/phase2d_fused_rmsnorm_gated.csv");
    csv2d << "card,shape_label,M,D,cores_used,unfused_us,fused_l1_us,speedup,fused_bw_gbs,pcc_vs_fp32\n";
    run_phase2d_fused_rmsnorm_gated(e150, "e150", csv2d);
    run_phase2d_fused_rmsnorm_gated(e75,  "e75",  csv2d);
    csv2d.close();

    std::ofstream csv2e(out_dir + "/phase2e_fused_selective_plif.csv");
    csv2e << "card,shape_label,M,D,cores_used,unfused_us,fused_l1_us,speedup,fused_bw_gbs,pcc_s,pcc_v\n";
    run_phase2e_fused_selective_plif(e150, "e150", csv2e);
    run_phase2e_fused_selective_plif(e75,  "e75",  csv2e);
    csv2e.close();

    std::ofstream csv2f(out_dir + "/phase2f_fused_sram_attention.csv");
    csv2f << "card,shape_label,H,S,D,cores_used,unfused_us,fused_sram_us,speedup,gflops,pcc_vs_fp32\n";
    run_phase2f_fused_sram_attention(e150, "e150", csv2f);
    run_phase2f_fused_sram_attention(e75,  "e75",  csv2f);
    csv2f.close();

    std::ofstream csv2g(out_dir + "/phase2g_fused_bitnet158_linear.csv");
    csv2g << "card,shape_label,M,K,N,cores_used,unfused_bf16_us,fused_bitnet158_us,speedup,gflops,pcc_vs_fp32\n";
    run_phase2g_fused_bitnet158_linear(e150, "e150", csv2g);
    run_phase2g_fused_bitnet158_linear(e75,  "e75",  csv2g);
    csv2g.close();

    std::ofstream csv2h(out_dir + "/phase2h_fused_mamba2_ssd.csv");
    csv2h << "card,shape_label,M,N,cores_used,unfused_us,fused_l1_us,speedup,fused_bw_gbs,pcc_h,pcc_y\n";
    run_phase2h_fused_mamba2_ssd(e150, "e150", csv2h);
    run_phase2h_fused_mamba2_ssd(e75,  "e75",  csv2h);
    csv2h.close();

    std::ofstream csv2i(out_dir + "/phase2i_fused_qknorm_rope.csv");
    csv2i << "card,shape_label,M,D,seq_S,cores_used,unfused_us,fused_l1_us,speedup,fused_bw_gbs,pcc_vs_fp32\n";
    run_phase2i_fused_qknorm_rope(e150, "e150", csv2i);
    run_phase2i_fused_qknorm_rope(e75,  "e75",  csv2i);
    csv2i.close();

    std::ofstream csv2j(out_dir + "/phase2j_fused_moe_router.csv");
    csv2j << "card,shape_label,M,E,cores_used,unfused_us,fused_dev_us,fused_e2e_us,speedup_dev,speedup_e2e,top1_pct,recall8_pct,pcc_w\n";
    run_phase2j_fused_moe_router(e150, "e150", csv2j);
    run_phase2j_fused_moe_router(e75,  "e75",  csv2j);
    csv2j.close();

    std::ofstream csv2k(out_dir + "/phase2k_fused_himuon_ns5.csv");
    csv2k << "card,shape_label,num_blocks,cores_used,unfused_us,fused_l1_us,speedup,gflops,pcc_vs_fp64\n";
    run_phase2k_fused_himuon_ns5(e150, "e150", csv2k);
    run_phase2k_fused_himuon_ns5(e75,  "e75",  csv2k);
    csv2k.close();

    std::ofstream csv2l(out_dir + "/phase2l_fused_mhc_sinkhorn.csv");
    csv2l << "card,shape_label,num_mats,cores_used,unfused_us,fused_l1_us,speedup,kmats_s,max_ds_err,pcc_vs_fp64\n";
    run_phase2l_fused_mhc_sinkhorn(e150, "e150", csv2l);
    run_phase2l_fused_mhc_sinkhorn(e75,  "e75",  csv2l);
    csv2l.close();

    std::ofstream csv2m(out_dir + "/phase2m_flash_sinkhorn.csv");
    csv2m << "card,shape_label,N,M,D,cores_used,unfused_us,flash_l1_us,speedup,gflops,max_abs_err,pcc_vs_fp64\n";
    run_phase2m_flash_sinkhorn(e150, "e150", csv2m);
    run_phase2m_flash_sinkhorn(e75,  "e75",  csv2m);
    csv2m.close();

    tt::tt_metal::detail::CloseDevices(devs);
    std::cout << "\n=== PHASE 2 COMPLETE ===\n";
    return 0;
}
