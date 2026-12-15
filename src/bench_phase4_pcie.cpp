// ============================================================================
// Phase 4: Dual-Card LLM Inter-Card PCIe Payload Sweep & Host Hugepage Audit
// Sweeps real LLM activation payload sizes (4 KiB single-token decode up to
// 4 MiB batched prefill) in BF16 & BFP8 across e75->e150 vs e150->e75!
// ============================================================================
#include "gllm_common.hpp"

using namespace gllm;
using namespace tt::tt_metal;

int main(int argc, char** argv) {
    UmdProcessLock lock;
    std::string out_dir = "data";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--out" && i + 1 < argc) out_dir = argv[++i];
    std::filesystem::create_directories(out_dir);

    std::cout << "===========================================================================\n";
    std::cout << " PHASE 4: Dual-Card LLM PCIe Handoff Sweep (4 KiB .. 4 MiB) & Host Audit\n";
    std::cout << "===========================================================================\n";

    // Audit host hugepages & PCIe link status
    std::string hp1g = read_sysfs_str("/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages");
    std::string hp2m = read_sysfs_str("/sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages");
    std::string e150_spd = read_sysfs_str("/sys/bus/pci/devices/0000:01:00.0/current_link_speed");
    std::string e150_wid = read_sysfs_str("/sys/bus/pci/devices/0000:01:00.0/current_link_width");
    std::string e75_spd  = read_sysfs_str("/sys/bus/pci/devices/0000:10:00.0/current_link_speed");
    std::string e75_wid  = read_sysfs_str("/sys/bus/pci/devices/0000:10:00.0/current_link_width");
    std::cout << "  Host HugePages: 1GiB=" << hp1g << " (target >= 4 for 2ch x 2 cards), 2MiB=" << hp2m << "\n";
    std::cout << "  PCIe Links:     e150=" << e150_spd << " x" << e150_wid
              << " | e75=" << e75_spd << " x" << e75_wid << "\n\n";

    auto devs = tt::tt_metal::detail::CreateDevices({0, 1});
    IDevice* e150 = devs.at(0);
    IDevice* e75  = devs.at(1);
    MemoryConfig dram_cfg{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};

    struct PayloadCase { std::string role; uint32_t M; uint32_t D; };
    std::vector<PayloadCase> cases = {
        {"1tok_Tile_32x896_0.5B",    32,  896},   // 56 KiB BF16 / 29.75 KiB BFP8
        {"1tok_Tile_32x2048_3B",     32, 2048},   // 128 KiB BF16 / 68 KiB BFP8
        {"1tok_Tile_32x4096_7B",     32, 4096},   // 256 KiB BF16 / 136 KiB BFP8
        {"Prefill_128x2048_3B",     128, 2048},   // 512 KiB BF16 / 272 KiB BFP8
        {"Prefill_256x2048_3B",     256, 2048},   // 1.0 MiB BF16 / 544 KiB BFP8
        {"Prefill_512x2048_3B",     512, 2048},   // 2.0 MiB BF16 / 1.06 MiB BFP8
        {"Batch_1024x2048_3B",     1024, 2048},   // 4.0 MiB BF16 / 2.125 MiB BFP8
    };

    std::ofstream csv(out_dir + "/phase4_pcie_llm_payload_sweep.csv");
    csv << "role,M,D,dtype,payload_kib,direction,d2h_us,h2d_us,handoff_us,d2h_gbs,h2d_gbs,eff_handoff_gbs\n";

    struct DirSpec { std::string name; IDevice* src; IDevice* dst; };
    std::vector<DirSpec> dirs = {
        {"e75_to_e150", e75, e150},
        {"e150_to_e75", e150, e75},
    };

    for (const auto& pc : cases) {
        size_t nelem = static_cast<size_t>(pc.M) * pc.D;
        std::vector<float> vals(nelem, 0.25f);
        for (auto dt : {DataType::BFLOAT16, DataType::BFLOAT8_B}) {
            double bpe = (dt == DataType::BFLOAT16) ? 2.0 : 1.0625;
            double payload_bytes = static_cast<double>(nelem) * bpe;
            double payload_kib = payload_bytes / 1024.0;
            std::string dt_s = (dt == DataType::BFLOAT16) ? "BF16" : "BFP8";

            for (const auto& ds : dirs) {
                Tensor src_t = to_dev_tile(ds.src, vals, ttnn::SimpleShape({1, 1, pc.M, pc.D}), dt, dram_cfg);
                Synchronize(ds.src);

                // Warmup
                {
                    Tensor h = src_t.cpu(true);
                    Tensor d = h.to(ds.dst, dram_cfg);
                    Synchronize(ds.dst);
                    d.deallocate(true);
                }

                const int iters = (payload_kib <= 256.0) ? 40 : 20;
                double d2h_sum = 0.0, h2d_sum = 0.0;
                for (int it = 0; it < iters; ++it) {
                    auto t0 = Clock::now();
                    Tensor h = src_t.cpu(true);
                    double d2h = us_since(t0);
                    auto t1 = Clock::now();
                    Tensor d = h.to(ds.dst, dram_cfg);
                    Synchronize(ds.dst);
                    double h2d = us_since(t1);
                    d.deallocate(true);
                    d2h_sum += d2h;
                    h2d_sum += h2d;
                }
                double d2h_us = d2h_sum / iters;
                double h2d_us = h2d_sum / iters;
                double ho_us = d2h_us + h2d_us;
                double d2h_gbs = (payload_bytes / 1e9) / (d2h_us / 1e6);
                double h2d_gbs = (payload_bytes / 1e9) / (h2d_us / 1e6);
                double ho_gbs  = (payload_bytes / 1e9) / (ho_us / 1e6);

                std::cout << "  [" << std::setw(22) << pc.role << " | " << dt_s
                          << " (" << std::fixed << std::setprecision(1) << std::setw(6) << payload_kib << " KiB) | "
                          << ds.name << "] D2H=" << std::setw(6) << d2h_us << " us | H2D="
                          << std::setw(6) << h2d_us << " us | Total=" << std::setw(7) << ho_us
                          << " us (" << std::setprecision(2) << ho_gbs << " GB/s)\n";

                csv << pc.role << "," << pc.M << "," << pc.D << "," << dt_s << ","
                    << std::fixed << std::setprecision(2) << payload_kib << "," << ds.name << ","
                    << d2h_us << "," << h2d_us << "," << ho_us << ","
                    << std::setprecision(3) << d2h_gbs << "," << h2d_gbs << "," << ho_gbs << "\n";

                src_t.deallocate(true);
            }
        }
    }

    csv.close();
    tt::tt_metal::detail::CloseDevices(devs);
    std::cout << "\n=== PHASE 4 COMPLETE ===\n";
    return 0;
}
