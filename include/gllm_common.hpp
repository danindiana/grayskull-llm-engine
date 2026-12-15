#pragma once
// ============================================================================
// grayskull-llm-engine — Common Runtime, .gllm Mmap Loader, Vocab, Telemetry
// ============================================================================
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "ttnn/device.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/matmul/device/matmul_op.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/normalization/rmsnorm/rmsnorm.hpp"
#include "ttnn/operations/data_movement/concat/concat.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/operations/data_movement/sharded/sharded_to_interleaved/sharded_to_interleaved.hpp"
#include "ttnn/operations/data_movement/sharded/interleaved_to_sharded/interleaved_to_sharded.hpp"
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/core_coord.hpp>

namespace gllm {

using namespace tt::tt_metal;
using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
inline double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

// ============================================================================
// Process-wide flock guard against concurrent UMD opens on /dev/tenstorrent/*
// ============================================================================
class UmdProcessLock {
    int fd_ = -1;
public:
    UmdProcessLock() {
        fd_ = open("/tmp/grayskull_tt_metal_umd.lock", O_CREAT | O_RDWR, 0666);
        if (fd_ < 0) throw std::runtime_error("Failed to open UMD flock");
        if (flock(fd_, LOCK_EX) != 0) throw std::runtime_error("Failed to lock UMD flock");
    }
    ~UmdProcessLock() {
        if (fd_ >= 0) {
            flock(fd_, LOCK_UN);
            close(fd_);
        }
    }
};

// ============================================================================
// Lock-Free Sysfs / HWMON Dual-Card Telemetry Reader (Zero tt-smi Contention)
// ============================================================================
struct CardTelemetry {
    double temp_c = 0.0;
    double power_w = 0.0;
    double aiclk_mhz = 0.0;
    uint64_t aer_total = 0;
};

inline std::string read_sysfs_str(const std::string& p) {
    std::ifstream f(p);
    if (!f) return "";
    std::string s;
    std::getline(f, s);
    return s;
}

inline double read_sysfs_num(const std::string& p) {
    auto s = read_sysfs_str(p);
    if (s.empty()) return 0.0;
    try { return std::stod(s); } catch (...) { return 0.0; }
}

inline uint64_t sum_aer_file(const std::string& p) {
    std::ifstream f(p);
    if (!f) return 0;
    uint64_t total = 0;
    std::string line;
    while (std::getline(f, line)) {
        auto pos = line.find_last_of(' ');
        if (pos != std::string::npos) {
            try { total += std::stoull(line.substr(pos + 1)); } catch (...) {}
        }
    }
    return total;
}

inline CardTelemetry read_card_telemetry(int dev_id) {
    CardTelemetry t;
    std::string base = "/sys/class/tenstorrent/tenstorrent!" + std::to_string(dev_id);
    t.aiclk_mhz = read_sysfs_num(base + "/tt_aiclk");
    std::string hwmon_dir = base + "/device/hwmon";
    if (std::filesystem::exists(hwmon_dir)) {
        for (auto& e : std::filesystem::directory_iterator(hwmon_dir)) {
            std::string hp = e.path().string();
            double temp_m = read_sysfs_num(hp + "/temp1_input");
            double pwr_u  = read_sysfs_num(hp + "/power1_input");
            if (temp_m > 0) t.temp_c = temp_m / 1000.0;
            if (pwr_u > 0)  t.power_w = pwr_u / 1e6;
            break;
        }
    }
    std::string bdf = (dev_id == 0) ? "0000:01:00.0" : "0000:10:00.0";
    t.aer_total = sum_aer_file("/sys/bus/pci/devices/" + bdf + "/aer_dev_correctable")
                + sum_aer_file("/sys/bus/pci/devices/" + bdf + "/aer_dev_nonfatal")
                + sum_aer_file("/sys/bus/pci/devices/" + bdf + "/aer_dev_fatal");
    return t;
}

// ============================================================================
// BF16 <-> FP32 fast helpers & Pearson Correlation Coefficient (PCC)
// ============================================================================
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(float));
    uint32_t rounding = 0x7FFF + ((u >> 16) & 1);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

inline double compute_pcc(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = std::min(a.size(), b.size());
    if (n == 0) return 0.0;
    double ma = 0.0, mb = 0.0;
    for (size_t i = 0; i < n; ++i) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double num = 0.0, da = 0.0, db = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb;
        da  += xa * xa;
        db  += xb * xb;
    }
    if (da <= 1e-20 || db <= 1e-20) return 0.0;
    return num / std::sqrt(da * db);
}

inline std::vector<float> transpose_bf16_to_f32(const uint16_t* src, uint32_t rows, uint32_t cols) {
    std::vector<float> dst(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* rowp = src + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            dst[static_cast<size_t>(c) * rows + r] = bf16_to_f32(rowp[c]);
        }
    }
    return dst;
}

inline std::vector<bfloat16> transpose_bf16(const uint16_t* src, uint32_t rows, uint32_t cols) {
    std::vector<bfloat16> dst(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* rowp = src + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            dst[static_cast<size_t>(c) * rows + r] = bfloat16(bf16_to_f32(rowp[c]));
        }
    }
    return dst;
}

// ============================================================================
// Memory-Mapped .gllm Weight Archive Loader (Zero-Copy Header + BF16 Payloads)
// ============================================================================
struct Qwen25Config {
    std::string model_type = "qwen2";
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_hidden_layers = 0;
    uint32_t num_attention_heads = 0;
    uint32_t num_key_value_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    float partial_rotary_factor = 1.0f;
    bool attention_bias = true;
    bool attn_output_gate = false;
    bool tie_word_embeddings = true;
    int32_t bos_token_id = 151643;
    int32_t eos_token_id = 151645;
    std::vector<std::string> layer_types;
    uint32_t linear_conv_kernel_dim = 4;
    uint32_t linear_key_head_dim = 128;
    uint32_t linear_num_key_heads = 16;
    uint32_t linear_value_head_dim = 128;
    uint32_t linear_num_value_heads = 32;
};

struct TensorEntry {
    std::vector<uint32_t> shape;
    std::string dtype = "BF16";
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

class GllmArchive {
    int fd_ = -1;
    void* map_ptr_ = nullptr;
    size_t file_size_ = 0;
    const uint8_t* payload_base_ = nullptr;
public:
    Qwen25Config cfg;
    std::unordered_map<std::string, TensorEntry> tensors;

    explicit GllmArchive(const std::string& path) {
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open .gllm archive: " + path);
        struct stat st{};
        if (fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        file_size_ = static_cast<size_t>(st.st_size);
        map_ptr_ = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (map_ptr_ == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        const uint8_t* p = static_cast<const uint8_t*>(map_ptr_);
        if (std::memcmp(p, "GLLM0001", 8) != 0) throw std::runtime_error("Bad GLLM magic");
        uint64_t mlen = 0;
        std::memcpy(&mlen, p + 8, 8);
        std::string jstr(reinterpret_cast<const char*>(p + 16), mlen);
        auto j = nlohmann::json::parse(jstr);
        auto& jc = j["config"];
        cfg.model_type          = jc.value("model_type", std::string("qwen2"));
        cfg.hidden_size         = jc["hidden_size"];
        cfg.intermediate_size   = jc["intermediate_size"];
        cfg.num_hidden_layers   = jc["num_hidden_layers"];
        cfg.num_attention_heads = jc["num_attention_heads"];
        cfg.num_key_value_heads = jc["num_key_value_heads"];
        cfg.head_dim            = jc.value("head_dim", cfg.hidden_size / cfg.num_attention_heads);
        cfg.vocab_size          = jc["vocab_size"];
        cfg.rms_norm_eps        = jc.value("rms_norm_eps", 1e-6f);
        cfg.rope_theta          = jc.value("rope_theta", 1000000.0f);
        cfg.partial_rotary_factor = jc.value("partial_rotary_factor", 1.0f);
        cfg.attention_bias      = jc.value("attention_bias", cfg.model_type == "qwen2");
        cfg.attn_output_gate    = jc.value("attn_output_gate", false);
        cfg.tie_word_embeddings = jc.value("tie_word_embeddings", true);
        cfg.bos_token_id        = jc.value("bos_token_id", 151643);
        cfg.eos_token_id        = jc.value("eos_token_id", 151645);
        if (jc.contains("layer_types") && jc["layer_types"].is_array()) {
            for (auto& lt : jc["layer_types"]) cfg.layer_types.push_back(lt.get<std::string>());
        }
        cfg.linear_conv_kernel_dim  = jc.value("linear_conv_kernel_dim", 4u);
        cfg.linear_key_head_dim     = jc.value("linear_key_head_dim", 128u);
        cfg.linear_num_key_heads    = jc.value("linear_num_key_heads", 16u);
        cfg.linear_value_head_dim   = jc.value("linear_value_head_dim", 128u);
        cfg.linear_num_value_heads  = jc.value("linear_num_value_heads", 32u);
        for (auto& [name, info] : j["tensors"].items()) {
            TensorEntry e;
            for (auto& d : info["shape"]) e.shape.push_back(d.get<uint32_t>());
            e.dtype  = info.value("dtype", std::string("BF16"));
            e.offset = info["offset"].get<uint64_t>();
            e.nbytes = info["nbytes"].get<uint64_t>();
            tensors[name] = std::move(e);
        }
        payload_base_ = p + 16 + mlen;
    }

    ~GllmArchive() {
        if (map_ptr_ && map_ptr_ != MAP_FAILED) munmap(map_ptr_, file_size_);
        if (fd_ >= 0) close(fd_);
    }

    const uint16_t* bf16_ptr(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return reinterpret_cast<const uint16_t*>(payload_base_ + it->second.offset);
    }

    std::vector<float> load_f32_vec(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        const auto& e = it->second;
        if (e.dtype == "F32") {
            size_t n = e.nbytes / 4;
            const float* src = reinterpret_cast<const float*>(payload_base_ + e.offset);
            return std::vector<float>(src, src + n);
        }
        size_t n = e.nbytes / 2;
        const uint16_t* src = reinterpret_cast<const uint16_t*>(payload_base_ + e.offset);
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
        return out;
    }

    const TensorEntry& entry(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }
};

// ============================================================================
// Lightweight Qwen2.5 Byte-Level BPE Token Decoder (vocab.bin -> UTF-8)
// ============================================================================
class GllmVocab {
    std::vector<std::string> pieces_;
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

    void init_gpt2_byte_decoder() {
        std::vector<int> bs;
        for (int c = '!'; c <= '~'; ++c) bs.push_back(c);
        for (int c = 0xA1; c <= 0xAC; ++c) bs.push_back(c);
        for (int c = 0xAE; c <= 0xFF; ++c) bs.push_back(c);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            unicode_to_byte_[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
        }
    }

public:
    explicit GllmVocab(const std::string& vocab_bin_path) {
        init_gpt2_byte_decoder();
        std::ifstream f(vocab_bin_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open vocab.bin: " + vocab_bin_path);
        uint32_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 4);
        pieces_.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            uint16_t len = 0;
            f.read(reinterpret_cast<char*>(&len), 2);
            pieces_[i].resize(len);
            if (len > 0) f.read(&pieces_[i][0], len);
        }
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) return "";
        const std::string& raw = pieces_[id];
        // Special tokens like <|im_end|>
        if (raw.size() >= 4 && raw.substr(0, 2) == "<|" && raw.substr(raw.size() - 2) == "|>") {
            return raw;
        }
        std::string out;
        size_t i = 0;
        while (i < raw.size()) {
            uint32_t cp = 0;
            uint8_t c0 = static_cast<uint8_t>(raw[i]);
            if (c0 < 0x80) { cp = c0; i += 1; }
            else if ((c0 & 0xE0) == 0xC0 && i + 1 < raw.size()) {
                cp = ((c0 & 0x1F) << 6) | (static_cast<uint8_t>(raw[i + 1]) & 0x3F);
                i += 2;
            } else if ((c0 & 0xF0) == 0xE0 && i + 2 < raw.size()) {
                cp = ((c0 & 0x0F) << 12) | ((static_cast<uint8_t>(raw[i + 1]) & 0x3F) << 6)
                   | (static_cast<uint8_t>(raw[i + 2]) & 0x3F);
                i += 3;
            } else { out.push_back(raw[i++]); continue; }
            auto it = unicode_to_byte_.find(cp);
            if (it != unicode_to_byte_.end()) out.push_back(static_cast<char>(it->second));
            else out.push_back('?');
        }
        return out;
    }

    std::string decode_ids(const std::vector<int32_t>& ids) const {
        std::string s;
        for (int32_t id : ids) s += decode_token(id);
        return s;
    }
};

// ============================================================================
// Grayskull Tensor Upload & Sharding Helpers (Interleaved + 8-Bank DRAM Sharded)
// ============================================================================
inline ttnn::GrayskullComputeKernelConfig gs_compute_cfg(MathFidelity fid = MathFidelity::HiFi2) {
    return ttnn::GrayskullComputeKernelConfig{
        .math_fidelity = fid,
        .math_approx_mode = true,
    };
}

inline Tensor make_host_tile_tensor(
    const std::vector<float>& vals,
    const ttnn::SimpleShape& shape,
    DataType dt = DataType::BFLOAT16,
    const MemoryConfig& mem_cfg = ttnn::DRAM_MEMORY_CONFIG) {
    return Tensor::from_vector(
        vals, TensorSpec(shape, TensorLayout(dt, PageConfig(Layout::TILE), mem_cfg)));
}

inline Tensor to_dev_tile(
    IDevice* dev,
    const std::vector<float>& vals,
    const ttnn::SimpleShape& shape,
    DataType dt = DataType::BFLOAT8_B,
    const MemoryConfig& mem_cfg = ttnn::DRAM_MEMORY_CONFIG) {
    Tensor t = make_host_tile_tensor(vals, shape, dt, mem_cfg);
    return t.to(dev, mem_cfg);
}

inline Tensor to_dev_tile(
    IDevice* dev,
    const std::vector<bfloat16>& vals,
    const ttnn::SimpleShape& shape,
    DataType dt = DataType::BFLOAT8_B,
    const MemoryConfig& mem_cfg = ttnn::DRAM_MEMORY_CONFIG) {
    if (dt == DataType::BFLOAT16) {
        Tensor t = Tensor::from_vector(
            vals, TensorSpec(shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mem_cfg)));
        return t.to(dev, mem_cfg);
    }
    std::vector<float> fv(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) fv[i] = vals[i].to_float();
    return to_dev_tile(dev, fv, shape, dt, mem_cfg);
}

// 8-bank WIDTH_SHARDED DRAM weight tensor for Grayskull's 8 LPDDR4 controllers
inline Tensor to_dev_dram_width_sharded(
    IDevice* dev,
    const std::vector<float>& vals,
    uint32_t K,
    uint32_t N,
    DataType dt = DataType::BFLOAT4_B) {
    uint32_t num_banks = static_cast<uint32_t>(dev->num_dram_channels()); // 8 on Grayskull
    uint32_t n_tiles = (N + 31) / 32;
    uint32_t shard_n_tiles = (n_tiles + num_banks - 1) / num_banks;
    uint32_t shard_w = shard_n_tiles * 32;
    CoreRangeSet dram_grid({CoreRange({0, 0}, {num_banks - 1, 0})});
    ShardSpec spec(dram_grid, {K, shard_w}, ShardOrientation::ROW_MAJOR);
    MemoryConfig dram_sharded_cfg(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM, spec);
    return to_dev_tile(dev, vals, ttnn::SimpleShape({1, 1, K, N}), dt, dram_sharded_cfg);
}

// Grayskull rms_norm weight MUST be compact ROW_MAJOR {1, 1, D/32, 32}
inline Tensor to_dev_rm_norm(IDevice* dev, const uint16_t* gamma_bf16, uint32_t D, float add_offset = 0.0f) {
    std::vector<bfloat16> v(D);
    for (uint32_t i = 0; i < D; ++i) v[i] = bfloat16(bf16_to_f32(gamma_bf16[i]) + add_offset);
    Tensor t = Tensor::from_vector(
        v, TensorSpec(ttnn::SimpleShape({1, 1, D / 32, 32}),
                      TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), ttnn::DRAM_MEMORY_CONFIG)));
    return t.to(dev, ttnn::DRAM_MEMORY_CONFIG);
}

// Extract [rows, cols] FP32 from a TILE device tensor (first `rows` rows of [1,1,M_pad,cols])
inline std::vector<float> read_dev_rows_f32(const Tensor& t, uint32_t rows, uint32_t cols) {
    auto full = t.cpu(true).to_vector<float>();
    size_t need = static_cast<size_t>(rows) * cols;
    if (full.size() > need) full.resize(need);
    return full;
}

} // namespace gllm
