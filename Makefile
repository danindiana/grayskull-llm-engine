# grayskull-llm-engine Makefile — Pure C++20 + RISC-V Tensix Engine targeting tt-metal v0.55.0
TT_METAL_HOME ?= /home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/repos/tt-metal
TT_BUILD      ?= $(TT_METAL_HOME)/build_Release

CXX           := /usr/bin/clang++-17
CPM_INCLUDES  := $(addprefix -I,$(wildcard $(TT_METAL_HOME)/.cpmcache/*/*/include))
REFLECT_INC   := $(addprefix -isystem ,$(wildcard $(TT_METAL_HOME)/.cpmcache/reflect/*))

CXXFLAGS := -stdlib=libc++ -std=c++20 -O3 -mavx2 -mfma -fPIC \
            -Wno-deprecated-declarations -Wno-c99-designator -Wno-shift-op-parentheses \
            -DBOOST_CONTAINER_NO_LIB -DBOOST_CONTAINER_STATIC_LINK -DFMT_HEADER_ONLY=1 \
            -Iinclude \
            -I$(TT_METAL_HOME)/ttnn \
            -I$(TT_METAL_HOME)/ttnn/cpp \
            -I$(TT_METAL_HOME)/ttnn/cpp/ttnn/deprecated \
            -I$(TT_METAL_HOME)/ttnn/cpp/ttnn/experimental/tt_lib \
            -I$(TT_METAL_HOME)/tt_metal \
            -I$(TT_METAL_HOME)/tt_metal/api \
            -I$(TT_METAL_HOME)/tt_metal/include \
            -I$(TT_METAL_HOME)/tt_metal/hostdevcommon/api \
            -I$(TT_METAL_HOME)/tt_metal/third_party/umd/device/api \
            $(CPM_INCLUDES) \
            -isystem $(TT_METAL_HOME)/tt_metal/third_party/tracy/public \
            $(REFLECT_INC)

LDFLAGS := -stdlib=libc++ -lc++ -lc++abi \
           -Wl,-rpath,$(TT_BUILD)/lib \
           -Wl,-rpath,$(TT_BUILD)/ttnn \
           -Wl,-rpath,$(TT_BUILD)/tt_metal \
           -Wl,-rpath,$(TT_BUILD)/tt_metal/third_party/umd/device \
           $(TT_BUILD)/lib/_ttnn.so \
           $(TT_BUILD)/lib/libtt_metal.so \
           $(TT_BUILD)/lib/libdevice.so \
           -ldl -lpthread -latomic

TARGETS := bin/bench_phase1_decode bin/bench_phase2_kernels bin/bench_phase3_dual_spec bin/bench_phase4_pcie bin/bench_m2_fast_engine bin/test_adversarial_audit bin/bench_m3_qwen3 bin/bench_m3_qwen35

.PHONY: all clean phase1 phase2 phase3 phase4 milestone2 audit qwen3 qwen35

all: $(TARGETS)

phase1: bin/bench_phase1_decode
phase2: bin/bench_phase2_kernels
phase3: bin/bench_phase3_dual_spec
phase4: bin/bench_phase4_pcie
milestone2: bin/bench_m2_fast_engine
audit: bin/test_adversarial_audit
qwen3: bin/bench_m3_qwen3
qwen35: bin/bench_m3_qwen35

bin:
	mkdir -p bin

bin/probe_m2_ops: src/probe_m2_ops.cpp include/gllm_common.hpp | bin
	$(CXX) $(CXXFLAGS) -o $@ src/probe_m2_ops.cpp $(LDFLAGS)

bin/bench_m2_fast_engine: src/bench_m2_fast_engine.cpp include/gllm_common.hpp include/qwen25_fast_engine.hpp | bin
	$(CXX) $(CXXFLAGS) -o $@ src/bench_m2_fast_engine.cpp $(LDFLAGS)

bin/test_adversarial_audit: src/test_adversarial_audit.cpp include/gllm_common.hpp include/qwen25_engine.hpp include/qwen25_fast_engine.hpp | bin
	$(CXX) $(CXXFLAGS) -o $@ src/test_adversarial_audit.cpp $(LDFLAGS)

bin/bench_m3_qwen3: src/bench_m3_qwen3.cpp include/gllm_common.hpp include/qwen25_fast_engine.hpp | bin
	$(CXX) $(CXXFLAGS) -o $@ src/bench_m3_qwen3.cpp $(LDFLAGS)

bin/bench_m3_qwen35: src/bench_m3_qwen35.cpp include/gllm_common.hpp include/qwen35_engine.hpp | bin
	$(CXX) $(CXXFLAGS) -o $@ src/bench_m3_qwen35.cpp $(LDFLAGS)

bin/bench_phase1_decode: src/bench_phase1_decode.cpp include/gllm_common.hpp include/qwen25_engine.hpp | bin
	$(CXX) $(CXXFLAGS) -o $@ src/bench_phase1_decode.cpp $(LDFLAGS)

bin/bench_phase2_kernels: src/bench_phase2_kernels.cpp include/gllm_common.hpp | bin
	$(CXX) $(CXXFLAGS) -o $@ src/bench_phase2_kernels.cpp $(LDFLAGS)

bin/bench_phase3_dual_spec: src/bench_phase3_dual_spec.cpp include/gllm_common.hpp include/qwen25_engine.hpp | bin
	$(CXX) $(CXXFLAGS) -o $@ src/bench_phase3_dual_spec.cpp $(LDFLAGS)

bin/bench_phase4_pcie: src/bench_phase4_pcie.cpp include/gllm_common.hpp | bin
	$(CXX) $(CXXFLAGS) -o $@ src/bench_phase4_pcie.cpp $(LDFLAGS)

clean:
	rm -rf bin
