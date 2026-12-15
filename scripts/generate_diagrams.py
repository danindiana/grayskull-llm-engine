#!/usr/bin/env python3
"""
Generate high-resolution dark-theme architecture & dataflow diagrams (.png + .mmd)
into diagrams/ for grayskull-llm-engine (Qwen2.5, Qwen3, Qwen3.5-4B Hybrid DeltaNet,
and Dual-Card Heterogeneous Speculative Decoding on Tenstorrent Grayskull e75 + e150).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = "diagrams"
os.makedirs(OUT_DIR, exist_ok=True)

BG     = "#0d1117"
PANEL  = "#161b22"
BORDER = "#30363d"
TEXT   = "#e6edf3"
MUTED  = "#8b949e"
CYAN   = "#58a6ff"
GREEN  = "#3fb950"
ORANGE = "#f78166"
PURPLE = "#bc8cff"
YELLOW = "#d29922"
PINK   = "#ff7b72"
TEAL   = "#39c5cf"


def box(ax, x, y, w, h, title, body="", fc="#161b22", ec="#58a6ff", title_color="#e6edf3",
        body_color="#c9d1d9", title_size=10.5, body_size=8.6, lw=1.8, radius=0.015, alpha=0.96):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.008,rounding_size={radius}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=3)
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                color=title_color, fontsize=title_size, fontweight="bold", zorder=4)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
                color=body_color, fontsize=body_size, linespacing=1.32, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                color=title_color, fontsize=title_size, fontweight="bold", zorder=4)


def group_box(ax, x, y, w, h, title, ec="#30363d", fc="#11161d", title_color="#58a6ff", title_size=9.5):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.018",
                       facecolor=fc, edgecolor=ec, linewidth=1.6, linestyle="--", alpha=0.85, zorder=1)
    ax.add_patch(p)
    ax.text(x + 0.014, y + h - 0.014, title, ha="left", va="top",
            color=title_color, fontsize=title_size, fontweight="bold", zorder=2)


def arrow(ax, x0, y0, x1, y1, color="#58a6ff", label="", lx=None, ly=None, lw=2.0, rad=0.0, ls="-"):
    arr = FancyArrowPatch((x0, y0), (x1, y1),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>,head_length=7,head_width=4.5",
                          color=color, linewidth=lw, linestyle=ls, zorder=5)
    ax.add_patch(arr)
    if label:
        mx = (x0 + x1) / 2 if lx is None else lx
        my = (y0 + y1) / 2 if ly is None else ly
        ax.text(mx, my, label, ha="center", va="center", color=color, fontsize=8.4,
                fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.22", fc=BG, ec=color, lw=0.8, alpha=0.92))


def new_canvas(title, subtitle, figsize=(16, 9.5)):
    fig, ax = plt.subplots(figsize=figsize, dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.968, title, ha="center", va="center", color=TEXT, fontsize=15.0, fontweight="bold")
    ax.text(0.5, 0.934, subtitle, ha="center", va="center", color=MUTED, fontsize=10.2)
    return fig, ax


# ============================================================================
# DIAGRAM 1: Heterogeneous Dual-Grayskull System Architecture
# ============================================================================
def diagram_01_system():
    fig, ax = new_canvas(
        "Dual-Grayskull (e75 + e150) Heterogeneous LLM Inference Architecture",
        "196 Tensix RISC-V Cores  •  196 MB Combined L1 SRAM  •  16 GB Pooled LPDDR4 (177 GB/s)  •  Zero Python at Runtime",
    )

    group_box(ax, 0.03, 0.725, 0.94, 0.175, "Host: spinoza (Ryzen 7 7700, 64 GB DDR5, TT-KMD 1.33, tt-metal v0.55.0)", ec=MUTED, title_color=TEXT)
    box(ax, 0.05, 0.742, 0.27, 0.112, "Zero-Copy mmap .gllm Loader",
        "Qwen2.5 (0.5B/3B) • Qwen3 (0.6B/4B)\nQwen3.5-4B (Hybrid DeltaNet)\n64B-aligned raw BF16 + F32 SSM params",
        fc="#132238", ec=CYAN, title_size=9.8, body_size=8.2)
    box(ax, 0.36, 0.742, 0.28, 0.112, "Pure C++20 Runtime & Scheduler",
        "UmdProcessLock (/tmp flock) + Program Cache\nAVX2+FMA FP32 DeltaNet State (Qwen3.5)\nLock-free sysfs/hwmon Telemetry",
        fc="#1a221b", ec=GREEN, title_size=9.8, body_size=8.2)
    box(ax, 0.68, 0.742, 0.27, 0.112, "Byte-Level BPE Tokenizer",
        "151,936 vocab (Qwen2.5 / Qwen3)\n248,320 vocab (Qwen3.5-4B)\nDirect UTF-8 Stream Output",
        fc="#241b2f", ec=PURPLE, title_size=9.8, body_size=8.2)

    # PCIe fabric band
    group_box(ax, 0.03, 0.505, 0.94, 0.175, "Asymmetric PCIe Fabric (Empirically Characterized via Phase 4 & Exp 09)", ec=YELLOW, fc="#16140f", title_color=YELLOW)
    box(ax, 0.055, 0.520, 0.39, 0.112, "PCIe Path A: Dual-Prom21 (Gen3 ×4)",
        "Device 1 (e75, 0000:10:00.0): D2H 3.56 GB/s | H2D 0.99 GB/s (PIO)\nOptimal Role: Stage 1 Producer OR Fast Small Draft Model",
        fc="#1c1910", ec=YELLOW, title_color=YELLOW, title_size=9.6, body_size=8.2)
    box(ax, 0.555, 0.520, 0.39, 0.112, "PCIe Path B: CPU Root Port (Gen4 ×16)",
        "Device 0 (e150, 0000:01:00.0): D2H 9.94 GB/s | H2D 2.84 GB/s (2.87× H2D!)\nOptimal Role: Stage 2 Consumer OR Large Batched Verifier",
        fc="#1c1910", ec=TEAL, title_color=TEAL, title_size=9.6, body_size=8.2)
    arrow(ax, 0.45, 0.576, 0.55, 0.576, color=GREEN, label="BFP8 Handoff\n95.6 µs (-52%)", ly=0.614)

    # e75 card
    group_box(ax, 0.03, 0.04, 0.445, 0.425, "Device 1: Grayskull e75 (88c @ 1000 MHz, 8 GB, 56 W)", ec=CYAN, fc="#0f1824", title_color=CYAN, title_size=9.4)
    box(ax, 0.052, 0.300, 0.400, 0.118, "8-Bank WIDTH_SHARDED + RISC-V Kernels",
        "All 8 LPDDR4 channels striped across cores {0..7,0}\n88c Fused L1 SwiGLU • tile_row_argmax (11.2 KiB)\nOn-Device RoPE + QK-Norm + HiFi4 GQA",
        fc="#13263d", ec=CYAN, title_size=9.4, body_size=8.0)
    box(ax, 0.052, 0.172, 0.400, 0.105, "Mode A: Pipeline Stage 1 (L0..14) → 16 GB",
        "Zero PCIe roundtrips across 15L; outputs BFP8 boundary\nOptimal e75→e150 PCIe direction (0.60 ms handoff)",
        fc="#132230", ec=TEAL, title_size=9.4, body_size=8.0)
    box(ax, 0.052, 0.062, 0.400, 0.088, "Mode B: Fast Draft (0.5B / Qwen3-0.6B)",
        "Generates K speculative token IDs (4 B/tok) @ 29 W\nUp to 35+ tok/s & 1.22 tok/J efficiency!",
        fc="#132920", ec=GREEN, title_size=9.4, body_size=8.0)

    # e150 card
    group_box(ax, 0.525, 0.04, 0.445, 0.425, "Device 0: Grayskull e150 (108c @ 1202 MHz, 8 GB, 170 W)", ec=PURPLE, fc="#161124", title_color=PURPLE, title_size=9.4)
    box(ax, 0.548, 0.300, 0.400, 0.118, "8-Bank Sharded BFP8/BFP4 + 108c RISC-V",
        "Native 4.5-bit BFP4_B (2.65× matmul) & BFP8_B\n108c Fused L1 SwiGLU (25.8 µs) • 99c NOC0 Mcast\nDirect-TILE ArgMax (151K & 248K vocab, 13.8 KiB)",
        fc="#25193d", ec=PURPLE, title_size=9.4, body_size=8.0)
    box(ax, 0.548, 0.172, 0.400, 0.105, "Mode A: Pipeline Stage 2 (L15..35) + LM Head",
        "Receives BFP8 hidden state, completes 21L + ArgMax\n92% of solo e150 speed while doubling DRAM to 16 GB",
        fc="#201835", ec=TEAL, title_size=9.4, body_size=8.0)
    box(ax, 0.548, 0.062, 0.400, 0.088, "Mode B: Batched Verifier (3B/4B) or Qwen3.5-4B",
        "Verifies K+1 tokens in ONE 32-row tile (ExactMatch=YES)\nOR runs full 32L Hybrid DeltaNet Qwen3.5-4B solo!",
        fc="#182a20", ec=GREEN, title_size=9.4, body_size=8.0)

    # Interconnect arrows
    arrow(ax, 0.25, 0.74, 0.25, 0.635, color=CYAN)
    arrow(ax, 0.75, 0.74, 0.75, 0.635, color=PURPLE)
    arrow(ax, 0.25, 0.518, 0.25, 0.466, color=CYAN)
    arrow(ax, 0.75, 0.518, 0.75, 0.466, color=PURPLE)
    arrow(ax, 0.456, 0.106, 0.544, 0.106, color=GREEN, label="Draft IDs", ly=0.142)

    plt.savefig(os.path.join(OUT_DIR, "01_dual_grayskull_system_architecture.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    mmd = """flowchart TB
    subgraph Host["Host: spinoza (Ryzen 7 7700, 64 GB DDR5, TT-KMD 1.33, tt-metal v0.55.0)"]
        GLLM["Zero-Copy mmap .gllm Loader\\nQwen2.5 / Qwen3 / Qwen3.5-4B"]
        RT["C++20 Runtime + AVX2 FP32 DeltaNet State\\nUmdProcessLock + Program Cache"]
        TOK["Byte-Level BPE Decoder\\n151,936 & 248,320 Vocab"]
    end
    subgraph E75["Device 1: Grayskull e75 (88c @ 1000 MHz, 8 GB LPDDR4, Gen3 x4)"]
        E75_CORE["8-Bank Sharded DRAM + 88c Fused SwiGLU + ArgMax\\nMode A: Pipeline Stage 1 (L0..14) | Mode B: Draft (0.5B / 0.6B)"]
    end
    subgraph E150["Device 0: Grayskull e150 (108c @ 1202 MHz, 8 GB LPDDR4, Gen4 x16)"]
        E150_CORE["8-Bank Sharded BFP8/BFP4 + 108c Fused SwiGLU + ArgMax\\nMode A: Pipeline Stage 2 (L15..35) | Mode B: Verifier (3B / 4B) | Qwen3.5-4B"]
    end
    GLLM --> E75_CORE
    GLLM --> E150_CORE
    E75_CORE -- "Optimal PCIe e75->e150 (BFP8 95.6 us / Draft IDs)" --> E150_CORE
    E150_CORE --> TOK
"""
    open(os.path.join(OUT_DIR, "01_dual_grayskull_system_architecture.mmd"), "w").write(mmd)


# ============================================================================
# DIAGRAM 2: 100% On-Device Qwen2.5 & Qwen3 Layer Dataflow
# ============================================================================
def diagram_02_qwen3_dataflow():
    fig, ax = new_canvas(
        "100% On-Device Qwen2.5 & Qwen3 Transformer Layer Dataflow (Zero PCIe Syncs)",
        "Custom Bare-Metal RISC-V Kernels + 8-Bank WIDTH_SHARDED DRAM + HiFi4 Exact GQA + Fused L1 SwiGLU",
    )

    # Top row: Attention Path
    group_box(ax, 0.03, 0.50, 0.94, 0.39, "Self-Attention Block (All On-Device inside Grayskull DRAM + L1 SRAM — Zero Host Roundtrips)", ec=CYAN, title_color=CYAN)

    box(ax, 0.05, 0.72, 0.14, 0.12, "Input x [32, D]", "Pre-Attn RMSNorm\n(ttnn::rms_norm)", fc="#132238", ec=CYAN)
    box(ax, 0.22, 0.72, 0.16, 0.12, "Fused QKV Linear", "8-Bank DRAM Sharded\nBFP8 / BFP4 Matmul\n(+ optional Qwen2.5 bias)", fc="#1f1a38", ec=PURPLE)
    box(ax, 0.41, 0.72, 0.17, 0.12, "qkv_split_to_heads.cpp", "RISC-V (n_kv cores)\nPacks S×gqa ≤ 32 rows\ninto 1 exact tile!", fc="#152b22", ec=GREEN, title_color=GREEN)
    box(ax, 0.61, 0.72, 0.16, 0.12, "QK-Norm + RoPE", "Qwen3: Per-Head RMSNorm\n+ rotate_half_tile.cpp\nFused 1/√hd in cos_q/sin_q", fc="#261d12", ec=YELLOW, title_color=YELLOW)
    box(ax, 0.80, 0.72, 0.15, 0.12, "Key-Center & KV", "Qwen2.5: K - K₀ (bcast_row0)\nkv_cache_insert.cpp\nMulti-token in-place", fc="#152b22", ec=GREEN, title_color=GREEN)

    box(ax, 0.80, 0.535, 0.15, 0.12, "HiFi4 Exact GQA", "Q @ Kᵀ + causal_mask\nExact SFPU softmax\nprobs @ V (HiFi4!)", fc="#291722", ec=PINK, title_color=PINK)
    box(ax, 0.58, 0.535, 0.18, 0.12, "attn_heads_to_hidden.cpp", "Head-Parallel RISC-V\n14/16/32 cores (1/head)\nWrites [32, q_dim]", fc="#152b22", ec=GREEN, title_color=GREEN)
    box(ax, 0.36, 0.535, 0.18, 0.12, "O_proj + Residual", "8-Bank DRAM Sharded\n[q_dim → D] Matmul\nx_mid = x + o_out", fc="#1f1a38", ec=PURPLE)
    box(ax, 0.05, 0.535, 0.27, 0.12, "Hardened v2.2 Guarantees", "deferred_free keeps RISC-V DRAM\ntensors alive until Synchronize(dev)\nLayer-0 PCC = 0.9992 vs FP32 GQA!", fc="#162028", ec=TEAL, title_color=TEAL)

    arrow(ax, 0.19, 0.78, 0.22, 0.78, CYAN)
    arrow(ax, 0.38, 0.78, 0.41, 0.78, PURPLE)
    arrow(ax, 0.58, 0.78, 0.61, 0.78, GREEN)
    arrow(ax, 0.77, 0.78, 0.80, 0.78, YELLOW)
    arrow(ax, 0.875, 0.72, 0.875, 0.655, GREEN)
    arrow(ax, 0.80, 0.595, 0.76, 0.595, PINK)
    arrow(ax, 0.58, 0.595, 0.54, 0.595, GREEN)

    # Bottom row: MLP + LM Head
    group_box(ax, 0.03, 0.08, 0.94, 0.37, "Feed-Forward MLP (Fused L1 SwiGLU) & Direct-TILE LM Head ArgMax", ec=PURPLE, title_color=PURPLE)

    box(ax, 0.05, 0.26, 0.15, 0.12, "Post-Attn RMSNorm", "h2 = rms_norm(x_mid)\nShared L1-sharded copy\nfor Gate + Up!", fc="#132238", ec=CYAN)
    box(ax, 0.23, 0.26, 0.16, 0.12, "Gate & Up Linear", "8-Bank DRAM Sharded\n[D → FFN] BFP8/BFP4\nSingle interleaved_to_sharded", fc="#1f1a38", ec=PURPLE)
    box(ax, 0.42, 0.26, 0.18, 0.12, "fused_swiglu_*.cpp", "108/88-Core RISC-V L1\nSiLU(gate)*up in SRAM\n22.7× faster (25.8 µs!)", fc="#152b22", ec=GREEN, title_color=GREEN)
    box(ax, 0.63, 0.26, 0.15, 0.12, "Down + Residual", "8-Bank DRAM Sharded\n[FFN → D] BFP8/BFP4\nx = x_mid + ffn_out", fc="#1f1a38", ec=PURPLE)
    box(ax, 0.81, 0.26, 0.14, 0.12, "Final Norm + LM", "4-Chunk LM Head\n[D → 37,984 × 4]\n(151,936 vocab)", fc="#261d12", ec=YELLOW, title_color=YELLOW)

    box(ax, 0.42, 0.105, 0.53, 0.11, "tile_row_argmax.cpp — 108/88-Core Direct-TILE BF16 Integer ArgMax",
        "Branchless IEEE-754 BF16→int32 ordering (zero soft-float, zero untilize, NaN-safe)\nShrinks PCIe readback from 9.72 MB → 13.8 KiB/chunk (>200× faster, ~72 µs/chunk)!",
        fc="#152b22", ec=GREEN, title_color=GREEN)
    box(ax, 0.05, 0.105, 0.34, 0.11, "Loop: 24L (0.5B) / 28L (Q3-0.6B) / 36L (3B & 4B)",
        "Qwen3 has 100% 256-aligned dims (1024/2560/9728)\nEvery projection uses 8-bank DRAM sharding!",
        fc="#161d29", ec=CYAN)

    arrow(ax, 0.45, 0.535, 0.125, 0.382, PURPLE, label="x_mid", lx=0.33, ly=0.475)
    arrow(ax, 0.20, 0.32, 0.23, 0.32, CYAN)
    arrow(ax, 0.39, 0.32, 0.42, 0.32, PURPLE)
    arrow(ax, 0.60, 0.32, 0.63, 0.32, GREEN)
    arrow(ax, 0.78, 0.32, 0.81, 0.32, PURPLE)
    arrow(ax, 0.88, 0.26, 0.88, 0.215, YELLOW)

    plt.savefig(os.path.join(OUT_DIR, "02_qwen3_on_device_dataflow.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    mmd = """flowchart LR
    X["x [32, D]"] --> LN1["RMSNorm"] --> QKV["8-Bank Sharded QKV"] --> SPLIT["RISC-V qkv_split_to_heads"]
    SPLIT --> QKN["Qwen3 Per-Head QK-Norm + rotate_half_tile"]
    QKN --> ROPE["On-Device RoPE + KV Cache Insert"]
    ROPE --> GQA["HiFi4 Exact GQA (Q@K^T + Softmax + @V)"]
    GQA --> UNPACK["RISC-V attn_heads_to_hidden"] --> OPROJ["8-Bank Sharded O_proj + Residual"]
    OPROJ --> LN2["Post-Attn RMSNorm"] --> GU["8-Bank Sharded Gate & Up"]
    GU --> SWIGLU["108c RISC-V Fused L1 SwiGLU (25.8 us)"] --> DOWN["8-Bank Sharded Down + Residual"]
    DOWN --> LM["4-Chunk LM Head"] --> ARGMAX["108c RISC-V tile_row_argmax (13.8 KiB)"]
"""
    open(os.path.join(OUT_DIR, "02_qwen3_on_device_dataflow.mmd"), "w").write(mmd)


# ============================================================================
# DIAGRAM 3: Qwen3.5-4B 3:1 Hybrid Gated DeltaNet + Partial-RoPE Gated GQA
# ============================================================================
def diagram_03_qwen35_hybrid():
    fig, ax = new_canvas(
        "Qwen3.5-4B Hybrid Gated DeltaNet + Gated GQA on Grayskull e150",
        "32 Layers (3:1 Ratio: 24 Gated DeltaNet + 8 Full Gated GQA)  •  D=2560, FFN=9216, Vocab=248,320  •  All 256-Aligned",
    )

    # Left: 24 Gated DeltaNet layers
    group_box(ax, 0.03, 0.245, 0.450, 0.655, "24× Linear Attention (L0,1,2, 4,5,6, ..., 30) — Gated DeltaNet", ec=CYAN, fc="#0e1722", title_color=CYAN, title_size=9.2)
    box(ax, 0.050, 0.742, 0.410, 0.112, "1. RMSNorm(1+w) + 8-Bank Sharded Projs [Grayskull]",
        "in_proj_qkv (2560→8192) & in_proj_z (2560→4096) share 1 L1 h1\nin_proj_ab (2560→64) fused on-device • 100% 8-bank sharded!",
        fc="#1c1836", ec=PURPLE, title_size=9.1, body_size=8.0)
    box(ax, 0.050, 0.598, 0.410, 0.112, "2. Causal conv1d (k=4) + SiLU + L2-Norm [AVX2 FP32]",
        "conv_hist [8192×3] → SiLU → split Q[16,128], K[16,128], V[32,128]\nPer-head L2-Norm on Q (1/√128) & K • repeat_interleave(2) → 32h",
        fc="#112430", ec=CYAN, title_size=9.1, body_size=8.0)
    box(ax, 0.050, 0.428, 0.410, 0.138, "3. Gated Delta-Rule State S [32, 128, 128] (O(1) Mem)",
        "β = σ(b),  g = -exp(A_log) · softplus(a + dt_bias),  decay = exp(g)\nPass 1: S ← decay·S,  kv_mem = Sᵀk  |  δ = (v - kv_mem)·β\nPass 2: S ← S + k·δᵀ,  out = Sᵀq   (FP32 vs BF16 audited!)",
        fc="#122b20", ec=GREEN, title_color=GREEN, title_size=9.1, body_size=8.0)
    box(ax, 0.050, 0.268, 0.410, 0.128, "4. RMSNormGated + Sharded out_proj & MLP [Grayskull]",
        "norm(out)·w·SiLU(z) → out_proj (4096→2560) + residual\nPost-LN (1+w) → Gate/Up (9216) → 108c Fused L1 SwiGLU → Down",
        fc="#1c1836", ec=PURPLE, title_size=9.1, body_size=8.0)
    arrow(ax, 0.255, 0.742, 0.255, 0.710, PURPLE)
    arrow(ax, 0.255, 0.598, 0.255, 0.566, CYAN)
    arrow(ax, 0.255, 0.428, 0.255, 0.396, GREEN)

    # Right: 8 Full Gated GQA layers
    group_box(ax, 0.520, 0.245, 0.450, 0.655, "8× Full Attention (L3, 7, 11, 15, 19, 23, 27, 31) — Gated GQA", ec=ORANGE, fc="#1c1312", title_color=ORANGE, title_size=9.2)
    box(ax, 0.540, 0.742, 0.410, 0.112, "1. RMSNorm(1+w) + Sharded Q+Gate & KV [Grayskull]",
        "q_proj (2560→8192 = 16 heads × [256 Q | 256 gate])\nfused kv_proj (2560→2048 = 4 KV heads × 256) • 8-bank sharded!",
        fc="#1c1836", ec=PURPLE, title_size=9.1, body_size=8.0)
    box(ax, 0.540, 0.598, 0.410, 0.112, "2. Zero-Centered QK-Norm + 25% Partial RoPE (64/256)",
        "q_norm (1+w) & k_norm (1+w) over head_dim=256\nRotary embeddings on dims [0..63] (θ=10⁷), [64..255] pass-through!",
        fc="#261c12", ec=YELLOW, title_color=YELLOW, title_size=9.1, body_size=8.0)
    box(ax, 0.540, 0.428, 0.410, 0.138, "3. Causal GQA (16Q / 4KV, gqa=4) + Output Gate",
        "4× smaller KV cache than 32L Transformer (only 8 KV layers!)\nattn_out = Softmax(Q·Kᵀ / √256) · V\nattn_out ← attn_out ⊙ σ(gate)  (suppresses attention sinks!)",
        fc="#291722", ec=PINK, title_color=PINK, title_size=9.1, body_size=8.0)
    box(ax, 0.540, 0.268, 0.410, 0.128, "4. Sharded o_proj (4096→2560) + Fused MLP [Grayskull]",
        "o_proj + residual → Post-LN (1+w) → Gate/Up (2560→9216)\n108-Core Custom RISC-V Fused L1 SwiGLU → Down (9216→2560)",
        fc="#1c1836", ec=PURPLE, title_size=9.1, body_size=8.0)
    arrow(ax, 0.745, 0.742, 0.745, 0.710, PURPLE)
    arrow(ax, 0.745, 0.598, 0.745, 0.566, YELLOW)
    arrow(ax, 0.745, 0.428, 0.745, 0.396, PINK)

    # Connecting 3:1 rhythm
    arrow(ax, 0.480, 0.55, 0.520, 0.55, TEAL, label="3:1", ly=0.592)

    # Bottom: 248,320 Vocab LM Head + MTP
    group_box(ax, 0.03, 0.035, 0.94, 0.175, "Output Head & Grayskull Memory Fit (Single e150 8 GB DRAM: ~4.5 GB BFP8 / ~2.4 GB BFP4)", ec=GREEN, fc="#0f1b15", title_color=GREEN, title_size=9.4)
    box(ax, 0.052, 0.055, 0.432, 0.108, "Zero-Centered Final Norm (1+w) + 8-Chunk Tied LM Head",
        "248,320 vocab = 8 × 31,040 (970 exact 32-col tiles/chunk)\n108-Core RISC-V tile_row_argmax.cpp → 13.8 KiB PCIe readback!",
        fc="#152b22", ec=GREEN, title_size=9.4, body_size=8.1)
    box(ax, 0.516, 0.055, 0.432, 0.108, "Why Hybrid Architecture Shines on Deprecated Grayskull",
        "99.5% of weight bytes (4.2B) run 8-bank DRAM-sharded on e150\nAVX2 FP32 DeltaNet avoids Grayskull 16-bit DST state drift (audited!)",
        fc="#142230", ec=TEAL, title_size=9.4, body_size=8.1)

    plt.savefig(os.path.join(OUT_DIR, "03_qwen35_hybrid_deltanet_architecture.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    mmd = """flowchart TB
    IN["Token Embed (248,320 vocab, D=2560)"] --> LOOP["32 Layers (3:1 Hybrid Pattern)"]
    subgraph LIN["24x Gated DeltaNet Layers"]
        L1["RMSNorm(1+w) + 8-Bank Sharded in_proj_qkv/z/ab (Grayskull)"]
        L2["Depthwise conv1d(k=4) + SiLU + L2Norm + Delta-Rule S[32,128,128] (AVX2 FP32)"]
        L3["RMSNormGated(w, silu(z)) + 8-Bank Sharded out_proj + 108c Fused L1 SwiGLU"]
        L1 --> L2 --> L3
    end
    subgraph FULL["8x Full Gated GQA Layers (L3,7,11,15,19,23,27,31)"]
        F1["RMSNorm(1+w) + 8-Bank Sharded Q+Gate(8192) & KV(2048)"]
        F2["Zero-Centered QK-Norm(hd=256) + 25% Partial RoPE(64) + GQA * sigmoid(gate)"]
        F3["8-Bank Sharded o_proj + 108c Fused L1 SwiGLU"]
        F1 --> F2 --> F3
    end
    LOOP --> LIN --> FULL --> LM["Final RMSNorm(1+w) + 8-Chunk 248K LM Head + 108c RISC-V tile_row_argmax"]
"""
    open(os.path.join(OUT_DIR, "03_qwen35_hybrid_deltanet_architecture.mmd"), "w").write(mmd)


# ============================================================================
# DIAGRAM 4: Dual-Card Lossless Speculative Decoding Timeline
# ============================================================================
def diagram_04_specdecode():
    fig, ax = new_canvas(
        "Dual-Card Lossless Speculative Decoding on Grayskull (e75 Draft → e150 Batched Verify)",
        "Single-Tile Batched Verification (K+1 Tokens in ONE 32-Row Tile) + Zero-Cost Fused Bonus-Round KV Sync",
    )

    # Row 1: Solo e150 baseline
    group_box(ax, 0.03, 0.67, 0.94, 0.21, "Baseline: Solo e150 Target Model (1 Token Verified per Full 36-Layer DRAM Sweep — Memory-Bandwidth Bound)", ec=ORANGE, fc="#1a1211", title_color=ORANGE)
    for i in range(6):
        box(ax, 0.055 + i * 0.15, 0.70, 0.135, 0.125, f"Step t+{i}", "1 token in 32-row tile\n(31 rows padded 0!)\n~79–95 ms/tok", fc="#2b1915", ec=ORANGE, title_size=9.5, body_size=8.0)
        if i < 5:
            arrow(ax, 0.19 + i * 0.15, 0.762, 0.205 + i * 0.15, 0.762, ORANGE, lw=1.6)

    # Row 2: Dual-card speculative decoding
    group_box(ax, 0.03, 0.12, 0.94, 0.50, "Dual-Card Lossless Speculative Decoding (e75 0.5B/0.6B → e150 3B/4B) — 100% Bit-Exact Output (ExactMatch = YES)", ec=GREEN, fc="#0e1913", title_color=GREEN)

    # e75 lane
    ax.text(0.055, 0.555, "Device 1: e75 Draft (88c, 29 W)", color=CYAN, fontsize=10.5, fontweight="bold")
    box(ax, 0.055, 0.425, 0.13, 0.105, "Draft d₁", "On-Device 0.5B/0.6B\n~28 ms (35+ tok/s)", fc="#13253a", ec=CYAN)
    box(ax, 0.205, 0.425, 0.13, 0.105, "Draft d₂", "On-Device 0.5B/0.6B\n~28 ms", fc="#13253a", ec=CYAN)
    box(ax, 0.355, 0.425, 0.12, 0.105, "Draft d_K", "K = 2..4 tokens\n(12–16 B PCIe!)", fc="#13253a", ec=CYAN)
    arrow(ax, 0.185, 0.478, 0.205, 0.478, CYAN)
    arrow(ax, 0.335, 0.478, 0.355, 0.478, CYAN)

    # e150 lane
    ax.text(0.055, 0.355, "Device 0: e150 Verifier (108c, 48 W)", color=PURPLE, fontsize=10.5, fontweight="bold")
    box(ax, 0.495, 0.245, 0.23, 0.135, "ONE Batched Verify Pass!",
        "Packs [last, d₁, ..., d_K] into\nONE exact 32-row GQA tile:\nQwen2.5-3B: S≤4 (gqa=8)\nQwen3-4B: S≤8 (gqa=4)!",
        fc="#26193f", ec=PURPLE, title_color=PURPLE)
    arrow(ax, 0.475, 0.45, 0.495, 0.34, GREEN, label="K IDs\n(16 B)", lx=0.47, ly=0.39)

    box(ax, 0.755, 0.395, 0.195, 0.14, "Exact Greedy Accept",
        "Accept longest matching\nprefix + 1 verifier token\n(up to K+1 tokens/round!)\nExactMatch = YES (100%)",
        fc="#142d20", ec=GREEN, title_color=GREEN)
    box(ax, 0.755, 0.200, 0.195, 0.15, "Fused Bonus KV Sync",
        "When all K match, feed\n[d_K, bonus] in ONE 2-row\ndraft pass on next round!\n(Zero extra e75 pass!)",
        fc="#261e12", ec=YELLOW, title_color=YELLOW)

    arrow(ax, 0.725, 0.34, 0.755, 0.45, GREEN)
    arrow(ax, 0.852, 0.395, 0.852, 0.350, YELLOW)
    arrow(ax, 0.755, 0.24, 0.12, 0.425, YELLOW, rad=-0.22, ls="--", label="Next Round (kv.truncate)", lx=0.36, ly=0.18)

    # Bottom takeaway strip
    box(ax, 0.03, 0.03, 0.94, 0.065, "Why Grayskull Makes Batched Verification Virtually Free",
        "Matmuls operate on 32×32 tiles: verifying S = 3..5 tokens reads the EXACT SAME DRAM weight bytes as S = 1 (1.03× cost for 2.0–2.8× verified tokens)!",
        fc="#161b22", ec=TEAL, title_color=TEAL, body_size=8.8)

    plt.savefig(os.path.join(OUT_DIR, "04_lossless_speculative_decoding_flow.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    mmd = """sequenceDiagram
    participant E75 as Grayskull e75 (Draft: 0.5B / 0.6B)
    participant Host as Host C++20 Coordinator
    participant E150 as Grayskull e150 (Verifier: 3B / 4B)
    Note over E75,E150: Parallel Prompt Prefill on Both Cards
    loop Until EOS or Target Length
        E75->>Host: Draft K tokens (d1..dK) + fused bonus KV sync
        Host->>E150: Send [last_verified, d1..dK] (16 bytes!)
        Note over E150: ONE 32-row GQA Tile Pass (same weight DRAM BW as S=1!)
        E150->>Host: Batched ArgMax predictions [v0..vK] (13.8 KiB)
        Host->>Host: Exact Greedy Match -> emit 1..K+1 bit-exact tokens
        Host->>E150: kv_v.truncate(v_pos)
    end
"""
    open(os.path.join(OUT_DIR, "04_lossless_speculative_decoding_flow.mmd"), "w").write(mmd)


if __name__ == "__main__":
    diagram_01_system()
    print("Generated diagrams/01_dual_grayskull_system_architecture.{png,mmd}")
    diagram_02_qwen3_dataflow()
    print("Generated diagrams/02_qwen3_on_device_dataflow.{png,mmd}")
    diagram_03_qwen35_hybrid()
    print("Generated diagrams/03_qwen35_hybrid_deltanet_architecture.{png,mmd}")
    diagram_04_specdecode()
    print("Generated diagrams/04_lossless_speculative_decoding_flow.{png,mmd}")
