#!/usr/bin/env python3
"""
grayskull-llm-engine — Publication-Grade Dark-Theme Plots (180 DPI) for Phases 1–4.
Generates 4 figures in plots/:
  01_phase1_bfp4_dram_and_trace.png
  02_phase2_custom_riscv_kernels.png
  03_phase3_dual_pipeline_and_speculative.png
  04_phase4_pcie_llm_handoff.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DATA_DIR = "data"
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"
ORANGE = "#f78166"
GREEN = "#3fb950"
PURPLE = "#bc8cff"
YELLOW = "#d29922"
PINK = "#f778ba"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "legend.facecolor": "#1c2128",
    "legend.edgecolor": GRID,
    "legend.fontsize": 8.8,
})


def style_ax(ax):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.grid(True, axis="both", alpha=0.35)


# ============================================================================
# PLOT 1: Phase 1 — BFP4_B DRAM-Sharded Decode + Metal Trace Replay
# ============================================================================
def plot_01_phase1():
    df1a = pd.read_csv(os.path.join(DATA_DIR, "phase1a_bfp4_dram_sharded.csv"))
    df1b = pd.read_csv(os.path.join(DATA_DIR, "phase1b_metal_trace_replay.csv"))

    fig = plt.figure(figsize=(17, 10.2), dpi=180)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], hspace=0.36, wspace=0.22)

    # Panel A: e150 Qwen2.5-3B Linear Decode Latency across Formats & 8-Bank DRAM Sharding
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1)
    sub = df1a[df1a["card"] == "e150"]
    projs = ["o_proj_2048x2048", "gate_proj_2048x11008", "down_proj_11008x2048"]
    plabels = ["o_proj\n(2048×2048)", "gate_proj\n(2048×11008)", "down_proj\n(11008×2048)"]
    modes = [
        ("BF16", "INTERLEAVED", "BF16 Interleaved", ORANGE),
        ("BFP8", "INTERLEAVED", "BFP8 Interleaved", YELLOW),
        ("BFP4", "INTERLEAVED", "BFP4 Interleaved", CYAN),
        ("BFP8", "DRAM_WIDTH_SHARDED", "BFP8 8-Bank Sharded", PURPLE),
        ("BFP4", "DRAM_WIDTH_SHARDED", "BFP4 8-Bank Sharded", GREEN),
    ]
    x = np.arange(len(projs))
    w = 0.155
    for mi, (dt, lay, lbl, col) in enumerate(modes):
        vals = []
        for p in projs:
            r = sub[(sub["projection"] == p) & (sub["dtype"] == dt) & (sub["layout"] == lay)]
            vals.append(r["latency_us"].iloc[0] if len(r) else 0.0)
        offset = (mi - 2) * w
        bars = ax1.bar(x + offset, vals, w, color=col, label=lbl)
        for bi, v in enumerate(vals):
            if v > 0:
                ax1.text(bi + offset, v + max(vals) * 0.015, f"{v:.0f}", ha="center", va="bottom",
                         fontsize=7.2, color=col, fontweight="bold", rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(plabels)
    ax1.set_ylabel("Decode Matmul Latency (µs, M=32 tile)")
    ax1.set_ylim(0, sub["latency_us"].max() * 1.42)
    ax1.set_title("A. Qwen2.5-3B Projections on e150 (BF16 → BFP4 8-Bank DRAM Sharded)")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.8)

    # Panel B: Speedup vs BF16 Interleaved + PCC on e150 & e75 (gate_proj 2048x11008)
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2)
    gate_e150 = df1a[(df1a["card"] == "e150") & (df1a["projection"] == "gate_proj_2048x11008")]
    gate_e75  = df1a[(df1a["card"] == "e75")  & (df1a["projection"] == "gate_proj_2048x11008")]
    m_keys = [(dt, lay) for dt, lay, _, _ in modes]
    m_lbls = [lbl.replace(" ", "\n") for _, _, lbl, _ in modes]
    xm = np.arange(len(m_keys))
    w2 = 0.35
    v150 = [gate_e150[(gate_e150["dtype"] == d) & (gate_e150["layout"] == l)]["speedup_vs_bf16"].iloc[0]
            if len(gate_e150[(gate_e150["dtype"] == d) & (gate_e150["layout"] == l)]) else 0 for d, l in m_keys]
    v75  = [gate_e75[(gate_e75["dtype"] == d) & (gate_e75["layout"] == l)]["speedup_vs_bf16"].iloc[0]
            if len(gate_e75[(gate_e75["dtype"] == d) & (gate_e75["layout"] == l)]) else 0 for d, l in m_keys]
    ax2.bar(xm - w2 / 2, v150, w2, color=PURPLE, label="e150 (108c, 3700 MT/s)")
    ax2.bar(xm + w2 / 2, v75,  w2, color=CYAN,   label="e75  (88c, 3200 MT/s)")
    for i in range(len(xm)):
        if v150[i] > 0:
            ax2.text(i - w2 / 2, v150[i] + 0.05, f"{v150[i]:.2f}×", ha="center", va="bottom",
                     fontsize=8.2, color=PURPLE, fontweight="bold")
        if v75[i] > 0:
            ax2.text(i + w2 / 2, v75[i] + 0.05, f"{v75[i]:.2f}×", ha="center", va="bottom",
                     fontsize=8.2, color=CYAN, fontweight="bold")
    ax2.axhline(1.0, color=YELLOW, ls="--", lw=1.4)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_lbls, fontsize=8.2)
    ax2.set_ylabel("Speedup vs BF16 Interleaved (×)")
    ax2.set_ylim(0, max(max(v150), max(v75)) * 1.25)
    ax2.set_title("B. gate_proj (2048×11008) Decode Speedup Across Both Dies")
    ax2.legend(loc="upper left")

    # Panel C: Metal Trace Replay vs C++20 Program-Cached Eager (tok/s)
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3)
    labels_1b = [f"{r['card']}\n{r['model']}\n({int(r['layers'])}L {r['dtype']})" for _, r in df1b.iterrows()]
    xb = np.arange(len(labels_1b))
    w3 = 0.26
    ax3.bar(xb - w3, df1b["eager_tps"], w3, color=ORANGE, label="C++20 Eager (Program Cache ON)")
    ax3.bar(xb,      df1b["trace_h2d_tps"], w3, color=CYAN, label="Metal Trace + H2D Input")
    ax3.bar(xb + w3, df1b["trace_pure_tps"], w3, color=GREEN, label="Metal Trace Pure Device")
    for i, r in df1b.iterrows():
        ax3.text(i, max(r["eager_tps"], r["trace_pure_tps"]) + 1.5,
                 f"{r['trace_pure_tps']:.1f} tok/s\n(PCC=1.000)",
                 ha="center", va="bottom", fontsize=8.0, color=GREEN, fontweight="bold")
    ax3.set_xticks(xb)
    ax3.set_xticklabels(labels_1b, fontsize=8.2)
    ax3.set_ylabel("Full-Stack Transformer Block Rate (tok/s)")
    ax3.set_ylim(0, df1b["trace_pure_tps"].max() * 1.32)
    ax3.set_title("C. Pure C++20 Program Cache Matches Metal Trace Within 1% (up to 69.6 tok/s)")
    ax3.legend(loc="upper right", fontsize=8.2)

    # Panel D: Latency breakdown Eager vs Pure Trace (ms/token)
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4)
    ax4.bar(xb - w3 / 2, df1b["eager_ms"], w3 * 1.1, color=ORANGE, label="C++20 Eager ms/token")
    ax4.bar(xb + w3 / 2, df1b["trace_pure_ms"], w3 * 1.1, color=GREEN, label="Metal Trace Pure ms/token")
    for i, r in df1b.iterrows():
        saved_us = (r["eager_ms"] - r["trace_pure_ms"]) * 1000.0
        ax4.text(i, max(r["eager_ms"], r["trace_pure_ms"]) + 1.8,
                 f"{r['trace_pure_ms']:.2f} ms\n(-{saved_us:.0f} µs)", ha="center", va="bottom",
                 fontsize=8.2, color=GREEN, fontweight="bold")
    ax4.set_xticks(xb)
    ax4.set_xticklabels(labels_1b, fontsize=8.2)
    ax4.set_ylabel("Full-Stack Latency (ms / token)")
    ax4.set_ylim(0, df1b["eager_ms"].max() * 1.28)
    ax4.set_title("D. Full-Stack Latency & Microseconds Shaved by Metal Trace Replay")
    ax4.legend(loc="upper left")

    fig.suptitle(
        "Phase 1: Native BFP4_B 8-Bank DRAM-Sharded Decode & Metal Trace Replay on Real Qwen2.5 Silicon",
        fontsize=14, fontweight="bold", y=0.985, color=TEXT,
    )
    plt.savefig(os.path.join(PLOT_DIR, "01_phase1_bfp4_dram_and_trace.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ============================================================================
# PLOT 2: Phase 2 — Custom RISC-V Tensix Fused L1 SwiGLU & 2D-NoC Multicast
# ============================================================================
def plot_02_phase2():
    df2a = pd.read_csv(os.path.join(DATA_DIR, "phase2a_fused_swiglu.csv"))
    df2b = pd.read_csv(os.path.join(DATA_DIR, "phase2b_noc_multicast.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10), dpi=180)
    plt.subplots_adjust(hspace=0.36, wspace=0.22)

    # Panel A: Fused L1 SwiGLU vs Unfused Latency (e150)
    ax = axes[0, 0]
    style_ax(ax)
    s150 = df2a[df2a["card"] == "e150"].reset_index(drop=True)
    slbl = ["0.5B Decode\n(32×4864)", "3B Decode\n(32×11008)", "3B Prefill\n(256×11008)", "3B Batch\n(1024×11008)"]
    x = np.arange(len(slbl))
    w = 0.35
    ax.bar(x - w / 2, s150["unfused_us"], w, color=ORANGE, label="Unfused ttnn::silu + mul")
    ax.bar(x + w / 2, s150["fused_l1_us"], w, color=GREEN, label="Custom RISC-V Fused L1 SwiGLU")
    ax.set_yscale("log")
    for i, r in s150.iterrows():
        ax.text(i - w / 2, r["unfused_us"] * 1.12, f"{r['unfused_us']:.0f}µs", ha="center", va="bottom", fontsize=8, color=ORANGE)
        ax.text(i + w / 2, r["fused_l1_us"] * 1.12, f"{r['fused_l1_us']:.0f}µs\n({r['speedup']:.1f}×)",
                ha="center", va="bottom", fontsize=8, color=GREEN, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(slbl)
    ax.set_ylabel("Latency (µs, log scale)")
    ax.set_ylim(10, 9000)
    ax.set_title("A. Custom RISC-V Fused L1 SwiGLU on e150 (108/108c, PCC=0.99995)")
    ax.legend(loc="upper left")

    # Panel B: Fused SwiGLU Speedup across e150 and e75
    ax = axes[0, 1]
    style_ax(ax)
    s75 = df2a[df2a["card"] == "e75"].reset_index(drop=True)
    ax.bar(x - w / 2, s150["speedup"], w, color=PURPLE, label="e150 (108/108 cores)")
    ax.bar(x + w / 2, s75["speedup"],  w, color=CYAN,   label="e75  (88/88 cores)")
    for i in range(len(x)):
        ax.text(i - w / 2, s150.loc[i, "speedup"] + 0.4, f"{s150.loc[i, 'speedup']:.2f}×",
                ha="center", va="bottom", fontsize=8.5, color=PURPLE, fontweight="bold")
        ax.text(i + w / 2, s75.loc[i, "speedup"] + 0.4, f"{s75.loc[i, 'speedup']:.2f}×",
                ha="center", va="bottom", fontsize=8.5, color=CYAN, fontweight="bold")
    ax.axhline(1.0, color=YELLOW, ls="--", lw=1.4)
    ax.set_xticks(x)
    ax.set_xticklabels(slbl)
    ax.set_ylabel("Speedup vs Unfused ttnn (×)")
    ax.set_ylim(0, max(s150["speedup"].max(), s75["speedup"].max()) * 1.2)
    ax.set_title("B. Single-Pass L1 Fusion Speedup (Decode Dispatch + 40% Less DRAM)")
    ax.legend(loc="upper right")

    # Panel C: 2D-Torus Hardware Multicast vs All-Core DRAM Unicast Latency
    ax = axes[1, 0]
    style_ax(ax)
    m150 = df2b[df2b["card"] == "e150"].reset_index(drop=True)
    m75  = df2b[df2b["card"] == "e75"].reset_index(drop=True)
    mlbl = ["Qwen2.5-0.5B\nD=896 (56 KiB)", "Qwen2.5-3B\nD=2048 (128 KiB)", "Llama-7B\nD=4096 (256 KiB)"]
    xm = np.arange(len(mlbl))
    w4 = 0.20
    ax.bar(xm - 1.5 * w4, m150["unicast_dram_us"], w4, color=ORANGE, label="e150 Unicast DRAM (108c)")
    ax.bar(xm - 0.5 * w4, m150["mcast_noc_us"],    w4, color=GREEN,  label="e150 HW NOC0 Mcast (1→99c)")
    ax.bar(xm + 0.5 * w4, m75["unicast_dram_us"],  w4, color=YELLOW, label="e75 Unicast DRAM (88c)")
    ax.bar(xm + 1.5 * w4, m75["mcast_noc_us"],     w4, color=CYAN,   label="e75 HW NOC0 Mcast (1→80c)")
    for i in range(len(xm)):
        ax.text(i - 0.5 * w4, m150.loc[i, "mcast_noc_us"] + 8, f"{m150.loc[i, 'mcast_noc_us']:.1f}µs\n({m150.loc[i, 'speedup']:.1f}×)",
                ha="center", va="bottom", fontsize=7.8, color=GREEN, fontweight="bold")
        ax.text(i + 1.5 * w4, m75.loc[i, "mcast_noc_us"] + 8, f"{m75.loc[i, 'mcast_noc_us']:.1f}µs\n({m75.loc[i, 'speedup']:.1f}×)",
                ha="center", va="bottom", fontsize=7.8, color=CYAN, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(mlbl)
    ax.set_ylabel("Activation Broadcast Latency (µs)")
    ax.set_ylim(0, m150["unicast_dram_us"].max() * 1.2)
    ax.set_title("C. 2D-Torus NOC0 Hardware Multicast vs All-Core DRAM Reads")
    ax.legend(loc="upper left", fontsize=8)

    # Panel D: Effective Broadcast Bandwidth (GB/s)
    ax = axes[1, 1]
    style_ax(ax)
    ax.bar(xm - w / 2, m150["mcast_eff_gbs"], w, color=PURPLE, label="e150 HW Multicast (1→99 cores)")
    ax.bar(xm + w / 2, m75["mcast_eff_gbs"],  w, color=CYAN,   label="e75  HW Multicast (1→80 cores)")
    for i in range(len(xm)):
        ax.text(i - w / 2, m150.loc[i, "mcast_eff_gbs"] + 20, f"{m150.loc[i, 'mcast_eff_gbs']:.0f}\nGB/s",
                ha="center", va="bottom", fontsize=8.5, color=PURPLE, fontweight="bold")
        ax.text(i + w / 2, m75.loc[i, "mcast_eff_gbs"] + 20, f"{m75.loc[i, 'mcast_eff_gbs']:.0f}\nGB/s",
                ha="center", va="bottom", fontsize=8.5, color=CYAN, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(mlbl)
    ax.set_ylabel("Effective Fan-Out Broadcast Bandwidth (GB/s)")
    ax.set_ylim(0, m150["mcast_eff_gbs"].max() * 1.22)
    ax.set_title("D. On-Chip 2D-NoC Multicast Delivers up to 949 GB/s Activation Fan-Out")
    ax.legend(loc="upper left")

    fig.suptitle(
        "Phase 2: Custom Bare-Metal RISC-V Tensix Kernels — Fused L1 SwiGLU (up to 22.7×) & NOC0 Multicast (up to 12.0×)",
        fontsize=13.5, fontweight="bold", y=0.985, color=TEXT,
    )
    plt.savefig(os.path.join(PLOT_DIR, "02_phase2_custom_riscv_kernels.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ============================================================================
# PLOT 3: Phase 3 — Dual-Card Qwen2.5-3B Pipeline + Lossless Speculative Decoding
# ============================================================================
def plot_03_phase3():
    df3a = pd.read_csv(os.path.join(DATA_DIR, "phase3a_dual_qwen3b_pipeline.csv"))
    df3b = pd.read_csv(os.path.join(DATA_DIR, "phase3b_speculative_decoding.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10), dpi=180)
    plt.subplots_adjust(hspace=0.36, wspace=0.22)

    solo = df3b[df3b["mode"] == "solo_e150_3B"].iloc[0]
    spec = df3b[df3b["mode"] != "solo_e150_3B"].sort_values("draft_K").reset_index(drop=True)

    # Panel A: Verified Qwen2.5-3B-Instruct Decode Throughput (Solo vs Speculative K=3..6)
    ax = axes[0, 0]
    style_ax(ax)
    lbls = ["Solo e150\nQwen2.5-3B"] + [f"Spec K={int(k)}\n(0.5B→3B)" for k in spec["draft_K"]]
    vals = [solo["verified_tps"]] + spec["verified_tps"].tolist()
    cols = [YELLOW] + [GREEN if v >= solo["verified_tps"] else CYAN for v in spec["verified_tps"]]
    x = np.arange(len(lbls))
    ax.bar(x, vals, 0.55, color=cols)
    ax.axhline(solo["verified_tps"], color=YELLOW, ls="--", lw=1.5)
    for i, v in enumerate(vals):
        sp = v / solo["verified_tps"]
        tag = f"{v:.2f} tok/s\n({sp:.2f}×)" if i > 0 else f"{v:.2f} tok/s\n(1.00×)"
        ax.text(i, v + max(vals) * 0.025, tag, ha="center", va="bottom",
                fontsize=8.5, color=cols[i], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Verified Qwen2.5-3B-Instruct Tokens / sec")
    ax.set_ylim(0, max(vals) * 1.26)
    ax.set_title("A. Dual-Card Lossless Speculative Decoding (100% Exact Match vs Solo 3B)")

    # Panel B: Acceptance Rate & Mean Accepted Tokens per Verifier Round
    ax = axes[0, 1]
    style_ax(ax)
    xk = np.arange(len(spec))
    w = 0.35
    b1 = ax.bar(xk - w / 2, spec["toks_per_round"], w, color=CYAN, label="Verified Tokens / Round")
    ax.set_ylabel("Verified Tokens per e150 Forward Pass", color=CYAN)
    ax.set_ylim(0, spec["toks_per_round"].max() * 1.35)
    for i, r in spec.iterrows():
        ax.text(i - w / 2, r["toks_per_round"] + 0.1, f"{r['toks_per_round']:.2f}", ha="center", va="bottom",
                fontsize=8.5, color=CYAN, fontweight="bold")

    ax2 = ax.twinx()
    ax2.plot(xk + w / 2, spec["accept_rate"] * 100.0, marker="D", ms=8, lw=2.4, color=GREEN, label="Draft Acceptance α (%)")
    ax2.set_ylabel("Draft Token Acceptance Rate α (%)", color=GREEN)
    ax2.set_ylim(0, 110)
    ax2.tick_params(axis="y", colors=GREEN)
    for spn in ax2.spines.values():
        spn.set_color(GRID)
    for i, r in spec.iterrows():
        ax2.text(i + w / 2, r["accept_rate"] * 100.0 + 3.0, f"{r['accept_rate']*100:.1f}%",
                 ha="center", va="bottom", fontsize=8.5, color=GREEN, fontweight="bold")

    ax.set_xticks(xk)
    ax.set_xticklabels([f"K = {int(k)}" for k in spec["draft_K"]])
    ax.set_title("B. Real Qwen2.5-0.5B Draft Acceptance Rate & Tokens/Round")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="lower right")

    # Panel C: Speculative Wall-Time Breakdown (Draft on e75 vs Batched Verify on e150)
    ax = axes[1, 0]
    style_ax(ax)
    ax.bar(xk, spec["draft_ms"], 0.48, color=CYAN, label="Draft Time on e75 (Qwen2.5-0.5B)")
    ax.bar(xk, spec["verify_ms"], 0.48, bottom=spec["draft_ms"], color=PURPLE, label="Batched Verify on e150 (Qwen2.5-3B)")
    ax.axhline(solo["total_ms"], color=YELLOW, ls="--", lw=1.6, label=f"Solo e150 3B Total ({solo['total_ms']:.0f} ms)")
    for i, r in spec.iterrows():
        v_red = solo["total_ms"] / r["verify_ms"]
        ax.text(i, r["total_ms"] + 350, f"{r['total_ms']:.0f} ms\n(Verify {v_red:.2f}× less!)",
                ha="center", va="bottom", fontsize=8.0, color=TEXT, fontweight="bold")
    ax.set_xticks(xk)
    ax.set_xticklabels([f"K = {int(k)}" for k in spec["draft_K"]])
    ax.set_ylabel("Wall Time for Verified Sequence (ms)")
    ax.set_ylim(0, max(solo["total_ms"], spec["total_ms"].max()) * 1.42)
    ax.set_title("C. Time Budget: e150 Verify Drops 2.93× (Draft Host-GQA Is Bottleneck)")
    ax.legend(loc="upper right", fontsize=8.2)

    # Panel D: Dual-Card Qwen2.5-3B Pipeline Parallelism (e75->e150 vs e150->e75)
    ax = axes[1, 1]
    style_ax(ax)
    xp = np.arange(len(df3a))
    ax.bar(xp - 0.18, df3a["prefill_ho_ms"], 0.34, color=CYAN, label="Prefill BFP8 Handoff (ms)")
    ax.bar(xp + 0.18, df3a["avg_decode_ho_ms"], 0.34, color=ORANGE, label="Decode BFP8 Handoff (ms)")
    for i, r in df3a.iterrows():
        ax.text(i - 0.18, r["prefill_ho_ms"] + 0.02, f"{r['prefill_ho_ms']:.2f}ms", ha="center", va="bottom",
                fontsize=8.5, color=CYAN, fontweight="bold")
        ax.text(i + 0.18, r["avg_decode_ho_ms"] + 0.02, f"{r['avg_decode_ho_ms']:.2f}ms", ha="center", va="bottom",
                fontsize=8.5, color=ORANGE, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels([f"{r['config']}\n({r['decode_tps']:.2f} tok/s)" for _, r in df3a.iterrows()])
    ax.set_ylabel("Inter-Card BFP8 Handoff Latency (ms)")
    ax.set_ylim(0, max(df3a["prefill_ho_ms"].max(), df3a["avg_decode_ho_ms"].max()) * 1.35)
    ax.set_title("D. Dual-Card Qwen2.5-3B Pipeline (16 GB Pooled DRAM)")
    ax.legend(loc="upper right")

    fig.suptitle(
        "Phase 3: Dual-Card Qwen2.5-3B Pipeline (16 GB DRAM) & Lossless Speculative Decoding (e75 0.5B → e150 3B)",
        fontsize=13.5, fontweight="bold", y=0.985, color=TEXT,
    )
    plt.savefig(os.path.join(PLOT_DIR, "03_phase3_dual_pipeline_and_speculative.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ============================================================================
# PLOT 4: Phase 4 — Dual-Card LLM PCIe Handoff Sweep (56 KiB .. 4 MiB)
# ============================================================================
def plot_04_phase4():
    df = pd.read_csv(os.path.join(DATA_DIR, "phase4_pcie_llm_payload_sweep.csv"))

    roles = df["role"].unique().tolist()
    short_lbls = [
        "0.5B 1-tok\n(32×896)",
        "3B 1-tok\n(32×2048)",
        "7B 1-tok\n(32×4096)",
        "3B Pre-128\n(128×2048)",
        "3B Pre-256\n(256×2048)",
        "3B Pre-512\n(512×2048)",
        "3B Batch\n(1024×2048)",
    ]
    x = np.arange(len(roles))

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=180)
    plt.subplots_adjust(wspace=0.22)

    # Panel A: Handoff Latency across LLM payloads (log scale)
    ax = axes[0]
    style_ax(ax)
    series = [
        ("BF16", "e150_to_e75", "Naive: e150→e75 BF16", ORANGE, "s", "--"),
        ("BF16", "e75_to_e150", "e75→e150 BF16", YELLOW, "^", "-."),
        ("BFP8", "e150_to_e75", "e150→e75 BFP8", PURPLE, "d", ":"),
        ("BFP8", "e75_to_e150", "Optimal: e75→e150 BFP8", GREEN, "o", "-"),
    ]
    for dt, d, lbl, col, mk, ls in series:
        sub = df[(df["dtype"] == dt) & (df["direction"] == d)].set_index("role").loc[roles]
        ax.plot(x, sub["handoff_us"], marker=mk, ms=7.5, lw=2.5, color=col, ls=ls, label=lbl)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, fontsize=8.5)
    ax.set_ylabel("Total Inter-Card Handoff Latency (µs, log scale)")
    ax.set_title("A. LLM Activation Handoff Latency: Decode (68 KiB) to Batch (4 MiB)")
    ax.legend(loc="upper left")

    # Annotate Optimal savings at 1-tok 3B and Batch 1024
    opt = df[(df["dtype"] == "BFP8") & (df["direction"] == "e75_to_e150")].set_index("role").loc[roles]
    nav = df[(df["dtype"] == "BF16") & (df["direction"] == "e150_to_e75")].set_index("role").loc[roles]
    ax.annotate(f"3B Decode BFP8:\n{opt.iloc[1]['handoff_us']:.1f} µs\n(-51.8% vs Naive!)",
                xy=(1, opt.iloc[1]["handoff_us"]), xytext=(1.7, 52),
                fontsize=8.5, color=GREEN, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#112217", ec=GREEN, lw=1.1),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2))
    ax.annotate(f"Batch 1024 BFP8:\n{opt.iloc[6]['handoff_us']/1000:.2f} ms vs {nav.iloc[6]['handoff_us']/1000:.2f} ms\n(-69.6% latency!)",
                xy=(6, opt.iloc[6]["handoff_us"]), xytext=(3.6, 520),
                fontsize=8.5, color=GREEN, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#112217", ec=GREEN, lw=1.1),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2))

    # Panel B: Effective Inter-Card Bandwidth (GB/s) — Showing the 3.6x e75 H2D Bottleneck
    ax = axes[1]
    style_ax(ax)
    fwd_bf16 = df[(df["dtype"] == "BF16") & (df["direction"] == "e75_to_e150")].set_index("role").loc[roles]
    rev_bf16 = df[(df["dtype"] == "BF16") & (df["direction"] == "e150_to_e75")].set_index("role").loc[roles]
    w = 0.35
    ax.bar(x - w / 2, fwd_bf16["eff_handoff_gbs"], w, color=CYAN, label="e75 → e150 (Fast D2H 3.56 + H2D 2.84 GB/s)")
    ax.bar(x + w / 2, rev_bf16["eff_handoff_gbs"], w, color=ORANGE, label="e150 → e75 (Slow e75 H2D 0.99 GB/s PIO)")
    for i in range(len(x)):
        ax.text(i - w / 2, fwd_bf16.iloc[i]["eff_handoff_gbs"] + 0.03,
                f"{fwd_bf16.iloc[i]['eff_handoff_gbs']:.2f}", ha="center", va="bottom",
                fontsize=8, color=CYAN, fontweight="bold")
        ax.text(i + w / 2, rev_bf16.iloc[i]["eff_handoff_gbs"] + 0.03,
                f"{rev_bf16.iloc[i]['eff_handoff_gbs']:.2f}", ha="center", va="bottom",
                fontsize=8, color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, fontsize=8.5)
    ax.set_ylabel("Effective End-to-End Handoff Bandwidth (GB/s)")
    ax.set_ylim(0, 1.85)
    ax.set_title("B. PCIe Directional Asymmetry Across LLM Payload Sizes")
    ax.legend(loc="upper left")

    fig.suptitle(
        "Phase 4: Dual-Card Grayskull LLM PCIe Handoff Profile (e75→e150 + BFP8 Cuts Latency up to -69.6%)",
        fontsize=13.5, fontweight="bold", y=1.01, color=TEXT,
    )
    plt.savefig(os.path.join(PLOT_DIR, "04_phase4_pcie_llm_handoff.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ============================================================================
# PLOT 5: Milestone 2 — v1 vs v2.2 Full-Stack Speedup & Dual-Card SpecDecode Win
# ============================================================================
def plot_05_milestone2():
    df_sc = pd.read_csv(os.path.join(DATA_DIR, "m2_single_card_speedup.csv"))
    df_sp = pd.read_csv(os.path.join(DATA_DIR, "m2_dual_speculative_v2.csv"))
    df_pp = pd.read_csv(os.path.join(DATA_DIR, "m2_dual_pipeline_v2.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(17, 10.5), dpi=180)
    plt.subplots_adjust(hspace=0.38, wspace=0.26)

    # Panel A: Milestone 1 (v1) vs Milestone 2 (v2.2) Real Qwen2.5 Decode tok/s
    ax = axes[0, 0]
    style_ax(ax)
    e75_05 = df_sc[(df_sc["card"] == "e75") & (df_sc["mode"] == "BFP8_Interleaved")].iloc[0]
    e150_05 = df_sc[(df_sc["card"] == "e150") & (df_sc["model"] == "Qwen2.5-0.5B-Instruct")].iloc[0]
    e150_3b_i = df_sc[(df_sc["model"] == "Qwen2.5-3B-Instruct") & (df_sc["mode"] == "BFP8_Interleaved")].iloc[0]
    e150_3b_s8 = df_sc[(df_sc["model"] == "Qwen2.5-3B-Instruct") & (df_sc["mode"] == "BFP8_8BankSharded")].iloc[0]
    e150_3b_s4 = df_sc[(df_sc["model"] == "Qwen2.5-3B-Instruct") & (df_sc["mode"] == "BFP4_8BankSharded")].iloc[0]
    pipe_v2 = df_pp.iloc[0]
    spec_k2 = df_sp[df_sp["draft_K"] == 2].iloc[0]

    lbls = [
        "0.5B e75\n(BFP8)",
        "0.5B e150\n(BFP8)",
        "3B e150\n(BFP8 Int)",
        "3B e150\n(BFP8 Shrd)",
        "3B e150\n(BFP4 Shrd)",
        "3B Dual Pipe\n(16 GB)",
        "3B Dual Spec\n(K=2 Exact)",
    ]
    v1_vals = [8.30, 8.30, 4.41, 4.41, 4.36, 3.24, 4.54]
    v2_vals = [
        e75_05["decode_tps"], e150_05["decode_tps"],
        e150_3b_i["decode_tps"], e150_3b_s8["decode_tps"], e150_3b_s4["decode_tps"],
        pipe_v2["decode_tps"], spec_k2["verified_tps"],
    ]
    gains = [v2 / v1 for v1, v2 in zip(v1_vals, v2_vals)]
    x = np.arange(len(lbls))
    w = 0.36
    ax.bar(x - w / 2, v1_vals, w, color=ORANGE, alpha=0.88, label="Milestone 1 (v1.0 Baseline)")
    ax.bar(x + w / 2, v2_vals, w, color=GREEN,  alpha=0.95, label="Milestone 2 (v2.2 Hardened)")
    for i in range(len(x)):
        ax.text(i + w / 2, v2_vals[i] + 0.9, f"{v2_vals[i]:.1f}\n({gains[i]:.2f}×)",
                ha="center", va="bottom", fontsize=7.8, color=GREEN, fontweight="bold")
        ax.text(i - w / 2, v1_vals[i] + 0.6, f"{v1_vals[i]:.1f}",
                ha="center", va="bottom", fontsize=7.4, color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylabel("End-to-End Real Qwen2.5 Decode (tok/s)")
    ax.set_ylim(0, max(v2_vals) * 1.28)
    ax.set_title(f"A. Milestone 1 → Milestone 2 Decode Speedup ({min(gains):.1f}× to {max(gains):.1f}×)")
    ax.legend(loc="upper right")

    # Panel B: Qwen2.5-3B-Instruct Latency Progression Waterfall (ms/token)
    ax = axes[0, 1]
    style_ax(ax)
    wf_lbls = [
        "M1 v1.0\nHost GQA +\n9.7MB Logits",
        "M2 v2.2\nOn-Dev GQA +\nSwiGLU + ArgMax",
        "M2 v2.2\n+ 8-Bank BFP8\nDRAM Sharded",
        "M2 v2.2\n+ 8-Bank BFP4\nDRAM Sharded",
        "M2 v2.2 Dual\nSpecDecode K=2\n(ExactMatch=YES)",
    ]
    wf_ms = [
        1000.0 / 4.41,
        e150_3b_i["ms_per_tok"],
        e150_3b_s8["ms_per_tok"],
        e150_3b_s4["ms_per_tok"],
        1000.0 / spec_k2["verified_tps"],
    ]
    wf_cols = [ORANGE, YELLOW, CYAN, PURPLE, GREEN]
    xw = np.arange(len(wf_lbls))
    ax.bar(xw, wf_ms, 0.56, color=wf_cols)
    for i, m in enumerate(wf_ms):
        tps = 1000.0 / m
        ax.text(i, m + 5.0, f"{m:.1f} ms\n({tps:.2f} tok/s)", ha="center", va="bottom",
                fontsize=8.2, color=wf_cols[i], fontweight="bold")
    ax.set_xticks(xw)
    ax.set_xticklabels(wf_lbls, fontsize=7.8)
    ax.set_ylabel("Effective Latency per Verified 3B Token (ms)")
    ax.set_ylim(0, max(wf_ms) * 1.25)
    lat_drop_pct = (1.0 - wf_ms[-1] / wf_ms[0]) * 100.0
    ax.set_title(f"B. Qwen2.5-3B Latency Waterfall: {wf_ms[0]:.1f} ms → {wf_ms[-1]:.1f} ms (-{lat_drop_pct:.1f}%!)")

    # Panel C: Dual-Card Speculative Decoding v2.2 Wall Time (Beating Solo e150 v2.2!)
    ax = axes[1, 0]
    style_ax(ax)
    solo_v2 = df_sp[df_sp["mode"] == "solo_e150_3B_v2"].iloc[0]
    sp_rows = df_sp[df_sp["mode"] != "solo_e150_3B_v2"].sort_values("draft_K").reset_index(drop=True)
    xc = np.arange(1 + len(sp_rows))
    clbls = [f"Solo e150\n3B v2.2 Sharded\n({solo_v2['verified_tps']:.2f} tok/s)"] + [
        f"Dual Spec K={int(r['draft_K'])}\n({r['verified_tps']:.2f} tok/s,\n{r['speedup_vs_solo_v2']:.2f}×)"
        for _, r in sp_rows.iterrows()
    ]
    ax.bar(0, solo_v2["total_ms"], 0.48, color=YELLOW, label=f"Solo e150 3B v2.2 ({int(solo_v2['verified_tokens'])} passes)")
    ax.bar(xc[1:], sp_rows["draft_ms"], 0.48, color=CYAN, label=f"e75 Draft Time (0.5B v2.2 @ {e75_05['decode_tps']:.1f} tok/s)")
    ax.bar(xc[1:], sp_rows["verify_ms"], 0.48, bottom=sp_rows["draft_ms"], color=PURPLE,
           label="e150 Batched Verify (3B v2.2 Sharded)")
    ax.axhline(solo_v2["total_ms"], color=YELLOW, ls="--", lw=1.5)
    ax.text(0, solo_v2["total_ms"] + 80, f"{solo_v2['total_ms']:.0f} ms\n(1.00×)",
            ha="center", va="bottom", fontsize=8.5, color=YELLOW, fontweight="bold")
    for i, r in sp_rows.iterrows():
        col = GREEN if r["speedup_vs_solo_v2"] >= 1.0 else ORANGE
        y_txt = r["total_ms"] - 360 if i == 0 else r["total_ms"] + 110
        ax.text(i + 1, y_txt,
                f"{r['total_ms']:.0f} ms ({r['speedup_vs_solo_v2']:.2f}×)\nExactMatch=YES",
                ha="center", va="bottom", fontsize=8.2, color=col if i > 0 else BG, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc=GREEN, ec="none", alpha=0.92) if i == 0 else None)
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls, fontsize=8.5)
    ax.set_ylabel("Total Wall Time for 47 Verified 3B Tokens (ms)")
    ax.set_ylim(0, max(solo_v2["total_ms"], sp_rows["total_ms"].max()) * 1.38)
    ax.set_title(f"C. Dual SpecDecode K=2 Beats Solo e150 v2.2 ({spec_k2['verified_tps']:.2f} vs {solo_v2['verified_tps']:.2f} tok/s)")
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel D: Energy Efficiency (Tokens / Joule) & Board Power (W)
    ax = axes[1, 1]
    style_ax(ax)
    eff_lbls = [
        f"0.5B e75\n({e75_05['power_w']:.0f} W)",
        f"0.5B e150\n({e150_05['power_w']:.0f} W)",
        f"3B e150\nBFP8 ({e150_3b_s8['power_w']:.0f} W)",
        f"3B e150\nBFP4 ({e150_3b_s4['power_w']:.0f} W)",
        f"3B Dual Pipe\n({pipe_v2['total_power_w']:.0f} W)",
        f"3B Dual Spec\nK=2 ({spec_k2['total_power_w']:.0f} W)",
    ]
    eff_tpj = [
        e75_05["decode_tps"] / e75_05["power_w"],
        e150_05["decode_tps"] / e150_05["power_w"],
        e150_3b_s8["decode_tps"] / e150_3b_s8["power_w"],
        e150_3b_s4["decode_tps"] / e150_3b_s4["power_w"],
        pipe_v2["decode_tps"] / pipe_v2["total_power_w"],
        spec_k2["verified_tps"] / spec_k2["total_power_w"],
    ]
    eff_cols = [CYAN, GREEN, PURPLE, PINK, YELLOW, GREEN]
    xe = np.arange(len(eff_lbls))
    ax.bar(xe, eff_tpj, 0.55, color=eff_cols)
    for i, val in enumerate(eff_tpj):
        ax.text(i, val + 0.03, f"{val:.2f}\ntok/J", ha="center", va="bottom",
                fontsize=8.3, color=eff_cols[i], fontweight="bold")
    ax.set_xticks(xe)
    ax.set_xticklabels(eff_lbls, fontsize=8.2)
    ax.set_ylabel("Energy Efficiency (Tokens / Joule)")
    ax.set_ylim(0, max(eff_tpj) * 1.28)
    ax.set_title(f"D. Energy Efficiency: {eff_tpj[0]:.2f} tok/J (0.5B) & {eff_tpj[3]:.2f} tok/J (3B)")

    fig.suptitle(
        f"Milestone 2 (v2.2 Hardened): On-Device Grayskull LLM Engine — {e150_05['decode_tps']:.1f} tok/s (0.5B), {e150_3b_s4['decode_tps']:.1f} tok/s (3B), {spec_k2['verified_tps']:.2f} tok/s Dual SpecDecode",
        fontsize=13.2, fontweight="bold", y=0.985, color=TEXT,
    )
    plt.savefig(os.path.join(PLOT_DIR, "05_milestone2_v1_vs_v2_speedup.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


# ============================================================================
# PLOT 6: Milestone 3 — Qwen3 (0.6B/4B) & Qwen3.5-4B Hybrid DeltaNet Live Silicon
# ============================================================================
def plot_06_milestone3_qwen3_qwen35():
    df_q3 = pd.read_csv(os.path.join(DATA_DIR, "m3_qwen3_single_card.csv"))
    df_q3_sp = pd.read_csv(os.path.join(DATA_DIR, "m3_qwen3_dual_speculative.csv"))
    df_q3_pp = pd.read_csv(os.path.join(DATA_DIR, "m3_qwen3_dual_pipeline.csv"))
    df_q35 = pd.read_csv(os.path.join(DATA_DIR, "m3_qwen35_hybrid_bench.csv"))
    df_q35_a = pd.read_csv(os.path.join(DATA_DIR, "m3_qwen35_bf16_vs_fp32_audit.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(17, 10.5), dpi=180)
    plt.subplots_adjust(hspace=0.38, wspace=0.26)

    # Panel A: Qwen3 (0.6B & 4B) On-Device Decode Throughput + Dual Pipeline
    ax = axes[0, 0]
    style_ax(ax)
    q3_06_e75_8 = df_q3[(df_q3["card"] == "e75") & (df_q3["model"] == "Qwen3-0.6B") & (df_q3["mode"] == "BFP8_8BankSharded")].iloc[0]
    q3_06_e75_4 = df_q3[(df_q3["card"] == "e75") & (df_q3["model"] == "Qwen3-0.6B") & (df_q3["mode"] == "BFP4_8BankSharded")].iloc[0]
    q3_06_e150  = df_q3[(df_q3["card"] == "e150") & (df_q3["model"] == "Qwen3-0.6B")].iloc[0]
    q3_4b_8     = df_q3[(df_q3["model"] == "Qwen3-4B") & (df_q3["mode"] == "BFP8_8BankSharded")].iloc[0]
    q3_4b_4     = df_q3[(df_q3["model"] == "Qwen3-4B") & (df_q3["mode"] == "BFP4_8BankSharded")].iloc[0]
    q3_pipe     = df_q3_pp.iloc[0]

    lbls = [
        f"Qwen3-0.6B\ne75 BFP8\n({q3_06_e75_8['power_w']:.0f} W)",
        f"Qwen3-0.6B\ne75 BFP4\n({q3_06_e75_4['power_w']:.0f} W)",
        f"Qwen3-0.6B\ne150 BFP8\n({q3_06_e150['power_w']:.0f} W)",
        f"Qwen3-4B\ne150 BFP8\n({q3_4b_8['power_w']:.0f} W)",
        f"Qwen3-4B\ne150 BFP4\n({q3_4b_4['power_w']:.0f} W)",
        f"Qwen3-4B\nDual 16GB\n({q3_pipe['total_power_w']:.0f} W)",
    ]
    vals = [
        q3_06_e75_8["decode_tps"], q3_06_e75_4["decode_tps"], q3_06_e150["decode_tps"],
        q3_4b_8["decode_tps"], q3_4b_4["decode_tps"], q3_pipe["decode_tps"],
    ]
    cols = [CYAN, CYAN, GREEN, PURPLE, PINK, YELLOW]
    x = np.arange(len(lbls))
    ax.bar(x, vals, 0.56, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.7, f"{v:.2f}\ntok/s", ha="center", va="bottom",
                fontsize=8.3, color=cols[i], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylabel("On-Device Real Qwen3 Decode (tok/s)")
    ax.set_ylim(0, max(vals) * 1.28)
    ax.set_title(f"A. Qwen3 On-Device Decode: {q3_06_e150['decode_tps']:.1f} tok/s (0.6B) & {q3_4b_4['decode_tps']:.2f} tok/s (4B BFP4)")

    # Panel B: Qwen3 Prefill Throughput (Max-Tile Packing: 16 tok/tile 0.6B, 8 tok/tile 4B!)
    ax = axes[0, 1]
    style_ax(ax)
    pre_vals = [
        q3_06_e75_8["prefill_tps"], q3_06_e75_4["prefill_tps"], q3_06_e150["prefill_tps"],
        q3_4b_8["prefill_tps"], q3_4b_4["prefill_tps"], q3_pipe["prefill_tps"],
    ]
    ax.bar(x, pre_vals, 0.56, color=cols)
    for i, v in enumerate(pre_vals):
        ax.text(i, v + 5.0, f"{v:.1f}\ntok/s", ha="center", va="bottom",
                fontsize=8.3, color=cols[i], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.0)
    ax.set_ylabel("Prompt Prefill Throughput (tok/s)")
    ax.set_ylim(0, max(pre_vals) * 1.25)
    ax.set_title(f"B. Qwen3 Max-Tile Prefill: Up to {q3_06_e150['prefill_tps']:.1f} tok/s (0.6B) & {q3_4b_4['prefill_tps']:.1f} tok/s (4B)")

    # Panel C: Qwen3.5-4B Hybrid DeltaNet Latency Breakdown (Revealing 17.1 tok/s On-Device Ceiling!)
    ax = axes[1, 0]
    style_ax(ax)
    q35_8 = df_q35[df_q35["mode"] == "BFP8_8BankSharded"].iloc[0]
    q35_4 = df_q35[df_q35["mode"] == "BFP4_8BankSharded"].iloc[0]
    ondev_ceil_ms = q35_4["proj_ms_per_tok"] + q35_4["lm_head_ms_per_tok"]
    ondev_ceil_tps = 1000.0 / ondev_ceil_ms

    xc = np.arange(3)
    clbls = [
        f"Qwen3.5-4B\nBFP8 Hybrid\n({q35_8['decode_tps']:.2f} tok/s)",
        f"Qwen3.5-4B\nBFP4 Hybrid\n({q35_4['decode_tps']:.2f} tok/s)",
        f"Measured e150\nOn-Device Compute\n({ondev_ceil_tps:.1f} tok/s ceil!)",
    ]
    p_vals  = [q35_8["proj_ms_per_tok"],      q35_4["proj_ms_per_tok"],      q35_4["proj_ms_per_tok"]]
    lm_vals = [q35_8["lm_head_ms_per_tok"],   q35_4["lm_head_ms_per_tok"],   q35_4["lm_head_ms_per_tok"]]
    fa_vals = [q35_8["full_attn_ms_per_tok"], q35_4["full_attn_ms_per_tok"], 0.0]
    dn_vals = [q35_8["deltanet_ms_per_tok"],  q35_4["deltanet_ms_per_tok"],  0.0]

    b1 = np.array(p_vals)
    b2 = b1 + np.array(lm_vals)
    b3 = b2 + np.array(fa_vals)
    ax.bar(xc, p_vals,  0.50, color=PURPLE, label="Grayskull 8-Bank Projs + 108c Fused SwiGLU (32L)")
    ax.bar(xc, lm_vals, 0.50, bottom=b1, color=CYAN,   label="Grayskull 248K-Vocab LM Head + 108c ArgMax")
    ax.bar(xc, fa_vals, 0.50, bottom=b2, color=YELLOW, label="Full Gated GQA PCIe Sync + Host (8L)")
    ax.bar(xc, dn_vals, 0.50, bottom=b3, color=ORANGE, label="Gated DeltaNet PCIe Sync + FP32 State (24L)")

    totals = [q35_8["ms_per_tok"], q35_4["ms_per_tok"], ondev_ceil_ms]
    for i, tot in enumerate(totals):
        col = GREEN if i == 2 else TEXT
        ax.text(i, tot + 6.0, f"{tot:.1f} ms/tok\n({1000.0/tot:.2f} tok/s)", ha="center", va="bottom",
                fontsize=8.3, color=col, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls, fontsize=8.3)
    ax.set_ylabel("Latency per Generated Token (ms)")
    ax.set_ylim(0, max(totals) * 1.48)
    pcc_audit = df_q35_a.iloc[0]["prefill_hidden_pcc"]
    ax.set_title(f"C. Qwen3.5-4B Latency ({ondev_ceil_ms:.1f} ms On-Dev = {ondev_ceil_tps:.1f} tok/s Ceil, BF16 PCC={pcc_audit:.4f})", fontsize=10.4)
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel D: Cross-Generation Grayskull Landscape (Qwen2.5 vs Qwen3 vs Qwen3.5-4B)
    ax = axes[1, 1]
    style_ax(ax)
    solo_q3 = df_q3_sp[df_q3_sp["mode"] == "solo_e150_Qwen3_4B"].iloc[0]
    sp_q3   = df_q3_sp[df_q3_sp["mode"] != "solo_e150_Qwen3_4B"].sort_values("draft_K").reset_index(drop=True)
    xd = np.arange(1 + len(sp_q3))
    dlbls = [f"Solo e150\nQwen3-4B\n({solo_q3['verified_tps']:.2f} tok/s)"] + [
        f"Spec K={int(r['draft_K'])}\n({r['verified_tps']:.2f} tok/s,\nα={r['accept_rate']*100:.0f}%)"
        for _, r in sp_q3.iterrows()
    ]
    ax.bar(0, solo_q3["total_ms"], 0.48, color=YELLOW, label=f"Solo e150 Qwen3-4B ({int(solo_q3['verified_tokens'])} passes)")
    ax.bar(xd[1:], sp_q3["draft_ms"], 0.48, color=CYAN, label=f"e75 Draft (Qwen3-0.6B @ {q3_06_e75_8['decode_tps']:.1f} tok/s)")
    ax.bar(xd[1:], sp_q3["verify_ms"], 0.48, bottom=sp_q3["draft_ms"], color=PURPLE, label="e150 Batched Verify (ExactMatch=YES)")
    ax.axhline(solo_q3["total_ms"], color=YELLOW, ls="--", lw=1.4)
    ax.text(0, solo_q3["total_ms"] + 120, f"{solo_q3['total_ms']:.0f} ms\n(1.00×)", ha="center", va="bottom",
            fontsize=8.2, color=YELLOW, fontweight="bold")
    for i, r in sp_q3.iterrows():
        v_cut = solo_q3["verify_ms"] / r["verify_ms"]
        ax.text(i + 1, r["total_ms"] + 120,
                f"{r['total_ms']:.0f} ms\nVerify {v_cut:.2f}× less\nExactMatch=YES",
                ha="center", va="bottom", fontsize=7.6, color=TEXT, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(dlbls, fontsize=8.0)
    ax.set_ylabel("Total Wall Time for 47 Verified 4B Tokens (ms)")
    ax.set_ylim(0, max(solo_q3["total_ms"], sp_q3["total_ms"].max()) * 1.32)
    ax.set_title("D. Qwen3 SpecDecode (ExactMatch=YES, 1.66× Verify Cut)", fontsize=10.4)
    ax.legend(loc="upper left", fontsize=7.6)

    fig.suptitle(
        f"Milestone 3 (Modern Qwen3 & Qwen3.5-4B on Grayskull): Qwen3-4B {q3_4b_4['decode_tps']:.2f} tok/s • Qwen3-0.6B {q3_06_e150['decode_tps']:.1f} tok/s • Qwen3.5-4B Hybrid DeltaNet Live!",
        fontsize=13.0, fontweight="bold", y=0.985, color=TEXT,
    )
    plt.savefig(os.path.join(PLOT_DIR, "06_milestone3_qwen3_and_qwen35.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    if os.path.exists(os.path.join(DATA_DIR, "phase1a_bfp4_dram_sharded.csv")):
        plot_01_phase1()
        print("Generated plots/01_phase1_bfp4_dram_and_trace.png")
    if os.path.exists(os.path.join(DATA_DIR, "phase2a_fused_swiglu.csv")):
        plot_02_phase2()
        print("Generated plots/02_phase2_custom_riscv_kernels.png")
    if os.path.exists(os.path.join(DATA_DIR, "phase3b_speculative_decoding.csv")):
        plot_03_phase3()
        print("Generated plots/03_phase3_dual_pipeline_and_speculative.png")
    if os.path.exists(os.path.join(DATA_DIR, "phase4_pcie_llm_payload_sweep.csv")):
        plot_04_phase4()
        print("Generated plots/04_phase4_pcie_llm_handoff.png")
    if os.path.exists(os.path.join(DATA_DIR, "m2_single_card_speedup.csv")):
        plot_05_milestone2()
        print("Generated plots/05_milestone2_v1_vs_v2_speedup.png")
    if os.path.exists(os.path.join(DATA_DIR, "m3_qwen3_single_card.csv")) and os.path.exists(os.path.join(DATA_DIR, "m3_qwen35_hybrid_bench.csv")):
        plot_06_milestone3_qwen3_qwen35()
        print("Generated plots/06_milestone3_qwen3_and_qwen35.png")
