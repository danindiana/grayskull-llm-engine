#!/usr/bin/env python3
"""
Generate dark-theme architecture & thermal-hysteresis diagrams (.png + .mmd)
for hardware_notes/fan_control/diagrams/.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagrams")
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
        body_color="#c9d1d9", title_size=9.5, body_size=8.1, lw=1.8, radius=0.015):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.007,rounding_size={radius}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, alpha=0.96, zorder=3)
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * 0.73, title, ha="center", va="center",
                color=title_color, fontsize=title_size, fontweight="bold", zorder=4)
        ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
                color=body_color, fontsize=body_size, linespacing=1.30, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                color=title_color, fontsize=title_size, fontweight="bold", zorder=4)


def group_box(ax, x, y, w, h, title, ec="#30363d", fc="#11161d", title_color="#58a6ff", title_size=9.5):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.018",
                       facecolor=fc, edgecolor=ec, linewidth=1.6, linestyle="--", alpha=0.88, zorder=1)
    ax.add_patch(p)
    ax.text(x + 0.014, y + h - 0.014, title, ha="left", va="top",
            color=title_color, fontsize=title_size, fontweight="bold", zorder=2)


def arrow(ax, x0, y0, x1, y1, color="#58a6ff", label="", lx=None, ly=None, lw=2.0, ls="-"):
    arr = FancyArrowPatch((x0, y0), (x1, y1),
                          arrowstyle="-|>,head_length=7,head_width=4.5",
                          color=color, linewidth=lw, linestyle=ls, zorder=5)
    ax.add_patch(arr)
    if label:
        mx = (x0 + x1) / 2 if lx is None else lx
        my = (y0 + y1) / 2 if ly is None else ly
        ax.text(mx, my, label, ha="center", va="center", color=color, fontsize=8.0,
                fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.20", fc=BG, ec=color, lw=0.8, alpha=0.92))


# ============================================================================
# DIAGRAM 1: Stock Grayskull vs Wormhole/Blackhole vs Motherboard PWM Loop
# ============================================================================
def diagram_01_thermal_stack():
    fig, ax = plt.subplots(figsize=(16, 9.2), dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.968, "Why Grayskull (e75 / e150) Has Zero Fan Hysteresis — And How to Add Closed-Loop PWM",
            ha="center", va="center", color=TEXT, fontsize=14.4, fontweight="bold")
    ax.text(0.5, 0.933, "Forensic Stack Comparison: Stock Grayskull (ARC 1.7.0.0)  vs  Wormhole/Blackhole  vs  Linux hwmon Workaround",
            ha="center", va="center", color=MUTED, fontsize=10.0)

    # Column 1: Stock Grayskull (Open Loop — No Fan Control!)
    group_box(ax, 0.03, 0.08, 0.295, 0.81, "1. Stock Grayskull (e75 / e150) — Open Loop", ec=ORANGE, fc="#1a1211", title_color=ORANGE, title_size=9.3)
    box(ax, 0.050, 0.72, 0.255, 0.115, "Linux tt-kmd 1.33 (grayskull.c)",
        "Read-only hwmon: temp1, in0, curr1, power1\nNO fan1_input  •  NO writable pwm1",
        fc="#261816", ec=ORANGE, title_color=ORANGE)
    box(ax, 0.050, 0.545, 0.255, 0.125, "ARC L2 FW 1.7.0.0 (SR5 Opcodes)",
        "Clocks & Power States only (0x52..0x55, 0xA0..A5)\nNO SetFanSpeed / ForceFanSpeed opcode!\nTelemetry fan_speed = 0xFF (static sentinel)",
        fc="#261816", ec=PINK, title_color=PINK)
    box(ax, 0.050, 0.365, 0.255, 0.125, "No Board-Management MCU",
        "m3_app_fw_version = 0x0 (none on PCB!)\nboard_temp = 0x0  •  vreg_temp = 0x0\nZero closed-loop PID or hysteresis",
        fc="#221619", ec=YELLOW, title_color=YELLOW)
    box(ax, 0.050, 0.115, 0.255, 0.195, "Fixed-Speed Stock Blower Fan",
        "e150: passive 200W server card +\nbolted-on high-RPM active kit blower\n(loud even at 26.25°C / 15W idle!)\n\ne75: smaller fixed 75W blower (33.7°C)",
        fc="#2b1715", ec=ORANGE, title_color=ORANGE)
    arrow(ax, 0.178, 0.72, 0.178, 0.67, ORANGE, label="read-only", lx=0.235)
    arrow(ax, 0.178, 0.545, 0.178, 0.49, PINK, label="no PWM msg", lx=0.238)
    ax.text(0.178, 0.335, "✕  NO PWM WIRE / CONTROL PATH  ✕", ha="center", va="center",
            color=PINK, fontsize=8.4, fontweight="bold")

    # Column 2: Wormhole / Blackhole (Reference — Onboard BMC/DMC)
    group_box(ax, 0.352, 0.08, 0.295, 0.81, "2. Wormhole / Blackhole (Next-Gen Ref)", ec=PURPLE, fc="#151120", title_color=PURPLE, title_size=9.3)
    box(ax, 0.372, 0.72, 0.255, 0.115, "tt-kmd / tt-smi / luwen",
        "Reads live FanSpeed (%) & FanRpm\nSends ASIC_STATE0 (0xA0) handoff",
        fc="#211835", ec=PURPLE, title_color=PURPLE)
    box(ax, 0.372, 0.545, 0.255, 0.125, "ARC / SMC Firmware",
        "Dispatches thermal updates to BMC/DMC\nSupports ForcedFanSpeedUpdate msg\n(kCm2DmMsgIdForcedFanSpeedUpdate)",
        fc="#211835", ec=CYAN, title_color=CYAN)
    box(ax, 0.372, 0.365, 0.255, 0.125, "Dedicated M3 BMC / Zephyr DMC",
        "m3_app_fw != 0 (autonomous fan loop)\nReads ASIC, VREG & Board thermistors\nApplies built-in fan curve + hysteresis",
        fc="#192338", ec=TEAL, title_color=TEAL)
    box(ax, 0.372, 0.115, 0.255, 0.195, "4-Pin PWM Blower + Tachometer",
        "Starts at 100% safe fallback on boot,\ndrops to quiet idle after 0xA0 init,\nramps smoothly with real thermal load",
        fc="#162620", ec=GREEN, title_color=GREEN)
    arrow(ax, 0.50, 0.72, 0.50, 0.67, PURPLE)
    arrow(ax, 0.50, 0.545, 0.50, 0.49, CYAN)
    arrow(ax, 0.50, 0.365, 0.50, 0.31, TEAL, label="4-pin PWM", lx=0.555)

    # Column 3: Recommended Grayskull Workaround (Closed-Loop Host PWM!)
    group_box(ax, 0.675, 0.08, 0.295, 0.81, "3. Grayskull Fix: Host hwmon → MB PWM", ec=GREEN, fc="#0e1a13", title_color=GREEN, title_size=9.3)
    box(ax, 0.695, 0.72, 0.255, 0.115, "Grayskull ASIC Thermal Diode",
        "e150: 0000:01:00.0/hwmon/*/temp1_input\ne75:  0000:10:00.0/hwmon/*/temp1_input\n(live 1/16°C sensor via tt-kmd!)",
        fc="#132538", ec=CYAN, title_color=CYAN)
    box(ax, 0.695, 0.545, 0.255, 0.125, "CoolerControl or lm-sensors fancontrol",
        "Polls both grayskull temp1_input sensors\nComputes smooth curve + 4°C hysteresis\n& 5 s step-down delay (zero hunting!)",
        fc="#142b20", ec=GREEN, title_color=GREEN)
    box(ax, 0.695, 0.365, 0.255, 0.125, "Motherboard Super-I/O (nct6775)",
        "Drives 2 spare 4-pin MB PWM headers\n(pwm2 → e150 fan, pwm3 → e75 fan)\nReads real RPM tachometer feedback",
        fc="#14242b", ec=TEAL, title_color=TEAL)
    box(ax, 0.695, 0.115, 0.255, 0.195, "Quiet 4-Pin PWM Blower / Noctua Shroud",
        "Whisper-quiet 33% PWM @ idle (26–34°C)\nSmooth ramp under 49W LLM inference\n100% fail-safe @ 68°C (7°C below max)\nZero firmware flashing or brick risk!",
        fc="#142d20", ec=GREEN, title_color=GREEN)
    arrow(ax, 0.822, 0.72, 0.822, 0.67, CYAN, label="temp1_input", lx=0.888)
    arrow(ax, 0.822, 0.545, 0.822, 0.49, GREEN, label="PWM + hyst", lx=0.885)
    arrow(ax, 0.822, 0.365, 0.822, 0.31, TEAL, label="4-pin PWM", lx=0.882)

    plt.savefig(os.path.join(OUT_DIR, "01_grayskull_vs_wh_bh_thermal_stack.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    mmd = """flowchart TB
    subgraph GS["Stock Grayskull e75/e150 (Open Loop)"]
        G1["tt-kmd hwmon (Read-Only: temp1, power1, in0, curr1)"] --> G2["ARC L2 FW 1.7.0.0 (No PWM Opcode, fan_speed=0xFF)"]
        G2 --> G3["No M3 BMC (m3_app_fw=0x0)"]
        G4["Stock Blower: Fixed High RPM (Zero Hysteresis)"]
    end
    subgraph FIX["Recommended Closed-Loop Workaround (Zero FW Risk)"]
        F1["tt-kmd grayskull temp1_input (e150 & e75)"] --> F2["CoolerControl / fancontrol (Curve + 4C Hysteresis)"]
        F2 --> F3["Motherboard 4-Pin PWM Headers (nct6775)"]
        F3 --> F4["Quiet 4-Pin Blower / 3D-Printed Noctua Shroud"]
    end
"""
    open(os.path.join(OUT_DIR, "01_grayskull_vs_wh_bh_thermal_stack.mmd"), "w").write(mmd)


# ============================================================================
# DIAGRAM 2: Live Thermal Headroom & Recommended PWM + 4°C Hysteresis Curve
# ============================================================================
def diagram_02_hysteresis_curve():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), dpi=180)
    fig.patch.set_facecolor(BG)
    plt.subplots_adjust(wspace=0.25)

    def style(ax):
        ax.set_facecolor(PANEL)
        for s in ax.spines.values():
            s.set_color(BORDER)
        ax.tick_params(colors=TEXT, labelsize=9.2)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)
        ax.grid(True, color=BORDER, linestyle="--", alpha=0.45)

    # Panel A: Recommended PWM Curve with 4°C Hysteresis vs Stock Fixed Blower
    ax = axes[0]
    style(ax)
    t_up = np.array([20, 40, 48, 56, 64, 68, 75])
    p_up = np.array([33, 33, 45, 62, 85, 100, 100])
    # Ramp-down curve shifted 4°C cooler (true hysteresis band!)
    t_dn = np.array([20, 36, 44, 52, 60, 64, 75])
    p_dn = np.array([33, 33, 45, 62, 85, 100, 100])

    ax.axhline(100, color=ORANGE, ls=":", lw=2.2, label="Stock e150 Blower (Fixed ~100% / 0xFF, Zero Hysteresis)")
    ax.plot(t_up, p_up, color=CYAN, lw=2.6, marker="o", ms=5, label="Host PWM Ramp-Up Curve (Heating)")
    ax.plot(t_dn, p_dn, color=GREEN, lw=2.4, ls="--", marker="s", ms=4.5, label="Host PWM Ramp-Down Curve (-4°C Hysteresis)")
    ax.fill_betweenx(p_up[1:6], t_dn[1:6], t_up[1:6], color=TEAL, alpha=0.18, label="4°C Deadband (Prevents Acoustic Hunting)")

    ax.axvline(26.25, color=PURPLE, ls="-.", lw=1.4)
    ax.text(26.8, 17, "e150 Idle\n26.25°C\n(15 W)", color=PURPLE, fontsize=8.3, fontweight="bold")
    ax.axvline(33.69, color=YELLOW, ls="-.", lw=1.4)
    ax.text(34.3, 17, "e75 Idle\n33.69°C\n(15 W)", color=YELLOW, fontsize=8.3, fontweight="bold")
    ax.axvline(75.0, color=PINK, ls="--", lw=1.8)
    ax.text(74.2, 52, "ASIC temp1_max\n(75°C Throttle)", color=PINK, fontsize=8.3, fontweight="bold", ha="right")

    ax.set_xlim(20, 78)
    ax.set_ylim(0, 115)
    ax.set_xlabel("Grayskull ASIC Temperature via hwmon temp1_input (°C)")
    ax.set_ylabel("Fan PWM Duty Cycle (%)")
    ax.set_title("A. Stock Open-Loop vs Host-Controlled 4°C Hysteresis Curve", fontsize=11.0, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT)

    # Panel B: Live Measured Power & Thermal Headroom on spinoza
    ax = axes[1]
    style(ax)
    cats = ["e150 Idle\n(250 MHz)", "e150 LLM\n(Qwen3-4B /\nQwen3.5-4B)", "e150 TDP\nCeiling", "e75 Idle\n(250 MHz)", "e75 LLM\n(Qwen2.5-0.5B /\nQwen3-0.6B)", "e75 TDP\nCeiling"]
    watts = [15.0, 49.0, 170.0, 15.0, 29.0, 56.0]
    cols  = [PURPLE, CYAN, BORDER, YELLOW, GREEN, BORDER]
    edge_cols = [PURPLE, CYAN, PINK, YELLOW, GREEN, PINK]
    x = np.arange(len(cats))
    bars = ax.bar(x, watts, 0.56, color=cols, edgecolor=edge_cols, linewidth=1.8)
    for i, wv in enumerate(watts):
        pct = ""
        if i == 1: pct = "\n(29% TDP!)"
        elif i == 4: pct = "\n(52% TDP)"
        ax.text(i, wv + 4.0, f"{wv:.0f} W{pct}", ha="center", va="bottom",
                color=edge_cols[i] if i in (2, 5) else cols[i], fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Board Power Draw via hwmon power1_input (W)")
    ax.set_ylim(0, 200)
    ax.set_title("B. Measured LLM Power vs TDP Ceiling (Huge e150 Thermal Margin!)", fontsize=11.0, fontweight="bold")

    fig.suptitle("Grayskull Thermal Headroom & Closed-Loop Motherboard PWM Strategy (spinoza)",
                 fontsize=13.5, fontweight="bold", y=0.99, color=TEXT)
    plt.savefig(os.path.join(OUT_DIR, "02_hwmon_pwm_hysteresis_curve.png"), bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    mmd = """flowchart LR
    T["hwmon temp1_input (°C)"] -->|"<= 40°C"| P1["33% Quiet Idle PWM"]
    T -->|"40°C -> 68°C (+4°C Hysteresis)"| P2["Smooth Linear Ramp (No Acoustic Hunting)"]
    T -->|">= 68°C"| P3["100% Fail-Safe (7°C Margin Below 75°C Max)"]
"""
    open(os.path.join(OUT_DIR, "02_hwmon_pwm_hysteresis_curve.mmd"), "w").write(mmd)


if __name__ == "__main__":
    diagram_01_thermal_stack()
    print("Generated hardware_notes/fan_control/diagrams/01_grayskull_vs_wh_bh_thermal_stack.{png,mmd}")
    diagram_02_hysteresis_curve()
    print("Generated hardware_notes/fan_control/diagrams/02_hwmon_pwm_hysteresis_curve.{png,mmd}")
