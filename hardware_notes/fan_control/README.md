# Grayskull (`e75` / `e150`) Fan Modulation & Thermal Hysteresis Audit

> **TL;DR:** There is **zero software fan speed modulation or thermal hysteresis** exposed on Tenstorrent Grayskull (`e75` / `e150`) cards. Neither `tt-kmd`, `tt-umd`/`luwen`, nor Grayskull's ARC L2 firmware (`1.7.0.0`, bundle `80.17.0.0`) implements PWM fan control or a board-management MCU (`m3_app_fw_version = 0x0`). The stock `e150` active-cooling blower runs at fixed high RPM (making it noticeably louder than the 75 W `e75` blower). However, because `tt-kmd` exports live ASIC temperatures via standard Linux `hwmon`, you can achieve true closed-loop PWM + hysteresis by routing the fans to motherboard 4-pin PWM headers driven by `fancontrol` or `CoolerControl`.

---

## Visual Overview (`diagrams/`)

![Why Grayskull Has Zero Fan Hysteresis & Closed-Loop Motherboard PWM Fix](diagrams/01_grayskull_vs_wh_bh_thermal_stack.png)

![Grayskull Thermal Headroom & Closed-Loop 4C Hysteresis Curve](diagrams/02_hwmon_pwm_hysteresis_curve.png)

*Editable Mermaid sources live alongside the PNGs in [`diagrams/`](diagrams/) and can be regenerated via [`generate_fan_diagrams.py`](generate_fan_diagrams.py).*

---

## 1. Forensic Evidence Across All Three Stack Layers (`spinoza`)

### A. Live Silicon ARC Telemetry (`pyluwen` — [`spinoza_fan_telemetry_snapshot.txt`](spinoza_fan_telemetry_snapshot.txt))

Captured at dead idle (`15 W`, `250 MHz` AICLK, `ARC FW 1.7.0.0`, `Bundle 80.17.0.0`):

| Metric | Device 0: `e150` (`0000:01:00.0`) | Device 1: `e75` (`0000:10:00.0`) | Meaning |
| :--- | :---: | :---: | :--- |
| `asic_temperature` | **`26.25°C`** | **`33.69°C`** | Cold idle — well below `75°C` `temp1_max` |
| `power` / `tdp_max` | `15 W` / `170 W` | `15 W` / `56 W` | Idle state (`250 MHz`) |
| **`fan_speed`** (`offset + 0x4C`) | **`255` (`0xFF`)** | **`255` (`0xFF`)** | Static `0xFF` sentinel — never modulates with temp |
| **`m3_app_fw_version`** | **`0x0`** | **`0x0`** | **No Cortex-M3 BMC** (unlike Wormhole / Blackhole) |
| `board_temperature` | `0x0` | `0x0` | Not populated on Grayskull |
| `vreg_temperature` | `0x0` | `0x0` | Not populated on Grayskull |

### B. Linux Kernel Driver (`tt-kmd 1.33.0`, `/usr/src/tenstorrent-1.33/grayskull.c`)

In `grayskull.c` (`gs_hwmon_attributes`, lines 656–680), `tt-kmd` registers **only four read-only `hwmon` channels** for Grayskull:
- `temp1_input` / `temp1_max` (`asic_temp`, `75000 m°C`)
- `in0_input` / `in0_max` (`vcore`)
- `curr1_input` / `curr1_max` (`current`)
- `power1_input` / `power1_max` (`power`)

There is **no `fan1_input` tachometer channel** and **no writable `pwm1` / `pwm1_enable` control file** under `/sys/bus/pci/devices/0000:{01,10}:00.0/hwmon/hwmon*/` or `/sys/class/tenstorrent/tenstorrent!{0,1}/`.

### C. Grayskull ARC Firmware Opcode Table (`grayskull.c` & `luwen v0.7.1` `arc_msg.rs`)

Grayskull's ARC scratch-register (`SR5`, `0xAA00 | msg_id`) message table implements only:
- Power/clock states: `0x52` (`Busy`), `0x53` (`ShortIdle`), `0x54` (`LongIdle`), `0x55` (`Shutdown`), `0xA0–0xA5` (`AState0/1/3/5`)
- Control/queries: `0x11` (`Nop`), `0x29–0x2B` (`SPI`), `0x2C` (`GetSmbusTelemetryAddr`), `0x34` (`GetAiclk`), `0x56` (`TriggerReset`), `0x57` (`GetHarvesting`), `0x90` (`Test`), `0x9E` (`PCIeMutexAcquire`), `0xAF` (`ToggleTensixReset`), `0xB7` (`CurrDate`), `0xB9` (`GetVersion`), `0xBA–0xBB` (`RiscVReset`/`SafeClks`)

There is **no `SetFanSpeed`, `ForceFanSpeed`, or PWM curve opcode** in Grayskull ARC firmware. Active closed-loop firmware fan control (`m3_app_fw` / DMC `kCm2DmMsgIdForcedFanSpeedUpdate`) was only introduced in **Wormhole** and **Blackhole**. Because the `e150` was originally designed as a passive 200 W server-airflow card, its bolted-on desktop Active Cooling Kit blower runs unmodulated at a much higher fixed RPM than the 75 W `e75` blower.

---

## 2. How to Get True Quiet PWM + Thermal Hysteresis on `e75` & `e150`

### Thermal Headroom Observed Under Real LLM Inference
During our heaviest full-stack live-silicon LLM benchmarks (`Qwen2.5-3B`, `Qwen3-4B`, and `Qwen3.5-4B`):
- **`e150` (`170 W` TDP, `75°C` max):** peaked at only **`48–49 W`** (~`29%` of TDP) and stayed far below `75°C`.
- **`e75` (`56 W` TDP, `75°C` max):** peaked at **`29–30 W`** (~`53%` of TDP).

### Recommended Hardware + Linux `hwmon` Workaround (Zero Firmware Risk)
1. **Route fan power/PWM off the cards to two motherboard 4-pin PWM headers** (either adapting the stock blower wires or using a 3D-printed dual-40mm Noctua PWM shroud).
2. **Drive each motherboard PWM header directly from `tt-kmd`'s live `grayskull` `hwmon` `temp1_input`:**
   - `e150` sensor: `/sys/bus/pci/devices/0000:01:00.0/hwmon/hwmon*/temp1_input`
   - `e75` sensor: `/sys/bus/pci/devices/0000:10:00.0/hwmon/hwmon*/temp1_input`
3. Use **[`CoolerControl`](https://gitlab.com/coolercontrol/coolercontrol)** (GUI + daemon with built-in step/response-time hysteresis) or standard Linux `fancontrol` (see [`fancontrol_grayskull_template.conf`](fancontrol_grayskull_template.conf)) with a gentle curve:
   - `≤ 40°C`: quiet minimum (`30–35%` PWM)
   - `40°C → 65°C`: smooth linear ramp with `3–4°C` hysteresis / `5 s` step-down delay
   - `≥ 70°C`: `100%` fail-safe (still `5°C` below the `75°C` ASIC throttle limit)
