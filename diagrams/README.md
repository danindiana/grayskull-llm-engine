# Architecture & Dataflow Diagrams (`diagrams/`)

High-resolution dark-theme visual diagrams (180 DPI `.png`) paired with editable Mermaid sources (`.mmd`), regenerated via [`scripts/generate_diagrams.py`](../scripts/generate_diagrams.py).

| Diagram | Visual PNG | Mermaid Source | Scope |
| :--- | :--- | :--- | :--- |
| **01. Dual-Grayskull System Architecture** | [`01_dual_grayskull_system_architecture.png`](01_dual_grayskull_system_architecture.png) | [`01_dual_grayskull_system_architecture.mmd`](01_dual_grayskull_system_architecture.mmd) | `e75` (88c, Gen3 ×4) + `e150` (108c, Gen4 ×16), 16 GB pooled LPDDR4, asymmetric PCIe handoff, Pipeline & SpecDecode modes |
| **02. On-Device Qwen2.5 & Qwen3 Dataflow** | [`02_qwen3_on_device_dataflow.png`](02_qwen3_on_device_dataflow.png) | [`02_qwen3_on_device_dataflow.mmd`](02_qwen3_on_device_dataflow.mmd) | Zero-PCIe-roundtrip layer pipeline: 8-bank sharded DRAM matmuls, Qwen3 QK-Norm + `rotate_half_tile.cpp`, HiFi4 GQA, 108c Fused L1 SwiGLU, `tile_row_argmax.cpp` |
| **03. Qwen3.5-4B Hybrid Gated DeltaNet** | [`03_qwen35_hybrid_deltanet_architecture.png`](03_qwen35_hybrid_deltanet_architecture.png) | [`03_qwen35_hybrid_deltanet_architecture.mmd`](03_qwen35_hybrid_deltanet_architecture.mmd) | 3:1 Hybrid architecture (`24×` Gated DeltaNet + `8×` Partial-RoPE Gated GQA), zero-centered `1+w` RMSNorm, `248,320`-vocab 8-chunk RISC-V ArgMax |
| **04. Lossless Speculative Decoding Flow** | [`04_lossless_speculative_decoding_flow.png`](04_lossless_speculative_decoding_flow.png) | [`04_lossless_speculative_decoding_flow.mmd`](04_lossless_speculative_decoding_flow.mmd) | `e75` Draft → `e150` single-tile batched verification (`S = K+1` packed in 1 Grayskull 32-row tile) + zero-cost fused bonus KV sync |

![Dual-Grayskull System Architecture](01_dual_grayskull_system_architecture.png)
![On-Device Qwen2.5 & Qwen3 Dataflow](02_qwen3_on_device_dataflow.png)
![Qwen3.5-4B Hybrid Gated DeltaNet Architecture](03_qwen35_hybrid_deltanet_architecture.png)
![Lossless Speculative Decoding Flow](04_lossless_speculative_decoding_flow.png)
