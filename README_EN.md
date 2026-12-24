# LLM Inference Optimization Calculator

<p align="center">
  <a href="./README.md">简体中文</a> | <b>English</b>
</p>

<p align="center">
  <a href="https://justvelkhana.github.io/llm-inference-calculator/?lang=en">🌐 Live Demo</a>
</p>

A clean, interactive **VRAM, KV Cache, and Compute vs. Memory-Bandwidth Bottleneck** calculator for LLM inference. Enter your GPU, model, batch size, and sequence length to instantly see whether inference is limited by **reading weights**, **reading KV cache**, or **compute**.

## Key Features

- **Bottleneck Classification**: Identifies **Weight-Read Bound**, **KV-Cache-Read Bound**, and **Compute-Bound** regimes for both Prefill and Decode, along with critical batch size `B*` and an interactive Roofline chart.
- **VRAM & KV Cache Breakdown**: Supports MHA / GQA / DeepSeek MLA and MoE models, showing per-GPU & cluster memory, KV cache size, max batch/context fit, and OOM alerts.
- **Built-in Presets + Full Customization**: Includes H100 / H200 / H20 / B200 / A100 / 4090 / 5090 / MI300X / Ascend 910B3 and Llama-3.1 / Qwen2.5 / Qwen3 / DeepSeek-V3 presets, with every parameter editable.
- **SLA Inverse Optimizer & PD Disaggregation Planner**: Enter target QPS, max TTFT/TPOT, and GPUs per node to automatically search optimal parallelism & batch size, calculate **Prefill nodes, Decode nodes, and P:D ratio**, and compare against colocated deployment.
- **Bilingual & Shareable**: Instant English/Chinese switch in the top bar and one-click shareable configuration URLs.

## How to Use

### 1. Quick Start (3 Steps)
1. **Pick a Scenario or Preset**: Click any preset chip at the top for an instant example, or select your **GPU**, **Parallelism (`TP / PP / EP`)**, and **Model** on the left sidebar.
2. **Configure Workload**: Adjust **Batch Size**, **Input Length (`S_in`)**, **Output Length (`S_out`)**, and precision (`BF16`, `FP8`, `INT4` / `W4A16`).
3. **Inspect Results**:
   - The 4 top cards summarize **Decode Bottleneck**, **KV Cache Footprint**, **Per-GPU VRAM**, and **Throughput / Latency (`TPOT` / `TTFT`)**.
   - Use the tabs below to switch between the **Roofline Chart**, **Prefill vs Decode Breakdown**, **Batch / Context Sensitivity Sweeps**, and **Calculation Details**.

### 2. Custom Hardware & Model Dimensions
- Expand **Custom Hardware & MFU/MBU** to edit VRAM, HBM bandwidth, peak TFLOPS, or switch from theoretical peak to practical utilization (e.g., 60% MFU / 80% MBU).
- Expand **Custom Dimensions** to edit layers, hidden size, GQA/MLA dimensions, and MoE expert counts.

### 3. Reading the Bottleneck & Optimization Tips

| Verdict | What It Means | Typical Optimizations |
| :--- | :--- | :--- |
| **Weight-Read Bound** | Typical small-batch Decode; Tensor Cores are idle waiting on weight reads | Increase batch size, quantize weights (`FP8` / `W4A16`), use higher-HBM-bandwidth GPUs |
| **KV-Cache-Read Bound** | Long context or high concurrency; KV reads dominate HBM traffic | Enable KV cache quantization (`FP8` / `INT8`), use GQA/MLA models, enable prefix caching |
| **Compute-Bound** | Arithmetic intensity exceeds hardware ridge point (typical in Prefill or low-TFLOPS GPUs like H20) | Use native `FP8`/`FP4` Tensor Cores, increase TP, or adopt Prefill-Decode disaggregation |

## Run Locally

```bash
npm install
npm run dev
```
