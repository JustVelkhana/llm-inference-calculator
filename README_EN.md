<div align="center">

# LLM Inference Optimization Calculator

**A clean, interactive AI Infra calculator for VRAM, KV Cache, Roofline Bottlenecks & PD Disaggregation Planning**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-2563eb?style=flat-square&logo=github)](https://justvelkhana.github.io/llm-inference-calculator/?lang=en)
[![Deploy](https://img.shields.io/github/actions/workflow/status/JustVelkhana/llm-inference-calculator/deploy.yml?style=flat-square&label=Deploy)](https://github.com/JustVelkhana/llm-inference-calculator/actions)
[![TypeScript](https://img.shields.io/badge/React%20%2B%20TypeScript-Vite-0f172a?style=flat-square)](https://github.com/JustVelkhana/llm-inference-calculator)

[简体中文](./README.md) · **English**

### [🌐 Open Live Demo](https://justvelkhana.github.io/llm-inference-calculator/?lang=en)

</div>

---

## ✨ Key Features

- **🔍 Bottleneck Verdict & Roofline**: Classifies **Weight-Read Bound**, **KV-Cache-Read Bound**, and **Compute-Bound** regimes with hardware Ridge Point, critical Decode batch size `B*`, and an interactive Roofline chart.
- **📦 VRAM & KV Cache Breakdown**: Supports **MHA / GQA / DeepSeek MLA / Hybrid SWA / Hybrid Linear Attention (GLA / MiniMax)** and **sparse MoE** models, reporting per-GPU weights, KV cache, activations, max feasible batch size, and OOM alerts.
- **🚀 Frontier Optimization Modeling**: Models **Speculative Decoding / DeepSeek MTP** (draft steps `K` and acceptance rate `α` lifting Decode arithmetic intensity & TPOT) and **Prefix Caching** (TTFT speedup + cross-batch CoW KV memory savings).
- **⚖️ A/B Multi-Scheme Compare & $/1M Token Cost**: Compare up to 4 deployment configs side by side (e.g., `8×H20 vs 4×H100`, `BF16 vs FP8 vs W4A16`) with editable GPU hourly rates and automatic **$/1M output tokens** winner badges.
- **📥 Hugging Face `config.json` Import**: Enter any HF repo ID to fetch `config.json` automatically (with `hf-mirror` fallback) or paste raw JSON to auto-detect GQA / MLA / MoE / SWA / Linear Hybrid models.
- **🧭 SLA Inverse Optimizer & PD Disaggregation Planner**: Enter target QPS and TTFT / TPOT SLAs to automatically search optimal parallelism & batch size, compute **Prefill nodes, Decode nodes, and P:D ratio**, and compare against colocated serving.
- **⚡ Curated Presets + Full Customization**: Built-in data center & consumer GPUs, 19 representative open-source LLMs (incl. Hybrid SWA / GLA / MiniMax), plus two rows of one-click scenarios covering both cluster serving and single-GPU `W4A16` local deployment.
- **🖼️ One-Click Visual Report Card**: Click **Report** in the top bar for a plain-language deployment summary (fluency grade, per-user & total speed, memory breakdown, and practical tips) that you can **save as a crisp PNG image**, **copy to clipboard**, or **print to PDF**.
- **🌐 Bilingual & Shareable**: Instant English/Chinese toggle in the header and one-click shareable configuration URLs.

---

## 📖 How to Use

### 1. Basic VRAM & Bottleneck Analysis (3 Steps)

1. **Pick a Scenario or Hardware + Model**
   - Click any preset chip under **Data Center** or **Single-GPU** at the top for an instant example;
   - Or choose your **GPU**, **Parallelism (`TP / PP / EP`)**, and **Model** in the left sidebar.
2. **Set Workload & Precision**
   - Drag the **Batch Size** slider (click ticks to jump or type any integer directly), and enter **Input Length (`S_in`)**, **Output Length (`S_out`)**, and precision (`BF16`, `FP8`, `W4A16`).
3. **Inspect Results & Charts**
   - The 4 top cards highlight **Decode Bottleneck**, **KV Cache Memory**, **Per-GPU VRAM**, and **Throughput / Latency (`TPOT` / `TTFT`)**;
   - Switch tabs below to inspect **Roofline**, **Prefill vs Decode Breakdown**, **Sensitivity Sweeps**, and **Formulas**.

> 💡 **Custom Hardware & Dimensions**: Expand **Custom Hardware & MFU/MBU** to edit VRAM/bandwidth/TFLOPS or toggle practical utilization; expand **Custom Dimensions** to edit layers, hidden size, GQA/MLA, and MoE expert settings.

---

### 2. SLA Inverse Optimizer & PD Disaggregation Planner

When you have production latency SLAs and traffic targets and want to answer **"How many GPUs and Prefill/Decode nodes do I need, and does PD disaggregation beat colocation?"**:

1. **Select Baseline Setup**: Choose your target **GPU**, **Model**, typical **Input/Output lengths**, and **Precision** in the left sidebar.
2. **Open the Planner & Enter Targets**: Switch to the **SLA & PD Planner** tab and enter:
   - **Target QPS** (`req/s`, automatically converted to input/output tok/s)
   - **Max TTFT** (`ms`) and **Max TPOT** (`ms`)
   - **GPUs / Node** (`1 / 2 / 4 / 8`) and **KV RDMA Bandwidth** (default `50 GB/s`, ~400Gb IB/RoCE)
3. **Compare PD Disaggregated vs. Colocated**:
   - View the optimal **PD Disaggregated Plan** with **Prefill Pool** sizing (nodes, GPUs, optimal TP & batch, end-to-end TTFT incl. KV transfer), **Decode Pool** sizing (nodes, GPUs, max feasible batch, TPOT), and **P:D GPU Ratio**;
   - Compare side-by-side against the optimal **Colocated Plan** (accounting for Chunked Prefill interference on Decode TPOT) to see the recommended mode and GPU savings. If targets are infeasible, the planner diagnoses the fastest achievable latency and suggests tuning steps.
4. **One-Click Apply**: Click **Apply P**, **Apply D**, or **Apply** on any recommended plan or candidate row to load its topology & batch size directly back into the main Roofline & VRAM calculator.

---

## 🎯 Bottleneck Cheat Sheet

| Verdict | What It Means | Common Optimizations |
| :--- | :--- | :--- |
| **Weight-Read Bound** | Typical small-batch Decode; Tensor Cores wait on weight reads | Increase batch size, quantize weights (`FP8` / `W4A16`), use higher-bandwidth GPUs |
| **KV-Cache-Read Bound** | Long context or high batch; KV traffic overtakes weight reads | Quantize KV cache (`FP8` / `INT8`), use GQA/MLA models, enable prefix caching |
| **Compute-Bound** | Arithmetic intensity exceeds hardware ridge point (Prefill or low-TFLOPS GPUs like H20) | Enable native `FP8`/`FP4` Tensor Cores, increase TP, or use PD disaggregation |

---

## 🧩 Built-in Presets

| Category | Presets (all parameters fully customizable) |
| :--- | :--- |
| **Consumer / Local** | RTX 3060 (12G) · 3090 (24G) · 4060 Ti (16G) · 4070 Ti Super · 4080 Super · 4090 (24G) · 5070 Ti · 5080 · 5090 (32G) · RX 7900 XTX · Apple M4 Max (128G) |
| **Data Center** | NVIDIA A100 · L40S · H20 (96G / 141G) · H100 · H200 · B200 · AMD MI300X · Huawei Ascend 910B3 |
| **Open LLMs (19)** | Llama-3.2 / 3.1 / 4-Scout · Qwen2.5 / Qwen3 (MoE) · DeepSeek-V2-Lite / V3 & R1 (MLA+MoE) · Gemma-2 / 3 (incl. 5:1 SWA) · Mistral / Mixtral · GLM-4 · GLA-Hybrid-7B · MiniMax-Text-01 (Lightning+MoE) · Any HF `config.json` Import |

---

## 💻 Run Locally

```bash
npm install
npm run dev      # Start local dev server
npm test         # Run unit tests (Vitest)
```
