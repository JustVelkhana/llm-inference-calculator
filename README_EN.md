# LLM Inference Optimization Calculator

<p align="center">
  <a href="./README.md">简体中文</a> | <b>English</b>
</p>

<p align="center">
  <a href="https://justvelkhana.github.io/llm-inference-optimizer-calc/?lang=en">🌐 Live Demo (English)</a> ·
  <a href="https://justvelkhana.github.io/llm-inference-optimizer-calc/?lang=zh">🚀 在线体验（中文版）</a>
</p>

An interactive **VRAM, KV Cache, and Compute/Memory Bottleneck (Roofline) Calculator** built for AI Infra engineers.

Configure your accelerator hardware, model architecture dimensions, batch size, prefill/decode sequence lengths, quantization formats, and parallelism topology (`TP / PP / EP`) to instantly analyze:

- **Exact Bottleneck Classification**: Distinguishes **Weight-Read Bound (Memory)**, **KV-Cache-Read Bound (Memory)**, and **Compute-Bound** regimes for both Prefill and Decode, along with the hardware Ridge Point and critical Decode batch size $B^*$.
- **KV Cache & VRAM Breakdown**: Supports **MHA / GQA / MQA** as well as DeepSeek **MLA (Multi-Head Latent Attention)** compressed latent caching, reporting per-token KV size, per-request peak KV, per-GPU/cluster VRAM usage, max batch size before OOM, and max context length.
- **MoE Expected Active Experts Modeling**: Uses the occupancy expectation formula $E_{\text{active}}(B) = E \cdot \left(1 - \left(1 - \frac{k}{E}\right)^B\right)$ to capture how Decode weight reads scale with batch size in sparse MoE models.
- **Interactive Roofline & Sensitivity Sweeps**: Log-log Roofline chart with Decode batch trajectory, Batch Size throughput/TPOT sweep, and Context Length KV-vs-Weight traffic crossover sweep.
- **Transparent Formula Audit**: Expandable panel showing the exact substituted first-principles formulas and intermediate numbers.
- **Bilingual UI & Shareable URLs**: Instant Chinese/English toggle in the header, plus one-click shareable configuration links (`?lang=en` / `?lang=zh`).

## Built-in Presets

| Category | Presets (all parameters fully editable) |
| :--- | :--- |
| **Accelerators** | NVIDIA H100 SXM (80GB), H200 SXM (141GB), H20 (96GB / 141GB), B200 SXM (192GB), A100 SXM (80GB), L40S (48GB), RTX 4090 (24GB), RTX 5090 (32GB), AMD MI300X (192GB), Huawei Ascend 910B3 (64GB) |
| **LLM Models** | Llama-3.1 (8B / 70B / 405B), Qwen2.5 (7B / 32B / 72B), Qwen3-235B-A22B (MoE), DeepSeek-V3 / R1 (671B MLA+MoE), Mixtral-8x7B |
| **Precision & Parallelism** | `BF16/FP16`, `FP8`, `INT8`, `INT4 (AWQ/GPTQ)`, `FP4` with decoupled weight & compute precision (e.g., `W4A16`); `TP / PP / EP` and `MLA DP-Attention` |

## First-Principles Formulas

1. **KV Cache Bytes per Token**
   - GQA / MHA / MQA: $$\text{KV}_{\text{tok}} = 2 \times L \times n_{kv} \times d_h \times \text{bytes}_{kv}$$
   - MLA (DeepSeek-V2 / V3 / R1): $$\text{KV}_{\text{tok}} = L \times (d_c + d_R) \times \text{bytes}_{kv}$$
2. **Hardware Ridge Point**
   $$\text{Ridge} = \frac{\text{Effective TFLOPS}}{\text{Effective HBM BW (TB/s)}} \quad (\text{FLOPs / Byte})$$
3. **Arithmetic Intensity & Bottleneck Rule**
   $$\text{AI} = \frac{\text{FLOPs}_{\text{per GPU}}}{\text{Bytes}_{\text{weights}} + \text{Bytes}_{\text{kv}} + \text{Bytes}_{\text{act}}}$$
   - $\text{AI} \ge \text{Ridge}$: **Compute-Bound**
   - $\text{AI} < \text{Ridge}$: **Memory-Bandwidth Bound**, further split into **Weight-Read Bound** vs **KV-Cache-Read Bound** based on HBM traffic share.

## Local Development

```bash
npm install
npm run dev      # Start local dev server
npm test         # Run unit tests (Vitest)
npm run build    # Build production bundle
```

## Deployment

Includes `.github/workflows/deploy.yml` to automatically run unit tests and deploy to GitHub Pages on every push to `main`.
