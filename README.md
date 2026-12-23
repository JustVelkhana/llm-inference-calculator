# LLM推理优化计算器

<p align="center">
  <b>简体中文</b> | <a href="./README_EN.md">English</a>
</p>

<p align="center">
  <a href="https://justvelkhana.github.io/llm-inference-optimizer-calc/?lang=zh">🚀 在线体验（中文版）</a> ·
  <a href="https://justvelkhana.github.io/llm-inference-optimizer-calc/?lang=en">🌐 Live Demo (English)</a>
</p>

一个面向 AI Infra 工程师的交互式大模型推理 **显存（VRAM）、KV Cache 与算力/访存瓶颈（Roofline）优化计算器**。

输入硬件设备、模型维度、Batch Size、输入/输出序列长度、量化精度以及并行切分（TP / PP / EP），实时输出：

- **推理瓶颈精确判定**：区分 **读权重瓶颈（Weight-Read Bound）**、**读 KV Cache 瓶颈（KV-Read Bound）** 与 **算力瓶颈（Compute-Bound）**，计算硬件拐点（Ridge Point）与 Decode 算力临界并发数 $B^*$。
- **KV Cache 显存拆解**：完整支持 **MHA / GQA / MQA** 及 DeepSeek **MLA（Multi-Head Latent Attention）** 潜在压缩缓存公式，自动计算单 Token KV、单请求峰值 KV、单卡/集群总显存、显存上限最大 Batch、最大上下文长度及 OOM 预警。
- **MoE 稀疏专家真实访存建模**：基于期望激活专家公式 $E_{\text{active}}(B) = E \cdot \left(1 - \left(1 - \frac{k}{E}\right)^B\right)$，刻画 Decode 阶段随并发增大带来的权重访存激增现象。
- **Roofline 屋顶线与敏感性扫描**：交互式对数坐标 Roofline 图（含 Decode Batch 轨迹）、Batch Size 吞吐/TPOT 扫描曲线、上下文长度 KV 访存占比交叉曲线。
- **全透明公式审计**：可随时展开查看每一步代入数值的第一性原理计算过程。
- **中英文双语界面 & URL 一键分享**：右上角一键切换中文/英文，支持将当前参数编码至 URL 分享给团队成员。

## 内置预设

| 类别 | 内置列表（均支持完全自定义微调） |
| :--- | :--- |
| **主流芯片** | NVIDIA H100 SXM (80G)、H200 SXM (141G)、H20 (96G / 141G)、B200 SXM (192G)、A100 SXM (80G)、L40S (48G)、RTX 4090 (24G)、RTX 5090 (32G)、AMD MI300X (192G)、Huawei Ascend 910B3 (64G) |
| **主流模型** | Llama-3.1 (8B / 70B / 405B)、Qwen2.5 (7B / 32B / 72B)、Qwen3-235B-A22B (MoE)、DeepSeek-V3 / R1 (671B MLA+MoE)、Mixtral-8x7B |
| **量化与并行** | `BF16/FP16`、`FP8`、`INT8`、`INT4 (AWQ/GPTQ)`、`FP4`，支持解耦权重精度与计算精度（如 `W4A16`）；支持 `TP / PP / EP` 与 `MLA DP-Attention` |

## 核心计算公式

1. **KV Cache 每 Token 显存**
   - GQA / MHA / MQA：$$\text{KV}_{\text{tok}} = 2 \times L \times n_{kv} \times d_h \times \text{bytes}_{kv}$$
   - MLA (DeepSeek-V2 / V3 / R1)：$$\text{KV}_{\text{tok}} = L \times (d_c + d_R) \times \text{bytes}_{kv}$$
2. **硬件屋顶线拐点（Ridge Point）**
   $$\text{Ridge} = \frac{\text{Effective TFLOPS}}{\text{Effective HBM BW (TB/s)}} \quad (\text{FLOPs / Byte})$$
3. **计算强度（Arithmetic Intensity）与瓶颈判定**
   $$\text{AI} = \frac{\text{FLOPs}_{\text{per GPU}}}{\text{Bytes}_{\text{weights}} + \text{Bytes}_{\text{kv}} + \text{Bytes}_{\text{act}}}$$
   - $\text{AI} \ge \text{Ridge}$：**算力瓶颈（Compute-Bound）**
   - $\text{AI} < \text{Ridge}$：**访存瓶颈（Memory-Bandwidth Bound）**，按 $\text{Bytes}_{\text{weights}}$ 与 $\text{Bytes}_{\text{kv}}$ 占比进一步区分 **读权重瓶颈** 与 **读 KV Cache 瓶颈**。

## 本地开发与测试

```bash
npm install
npm run dev      # 启动本地开发服务器
npm test         # 运行核心公式单元测试 (Vitest)
npm run build    # 构建生产包
```

## 自动部署

仓库内置 `.github/workflows/deploy.yml`，推送至 `main` 分支后自动运行单元测试并构建部署至 GitHub Pages。
