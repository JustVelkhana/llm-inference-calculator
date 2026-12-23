# LLM Infra Calc — AI 推理显存与算力瓶颈计算器

一个面向 AI Infra 工程师的交互式大模型推理 **显存（VRAM）、KV Cache 与算力/访存瓶颈（Roofline）计算器**。

输入硬件设备、模型维度、Batch Size、输入/输出序列长度、量化精度及并行切分（TP / PP / EP），实时计算：
- **推理瓶颈判定**：精确区分 **读权重瓶颈（Weight-Read Bound）**、**读 KV Cache 瓶颈（KV-Read Bound）** 与 **算力瓶颈（Compute-Bound）**，并给出算力临界 Batch Size $B^*$。
- **KV Cache 显存拆解**：支持 **MHA / GQA / MQA** 以及 DeepSeek **MLA（Multi-Head Latent Attention）** 压缩缓存公式，自动计算单 Token KV、单请求峰值 KV、显存上限最大并发 Batch 及最大上下文长度。
- **MoE 稀疏专家建模**：采用期望激活专家公式 $E_{\text{active}}(B) = E \cdot \left(1 - \left(1 - \frac{k}{E}\right)^B\right)$，真实刻画 Decode 阶段随 Batch 增大带来的权重访存激增。
- **Roofline 屋顶线与敏感性扫描**：交互式对数坐标 Roofline 图、Batch Size 吞吐/TPOT 扫描曲线、上下文长度 KV 占比交叉曲线。
- **全透明公式审计**：可展开查看每一步代入数值的第一性原理计算公式。

## 内置预设

- **主流芯片**：NVIDIA H100 SXM、H200 SXM、H20 (96GB / 141GB)、B200 SXM、A100 80GB SXM、L40S、RTX 4090、RTX 5090、AMD MI300X、Huawei Ascend 910B3，全部支持手动微调与自定义。
- **主流模型**：Llama-3.1 (8B / 70B / 405B)、Qwen2.5 (7B / 32B / 72B)、Qwen3-235B-A22B (MoE)、DeepSeek-V3 / R1 (671B MLA+MoE)、Mixtral-8x7B，全部支持自定义层数/维度/头数/专家数。
- **量化与精度**：支持 `BF16/FP16`、`FP8`、`INT8`、`INT4 (AWQ/GPTQ)`、`FP4`，支持解耦权重精度与计算精度（如 `W4A16`）。

## 核心计算公式

1. **KV Cache 每 Token 显存**
   - GQA / MHA / MQA：$\text{KV}_{\text{tok}} = 2 \times L \times n_{kv} \times d_h \times \text{bytes}_{kv}$
   - MLA (DeepSeek-V2/V3)：$\text{KV}_{\text{tok}} = L \times (d_c + d_R) \times \text{bytes}_{kv}$
2. **硬件屋顶线拐点（Ridge Point）**
   - $\text{Ridge} = \frac{\text{Effective TFLOPS}}{\text{Effective HBM BW (TB/s)}}$ （单位：FLOPs / Byte）
3. **计算强度（Arithmetic Intensity）与瓶颈判定**
   - $\text{AI} = \frac{\text{FLOPs}_{\text{per GPU}}}{\text{Bytes}_{\text{weights}} + \text{Bytes}_{\text{kv}} + \text{Bytes}_{\text{act}}}$
   - 当 $\text{AI} \ge \text{Ridge}$ 为**算力瓶颈**；当 $\text{AI} < \text{Ridge}$ 为**访存瓶颈**，按 $\text{Bytes}_{\text{weights}}$ 与 $\text{Bytes}_{\text{kv}}$ 占比进一步区分**读权重瓶颈**或**读 KV Cache 瓶颈**。

## 本地开发

```bash
npm install
npm run dev      # 启动本地开发服务器
npm test         # 运行核心公式单元测试 (Vitest)
npm run build    # 构建生产包
```

## 自动部署 (GitHub Pages)

仓库内置 `.github/workflows/deploy.yml`，推送至 `main` 分支后自动运行单元测试并构建部署至 GitHub Pages。
