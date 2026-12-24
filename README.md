# LLM推理优化计算器

<p align="center">
  <b>简体中文</b> | <a href="./README_EN.md">English</a>
</p>

<p align="center">
  <a href="https://justvelkhana.github.io/llm-inference-calculator/">🚀 在线打开</a>
</p>

一款轻量、直观的大模型推理 **显存、KV Cache 与算力/访存瓶颈** 在线计算工具。输入芯片、模型、Batch 与序列长度，即可快速判断推理卡在**读权重**、**读 KV Cache** 还是**算力**，并评估显存上限与最优并发。

## 主要功能

- **瓶颈判定**：实时区分 Prefill / Decode 的**读权重瓶颈**、**读 KV 瓶颈**与**算力瓶颈**，给出临界并发 `B*` 与 Roofline 屋顶线图。
- **显存与 KV Cache 拆解**：支持 MHA / GQA / DeepSeek MLA 与 MoE 模型，计算单卡及集群总显存、KV 占比、最大并发与 OOM 预警。
- **主流预设 + 全自定义**：内置 H100 / H200 / H20 / B200 / A100 / 4090 / 5090 / MI300X / 昇腾 910B3 与 Llama-3.1 / Qwen2.5 / Qwen3 / DeepSeek-V3 等预设，也支持自定义所有维度。
- **SLA 反向寻优 & PD 分离规划**：输入目标 QPS、TTFT/TPOT 上限与单节点卡数，自动搜索最优并行拓扑与 Batch，算出所需 **Prefill 节点数、Decode 节点数与 P:D 配比**，并与混部方案对比成本。
- **双语 & 一键分享**：右上角切换中/英文，支持复制链接直接分享当前配置。

## 使用教程

### 1. 快速上手（3 步）
1. **选择预设或场景**：直接点击顶部「典型场景」一键体验，或在左侧依次选择 **GPU 型号**、**并行切分（TP / PP / EP）** 和 **模型**。
2. **设置推理负载**：拖动 **Batch Size** 滑块，填写输入长度（`S_in`）、输出长度（`S_out`）以及权重/KV 量化精度（如 `BF16`、`FP8`、`INT4`）。
3. **查看结果与图表**：
   - 顶部 4 张卡片直接给出 **Decode 瓶颈结论**、**KV Cache 占用**、**单卡总显存** 与 **吞吐 / 延迟（TPOT / TTFT）**。
   - 下方标签页可切换查看 **Roofline 屋顶线**、**Prefill / Decode 耗时与流量拆解**、**Batch / 上下文长度扫描曲线** 以及 **计算过程详情**。

### 2. 自定义模型与硬件
- 点击左侧的 **「自定义硬件参数 & MFU/MBU」**，可修改显存、HBM 带宽、峰值算力，或切换为实际利用率模式（如 MFU 60% / MBU 80%）。
- 点击 **「自定义模型维度」**，可自由编辑层数、隐藏维度、KV 头数、MLA 压缩维度及 MoE 专家数。

### 3. 如何看懂瓶颈并做优化？

| 判定结果 | 含义 | 常见优化方向 |
| :--- | :--- | :--- |
| **读权重瓶颈** | 小并发 Decode 典型状态，算力大量闲置，时间花在搬运权重 | 增大 Batch Size、权重量化（FP8 / W4A16）、选用更高 HBM 带宽的卡 |
| **读 KV Cache 瓶颈** | 长上下文或大并发下，读 KV 流量超过读权重 | 开启 KV Cache 量化（FP8 / INT8）、采用 GQA / MLA 模型、启用 Prefix Caching |
| **算力瓶颈** | 计算强度超过硬件拐点（常见于 Prefill 或 H20 等低算力卡） | 开启 FP8/FP4 Tensor Core、增加 TP 切分、或做 PD 分离部署 |

## 本地运行

```bash
npm install
npm run dev
```
