<div align="center">

# LLM 推理优化计算器

**轻量化 AI Infra 大模型推理显存、KV Cache、Roofline 瓶颈与 PD 分离规划工具**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-2563eb?style=flat-square&logo=github)](https://justvelkhana.github.io/llm-inference-calculator/)
[![Deploy](https://img.shields.io/github/actions/workflow/status/JustVelkhana/llm-inference-calculator/deploy.yml?style=flat-square&label=Deploy)](https://github.com/JustVelkhana/llm-inference-calculator/actions)
[![TypeScript](https://img.shields.io/badge/React%20%2B%20TypeScript-Vite-0f172a?style=flat-square)](https://github.com/JustVelkhana/llm-inference-calculator)

**简体中文** · [English](./README_EN.md)

### [🚀 点击在线打开](https://justvelkhana.github.io/llm-inference-calculator/)

</div>

---

## ✨ 核心功能

- **🔍 推理瓶颈判定与 Roofline**：实时区分 **读权重瓶颈**、**读 KV Cache 瓶颈** 与 **算力瓶颈**，给出硬件拐点、Decode 临界并发 `B*` 及交互式 Roofline 屋顶线图。
- **📦 显存与 KV Cache 拆解**：支持 **MHA / GQA / DeepSeek MLA / SWA 滑动窗口 / 线性混合注意力（GLA / MiniMax）** 与 **MoE 稀疏专家**，精确拆解单卡权重、KV Cache、激活占用、最大并发 Batch 与 OOM 预警。
- **🚀 前沿推理加速建模**：支持 **Speculative Decoding / DeepSeek MTP**（接受率 $\alpha$ 与预测步数 $K$ 对算术强度和 TPOT 的拉升）以及 **Prefix Caching**（前缀命中率对 TTFT 加速与跨请求 CoW KV 显存节省）。
- **⚖️ A/B 多方案对比 & 百万 Token 成本**：并排对比最多 4 套集群/量化/架构方案（如 `8×H20 vs 4×H100`、`BF16 vs FP8 vs W4A16`），自定义卡时薪自动算出 **每百万输出 Token 成本（$/1M tok）** 与最优胜出项。
- **📥 Hugging Face `config.json` 一键导入**：输入任意 HF 仓库 ID 自动拉取（内置 `hf-mirror` 回退）或直接粘贴 JSON，自动识别 GQA / MLA / MoE / SWA / 线性混合架构。
- **🧭 SLA 反向寻优 & PD 分离规划**：输入业务 QPS 与 TTFT / TPOT 上限，自动搜索最优并行拓扑与并发，直接算出 **Prefill 节点数、Decode 节点数与 P:D 配比**，并与混部方案对比成本。
- **⚡ 精选预设 + 全自定义**：内置数据中心卡与民用消费级显卡、19 款代表性开源模型（含 Hybrid SWA / GLA / MiniMax），顶部两行一键场景覆盖集群部署与单卡 W4A16 本地量化。
- **🖼️ 一键生成评估报告图**：配好参数后点击右上角 **「生成报告」**，用通俗易懂的语言总结流畅度评级、单人/多人推理速度、显存分布与实用建议，支持一键 **保存高清 PNG 图片**、**复制图片** 或 **打印导出 PDF**。
- **🌐 中英双语 & 链接分享**：右上角一键切换中/英文，支持复制链接直接分享当前配置。

---

## 📖 使用教程

### 一、基础显存与瓶颈计算（3 步上手）

1. **选择场景或设备与模型**
   - 直接点击顶部 **「集群典型场景」** 或 **「单卡量化场景」** 一键体验；
   - 或在左侧栏依次选择 **GPU 型号**、**并行切分（TP / PP / EP）** 与 **模型**。
2. **调整推理负载与精度**
   - 拖动 **Batch Size** 滑块（支持点击刻度跳转或手工输入任意整数），设置输入长度（`S_in`）、输出长度（`S_out`）以及权重 / KV / 计算精度（如 `BF16`、`FP8`、`W4A16`）。
3. **查看结论与可视化图表**
   - 顶部 4 张核心卡片直接给出 **Decode 瓶颈**、**KV Cache 显存**、**单卡总显存** 与 **吞吐 / 延迟（TPOT / TTFT）**；
   - 中间标签页可切换查看 **Roofline 屋顶线**、**Prefill / Decode 耗时与流量拆解**、**Batch / 长度扫描曲线** 与 **计算公式**。

> 💡 **自定义硬件与模型维度**：展开左侧 **「自定义硬件参数 & MFU/MBU」** 可修改显存/带宽/算力或切换实际利用率模式；展开 **「自定义模型维度」** 可编辑层数、隐藏维度、GQA/MLA 与 MoE 专家参数。

---

### 二、SLA 反向寻优 & PD 分离配比规划

当你已知线上业务的延迟要求与流量目标，想反推**需要多少张卡、多少台 Prefill / Decode 节点、该用 PD 分离还是混部**时：

1. **先选好硬件与业务长度**：在左侧栏选定目标 **GPU**、**模型**、典型 **输入/输出长度** 及 **量化精度**。
2. **进入规划器并输入 SLA 目标**：切换至主面板 **「SLA 寻优 & PD 分离」** 标签页，填写：
   - **目标 QPS**（`req/s`，右上角自动换算为总输入/输出 tok/s）
   - **TTFT 上限**（首字延迟，单位 `ms`）与 **TPOT 上限**（单 Token 生成耗时，单位 `ms`）
   - **单节点卡数**（`1 / 2 / 4 / 8` 卡）与 **跨机 KV 传输带宽**（默认 `50 GB/s`，约 400Gb IB/RoCE）
3. **对比 PD 分离与混部方案**：
   - 自动给出 **PD 分离最优方案**：包含 **Prefill 节点池（节点数 / 卡数 / 最优 TP & Batch / 含传输 TTFT）**、**Decode 节点池（节点数 / 卡数 / 最大可行 Batch / TPOT）** 与 **P:D 卡数配比**；
   - 并排对比 **PD 混部最优方案**（已计入 Chunked Prefill 对 Decode TPOT 的干扰拉伸），自动标出推荐架构与可节省的 GPU 比例；若当前硬件无法满足 SLA，会直接提示最快可达延迟与调优方向。
4. **一键回填精查**：在推荐卡片或下方 **「候选拓扑搜索排行」** 中，点击 **「应用 P / 应用 D / 应用混部」**，即可一键将对应并行拓扑与 Batch 回填到主计算器，跳回 Roofline 与显存视图做细节核验。

---

## 🎯 如何看懂瓶颈并优化？

| 瓶颈判定 | 典型特征 | 常用优化手段 |
| :--- | :--- | :--- |
| **读权重瓶颈** | 小并发 Decode，算力大量闲置，时间花在搬运模型权重 | 增大 Batch Size、权重量化（`FP8` / `W4A16`）、选用更高带宽 GPU |
| **读 KV Cache 瓶颈** | 长上下文或大并发下，读取 KV 流量超过读取权重 | 开启 KV Cache 量化（`FP8` / `INT8`）、选用 GQA / MLA 模型、开启 Prefix Caching |
| **算力瓶颈** | 计算强度超过硬件拐点（常见于 Prefill 或 H20 等低算力卡） | 启用原生 `FP8` / `FP4` Tensor Core、增大 TP 切分、采用 PD 分离部署 |

---

## 🧩 内置预设速览

| 类别 | 内置型号（全部支持自定义微调） |
| :--- | :--- |
| **消费级 / 本地设备** | RTX 3060 (12G) · 3090 (24G) · 4060 Ti (16G) · 4070 Ti Super · 4080 Super · 4090 (24G) · 5070 Ti · 5080 · 5090 (32G) · RX 7900 XTX · Apple M4 Max (128G) |
| **数据中心卡** | NVIDIA A100 · L40S · H20 (96G / 141G) · H100 · H200 · B200 · AMD MI300X · Huawei Ascend 910B3 |
| **开源模型（19 款）** | Llama-3.2 / 3.1 / 4-Scout · Qwen2.5 / Qwen3 (MoE) · DeepSeek-V2-Lite / V3 & R1 (MLA+MoE) · Gemma-2 / 3 (含 5:1 SWA) · Mistral / Mixtral · GLM-4 · GLA-Hybrid-7B · MiniMax-Text-01 (Lightning+MoE) · 支持任意 HF `config.json` 导入 |

---

## 💻 本地运行

```bash
npm install
npm run dev      # 启动本地开发服务
npm test         # 运行全部单元测试 (Vitest)
```
