import { calculateInference } from './calculator';
import {
  CalculationResult,
  HardwareSpec,
  ModelSpec,
  WorkloadConfig,
} from './types';
import { Lang } from '../i18n';
import { formatBytes, formatGB, formatMs, formatParams, formatTps } from '../utils/format';

export interface ReportBatchRow {
  batchSize: number;
  isCurrent: boolean;
  vramUsedGB: number;
  isOOM: boolean;
  tpotMs: number;
  perUserTps: number;
  totalTps: number;
  bottleneckLabel: string;
}

export interface InferenceReport {
  generatedAt: string;
  title: string;
  summaryLine: string;
  e2eLatencyMs: number;
  decodeBottleneckLabel: string;
  prefillBottleneckLabel: string;
  recommendations: string[];
  batchRows: ReportBatchRow[];
  markdown: string;
  filename: string;
}

function getBottleneckText(
  bn: CalculationResult['decode']['bottleneck'],
  lang: Lang
): string {
  if (lang === 'zh') {
    switch (bn) {
      case 'compute':
        return '算力瓶颈 (Compute-Bound)';
      case 'memory_weights':
        return '读权重瓶颈 (Weight-Read Bound)';
      case 'memory_kv':
        return '读 KV Cache 瓶颈 (KV-Read Bound)';
      case 'balanced':
        return '算力/访存均衡 (Near Ridge)';
    }
  }
  switch (bn) {
    case 'compute':
      return 'Compute-Bound';
    case 'memory_weights':
      return 'Weight-Read Bound (Memory)';
    case 'memory_kv':
      return 'KV-Cache-Read Bound (Memory)';
    case 'balanced':
      return 'Balanced (Near Ridge)';
  }
}

function buildRecommendations(
  hw: HardwareSpec,
  model: ModelSpec,
  workload: WorkloadConfig,
  result: CalculationResult,
  lang: Lang
): string[] {
  const recs: string[] = [];

  if (result.vram.isOOM) {
    const overflow = (result.vram.totalUsedPerGpuGB - hw.vramGB).toFixed(1);
    recs.push(
      lang === 'zh'
        ? `当前配置单卡显存溢出 ${overflow} GB：建议增大 TP/PP 切分、开启 FP8 / W4A16 权重量化，或将 Batch 降至 ${Math.max(1, result.vram.maxBatchSizeFit)} 以下。`
        : `Single-GPU VRAM overflows by ${overflow} GB: increase TP/PP, apply FP8/W4A16 quantization, or lower Batch Size to ≤ ${Math.max(1, result.vram.maxBatchSizeFit)}.`
    );
  }

  if (result.decode.bottleneck === 'memory_weights') {
    const targetB = Number.isFinite(result.criticalBatchSize)
      ? Math.min(result.criticalBatchSize, Math.max(workload.batchSize, result.vram.maxBatchSizeFit))
      : result.vram.maxBatchSizeFit;
    if (targetB > workload.batchSize && !result.vram.isOOM) {
      recs.push(
        lang === 'zh'
          ? `Decode 当前处于读权重瓶颈（AI=${result.decode.arithmeticIntensity.toFixed(1)} < 拐点 ${result.hardwareRidgePoint.toFixed(0)}），算力利用率偏低；在显存允许下可将并发提升至 B≈${targetB}，显著提高集群总吞吐。`
          : `Decode is Weight-Read Bound (AI=${result.decode.arithmeticIntensity.toFixed(1)} < Ridge ${result.hardwareRidgePoint.toFixed(0)}). Increasing concurrency toward B≈${targetB} (within VRAM) can significantly boost total throughput.`
      );
    }
    if (workload.weightPrecision === 'bf16' || workload.weightPrecision === 'fp32') {
      recs.push(
        lang === 'zh'
          ? `若需进一步降低单用户 TPOT，可采用 FP8 或 W4A16 权重量化，直接减少权重访存字节数（理论可将小 Batch Decode 加速约 1.8×–3.5×）。`
          : `To further reduce per-user TPOT, consider FP8 or W4A16 weight quantization to slash HBM weight traffic (~1.8×–3.5× speedup at small batch).`
      );
    }
  } else if (result.decode.bottleneck === 'memory_kv') {
    recs.push(
      lang === 'zh'
        ? `Decode 当前由读 KV Cache 主导（占 HBM 流量 ${result.decode.kvTrafficSharePct.toFixed(1)}%）：建议开启 FP8 / INT8 KV Cache 量化（可将 KV 显存与带宽开销减半）或启用 Prefix Caching。`
        : `Decode is dominated by KV Cache reads (${result.decode.kvTrafficSharePct.toFixed(1)}% of HBM traffic): enable FP8/INT8 KV quantization or Prefix Caching to cut KV memory and bandwidth.`
    );
  } else if (result.decode.bottleneck === 'compute') {
    recs.push(
      lang === 'zh'
        ? `Decode 已进入算力瓶颈区（AI=${result.decode.arithmeticIntensity.toFixed(1)} ≥ 拐点 ${result.hardwareRidgePoint.toFixed(0)}）：继续增大 Batch 将线性拉高 TPOT，若需提速建议开启原生 FP8/FP4 Tensor Core 或增大 TP。`
        : `Decode is Compute-Bound (AI=${result.decode.arithmeticIntensity.toFixed(1)} ≥ Ridge ${result.hardwareRidgePoint.toFixed(0)}): raising Batch further increases TPOT linearly. Enable native FP8/FP4 Tensor Cores or scale TP.`
    );
  }

  if (model.attentionType === 'mla' && workload.tpSize > 1 && !workload.mlaDpAttention) {
    recs.push(
      lang === 'zh'
        ? `检测到 MLA 模型在 TP=${workload.tpSize} 下未开启 DP-Attention，建议生产环境启用 DP-Attention 避免跨卡重复缓存 KV。`
        : `MLA with TP=${workload.tpSize} replicates KV across TP ranks; enable DP-Attention in production to maximize KV capacity.`
    );
  }

  if (!workload.usePracticalEfficiency) {
    recs.push(
      lang === 'zh'
        ? `当前速度为 100% 硬件理论峰值估算；实际线上部署受算子调度、Kernel 开销与框架影响，建议按实际 MFU（50%–65%）与 MBU（70%–85%）折算预期。`
        : `Speed estimates reflect 100% theoretical hardware peak; for production capacity planning, switch to practical efficiency (typically 50%–65% MFU, 70%–85% MBU).`
    );
  }

  return recs;
}

export function generateInferenceReport(
  hw: HardwareSpec,
  model: ModelSpec,
  workload: WorkloadConfig,
  result: CalculationResult,
  lang: Lang
): InferenceReport {
  const now = new Date();
  const generatedAt = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(
    now.getDate()
  ).padStart(2, '0')} ${String(now.getHours()).padStart(2, '0')}:${String(
    now.getMinutes()
  ).padStart(2, '0')}`;

  const e2eLatencyMs =
    result.prefill.stepTimeMs + workload.decodeLen * result.decode.stepTimeMs;

  const decodeBottleneckLabel = getBottleneckText(result.decode.bottleneck, lang);
  const prefillBottleneckLabel = getBottleneckText(result.prefill.bottleneck, lang);

  // Reference batch table (1, 4, 16, 64, 128 + current batch)
  const batchCandidates = Array.from(
    new Set([1, 4, 16, 64, 128, workload.batchSize])
  )
    .filter((b) => b >= 1)
    .sort((a, b) => a - b);

  const batchRows: ReportBatchRow[] = batchCandidates.map((b) => {
    const r = b === workload.batchSize ? result : calculateInference(hw, model, { ...workload, batchSize: b });
    return {
      batchSize: b,
      isCurrent: b === workload.batchSize,
      vramUsedGB: r.vram.totalUsedPerGpuGB,
      isOOM: r.vram.isOOM,
      tpotMs: r.decode.stepTimeMs,
      perUserTps: r.decode.perUserTokPerSec,
      totalTps: r.decode.throughputTokPerSec,
      bottleneckLabel: getBottleneckText(r.decode.bottleneck, lang),
    };
  });

  const recommendations = buildRecommendations(hw, model, workload, result, lang);

  const topoStr = [
    `TP=${workload.tpSize}`,
    workload.ppSize > 1 ? `PP=${workload.ppSize}` : null,
    model.isMoE && workload.epSize > 1 ? `EP=${workload.epSize}` : null,
  ]
    .filter(Boolean)
    .join(', ');

  const precStr = `W:${workload.weightPrecision.toUpperCase()} / KV:${workload.kvPrecision.toUpperCase()} / Compute:${workload.computePrecision.toUpperCase()}`;
  const effStr = workload.usePracticalEfficiency
    ? `MFU ${workload.computeUtilPct}% · MBU ${workload.memoryUtilPct}%`
    : lang === 'zh'
    ? '理论峰值 (100%)'
    : 'Theoretical Peak (100%)';

  const title =
    lang === 'zh'
      ? `${model.name} 部署在 ${result.vram.totalGpus}× ${hw.name} 推理性能评估报告`
      : `LLM Inference Report: ${model.name} on ${result.vram.totalGpus}× ${hw.name}`;

  const summaryLine =
    lang === 'zh'
      ? `在 Batch=${workload.batchSize}、上下文 ${workload.prefillLen}+${workload.decodeLen}、${precStr} 条件下，Decode 总吞吐约 ${formatTps(
          result.decode.throughputTokPerSec
        )} tok/s（单用户 ${result.decode.perUserTokPerSec.toFixed(1)} tok/s，TPOT ${formatMs(
          result.decode.stepTimeMs
        )}），首字延迟 TTFT ${formatMs(result.prefill.stepTimeMs)}，单卡显存 ${formatGB(
          result.vram.totalUsedPerGpuGB
        )} / ${hw.vramGB} GB（${result.vram.isOOM ? 'OOM 溢出' : '显存健康'}），Decode 瓶颈为「${decodeBottleneckLabel}」。`
      : `At Batch=${workload.batchSize}, Context ${workload.prefillLen}+${workload.decodeLen}, ${precStr}: Total Decode throughput is ~${formatTps(
          result.decode.throughputTokPerSec
        )} tok/s (${result.decode.perUserTokPerSec.toFixed(1)} tok/s/user, TPOT ${formatMs(
          result.decode.stepTimeMs
        )}), TTFT is ${formatMs(result.prefill.stepTimeMs)}, per-GPU VRAM is ${formatGB(
          result.vram.totalUsedPerGpuGB
        )} / ${hw.vramGB} GB (${result.vram.isOOM ? 'OOM' : 'Healthy'}), and Decode is ${decodeBottleneckLabel}.`;

  // Build clean Markdown document
  const mdLines: string[] = [];
  if (lang === 'zh') {
    mdLines.push(`# ${title}`);
    mdLines.push(`> 生成时间：${generatedAt} · 效率口径：${effStr}`);
    mdLines.push('');
    mdLines.push(`## 1. 核心结论`);
    mdLines.push(summaryLine);
    mdLines.push('');
    mdLines.push(`| 核心指标 | 评估结果 |`);
    mdLines.push(`| :--- | :--- |`);
    mdLines.push(`| **Decode 总输出吞吐** | **${formatTps(result.decode.throughputTokPerSec)} tok/s** |`);
    mdLines.push(`| **单用户生成速度** | **${result.decode.perUserTokPerSec.toFixed(1)} tok/s** (TPOT ${formatMs(result.decode.stepTimeMs)}) |`);
    mdLines.push(`| **首字延迟 (TTFT)** | **${formatMs(result.prefill.stepTimeMs)}** (Prefill 吞吐 ${formatTps(result.prefill.throughputTokPerSec)} tok/s) |`);
    mdLines.push(`| **单请求端到端耗时 (E2E)** | ${formatMs(e2eLatencyMs)} (${workload.decodeLen} tokens 输出) |`);
    mdLines.push(`| **Decode 推理瓶颈** | **${decodeBottleneckLabel}** (AI=${result.decode.arithmeticIntensity.toFixed(1)} vs 拐点 ${result.hardwareRidgePoint.toFixed(0)} FLOPs/B，B*=${Number.isFinite(result.criticalBatchSize) ? result.criticalBatchSize : '∞'}) |`);
    mdLines.push(`| **Prefill 推理瓶颈** | ${prefillBottleneckLabel} (AI=${result.prefill.arithmeticIntensity.toFixed(0)} FLOPs/B) |`);
    mdLines.push(`| **单卡显存占用** | ${formatGB(result.vram.totalUsedPerGpuGB)} / ${hw.vramGB} GB (${result.vram.utilizationPct.toFixed(1)}% · ${result.vram.isOOM ? '⚠️ OOM' : '✅ 健康'}) |`);
    mdLines.push(`| **KV Cache 占用** | 单卡 ${formatGB(result.vram.kvCachePerGpuGB)} / 集群 ${formatGB(result.vram.kvCacheTotalGB)} (${formatBytes(result.vram.kvPerTokenBytes)}/tok) |`);
    mdLines.push('');
    mdLines.push(`## 2. 部署配置参数`);
    mdLines.push(`- **模型**：${model.name}（总参数 ${formatParams(result.params.totalParams)}${model.isMoE ? `，激活 ${formatParams(result.params.activeParamsPerToken)}` : ''}，${model.attentionType.toUpperCase()}，L=${model.numLayers}，h=${model.hiddenSize}）`);
    mdLines.push(`- **硬件集群**：${result.vram.totalGpus}× ${hw.name}（${topoStr}，单卡 ${hw.vramGB} GB / ${hw.hbmBandwidthTBps} TB/s / ${result.effectiveTflopsPerGpu.toFixed(0)} TFLOPS）`);
    mdLines.push(`- **负载与精度**：Batch=${workload.batchSize}，输入 ${workload.prefillLen} + 输出 ${workload.decodeLen} tokens，${precStr}`);
    mdLines.push('');
    mdLines.push(`## 3. 显存与访存流量拆解`);
    mdLines.push(`- **单卡显存构成**：权重 ${formatGB(result.vram.weightsPerGpuGB)} + KV Cache ${formatGB(result.vram.kvCachePerGpuGB)} + 激活 ${formatGB(result.vram.activationsPerGpuGB)} + 框架预留 ${formatGB(result.vram.runtimeOverheadGB)} = **${formatGB(result.vram.totalUsedPerGpuGB)}**`);
    mdLines.push(`- **显存容量边界**：当前序列下最大并发 **Batch=${result.vram.maxBatchSizeFit}**；当前 Batch 下最大上下文 **${result.vram.maxContextLenFit.toLocaleString()} tokens**`);
    mdLines.push(`- **Decode HBM 流量占比**：读权重 **${result.decode.weightTrafficSharePct.toFixed(1)}%** (${formatBytes(result.decode.weightBytesPerGpu)}) · 读写 KV **${result.decode.kvTrafficSharePct.toFixed(1)}%** (${formatBytes(result.decode.kvBytesPerGpu)})`);
    mdLines.push('');
    mdLines.push(`## 4. 不同并发档位推理速度参考`);
    mdLines.push(`| Batch | 单卡显存 | TPOT | 单用户速度 | 总输出吞吐 | Decode 瓶颈 |`);
    mdLines.push(`| :---: | :---: | :---: | :---: | :---: | :--- |`);
    for (const row of batchRows) {
      const mark = row.isCurrent ? '**(当前)**' : '';
      mdLines.push(
        `| ${row.batchSize} ${mark} | ${formatGB(row.vramUsedGB)} ${row.isOOM ? '(OOM)' : ''} | ${formatMs(row.tpotMs)} | ${row.perUserTps.toFixed(1)} tok/s | ${formatTps(row.totalTps)} tok/s | ${row.bottleneckLabel} |`
      );
    }
    mdLines.push('');
    mdLines.push(`## 5. 优化建议`);
    for (const rec of recommendations) {
      mdLines.push(`- ${rec}`);
    }
  } else {
    mdLines.push(`# ${title}`);
    mdLines.push(`> Generated: ${generatedAt} · Efficiency Mode: ${effStr}`);
    mdLines.push('');
    mdLines.push(`## 1. Executive Summary`);
    mdLines.push(summaryLine);
    mdLines.push('');
    mdLines.push(`| Key Metric | Value |`);
    mdLines.push(`| :--- | :--- |`);
    mdLines.push(`| **Total Decode Throughput** | **${formatTps(result.decode.throughputTokPerSec)} tok/s** |`);
    mdLines.push(`| **Per-User Generation Speed** | **${result.decode.perUserTokPerSec.toFixed(1)} tok/s** (TPOT ${formatMs(result.decode.stepTimeMs)}) |`);
    mdLines.push(`| **Time To First Token (TTFT)** | **${formatMs(result.prefill.stepTimeMs)}** (Prefill ${formatTps(result.prefill.throughputTokPerSec)} tok/s) |`);
    mdLines.push(`| **End-to-End Request Latency** | ${formatMs(e2eLatencyMs)} (${workload.decodeLen} output tokens) |`);
    mdLines.push(`| **Decode Bottleneck** | **${decodeBottleneckLabel}** (AI=${result.decode.arithmeticIntensity.toFixed(1)} vs Ridge ${result.hardwareRidgePoint.toFixed(0)} FLOPs/B, B*=${Number.isFinite(result.criticalBatchSize) ? result.criticalBatchSize : '∞'}) |`);
    mdLines.push(`| **Prefill Bottleneck** | ${prefillBottleneckLabel} (AI=${result.prefill.arithmeticIntensity.toFixed(0)} FLOPs/B) |`);
    mdLines.push(`| **Per-GPU VRAM** | ${formatGB(result.vram.totalUsedPerGpuGB)} / ${hw.vramGB} GB (${result.vram.utilizationPct.toFixed(1)}% · ${result.vram.isOOM ? '⚠️ OOM' : '✅ Fits'}) |`);
    mdLines.push(`| **KV Cache Footprint** | ${formatGB(result.vram.kvCachePerGpuGB)} / GPU · ${formatGB(result.vram.kvCacheTotalGB)} cluster (${formatBytes(result.vram.kvPerTokenBytes)}/tok) |`);
    mdLines.push('');
    mdLines.push(`## 2. Deployment Configuration`);
    mdLines.push(`- **Model**: ${model.name} (Total ${formatParams(result.params.totalParams)}${model.isMoE ? `, Active ${formatParams(result.params.activeParamsPerToken)}` : ''}, ${model.attentionType.toUpperCase()}, L=${model.numLayers}, h=${model.hiddenSize})`);
    mdLines.push(`- **Cluster**: ${result.vram.totalGpus}× ${hw.name} (${topoStr}, ${hw.vramGB} GB VRAM / ${hw.hbmBandwidthTBps} TB/s / ${result.effectiveTflopsPerGpu.toFixed(0)} TFLOPS)`);
    mdLines.push(`- **Workload & Precision**: Batch=${workload.batchSize}, Prompt ${workload.prefillLen} + Output ${workload.decodeLen} tokens, ${precStr}`);
    mdLines.push('');
    mdLines.push(`## 3. VRAM & HBM Traffic Breakdown`);
    mdLines.push(`- **Per-GPU VRAM**: Weights ${formatGB(result.vram.weightsPerGpuGB)} + KV Cache ${formatGB(result.vram.kvCachePerGpuGB)} + Activations ${formatGB(result.vram.activationsPerGpuGB)} + Reserve ${formatGB(result.vram.runtimeOverheadGB)} = **${formatGB(result.vram.totalUsedPerGpuGB)}**`);
    mdLines.push(`- **Capacity Limits**: Max Batch **${result.vram.maxBatchSizeFit}** at current context; Max Context **${result.vram.maxContextLenFit.toLocaleString()} tokens** at current batch`);
    mdLines.push(`- **Decode HBM Traffic**: Read Weights **${result.decode.weightTrafficSharePct.toFixed(1)}%** (${formatBytes(result.decode.weightBytesPerGpu)}) · R/W KV **${result.decode.kvTrafficSharePct.toFixed(1)}%** (${formatBytes(result.decode.kvBytesPerGpu)})`);
    mdLines.push('');
    mdLines.push(`## 4. Speed Across Batch Sizes`);
    mdLines.push(`| Batch | VRAM / GPU | TPOT | Per-User Speed | Total Throughput | Decode Bottleneck |`);
    mdLines.push(`| :---: | :---: | :---: | :---: | :---: | :--- |`);
    for (const row of batchRows) {
      const mark = row.isCurrent ? '**(Current)**' : '';
      mdLines.push(
        `| ${row.batchSize} ${mark} | ${formatGB(row.vramUsedGB)} ${row.isOOM ? '(OOM)' : ''} | ${formatMs(row.tpotMs)} | ${row.perUserTps.toFixed(1)} tok/s | ${formatTps(row.totalTps)} tok/s | ${row.bottleneckLabel} |`
      );
    }
    mdLines.push('');
    mdLines.push(`## 5. Optimization Recommendations`);
    for (const rec of recommendations) {
      mdLines.push(`- ${rec}`);
    }
  }

  const safeModelSlug = model.id.replace(/[^a-zA-Z0-9-_]/g, '');
  const safeHwSlug = hw.id.replace(/[^a-zA-Z0-9-_]/g, '');
  const filename = `${safeModelSlug}_${result.vram.totalGpus}x${safeHwSlug}_report.md`;

  return {
    generatedAt,
    title,
    summaryLine,
    e2eLatencyMs,
    decodeBottleneckLabel,
    prefillBottleneckLabel,
    recommendations,
    batchRows,
    markdown: mdLines.join('\n'),
    filename,
  };
}
