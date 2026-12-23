import {
  BatchSweepPoint,
  BottleneckType,
  CalculationResult,
  HardwareSpec,
  ModelSpec,
  ParamBreakdown,
  PhaseMetrics,
  PrecisionType,
  SeqSweepPoint,
  VramBreakdown,
  WorkloadConfig,
} from './types';

const GIB = 1024 ** 3; // 1 GiB in bytes (GPU VRAM standard)

/**
 * Effective bytes per element by precision.
 * INT4 includes ~10% metadata overhead for group-wise scales/zeros (e.g. AWQ/GPTQ g128).
 */
export function getPrecisionBytes(p: PrecisionType, isWeight = true): number {
  switch (p) {
    case 'fp32':
      return 4;
    case 'bf16':
      return 2;
    case 'fp8':
      return 1;
    case 'int8':
      return 1;
    case 'int4':
      return isWeight ? 0.55 : 0.52;
    case 'fp4':
      return isWeight ? 0.53 : 0.52;
  }
}

export function getPeakTflopsForPrecision(
  hw: HardwareSpec,
  computePrecision: WorkloadConfig['computePrecision']
): number {
  switch (computePrecision) {
    case 'bf16':
      return hw.tflopsBF16;
    case 'fp8':
      return hw.tflopsFP8;
    case 'int8':
      return hw.topsINT8;
    case 'fp4':
      return hw.tflopsFP4;
  }
}

/**
 * Expected number of unique routed experts activated when processing `numTokens` tokens
 * under uniform top-k routing: E * (1 - (1 - k/E)^T).
 */
export function computeExpectedActiveExperts(
  numRoutedExperts: number,
  numActiveExperts: number,
  numTokens: number
): number {
  if (numRoutedExperts <= 1) return 1;
  const k = Math.min(numActiveExperts, numRoutedExperts);
  if (numTokens <= 1) return k;
  const probNotSelected = Math.pow(1 - k / numRoutedExperts, numTokens);
  return numRoutedExperts * (1 - probNotSelected);
}

/**
 * First-principles parameter count breakdown (Total & Active per single token).
 */
export function calculateParameters(model: ModelSpec): ParamBreakdown {
  const {
    numLayers: L,
    hiddenSize: h,
    numAttentionHeads: nq,
    numKeyValueHeads: nkv,
    headDim: dh,
    intermediateSize: dff,
    vocabSize: V,
    tieWordEmbeddings,
    mlpGated,
    attentionType,
    qLoraRank,
    kvLoraRank,
    qkNopeHeadDim,
    qkRopeHeadDim,
    vHeadDim,
    isMoE,
    numRoutedExperts,
    numActiveExperts,
    moeIntermediateSize,
    numSharedExperts,
    numDenseLayers,
  } = model;

  const embeddingParams = (tieWordEmbeddings ? 1 : 2) * V * h;

  let attnPerLayer = 0;
  if (attentionType === 'mla') {
    const qDim = nq * (qkNopeHeadDim + qkRopeHeadDim);
    const qProj = qLoraRank > 0 ? h * qLoraRank + qLoraRank * qDim : h * qDim;
    const kvDown = h * (kvLoraRank + qkRopeHeadDim);
    const kvUp = kvLoraRank * nq * (qkNopeHeadDim + vHeadDim);
    const oProj = nq * vHeadDim * h;
    attnPerLayer = qProj + kvDown + kvUp + oProj;
  } else {
    const qProj = h * (nq * dh);
    const kProj = h * (nkv * dh);
    const vProj = h * (nkv * dh);
    const oProj = (nq * dh) * h;
    attnPerLayer = qProj + kProj + vProj + oProj;
  }
  const attentionParams = L * attnPerLayer;

  const gateMul = mlpGated ? 3 : 2;
  const actualDenseLayers = isMoE ? Math.min(Math.max(0, numDenseLayers), L) : L;
  const moeLayers = L - actualDenseLayers;

  const denseFfnParams = actualDenseLayers * gateMul * h * dff;

  let sharedExpertParams = 0;
  let routedExpertParams = 0;
  let activeRoutedParams = 0;
  let routerParams = 0;

  if (isMoE && moeLayers > 0) {
    const singleExpertParams = gateMul * h * moeIntermediateSize;
    sharedExpertParams = moeLayers * numSharedExperts * singleExpertParams;
    routedExpertParams = moeLayers * numRoutedExperts * singleExpertParams;
    const k = Math.min(numActiveExperts, numRoutedExperts);
    activeRoutedParams = moeLayers * k * singleExpertParams;
    routerParams = moeLayers * h * numRoutedExperts;
  }

  // RMSNorm / LayerNorm weights (negligible ~2*L*h, included for completeness)
  const normParams = (2 * L + 1) * h;

  const totalParams =
    embeddingParams +
    attentionParams +
    denseFfnParams +
    sharedExpertParams +
    routedExpertParams +
    routerParams +
    normParams;

  const activeParamsPerToken =
    embeddingParams +
    attentionParams +
    denseFfnParams +
    sharedExpertParams +
    activeRoutedParams +
    routerParams +
    normParams;

  return {
    totalParams,
    activeParamsPerToken,
    embeddingParams,
    attentionParams,
    denseFfnParams,
    sharedExpertParams,
    routedExpertParams,
    routerParams,
  };
}

/**
 * KV cache bytes per token across all layers (cluster total & per GPU).
 */
export function calculateKvPerTokenBytes(
  model: ModelSpec,
  workload: WorkloadConfig
): { totalBytes: number; perGpuBytes: number } {
  const kvBytes = getPrecisionBytes(workload.kvPrecision, false);
  const tp = Math.max(1, workload.tpSize);
  const pp = Math.max(1, workload.ppSize);

  if (model.attentionType === 'mla') {
    // DeepSeek MLA caches compressed latent c_t^{KV} (kvLoraRank) + decoupled RoPE key k_t^R (qkRopeHeadDim)
    // No factor of 2!
    const totalBytes = model.numLayers * (model.kvLoraRank + model.qkRopeHeadDim) * kvBytes;
    // Standard TP replicates latent KV across TP ranks; DP-Attention partitions batch across TP ranks.
    const perGpuBytes = workload.mlaDpAttention
      ? totalBytes / (tp * pp)
      : totalBytes / pp;
    return { totalBytes, perGpuBytes };
  }

  // Standard GQA / MHA / MQA: 2 (K and V) * L * n_kv * d_h * bytes
  const totalBytes = 2 * model.numLayers * model.numKeyValueHeads * model.headDim * kvBytes;
  // If TP > numKeyValueHeads, KV heads must be replicated across extra TP ranks
  const kvShardFactor = Math.min(tp, Math.max(1, model.numKeyValueHeads));
  const perGpuBytes = totalBytes / (kvShardFactor * pp);
  return { totalBytes, perGpuBytes };
}

function classifyBottleneck(
  ai: number,
  ridgePoint: number,
  weightBytes: number,
  kvBytes: number
): BottleneckType {
  const ratio = ai / ridgePoint;
  if (ratio >= 0.95 && ratio <= 1.05) return 'balanced';
  if (ratio > 1.05) return 'compute';
  return kvBytes > weightBytes ? 'memory_kv' : 'memory_weights';
}

/**
 * Estimate TP All-Reduce communication time per step (ms).
 * Each transformer layer has 2 All-Reduces (after Attention O-proj and after FFN down-proj).
 * Ring / NVSwitch All-Reduce traffic per GPU = 2 * (TP - 1) / TP * payload.
 */
function estimateTpCommTimeMs(
  model: ModelSpec,
  hw: HardwareSpec,
  tp: number,
  pp: number,
  tokensPerStep: number
): number {
  if (tp <= 1) return 0;
  const layersPerGpu = model.numLayers / pp;
  const actBytes = 2; // BF16/FP16 activations for All-Reduce
  const payloadBytes = tokensPerStep * model.hiddenSize * actBytes;
  const allReduceBytesPerOp = 2 * ((tp - 1) / tp) * payloadBytes;
  const totalBytes = 2 * layersPerGpu * allReduceBytesPerOp;
  const bwBytesPerSec = Math.max(1, hw.interconnectGBps) * 1e9;
  const transferMs = (totalBytes / bwBytesPerSec) * 1000;
  // Launch / sync latency ~6 us per All-Reduce op on NVLink, ~15 us on PCIe
  const latencyPerOpMs = hw.interconnectGBps >= 150 ? 0.006 : 0.015;
  const launchMs = 2 * layersPerGpu * latencyPerOpMs;
  return transferMs + launchMs;
}

export function calculateInference(
  hw: HardwareSpec,
  model: ModelSpec,
  workload: WorkloadConfig
): CalculationResult {
  const tp = Math.max(1, Math.round(workload.tpSize));
  const pp = Math.max(1, Math.round(workload.ppSize));
  const ep = model.isMoE ? Math.max(1, Math.round(workload.epSize)) : 1;
  // Cluster GPU count: EP typically spans across TP*DP ranks; we treat total GPUs per PP stage as max(TP, EP)
  const gpusPerStage = Math.max(tp, ep);
  const totalGpus = gpusPerStage * pp;

  const B = Math.max(1, Math.round(workload.batchSize));
  const Sin = Math.max(1, Math.round(workload.prefillLen));
  const Sout = Math.max(0, Math.round(workload.decodeLen));
  const totalSeqLen = Sin + Sout;
  const decodeContextLen =
    workload.decodeContextMode === 'peak'
      ? Math.max(1, totalSeqLen)
      : Math.max(1, Math.round(Sin + Sout / 2));

  const params = calculateParameters(model);
  const weightBytesPerElem = getPrecisionBytes(workload.weightPrecision, true);
  const kvInfo = calculateKvPerTokenBytes(model, workload);

  // 1. VRAM Breakdown
  const nonRoutedParams = params.totalParams - params.routedExpertParams;
  const weightsTotalBytes = params.totalParams * weightBytesPerElem;
  // Non-routed weights sharded across TP * PP; routed MoE experts sharded across EP * PP (or TP * PP when EP=1)
  const expertShard = model.isMoE ? Math.max(tp, ep) : tp;
  const weightsPerGpuBytes =
    (nonRoutedParams / (tp * pp) + params.routedExpertParams / (expertShard * pp)) *
    weightBytesPerElem;

  const kvCacheTotalBytes = B * totalSeqLen * kvInfo.totalBytes;
  const kvCachePerGpuBytes = B * totalSeqLen * kvInfo.perGpuBytes;

  // Peak temporary activation buffer during prefill (chunked to max 8192 tokens if huge to reflect vLLM/SGLang chunked prefill)
  const effectiveActTokens = Math.min(B * Sin, Math.max(B * 512, 8192));
  const actBytesPerElem = 2; // BF16 activations
  // Roughly ~6 * h working buffers per token (QKV, MLP gate/up, residual) sharded across TP
  const activationsPerGpuBytes =
    (effectiveActTokens * model.hiddenSize * 6 * actBytesPerElem) / tp;

  const weightsPerGpuGB = weightsPerGpuBytes / GIB;
  const kvCachePerGpuGB = kvCachePerGpuBytes / GIB;
  const activationsPerGpuGB = activationsPerGpuBytes / GIB;
  const runtimeOverheadGB = Math.max(0, workload.runtimeOverheadGB);

  const totalUsedPerGpuGB =
    weightsPerGpuGB + kvCachePerGpuGB + activationsPerGpuGB + runtimeOverheadGB;
  const freePerGpuGB = hw.vramGB - totalUsedPerGpuGB;
  const utilizationPct = (totalUsedPerGpuGB / Math.max(0.1, hw.vramGB)) * 100;
  const isOOM = totalUsedPerGpuGB > hw.vramGB;

  // Max batch size & max context that fit in remaining VRAM (after weights + overhead + baseline activations)
  const vramAvailableForKvGB = Math.max(
    0,
    hw.vramGB - weightsPerGpuGB - runtimeOverheadGB - Math.min(activationsPerGpuGB, 2.0)
  );
  const kvPerRequestPerGpuGB = (totalSeqLen * kvInfo.perGpuBytes) / GIB;
  const maxBatchSizeFit =
    kvPerRequestPerGpuGB > 0 ? Math.floor(vramAvailableForKvGB / kvPerRequestPerGpuGB) : 0;

  const kvPerBatchTokenPerGpuGB = (B * kvInfo.perGpuBytes) / GIB;
  const maxContextLenFit =
    kvPerBatchTokenPerGpuGB > 0 ? Math.floor(vramAvailableForKvGB / kvPerBatchTokenPerGpuGB) : 0;

  const vram: VramBreakdown = {
    weightsPerGpuGB,
    kvCachePerGpuGB,
    activationsPerGpuGB,
    runtimeOverheadGB,
    totalUsedPerGpuGB,
    freePerGpuGB,
    vramLimitPerGpuGB: hw.vramGB,
    utilizationPct,
    isOOM,
    totalGpus,
    weightsTotalGB: weightsTotalBytes / GIB,
    kvCacheTotalGB: kvCacheTotalBytes / GIB,
    kvPerTokenBytes: kvInfo.totalBytes,
    kvPerTokenPerGpuBytes: kvInfo.perGpuBytes,
    kvPerRequestMB: (totalSeqLen * kvInfo.totalBytes) / (1024 ** 2),
    maxBatchSizeFit,
    maxContextLenFit,
  };

  // 2. Effective Hardware Specs
  const peakTflopsPerGpu = getPeakTflopsForPrecision(hw, workload.computePrecision);
  const peakBandwidthTBps = hw.hbmBandwidthTBps;
  const computeEff = workload.usePracticalEfficiency
    ? Math.max(0.05, Math.min(1, workload.computeUtilPct / 100))
    : 1.0;
  const memEff = workload.usePracticalEfficiency
    ? Math.max(0.05, Math.min(1, workload.memoryUtilPct / 100))
    : 1.0;

  const effectiveTflopsPerGpu = peakTflopsPerGpu * computeEff;
  const effectiveBandwidthTBps = peakBandwidthTBps * memEff;
  const hardwareRidgePoint = effectiveTflopsPerGpu / Math.max(1e-6, effectiveBandwidthTBps);

  // Helper to compute metrics for Prefill or Decode
  const computePhase = (phase: 'prefill' | 'decode', batchOverride?: number, ctxOverride?: number): PhaseMetrics => {
    const batch = batchOverride ?? B;
    const prefillTokens = batch * Sin;
    const stepTokens = phase === 'prefill' ? prefillTokens : batch;
    const ctxLen = ctxOverride ?? decodeContextLen;

    // Linear / GEMM FLOPs (cluster total across all active parameters, excl. embedding lookup which is gather)
    const activeMatmulParams = params.activeParamsPerToken - model.vocabSize * model.hiddenSize;
    const totalLinearFlops = 2 * activeMatmulParams * stepTokens;

    // Attention FLOPs (QK^T + PV)
    let totalAttnFlops = 0;
    if (phase === 'prefill') {
      if (model.attentionType === 'mla') {
        // Causal attention: 0.5 * 2 * (d_nope + d_R) * S^2 + 0.5 * 2 * d_v * S^2
        totalAttnFlops =
          model.numLayers *
          batch *
          model.numAttentionHeads *
          (model.qkNopeHeadDim + model.qkRopeHeadDim + model.vHeadDim) *
          Sin *
          Sin;
      } else {
        // Causal mask halves full 4 * n_q * d_h * S^2 to 2 * n_q * d_h * S^2
        totalAttnFlops =
          2 * model.numLayers * batch * model.numAttentionHeads * model.headDim * Sin * Sin;
      }
    } else {
      // Decode: 1 query token attending to ctxLen cached tokens
      if (model.attentionType === 'mla') {
        // Absorbed MLA matrix form: Q_absorbed * C_KV^T (d_c + d_R) + attn * C_KV (d_c)
        totalAttnFlops =
          2 *
          model.numLayers *
          batch *
          model.numAttentionHeads *
          (2 * model.kvLoraRank + model.qkRopeHeadDim) *
          ctxLen;
      } else {
        totalAttnFlops =
          4 * model.numLayers * batch * model.numAttentionHeads * model.headDim * ctxLen;
      }
    }

    // Per-GPU FLOPs (distributed across totalGpus for balanced pipeline / tensor / expert parallel)
    const linearFlopsPerGpu = totalLinearFlops / totalGpus;
    const attentionFlopsPerGpu = totalAttnFlops / totalGpus;
    const totalFlopsPerGpu = linearFlopsPerGpu + attentionFlopsPerGpu;

    // Expected active routed experts read from HBM in this step
    const expectedActiveExperts = model.isMoE
      ? computeExpectedActiveExperts(model.numRoutedExperts, model.numActiveExperts, stepTokens)
      : 1;

    // Weight bytes read per GPU per step
    const activeRoutedFraction =
      model.isMoE && model.numRoutedExperts > 0
        ? expectedActiveExperts / model.numRoutedExperts
        : 1;
    // Embedding lookup only reads touched rows (tiny), LM head read once
    const nonRoutedReadParams =
      params.totalParams - params.routedExpertParams - model.vocabSize * model.hiddenSize;
    const weightBytesPerGpu =
      (nonRoutedReadParams / (tp * pp) +
        (params.routedExpertParams * activeRoutedFraction) / (expertShard * pp)) *
      weightBytesPerElem;

    // KV Cache HBM traffic per GPU per step
    let kvBytesPerGpu = 0;
    if (phase === 'prefill') {
      // Prefill writes KV cache once for B * Sin tokens (FlashAttention keeps scores in SRAM)
      kvBytesPerGpu = batch * Sin * kvInfo.perGpuBytes;
    } else {
      // Decode reads entire KV cache for B * ctxLen tokens + writes B new tokens
      kvBytesPerGpu = batch * (ctxLen + 1) * kvInfo.perGpuBytes;
    }

    // Activation HBM traffic (residual stream read/write across layers)
    const activationBytesPerGpu =
      (2 * (model.numLayers / pp) * stepTokens * model.hiddenSize * actBytesPerElem) / tp;

    const totalBytesPerGpu = weightBytesPerGpu + kvBytesPerGpu + activationBytesPerGpu;
    const weightTrafficSharePct = (weightBytesPerGpu / Math.max(1, totalBytesPerGpu)) * 100;
    const kvTrafficSharePct = (kvBytesPerGpu / Math.max(1, totalBytesPerGpu)) * 100;

    const arithmeticIntensity = totalFlopsPerGpu / Math.max(1, totalBytesPerGpu);
    const bottleneck = classifyBottleneck(
      arithmeticIntensity,
      hardwareRidgePoint,
      weightBytesPerGpu,
      kvBytesPerGpu
    );
    const bottleneckRatio = arithmeticIntensity / Math.max(1e-6, hardwareRidgePoint);

    const computeTimeMs = (totalFlopsPerGpu / (effectiveTflopsPerGpu * 1e12)) * 1000;
    const memoryTimeMs = (totalBytesPerGpu / (effectiveBandwidthTBps * 1e12)) * 1000;
    const commTimeMs = estimateTpCommTimeMs(model, hw, tp, pp, stepTokens);

    // Roofline step time (overlap compute & memory, add TP communication overhead; for PP>1 single microbatch latency spans PP stages,
    // while per-GPU compute/memory is already divided by PP, so latency for a full forward pass across PP stages scales by PP for single batch)
    const perGpuCoreMs = Math.max(computeTimeMs, memoryTimeMs) + commTimeMs;
    const stepTimeMs = perGpuCoreMs * pp;

    const achievedTflopsPerGpu =
      totalFlopsPerGpu / ((Math.max(computeTimeMs, memoryTimeMs) / 1000) * 1e12);
    const achievedBandwidthTBps =
      totalBytesPerGpu / ((Math.max(computeTimeMs, memoryTimeMs) / 1000) * 1e12);

    // Throughput: for PP, pipeline fills across microbatches; here we report effective throughput based on per-step latency
    const throughputTokPerSec = stepTimeMs > 0 ? (stepTokens / (stepTimeMs / 1000)) * pp : 0;
    const perUserTokPerSec =
      phase === 'decode' ? (stepTimeMs > 0 ? 1000 / stepTimeMs : 0) : throughputTokPerSec / batch;

    return {
      phase,
      totalFlopsPerGpu,
      linearFlopsPerGpu,
      attentionFlopsPerGpu,
      totalBytesPerGpu,
      weightBytesPerGpu,
      kvBytesPerGpu,
      activationBytesPerGpu,
      weightTrafficSharePct,
      kvTrafficSharePct,
      arithmeticIntensity,
      ridgePoint: hardwareRidgePoint,
      bottleneck,
      bottleneckRatio,
      achievedTflopsPerGpu,
      achievedBandwidthTBps,
      computeTimeMs: computeTimeMs * pp,
      memoryTimeMs: memoryTimeMs * pp,
      commTimeMs: commTimeMs * pp,
      stepTimeMs,
      throughputTokPerSec,
      perUserTokPerSec,
      expectedActiveExperts,
    };
  };

  const prefill = computePhase('prefill');
  const decode = computePhase('decode');

  // Numerically find critical batch size B* where Decode AI >= hardwareRidgePoint
  let criticalBatchSize = 1;
  if (decode.arithmeticIntensity >= hardwareRidgePoint) {
    // Search downwards / binary search in [1, B]
    let lo = 1;
    let hi = B;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (computePhase('decode', mid).arithmeticIntensity >= hardwareRidgePoint) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    criticalBatchSize = lo;
  } else {
    // Search upwards up to 65536
    let lo = B;
    let hi = 65536;
    if (computePhase('decode', hi).arithmeticIntensity < hardwareRidgePoint) {
      criticalBatchSize = Infinity;
    } else {
      while (lo < hi) {
        const mid = Math.floor((lo + hi) / 2);
        if (computePhase('decode', mid).arithmeticIntensity >= hardwareRidgePoint) {
          hi = mid;
        } else {
          lo = mid + 1;
        }
      }
      criticalBatchSize = lo;
    }
  }

  // Helpful AI Infra engineering warnings (bilingual)
  const warnings: { zh: string; en: string }[] = [];
  if (isOOM) {
    warnings.push({
      zh: `显存溢出 (OOM)：单卡需求 ${totalUsedPerGpuGB.toFixed(1)} GB，超出 ${hw.vramGB} GB 上限 ${(totalUsedPerGpuGB - hw.vramGB).toFixed(1)} GB。建议增大 TP/PP/EP、开启量化或降低 Batch/序列长度。`,
      en: `OOM: Single-GPU VRAM (${totalUsedPerGpuGB.toFixed(1)} GB) exceeds ${hw.vramGB} GB limit by ${(totalUsedPerGpuGB - hw.vramGB).toFixed(1)} GB. Increase TP/PP/EP, quantize weights/KV, or reduce batch/context.`,
    });
  }
  if (model.attentionType === 'gqa' && tp > model.numKeyValueHeads) {
    warnings.push({
      zh: `TP (${tp}) > KV 头数 (${model.numKeyValueHeads})：每个 KV 头会在 ${Math.ceil(tp / model.numKeyValueHeads)} 张卡上冗余复制，单卡 KV Cache 不再随 TP 线性减少。`,
      en: `TP (${tp}) > KV Heads (${model.numKeyValueHeads}): KV cache is replicated across ${Math.ceil(tp / model.numKeyValueHeads)}x ranks per KV head.`,
    });
  }
  if (model.attentionType === 'mla' && tp > 1 && !workload.mlaDpAttention) {
    warnings.push({
      zh: `MLA 在 TP=${tp} 且未开启 DP-Attention 时，压缩后的潜在 KV 向量会在每张 TP 卡上完整复制一份。`,
      en: `MLA with TP=${tp} without DP-Attention replicates compressed KV cache on every TP rank.`,
    });
  }
  if (
    hw.id === 'a100-80g-sxm' &&
    (workload.weightPrecision === 'fp8' || workload.computePrecision === 'fp8')
  ) {
    warnings.push({
      zh: `A100 不具备原生 FP8 Tensor Core，FP8 权重需反量化为 BF16/FP16 计算（等效 W8A16）。`,
      en: `A100 lacks native FP8 Tensor Cores; FP8 weights are dequantized to BF16/FP16 for compute (W8A16).`,
    });
  }
  if (
    (workload.weightPrecision === 'int4' || workload.weightPrecision === 'fp4') &&
    workload.computePrecision === 'bf16'
  ) {
    warnings.push({
      zh: `当前处于 W4A16 模式：HBM 权重读取流量降低至 ~1/4，同时在 BF16 Tensor Core 上执行矩阵乘法，大幅加速小 Batch Decode。`,
      en: `W4A16 mode active: reading 4-bit weights slashes HBM weight traffic while computing in BF16 Tensor Cores.`,
    });
  }

  return {
    params,
    vram,
    prefill,
    decode,
    effectiveTflopsPerGpu,
    effectiveBandwidthTBps,
    peakTflopsPerGpu,
    peakBandwidthTBps,
    hardwareRidgePoint,
    criticalBatchSize,
    decodeContextLen,
    totalSeqLen,
    warnings,
  };
}

/**
 * Sweep Batch Size from 1 to max(512, B*2) to plot Roofline trajectory & Throughput/TPOT curve.
 */
export function generateBatchSweep(
  hw: HardwareSpec,
  model: ModelSpec,
  workload: WorkloadConfig
): BatchSweepPoint[] {
  const candidates = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024];
  const uniqueSet = new Set(candidates);
  uniqueSet.add(Math.max(1, workload.batchSize));
  const sorted = Array.from(uniqueSet)
    .filter((b) => b <= Math.max(512, workload.batchSize * 2))
    .sort((a, b) => a - b);

  return sorted.map((batchSize) => {
    const res = calculateInference(hw, model, { ...workload, batchSize });
    return {
      batchSize,
      decodeAI: res.decode.arithmeticIntensity,
      achievedTflops: res.decode.achievedTflopsPerGpu,
      tpotMs: res.decode.stepTimeMs,
      throughputTokPerSec: res.decode.throughputTokPerSec,
      perUserTokPerSec: res.decode.perUserTokPerSec,
      vramUsedGB: res.vram.totalUsedPerGpuGB,
      kvCacheGB: res.vram.kvCachePerGpuGB,
      isOOM: res.vram.isOOM,
      bottleneck: res.decode.bottleneck,
      weightTrafficSharePct: res.decode.weightTrafficSharePct,
      kvTrafficSharePct: res.decode.kvTrafficSharePct,
    };
  });
}

/**
 * Sweep Total Context Length from 512 up to 128K+ to visualize KV Cache dominance & OOM point.
 */
export function generateSeqSweep(
  hw: HardwareSpec,
  model: ModelSpec,
  workload: WorkloadConfig
): SeqSweepPoint[] {
  const currentTotal = Math.max(512, workload.prefillLen + workload.decodeLen);
  const candidates = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];
  const uniqueSet = new Set(candidates);
  uniqueSet.add(currentTotal);
  const sorted = Array.from(uniqueSet)
    .filter((s) => s <= Math.max(131072, currentTotal * 2))
    .sort((a, b) => a - b);

  return sorted.map((seqLen) => {
    const decodeLen = Math.min(workload.decodeLen, Math.floor(seqLen * 0.25));
    const prefillLen = Math.max(1, seqLen - decodeLen);
    const res = calculateInference(hw, model, {
      ...workload,
      prefillLen,
      decodeLen,
    });
    return {
      seqLen,
      kvCachePerGpuGB: res.vram.kvCachePerGpuGB,
      vramUsedGB: res.vram.totalUsedPerGpuGB,
      isOOM: res.vram.isOOM,
      tpotMs: res.decode.stepTimeMs,
      ttftMs: res.prefill.stepTimeMs,
      weightTrafficSharePct: res.decode.weightTrafficSharePct,
      kvTrafficSharePct: res.decode.kvTrafficSharePct,
      decodeAI: res.decode.arithmeticIntensity,
      bottleneck: res.decode.bottleneck,
    };
  });
}
