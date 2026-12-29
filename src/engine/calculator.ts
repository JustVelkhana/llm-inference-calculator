import {
  BatchSweepPoint,
  BottleneckType,
  CalculationResult,
  HardwareSpec,
  ModelSpec,
  ParamBreakdown,
  PhaseMetrics,
  PrecisionType,
  PrefixCacheSummary,
  SeqSweepPoint,
  SpeculativeSummary,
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
 * Expected accepted tokens per verification step for Speculative Decoding / MTP:
 * E[tokens] = (1 - alpha^(K+1)) / (1 - alpha)
 */
export function computeSpeculativeExpectedTokens(draftSteps: number, acceptRate: number): number {
  const k = Math.max(1, Math.round(draftSteps));
  const a = Math.max(0, Math.min(0.9999, acceptRate));
  if (a >= 0.999) return k + 1;
  return (1 - Math.pow(a, k + 1)) / (1 - a);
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
 * Helper to split layers between Global Full Attention and Local SWA / Linear Recurrent layers.
 */
export function getHybridLayerCounts(model: ModelSpec): {
  globalLayers: number;
  swaLayers: number;
  linearLayers: number;
  slidingWindow: number;
  linearStateDim: number;
} {
  const L = Math.max(1, model.numLayers);
  if (model.attentionType === 'hybrid_swa') {
    const ratio = Math.max(0, Math.min(1, model.globalAttnLayerRatio ?? 1 / 6));
    const globalLayers = Math.max(0, Math.min(L, Math.round(L * ratio)));
    return {
      globalLayers,
      swaLayers: L - globalLayers,
      linearLayers: 0,
      slidingWindow: Math.max(64, Math.round(model.slidingWindowSize ?? 1024)),
      linearStateDim: model.headDim,
    };
  }
  if (model.attentionType === 'hybrid_linear') {
    const ratio = Math.max(0, Math.min(1, model.globalAttnLayerRatio ?? 0.25));
    const globalLayers = Math.max(0, Math.min(L, Math.round(L * ratio)));
    return {
      globalLayers,
      swaLayers: 0,
      linearLayers: L - globalLayers,
      slidingWindow: 0,
      linearStateDim: Math.max(16, Math.round(model.linearStateDim ?? model.headDim)),
    };
  }
  return {
    globalLayers: L,
    swaLayers: 0,
    linearLayers: 0,
    slidingWindow: 0,
    linearStateDim: model.headDim,
  };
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

  let attentionParams = 0;
  if (attentionType === 'mla') {
    const qDim = nq * (qkNopeHeadDim + qkRopeHeadDim);
    const qProj = qLoraRank > 0 ? h * qLoraRank + qLoraRank * qDim : h * qDim;
    const kvDown = h * (kvLoraRank + qkRopeHeadDim);
    const kvUp = kvLoraRank * nq * (qkNopeHeadDim + vHeadDim);
    const oProj = nq * vHeadDim * h;
    attentionParams = L * (qProj + kvDown + kvUp + oProj);
  } else if (attentionType === 'hybrid_linear') {
    const { globalLayers, linearLayers } = getHybridLayerCounts(model);
    const stdAttn = h * (nq * dh) + 2 * h * (nkv * dh) + nq * dh * h;
    // Gated Linear Attention / Lightning / Mamba-2 projection block (~Q, K, V, Gate, Out ~ 4.5 * h * d_inner)
    const dInner = nq * dh;
    const linearAttn = 4.5 * h * dInner;
    attentionParams = globalLayers * stdAttn + linearLayers * linearAttn;
  } else {
    const qProj = h * (nq * dh);
    const kProj = h * (nkv * dh);
    const vProj = h * (nkv * dh);
    const oProj = nq * dh * h;
    attentionParams = L * (qProj + kProj + vProj + oProj);
  }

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
 * Note: For hybrid_swa / hybrid_linear, returns the effective average per-token bytes at the given seqLen.
 */
export function calculateKvPerTokenBytes(
  model: ModelSpec,
  workload: WorkloadConfig,
  seqLenOverride?: number
): { totalBytes: number; perGpuBytes: number } {
  const kvBytes = getPrecisionBytes(workload.kvPrecision, false);
  const tp = Math.max(1, workload.tpSize);
  const pp = Math.max(1, workload.ppSize);

  if (model.attentionType === 'mla') {
    // DeepSeek MLA caches compressed latent c_t^{KV} (kvLoraRank) + decoupled RoPE key k_t^R (qkRopeHeadDim)
    const totalBytes = model.numLayers * (model.kvLoraRank + model.qkRopeHeadDim) * kvBytes;
    const perGpuBytes = workload.mlaDpAttention
      ? totalBytes / (tp * pp)
      : totalBytes / pp;
    return { totalBytes, perGpuBytes };
  }

  const kvShardFactor = Math.min(tp, Math.max(1, model.numKeyValueHeads));
  const perLayerPerTok = 2 * model.numKeyValueHeads * model.headDim * kvBytes;

  if (model.attentionType === 'hybrid_swa') {
    const { globalLayers, swaLayers, slidingWindow } = getHybridLayerCounts(model);
    const seq = Math.max(1, seqLenOverride ?? workload.prefillLen + workload.decodeLen);
    const swaEffectiveFactor = Math.min(seq, slidingWindow) / seq;
    const totalBytes = (globalLayers + swaLayers * swaEffectiveFactor) * perLayerPerTok;
    const perGpuBytes = totalBytes / (kvShardFactor * pp);
    return { totalBytes, perGpuBytes };
  }

  if (model.attentionType === 'hybrid_linear') {
    const { globalLayers, linearLayers, linearStateDim } = getHybridLayerCounts(model);
    const seq = Math.max(1, seqLenOverride ?? workload.prefillLen + workload.decodeLen);
    // Global layers grow O(S); linear layers hold fixed O(1) recurrent state S_t ∈ R^{n_q × d_h × d_state} per request
    const globalPerTokTotal = globalLayers * perLayerPerTok;
    const globalPerTokPerGpu = globalPerTokTotal / (kvShardFactor * pp);

    const linearStatePerReqTotal =
      linearLayers * model.numAttentionHeads * model.headDim * linearStateDim * kvBytes;
    const linearStatePerReqPerGpu = linearStatePerReqTotal / (tp * pp);

    return {
      totalBytes: globalPerTokTotal + linearStatePerReqTotal / seq,
      perGpuBytes: globalPerTokPerGpu + linearStatePerReqPerGpu / seq,
    };
  }

  // Standard GQA / MHA / MQA: 2 (K and V) * L * n_kv * d_h * bytes
  const totalBytes = model.numLayers * perLayerPerTok;
  const perGpuBytes = totalBytes / (kvShardFactor * pp);
  return { totalBytes, perGpuBytes };
}

/**
 * Total KV + recurrent state bytes for a single sequence of length `seqLen`.
 */
function calculateSequenceKvBytes(
  model: ModelSpec,
  workload: WorkloadConfig,
  seqLen: number
): { totalBytes: number; perGpuBytes: number } {
  const s = Math.max(1, seqLen);
  const perTok = calculateKvPerTokenBytes(model, workload, s);
  return {
    totalBytes: perTok.totalBytes * s,
    perGpuBytes: perTok.perGpuBytes * s,
  };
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

  // Prefix Caching settings
  const prefixHitPct = Math.max(0, Math.min(95, workload.prefixCacheHitPct ?? 0));
  const prefixHitRatio = prefixHitPct / 100;
  const cachedPromptTokens = Math.min(Sin - 1, Math.floor(Sin * prefixHitRatio));
  const uncachedPromptTokens = Math.max(1, Sin - cachedPromptTokens);

  // Speculative Decoding / MTP settings
  const specEnabled = Boolean(workload.speculativeEnabled);
  const specSteps = Math.max(1, Math.min(8, Math.round(workload.speculativeSteps ?? 3)));
  const specAlpha = Math.max(0, Math.min(0.99, workload.speculativeAcceptRate ?? 0.75));
  const specExpectedTokens = specEnabled
    ? computeSpeculativeExpectedTokens(specSteps, specAlpha)
    : 1;

  const params = calculateParameters(model);
  const weightBytesPerElem = getPrecisionBytes(workload.weightPrecision, true);
  const kvInfo = calculateKvPerTokenBytes(model, workload, totalSeqLen);
  const hybrid = getHybridLayerCounts(model);

  // 1. VRAM Breakdown
  const nonRoutedParams = params.totalParams - params.routedExpertParams;
  const weightsTotalBytes = params.totalParams * weightBytesPerElem;
  const expertShard = model.isMoE ? Math.max(tp, ep) : tp;
  const weightsPerGpuBytes =
    (nonRoutedParams / (tp * pp) + params.routedExpertParams / (expertShard * pp)) *
    weightBytesPerElem;

  // KV Cache VRAM (with Prefix Caching CoW sharing across B > 1 requests!)
  // For standard/MLA/SWA/Global layers, shared prefix tokens are stored ONCE across the batch instead of B times.
  const fullSeqKv = calculateSequenceKvBytes(model, workload, totalSeqLen);
  let savedKvTotalBytes = 0;
  let savedKvPerGpuBytes = 0;
  if (cachedPromptTokens > 0 && B > 1) {
    // Only token-indexed KV layers benefit from CoW prefix block sharing; linear recurrent states are per-branch
    const kvBytesElem = getPrecisionBytes(workload.kvPrecision, false);
    const kvShardFactor = Math.min(tp, Math.max(1, model.numKeyValueHeads));
    let shareablePerTokTotal = 0;
    let shareablePerTokPerGpu = 0;

    if (model.attentionType === 'mla') {
      shareablePerTokTotal = model.numLayers * (model.kvLoraRank + model.qkRopeHeadDim) * kvBytesElem;
      shareablePerTokPerGpu = workload.mlaDpAttention
        ? shareablePerTokTotal / (tp * pp)
        : shareablePerTokTotal / pp;
    } else if (model.attentionType === 'hybrid_linear') {
      shareablePerTokTotal =
        hybrid.globalLayers * 2 * model.numKeyValueHeads * model.headDim * kvBytesElem;
      shareablePerTokPerGpu = shareablePerTokTotal / (kvShardFactor * pp);
    } else if (model.attentionType === 'hybrid_swa') {
      const effectiveCachedSwa = Math.min(cachedPromptTokens, hybrid.slidingWindow);
      const perLayer = 2 * model.numKeyValueHeads * model.headDim * kvBytesElem;
      const shareableTotal =
        (hybrid.globalLayers * cachedPromptTokens + hybrid.swaLayers * effectiveCachedSwa) *
        perLayer;
      savedKvTotalBytes = (B - 1) * shareableTotal;
      savedKvPerGpuBytes = savedKvTotalBytes / (kvShardFactor * pp);
    } else {
      shareablePerTokTotal =
        model.numLayers * 2 * model.numKeyValueHeads * model.headDim * kvBytesElem;
      shareablePerTokPerGpu = shareablePerTokTotal / (kvShardFactor * pp);
    }

    if (model.attentionType !== 'hybrid_swa') {
      savedKvTotalBytes = (B - 1) * cachedPromptTokens * shareablePerTokTotal;
      savedKvPerGpuBytes = (B - 1) * cachedPromptTokens * shareablePerTokPerGpu;
    }
  }

  const kvCacheTotalBytes = Math.max(0, B * fullSeqKv.totalBytes - savedKvTotalBytes);
  const kvCachePerGpuBytes = Math.max(0, B * fullSeqKv.perGpuBytes - savedKvPerGpuBytes);

  // Peak temporary activation buffer during prefill (chunked to max 8192 tokens if huge)
  const effectiveActTokens = Math.min(B * uncachedPromptTokens, Math.max(B * 512, 8192));
  const actBytesPerElem = 2; // BF16 activations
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

  const vramAvailableForKvGB = Math.max(
    0,
    hw.vramGB - weightsPerGpuGB - runtimeOverheadGB - Math.min(activationsPerGpuGB, 2.0)
  );
  const kvPerRequestPerGpuGB = fullSeqKv.perGpuBytes / GIB;
  const incrementalKvPerReqGB =
    B > 1 && savedKvPerGpuBytes > 0
      ? Math.max(1e-9, (fullSeqKv.perGpuBytes - savedKvPerGpuBytes / (B - 1)) / GIB)
      : kvPerRequestPerGpuGB;
  const maxBatchSizeFit =
    kvPerRequestPerGpuGB <= 0
      ? 0
      : vramAvailableForKvGB < kvPerRequestPerGpuGB
      ? 0
      : 1 + Math.floor((vramAvailableForKvGB - kvPerRequestPerGpuGB) / Math.max(1e-9, incrementalKvPerReqGB));

  // For hybrid_linear, if globalLayers === 0, context can grow unbounded in O(1) VRAM
  const kvPerBatchTokenPerGpuGB = (B * kvInfo.perGpuBytes) / GIB;
  const maxContextLenFit =
    model.attentionType === 'hybrid_linear' && hybrid.globalLayers === 0
      ? vramAvailableForKvGB >= kvCachePerGpuGB
        ? 1_048_576
        : 0
      : kvPerBatchTokenPerGpuGB > 0
      ? Math.floor(vramAvailableForKvGB / kvPerBatchTokenPerGpuGB)
      : 0;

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
    kvPerRequestMB: fullSeqKv.totalBytes / 1024 ** 2,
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

  // Core phase evaluator (supports Prefix Caching on Prefill and Speculative Verification tokens on Decode)
  const computePhase = (
    phase: 'prefill' | 'decode',
    opts?: {
      batchOverride?: number;
      ctxOverride?: number;
      ignorePrefixCache?: boolean;
      verifyTokensPerSeq?: number; // 1 for standard decode, K+1 for speculative verify
    }
  ): PhaseMetrics => {
    const batch = opts?.batchOverride ?? B;
    const ctxLen = opts?.ctxOverride ?? decodeContextLen;
    const verifyTok = phase === 'decode' ? Math.max(1, opts?.verifyTokensPerSeq ?? 1) : 1;

    const effCached = phase === 'prefill' && !opts?.ignorePrefixCache ? cachedPromptTokens : 0;
    const effUncached = phase === 'prefill' ? Math.max(1, Sin - effCached) : 0;

    const stepTokens = phase === 'prefill' ? batch * effUncached : batch * verifyTok;

    // Linear / GEMM FLOPs
    const activeMatmulParams = params.activeParamsPerToken - model.vocabSize * model.hiddenSize;
    const totalLinearFlops = 2 * activeMatmulParams * stepTokens;

    // Attention FLOPs (QK^T + PV or Linear Recurrent Update)
    let totalAttnFlops = 0;
    if (phase === 'prefill') {
      // Causal trapezoid area: effUncached * effCached + 0.5 * effUncached^2 (equals 0.5 * Sin^2 when effCached=0)
      const causalPairs = effUncached * effCached + 0.5 * effUncached * effUncached;
      if (model.attentionType === 'mla') {
        totalAttnFlops =
          model.numLayers *
          batch *
          model.numAttentionHeads *
          (model.qkNopeHeadDim + model.qkRopeHeadDim + model.vHeadDim) *
          (2 * causalPairs);
      } else if (model.attentionType === 'hybrid_swa') {
        const swaPairs = effUncached * Math.min(Sin, hybrid.slidingWindow) * 0.5 +
          Math.max(0, effUncached * Math.min(effCached, hybrid.slidingWindow));
        const clampedSwaPairs = Math.min(causalPairs, swaPairs);
        const globalFlops =
          4 * hybrid.globalLayers * batch * model.numAttentionHeads * model.headDim * causalPairs;
        const swaFlops =
          4 * hybrid.swaLayers * batch * model.numAttentionHeads * model.headDim * clampedSwaPairs;
        totalAttnFlops = globalFlops + swaFlops;
      } else if (model.attentionType === 'hybrid_linear') {
        const globalFlops =
          4 * hybrid.globalLayers * batch * model.numAttentionHeads * model.headDim * causalPairs;
        // Linear/GLA chunkwise prefill is O(S * d_h * d_state) instead of O(S^2)
        const linearFlops =
          4 *
          hybrid.linearLayers *
          batch *
          model.numAttentionHeads *
          model.headDim *
          hybrid.linearStateDim *
          effUncached;
        totalAttnFlops = globalFlops + linearFlops;
      } else {
        totalAttnFlops =
          4 * model.numLayers * batch * model.numAttentionHeads * model.headDim * causalPairs;
      }
    } else {
      // Decode (or Speculative Verify of `verifyTok` tokens attending to ctxLen)
      if (model.attentionType === 'mla') {
        totalAttnFlops =
          2 *
          model.numLayers *
          batch *
          verifyTok *
          model.numAttentionHeads *
          (2 * model.kvLoraRank + model.qkRopeHeadDim) *
          ctxLen;
      } else if (model.attentionType === 'hybrid_swa') {
        const swaCtx = Math.min(ctxLen, hybrid.slidingWindow);
        const globalFlops =
          4 * hybrid.globalLayers * batch * verifyTok * model.numAttentionHeads * model.headDim * ctxLen;
        const swaFlops =
          4 * hybrid.swaLayers * batch * verifyTok * model.numAttentionHeads * model.headDim * swaCtx;
        totalAttnFlops = globalFlops + swaFlops;
      } else if (model.attentionType === 'hybrid_linear') {
        const globalFlops =
          4 * hybrid.globalLayers * batch * verifyTok * model.numAttentionHeads * model.headDim * ctxLen;
        // Recurrent state update S_t = alpha * S_{t-1} + k_t v_t^T, y_t = q_t^T S_t: 4 * n_q * d_h * d_state per token (O(1) in ctxLen!)
        const linearFlops =
          4 *
          hybrid.linearLayers *
          batch *
          verifyTok *
          model.numAttentionHeads *
          model.headDim *
          hybrid.linearStateDim;
        totalAttnFlops = globalFlops + linearFlops;
      } else {
        totalAttnFlops =
          4 * model.numLayers * batch * verifyTok * model.numAttentionHeads * model.headDim * ctxLen;
      }
    }

    const linearFlopsPerGpu = totalLinearFlops / totalGpus;
    const attentionFlopsPerGpu = totalAttnFlops / totalGpus;
    const totalFlopsPerGpu = linearFlopsPerGpu + attentionFlopsPerGpu;

    // Expected active routed experts read from HBM in this step
    const expectedActiveExperts = model.isMoE
      ? computeExpectedActiveExperts(model.numRoutedExperts, model.numActiveExperts, stepTokens)
      : 1;

    const activeRoutedFraction =
      model.isMoE && model.numRoutedExperts > 0
        ? expectedActiveExperts / model.numRoutedExperts
        : 1;
    const nonRoutedReadParams =
      params.totalParams - params.routedExpertParams - model.vocabSize * model.hiddenSize;
    const weightBytesPerGpu =
      (nonRoutedReadParams / (tp * pp) +
        (params.routedExpertParams * activeRoutedFraction) / (expertShard * pp)) *
      weightBytesPerElem;

    // KV Cache HBM traffic per GPU per step
    let kvBytesPerGpu = 0;
    if (phase === 'prefill') {
      const prefillKv = calculateKvPerTokenBytes(model, workload, Sin);
      // Write uncached KV tokens + read cached prefix KV if prefix caching hit > 0
      kvBytesPerGpu = batch * (effUncached + effCached) * prefillKv.perGpuBytes;
    } else {
      // Decode reads KV/state once for all `verifyTok` queries + writes `verifyTok` new KV tokens
      const decodeKvSeq = calculateSequenceKvBytes(model, workload, ctxLen);
      const kvBytesElem = getPrecisionBytes(workload.kvPrecision, false);
      const kvShardFactor = Math.min(tp, Math.max(1, model.numKeyValueHeads));
      let writeNewKvPerTokPerGpu = kvInfo.perGpuBytes;
      if (model.attentionType === 'hybrid_linear') {
        // Linear layers update fixed state (read + write state); global layers append 1 token
        const globalWritePerTok =
          (hybrid.globalLayers * 2 * model.numKeyValueHeads * model.headDim * kvBytesElem) /
          (kvShardFactor * pp);
        const linearStatePerGpu =
          (hybrid.linearLayers *
            model.numAttentionHeads *
            model.headDim *
            hybrid.linearStateDim *
            kvBytesElem) /
          (tp * pp);
        kvBytesPerGpu = batch * (decodeKvSeq.perGpuBytes + verifyTok * globalWritePerTok + linearStatePerGpu);
      } else {
        if (model.attentionType === 'hybrid_swa') {
          writeNewKvPerTokPerGpu =
            (model.numLayers * 2 * model.numKeyValueHeads * model.headDim * kvBytesElem) /
            (kvShardFactor * pp);
        }
        kvBytesPerGpu = batch * (decodeKvSeq.perGpuBytes + verifyTok * writeNewKvPerTokPerGpu);
      }
    }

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

    const perGpuCoreMs = Math.max(computeTimeMs, memoryTimeMs) + commTimeMs;
    const stepTimeMs = perGpuCoreMs * pp;

    const achievedTflopsPerGpu =
      totalFlopsPerGpu / ((Math.max(computeTimeMs, memoryTimeMs) / 1000) * 1e12);
    const achievedBandwidthTBps =
      totalBytesPerGpu / ((Math.max(computeTimeMs, memoryTimeMs) / 1000) * 1e12);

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

  // Prefill (with & without Prefix Caching for exact speedup summary)
  const prefill = computePhase('prefill');
  const prefillBaseline =
    cachedPromptTokens > 0
      ? computePhase('prefill', { ignorePrefixCache: true })
      : prefill;

  const prefixCache: PrefixCacheSummary = {
    hitPct: prefixHitPct,
    cachedPromptTokens,
    uncachedPromptTokens,
    baselineTtftMs: prefillBaseline.stepTimeMs,
    effectiveTtftMs: prefill.stepTimeMs,
    ttftSpeedup:
      prefill.stepTimeMs > 0 ? prefillBaseline.stepTimeMs / prefill.stepTimeMs : 1,
    savedKvPerGpuGB: savedKvPerGpuBytes / GIB,
  };

  // Decode (Baseline 1-token vs Speculative Decoding / MTP verification)
  const decodeBaseline = computePhase('decode', { verifyTokensPerSeq: 1 });
  let decode = decodeBaseline;
  let speculative: SpeculativeSummary = {
    enabled: false,
    draftSteps: specSteps,
    acceptRate: specAlpha,
    expectedTokensPerStep: 1,
    verifyStepMs: decodeBaseline.stepTimeMs,
    baselineTpotMs: decodeBaseline.stepTimeMs,
    effectiveTpotMs: decodeBaseline.stepTimeMs,
    speedupVsBaseline: 1,
  };

  if (specEnabled) {
    const verifyPass = computePhase('decode', { verifyTokensPerSeq: specSteps + 1 });
    // Lightweight MTP / EAGLE draft head overhead (~3.5% per draft step)
    const draftOverheadMul = 1 + 0.035 * specSteps;
    const verifyStepMs = verifyPass.stepTimeMs * draftOverheadMul;
    const effectiveTpotMs = verifyStepMs / Math.max(1, specExpectedTokens);
    const effectiveThroughput =
      effectiveTpotMs > 0 ? ((B * 1000) / effectiveTpotMs) * pp : 0;
    const effectivePerUser = effectiveTpotMs > 0 ? 1000 / effectiveTpotMs : 0;
    const speedup =
      effectiveTpotMs > 0 ? decodeBaseline.stepTimeMs / effectiveTpotMs : 1;

    decode = {
      ...verifyPass,
      computeTimeMs: (verifyPass.computeTimeMs * draftOverheadMul) / specExpectedTokens,
      memoryTimeMs: (verifyPass.memoryTimeMs * draftOverheadMul) / specExpectedTokens,
      commTimeMs: (verifyPass.commTimeMs * draftOverheadMul) / specExpectedTokens,
      stepTimeMs: effectiveTpotMs,
      throughputTokPerSec: effectiveThroughput,
      perUserTokPerSec: effectivePerUser,
    };

    speculative = {
      enabled: true,
      draftSteps: specSteps,
      acceptRate: specAlpha,
      expectedTokensPerStep: specExpectedTokens,
      verifyStepMs,
      baselineTpotMs: decodeBaseline.stepTimeMs,
      effectiveTpotMs,
      speedupVsBaseline: speedup,
    };
  }

  // Numerically find critical batch size B* where Decode AI >= hardwareRidgePoint
  const verifyTokensForSweep = specEnabled ? specSteps + 1 : 1;
  let criticalBatchSize = 1;
  if (decode.arithmeticIntensity >= hardwareRidgePoint) {
    let lo = 1;
    let hi = B;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (
        computePhase('decode', { batchOverride: mid, verifyTokensPerSeq: verifyTokensForSweep })
          .arithmeticIntensity >= hardwareRidgePoint
      ) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    criticalBatchSize = lo;
  } else {
    let lo = B;
    let hi = 65536;
    if (
      computePhase('decode', { batchOverride: hi, verifyTokensPerSeq: verifyTokensForSweep })
        .arithmeticIntensity < hardwareRidgePoint
    ) {
      criticalBatchSize = Infinity;
    } else {
      while (lo < hi) {
        const mid = Math.floor((lo + hi) / 2);
        if (
          computePhase('decode', { batchOverride: mid, verifyTokensPerSeq: verifyTokensForSweep })
            .arithmeticIntensity >= hardwareRidgePoint
        ) {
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
  if (
    (model.attentionType === 'gqa' || model.attentionType === 'hybrid_swa') &&
    tp > model.numKeyValueHeads
  ) {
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
  if (specEnabled && speculative.speedupVsBaseline < 1.02) {
    warnings.push({
      zh: `当前已接近或进入算力瓶颈区（或接受率 α 偏低），Speculative / MTP 验证 ${specSteps + 1} 个 Token 的额外算力抵消了访存摊薄收益（净加速 ${speculative.speedupVsBaseline.toFixed(2)}×）。`,
      en: `Near compute-bound regime (or low α): extra FLOPs for verifying ${specSteps + 1} tokens offset memory amortization (net ${speculative.speedupVsBaseline.toFixed(2)}×).`,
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
    speculative,
    prefixCache,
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
