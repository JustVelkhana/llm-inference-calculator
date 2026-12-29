export type PrecisionType = 'fp32' | 'bf16' | 'fp8' | 'int8' | 'int4' | 'fp4';
export type AttentionType = 'gqa' | 'mla' | 'hybrid_swa' | 'hybrid_linear';
export type BottleneckType = 'compute' | 'memory_weights' | 'memory_kv' | 'balanced';

export interface HardwareSpec {
  id: string;
  name: string;
  vendor: 'NVIDIA' | 'AMD' | 'Apple' | 'Huawei' | 'Custom';
  category?: string;
  vramGB: number;
  hbmBandwidthTBps: number;
  /** Peak dense Tensor Core compute (TFLOPS / TOPS) */
  tflopsBF16: number;
  tflopsFP8: number;
  topsINT8: number;
  tflopsFP4: number;
  /** Unidirectional interconnect bandwidth (GB/s) for TP/EP All-Reduce */
  interconnectGBps: number;
  /** Reference cloud/market hourly price per GPU in USD (for $/1M token cost modeling) */
  defaultHourlyCostUsd?: number;
  notes?: string;
}

export interface ModelSpec {
  id: string;
  name: string;
  family: string;
  attentionType: AttentionType;
  numLayers: number;
  hiddenSize: number;
  numAttentionHeads: number;
  numKeyValueHeads: number;
  headDim: number;
  intermediateSize: number;
  vocabSize: number;
  tieWordEmbeddings: boolean;
  mlpGated: boolean;
  /** MLA specific parameters (DeepSeek-V2 / V3 / R1) */
  qLoraRank: number;
  kvLoraRank: number;
  qkNopeHeadDim: number;
  qkRopeHeadDim: number;
  vHeadDim: number;
  /** Hybrid SWA / Linear Attention parameters */
  slidingWindowSize?: number;
  /** Fraction of layers using full global softmax attention (0..1), e.g., 1/6 for Gemma-3 5:1, 0.25 for 3:1 Linear+Full */
  globalAttnLayerRatio?: number;
  /** Recurrent state dimension per head for linear/SSM layers (default = headDim) */
  linearStateDim?: number;
  /** MoE specific parameters */
  isMoE: boolean;
  numRoutedExperts: number;
  numActiveExperts: number;
  moeIntermediateSize: number;
  numSharedExperts: number;
  numDenseLayers: number;
}

export interface WorkloadConfig {
  batchSize: number;
  prefillLen: number;
  decodeLen: number;
  weightPrecision: PrecisionType;
  kvPrecision: PrecisionType;
  computePrecision: 'bf16' | 'fp8' | 'int8' | 'fp4';
  tpSize: number;
  ppSize: number;
  epSize: number;
  /** Whether MLA uses DP-Attention (reduces per-GPU KV cache replication across TP) */
  mlaDpAttention: boolean;
  /** Efficiency mode: theoretical (100%) vs practical (user-tuned MFU / MBU) */
  usePracticalEfficiency: boolean;
  computeUtilPct: number; // e.g., 55%
  memoryUtilPct: number;  // e.g., 75%
  runtimeOverheadGB: number;
  /** Decode context evaluation point: 'average' (Sin + Sout/2) or 'peak' (Sin + Sout) */
  decodeContextMode: 'average' | 'peak';
  /** Prefix Caching hit rate on prompt tokens (0..95%) */
  prefixCacheHitPct?: number;
  /** Speculative Decoding / DeepSeek MTP */
  speculativeEnabled?: boolean;
  /** Number of draft tokens K per verification step (1..8) */
  speculativeSteps?: number;
  /** Per-token acceptance rate alpha (0..1) */
  speculativeAcceptRate?: number;
}

export interface ParamBreakdown {
  totalParams: number;
  activeParamsPerToken: number;
  embeddingParams: number;
  attentionParams: number;
  denseFfnParams: number;
  sharedExpertParams: number;
  routedExpertParams: number;
  routerParams: number;
}

export interface VramBreakdown {
  /** Per GPU values in GB (decimal GB = 1e9 or GiB? We use GiB = 1024^3 consistently and label GB/GiB clearly; wait: GPU vendors market HBM in GiB/GB where 80GB = 80 GiB HBM3; using GiB = 1024^3 is standard in CUDA/vLLM!) */
  weightsPerGpuGB: number;
  kvCachePerGpuGB: number;
  activationsPerGpuGB: number;
  runtimeOverheadGB: number;
  totalUsedPerGpuGB: number;
  freePerGpuGB: number;
  vramLimitPerGpuGB: number;
  utilizationPct: number;
  isOOM: boolean;
  /** Cluster totals */
  totalGpus: number;
  weightsTotalGB: number;
  kvCacheTotalGB: number;
  kvPerTokenBytes: number;
  kvPerTokenPerGpuBytes: number;
  kvPerRequestMB: number;
  /** Capacity boundaries */
  maxBatchSizeFit: number;
  maxContextLenFit: number;
}

export interface PhaseMetrics {
  phase: 'prefill' | 'decode';
  /** FLOPs per GPU for one step (Prefill: B*Sin tokens; Decode: B tokens) */
  totalFlopsPerGpu: number;
  linearFlopsPerGpu: number;
  attentionFlopsPerGpu: number;
  /** HBM traffic per GPU in bytes */
  totalBytesPerGpu: number;
  weightBytesPerGpu: number;
  kvBytesPerGpu: number;
  activationBytesPerGpu: number;
  weightTrafficSharePct: number;
  kvTrafficSharePct: number;
  /** Roofline metrics */
  arithmeticIntensity: number; // FLOPs / Byte
  ridgePoint: number;          // Effective TFLOPS / Effective TB/s
  bottleneck: BottleneckType;
  bottleneckRatio: number;     // AI / RidgePoint (<1 memory bound, >1 compute bound)
  achievedTflopsPerGpu: number;
  achievedBandwidthTBps: number;
  /** Timing breakdown (ms) */
  computeTimeMs: number;
  memoryTimeMs: number;
  commTimeMs: number;
  stepTimeMs: number;
  /** Throughput (cluster-wide tokens/s) */
  throughputTokPerSec: number;
  perUserTokPerSec: number;
  /** Expected active experts read per MoE layer in this step */
  expectedActiveExperts: number;
}

export interface SpeculativeSummary {
  enabled: boolean;
  draftSteps: number;
  acceptRate: number;
  expectedTokensPerStep: number;
  verifyStepMs: number;
  baselineTpotMs: number;
  effectiveTpotMs: number;
  speedupVsBaseline: number;
}

export interface PrefixCacheSummary {
  hitPct: number;
  cachedPromptTokens: number;
  uncachedPromptTokens: number;
  baselineTtftMs: number;
  effectiveTtftMs: number;
  ttftSpeedup: number;
  savedKvPerGpuGB: number;
}

export interface CalculationResult {
  params: ParamBreakdown;
  vram: VramBreakdown;
  prefill: PhaseMetrics;
  decode: PhaseMetrics;
  /** Effective per-GPU hardware capabilities */
  effectiveTflopsPerGpu: number;
  effectiveBandwidthTBps: number;
  peakTflopsPerGpu: number;
  peakBandwidthTBps: number;
  hardwareRidgePoint: number;
  /** Critical batch size where Decode transitions from Memory-Bound to Compute-Bound */
  criticalBatchSize: number;
  decodeContextLen: number;
  totalSeqLen: number;
  speculative: SpeculativeSummary;
  prefixCache: PrefixCacheSummary;
  warnings: { zh: string; en: string }[];
}

export interface BatchSweepPoint {
  batchSize: number;
  decodeAI: number;
  achievedTflops: number;
  tpotMs: number;
  throughputTokPerSec: number;
  perUserTokPerSec: number;
  vramUsedGB: number;
  kvCacheGB: number;
  isOOM: boolean;
  bottleneck: BottleneckType;
  weightTrafficSharePct: number;
  kvTrafficSharePct: number;
}

export interface SeqSweepPoint {
  seqLen: number;
  kvCachePerGpuGB: number;
  vramUsedGB: number;
  isOOM: boolean;
  tpotMs: number;
  ttftMs: number;
  weightTrafficSharePct: number;
  kvTrafficSharePct: number;
  decodeAI: number;
  bottleneck: BottleneckType;
}

export interface QuickScenario {
  id: string;
  group: 'cluster' | 'local';
  labelZh: string;
  labelEn: string;
  descZh: string;
  descEn: string;
  hardwareId: string;
  modelId: string;
  workload: Partial<WorkloadConfig>;
}
