import { calculateInference } from './calculator';
import { DEFAULT_WORKLOAD, HARDWARE_PRESETS, MODEL_PRESETS } from './presets';
import { CalculationResult, HardwareSpec, ModelSpec, WorkloadConfig } from './types';

export interface CompareScheme {
  id: string;
  label: string;
  hw: HardwareSpec;
  model: ModelSpec;
  workload: WorkloadConfig;
  hourlyCostPerGpuUsd: number;
}

export interface CompareEntryResult {
  scheme: CompareScheme;
  calc: CalculationResult;
  hourlyClusterCostUsd: number;
  /** USD per 1M generated output tokens */
  costPer1MOutputUsd: number;
  /** USD per 1M total (prefill + decode) tokens at sustainable steady-state */
  costPer1MTotalUsd: number;
  /** Steady-state QPS (accounting for both prefill and decode time) */
  steadyQps: number;
  /** Relative metrics vs Scheme A (index 0) */
  throughputRatioVsA: number;
  tpotSpeedupVsA: number;
  costDeltaPctVsA: number | null;
}

export interface CompareSummary {
  entries: CompareEntryResult[];
  bestCostId: string | null;
  bestThroughputId: string | null;
  bestTpotId: string | null;
  bestTtftId: string | null;
}

export interface ComparePreset {
  id: string;
  labelZh: string;
  labelEn: string;
  descZh: string;
  descEn: string;
  buildSchemes: () => CompareScheme[];
}

export function getDefaultGpuHourlyCost(hw: HardwareSpec): number {
  if (typeof hw.defaultHourlyCostUsd === 'number' && hw.defaultHourlyCostUsd > 0) {
    return hw.defaultHourlyCostUsd;
  }
  return 2.0;
}

export function evaluateComparison(schemes: CompareScheme[]): CompareSummary {
  const rawEntries: CompareEntryResult[] = schemes.map((scheme) => {
    const calc = calculateInference(scheme.hw, scheme.model, scheme.workload);
    const hourlyClusterCostUsd = calc.vram.totalGpus * Math.max(0, scheme.hourlyCostPerGpuUsd);
    const decodeTps = calc.decode.throughputTokPerSec;

    // Output token cost: ($ / hr) / (tok/s * 3600 s/hr) * 1,000,000
    const costPer1MOutputUsd =
      !calc.vram.isOOM && decodeTps > 0
        ? (hourlyClusterCostUsd / (decodeTps * 3600)) * 1_000_000
        : Infinity;

    // Steady-state combined QPS (amortizing prefill + decode across batch B)
    const prefillSecPerReq = calc.prefill.stepTimeMs / 1000 / Math.max(1, scheme.workload.batchSize);
    const decodeSecPerReq =
      (Math.max(1, scheme.workload.decodeLen) * (calc.decode.stepTimeMs / 1000)) /
      Math.max(1, scheme.workload.batchSize);
    const steadyQps =
      !calc.vram.isOOM && prefillSecPerReq + decodeSecPerReq > 0
        ? 1 / (prefillSecPerReq + decodeSecPerReq)
        : 0;
    const totalTokensPerReq = scheme.workload.prefillLen + Math.max(1, scheme.workload.decodeLen);
    const steadyTotalTps = steadyQps * totalTokensPerReq;
    const costPer1MTotalUsd =
      !calc.vram.isOOM && steadyTotalTps > 0
        ? (hourlyClusterCostUsd / (steadyTotalTps * 3600)) * 1_000_000
        : Infinity;

    return {
      scheme,
      calc,
      hourlyClusterCostUsd,
      costPer1MOutputUsd,
      costPer1MTotalUsd,
      steadyQps,
      throughputRatioVsA: 1,
      tpotSpeedupVsA: 1,
      costDeltaPctVsA: null,
    };
  });

  const base = rawEntries[0];
  const entries = rawEntries.map((entry, idx) => {
    if (!base || idx === 0) return entry;
    const throughputRatioVsA =
      base.calc.decode.throughputTokPerSec > 0
        ? entry.calc.decode.throughputTokPerSec / base.calc.decode.throughputTokPerSec
        : 1;
    const tpotSpeedupVsA =
      entry.calc.decode.stepTimeMs > 0
        ? base.calc.decode.stepTimeMs / entry.calc.decode.stepTimeMs
        : 1;
    const costDeltaPctVsA =
      Number.isFinite(base.costPer1MOutputUsd) &&
      base.costPer1MOutputUsd > 0 &&
      Number.isFinite(entry.costPer1MOutputUsd)
        ? ((entry.costPer1MOutputUsd - base.costPer1MOutputUsd) / base.costPer1MOutputUsd) * 100
        : null;
    return {
      ...entry,
      throughputRatioVsA,
      tpotSpeedupVsA,
      costDeltaPctVsA,
    };
  });

  const valid = entries.filter((e) => !e.calc.vram.isOOM);

  const bestCostId =
    valid.length > 0
      ? valid.reduce((best, cur) =>
          cur.costPer1MOutputUsd < best.costPer1MOutputUsd ? cur : best
        ).scheme.id
      : null;

  const bestThroughputId =
    valid.length > 0
      ? valid.reduce((best, cur) =>
          cur.calc.decode.throughputTokPerSec > best.calc.decode.throughputTokPerSec ? cur : best
        ).scheme.id
      : null;

  const bestTpotId =
    valid.length > 0
      ? valid.reduce((best, cur) =>
          cur.calc.decode.stepTimeMs < best.calc.decode.stepTimeMs ? cur : best
        ).scheme.id
      : null;

  const bestTtftId =
    valid.length > 0
      ? valid.reduce((best, cur) =>
          cur.calc.prefill.stepTimeMs < best.calc.prefill.stepTimeMs ? cur : best
        ).scheme.id
      : null;

  return {
    entries,
    bestCostId,
    bestThroughputId,
    bestTpotId,
    bestTtftId,
  };
}

const findHw = (id: string) =>
  ({ ...(HARDWARE_PRESETS.find((h) => h.id === id) ?? HARDWARE_PRESETS[0]) });
const findModel = (id: string) =>
  ({ ...(MODEL_PRESETS.find((m) => m.id === id) ?? MODEL_PRESETS[0]) });

export const COMPARE_PRESETS: ComparePreset[] = [
  {
    id: 'h20-vs-h100',
    labelZh: '8×H20 vs 4×H100 (Llama-70B 选型)',
    labelEn: '8×H20 vs 4×H100 (Llama-70B)',
    descZh: '经典集群采购选型对决：高带宽低算力 H20 vs 旗舰 H100',
    descEn: 'Cluster procurement showdown: high-BW H20 vs flagship H100',
    buildSchemes: () => {
      const h100 = findHw('h100-sxm');
      const h20 = findHw('h20-96g');
      const h200 = findHw('h200-sxm');
      const llama70b = findModel('llama-3.1-70b');
      return [
        {
          id: 'scheme-a',
          label: 'A: 4×H100 BF16',
          hw: h100,
          model: llama70b,
          workload: { ...DEFAULT_WORKLOAD, tpSize: 4, batchSize: 32, prefillLen: 4096, decodeLen: 1024 },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h100),
        },
        {
          id: 'scheme-b',
          label: 'B: 8×H20 BF16',
          hw: h20,
          model: llama70b,
          workload: { ...DEFAULT_WORKLOAD, tpSize: 8, batchSize: 32, prefillLen: 4096, decodeLen: 1024 },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h20),
        },
        {
          id: 'scheme-c',
          label: 'C: 2×H200 FP8',
          hw: h200,
          model: llama70b,
          workload: {
            ...DEFAULT_WORKLOAD,
            tpSize: 2,
            batchSize: 32,
            prefillLen: 4096,
            decodeLen: 1024,
            weightPrecision: 'fp8',
            kvPrecision: 'fp8',
            computePrecision: 'fp8',
          },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h200),
        },
      ];
    },
  },
  {
    id: 'quant-roi',
    labelZh: 'BF16 vs FP8 vs W4A16 (量化 ROI)',
    labelEn: 'BF16 vs FP8 vs W4A16 (Quant ROI)',
    descZh: '对比同一模型在不同量化方案下的显存、TPOT 与百万 Token 成本',
    descEn: 'Compare VRAM, TPOT, and $/1M tokens across BF16, FP8, and W4A16',
    buildSchemes: () => {
      const h100 = findHw('h100-sxm');
      const llama70b = findModel('llama-3.1-70b');
      return [
        {
          id: 'scheme-a',
          label: 'A: BF16 (TP=4)',
          hw: h100,
          model: llama70b,
          workload: {
            ...DEFAULT_WORKLOAD,
            tpSize: 4,
            batchSize: 16,
            weightPrecision: 'bf16',
            kvPrecision: 'bf16',
            computePrecision: 'bf16',
          },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h100),
        },
        {
          id: 'scheme-b',
          label: 'B: FP8 (TP=2)',
          hw: h100,
          model: llama70b,
          workload: {
            ...DEFAULT_WORKLOAD,
            tpSize: 2,
            batchSize: 16,
            weightPrecision: 'fp8',
            kvPrecision: 'fp8',
            computePrecision: 'fp8',
          },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h100),
        },
        {
          id: 'scheme-c',
          label: 'C: W4A16 (TP=1)',
          hw: h100,
          model: llama70b,
          workload: {
            ...DEFAULT_WORKLOAD,
            tpSize: 1,
            batchSize: 16,
            weightPrecision: 'int4',
            kvPrecision: 'fp8',
            computePrecision: 'bf16',
          },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h100),
        },
      ];
    },
  },
  {
    id: 'mtp-prefix',
    labelZh: '原生 vs MTP 投机解码 + Prefix Cache',
    labelEn: 'Baseline vs MTP + Prefix Cache',
    descZh: '量化 DeepSeek MTP (K=3, α=0.75) 与 70% 前缀缓存对 TTFT/TPOT/成本的综合收益',
    descEn: 'Quantify MTP speculative decoding + 70% prefix cache hit rate impact',
    buildSchemes: () => {
      const h100 = findHw('h100-sxm');
      const llama70b = findModel('llama-3.1-70b');
      return [
        {
          id: 'scheme-a',
          label: 'A: Baseline',
          hw: h100,
          model: llama70b,
          workload: {
            ...DEFAULT_WORKLOAD,
            tpSize: 4,
            batchSize: 8,
            prefillLen: 8192,
            decodeLen: 1024,
            prefixCacheHitPct: 0,
            speculativeEnabled: false,
          },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h100),
        },
        {
          id: 'scheme-b',
          label: 'B: +MTP (K=3, α=0.75)',
          hw: h100,
          model: llama70b,
          workload: {
            ...DEFAULT_WORKLOAD,
            tpSize: 4,
            batchSize: 8,
            prefillLen: 8192,
            decodeLen: 1024,
            prefixCacheHitPct: 0,
            speculativeEnabled: true,
            speculativeSteps: 3,
            speculativeAcceptRate: 0.75,
          },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h100),
        },
        {
          id: 'scheme-c',
          label: 'C: +MTP +Prefix 70%',
          hw: h100,
          model: llama70b,
          workload: {
            ...DEFAULT_WORKLOAD,
            tpSize: 4,
            batchSize: 8,
            prefillLen: 8192,
            decodeLen: 1024,
            prefixCacheHitPct: 70,
            speculativeEnabled: true,
            speculativeSteps: 3,
            speculativeAcceptRate: 0.75,
          },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h100),
        },
      ];
    },
  },
  {
    id: 'attn-64k',
    labelZh: '64K 长文本: GQA vs SWA vs 线性混合',
    labelEn: '64K Context: GQA vs SWA vs Linear Hybrid',
    descZh: '同为单卡 80G H100 跑 64K 长上下文，对比标准 GQA、滑动窗口与线性混合注意力 KV 显存',
    descEn: 'Compare KV VRAM and decode speed at 64K context across GQA, SWA, and Hybrid Linear',
    buildSchemes: () => {
      const h100 = findHw('h100-sxm');
      const gqa8b = findModel('llama-3.1-8b');
      const swa27b = findModel('gemma-3-27b-swa');
      const gla7b = findModel('gla-hybrid-7b');
      return [
        {
          id: 'scheme-a',
          label: 'A: Llama-8B (Full GQA)',
          hw: h100,
          model: gqa8b,
          workload: { ...DEFAULT_WORKLOAD, tpSize: 1, batchSize: 4, prefillLen: 60000, decodeLen: 5536 },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h100),
        },
        {
          id: 'scheme-b',
          label: 'B: GLA-Hybrid-7B (3:1 Linear)',
          hw: h100,
          model: gla7b,
          workload: { ...DEFAULT_WORKLOAD, tpSize: 1, batchSize: 4, prefillLen: 60000, decodeLen: 5536 },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h100),
        },
        {
          id: 'scheme-c',
          label: 'C: Gemma-3-27B (5:1 SWA)',
          hw: h100,
          model: swa27b,
          workload: {
            ...DEFAULT_WORKLOAD,
            tpSize: 1,
            batchSize: 4,
            prefillLen: 60000,
            decodeLen: 5536,
            weightPrecision: 'fp8',
            kvPrecision: 'bf16',
            computePrecision: 'fp8',
          },
          hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(h100),
        },
      ];
    },
  },
];
