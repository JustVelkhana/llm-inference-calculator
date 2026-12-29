import { describe, expect, it } from 'vitest';
import {
  calculateInference,
  calculateKvPerTokenBytes,
  computeSpeculativeExpectedTokens,
} from './calculator';
import { COMPARE_PRESETS, evaluateComparison } from './compare';
import { HF_SAMPLE_CONFIGS, parseHuggingFaceConfig } from './hfParser';
import { DEFAULT_WORKLOAD, HARDWARE_PRESETS, MODEL_PRESETS } from './presets';

const getHw = (id: string) => HARDWARE_PRESETS.find((h) => h.id === id)!;
const getModel = (id: string) => MODEL_PRESETS.find((m) => m.id === id)!;

describe('Frontier Inference Optimization Modeling', () => {
  it('computes exact Speculative Decoding / MTP expected tokens and speedup in memory-bound regime', () => {
    // K=3, alpha=0.8 => (1 - 0.8^4) / (1 - 0.8) = (1 - 0.4096) / 0.2 = 2.952
    expect(computeSpeculativeExpectedTokens(3, 0.8)).toBeCloseTo(2.952, 3);
    expect(computeSpeculativeExpectedTokens(3, 0)).toBeCloseTo(1.0, 3);

    const base = calculateInference(getHw('h100-sxm'), getModel('llama-3.1-70b'), {
      ...DEFAULT_WORKLOAD,
      batchSize: 4,
      tpSize: 4,
      speculativeEnabled: false,
    });
    const mtp = calculateInference(getHw('h100-sxm'), getModel('llama-3.1-70b'), {
      ...DEFAULT_WORKLOAD,
      batchSize: 4,
      tpSize: 4,
      speculativeEnabled: true,
      speculativeSteps: 3,
      speculativeAcceptRate: 0.75,
    });

    // In small-batch memory-bound regime, verifying 4 tokens reads weights once => AI ~4x higher, strong TPOT speedup
    expect(mtp.speculative.enabled).toBe(true);
    expect(mtp.decode.arithmeticIntensity).toBeGreaterThan(base.decode.arithmeticIntensity * 3.0);
    expect(mtp.decode.stepTimeMs).toBeLessThan(base.decode.stepTimeMs * 0.5);
    expect(mtp.speculative.speedupVsBaseline).toBeGreaterThan(2.0);
  });

  it('models Prefix Caching TTFT speedup and batch CoW KV VRAM savings accurately', () => {
    const base = calculateInference(getHw('h100-sxm'), getModel('llama-3.1-70b'), {
      ...DEFAULT_WORKLOAD,
      batchSize: 16,
      prefillLen: 8192,
      decodeLen: 512,
      tpSize: 4,
      prefixCacheHitPct: 0,
    });
    const cached = calculateInference(getHw('h100-sxm'), getModel('llama-3.1-70b'), {
      ...DEFAULT_WORKLOAD,
      batchSize: 16,
      prefillLen: 8192,
      decodeLen: 512,
      tpSize: 4,
      prefixCacheHitPct: 75,
    });

    expect(cached.prefixCache.ttftSpeedup).toBeGreaterThan(2.5);
    expect(cached.prefill.stepTimeMs).toBeLessThan(base.prefill.stepTimeMs * 0.45);
    expect(cached.prefixCache.savedKvPerGpuGB).toBeGreaterThan(0);
    expect(cached.vram.kvCachePerGpuGB).toBeLessThan(base.vram.kvCachePerGpuGB);

    // At B=1, single request still holds 1 copy of prefix KV => VRAM saved = 0, but TTFT still improves!
    const singleCached = calculateInference(getHw('h100-sxm'), getModel('llama-3.1-70b'), {
      ...DEFAULT_WORKLOAD,
      batchSize: 1,
      prefillLen: 8192,
      decodeLen: 512,
      tpSize: 4,
      prefixCacheHitPct: 75,
    });
    expect(singleCached.prefixCache.savedKvPerGpuGB).toBe(0);
    expect(singleCached.prefixCache.ttftSpeedup).toBeGreaterThan(2.5);
  });

  it('dramatically reduces long-context KV cache for Hybrid SWA and Hybrid Linear Attention', () => {
    const longWl = {
      ...DEFAULT_WORKLOAD,
      batchSize: 4,
      prefillLen: 60000,
      decodeLen: 5536,
      tpSize: 1,
    };
    const fullGemma = calculateKvPerTokenBytes(getModel('gemma-3-27b'), longWl, 65536);
    const swaGemma = calculateKvPerTokenBytes(getModel('gemma-3-27b-swa'), longWl, 65536);
    // 5:1 SWA with W=1024 at 64K reduces KV per token by > 4.5x
    expect(swaGemma.totalBytes).toBeLessThan(fullGemma.totalBytes * 0.25);

    const gqa8b = calculateInference(getHw('h100-sxm'), getModel('llama-3.1-8b'), longWl);
    const gla7b = calculateInference(getHw('h100-sxm'), getModel('gla-hybrid-7b'), longWl);
    // 3:1 Linear+Full hybrid has ~75% O(1) recurrent layers => far less KV VRAM at 64K
    expect(gla7b.vram.kvCachePerGpuGB).toBeLessThan(gqa8b.vram.kvCachePerGpuGB * 0.45);
  });
});

describe('Hugging Face config.json Parser', () => {
  it('parses all built-in sample configs (Qwen2.5-72B, DeepSeek-R1 MLA+MoE, Gemma-3 multimodal SWA)', () => {
    const qwen = parseHuggingFaceConfig(HF_SAMPLE_CONFIGS[0].json, 'Qwen/Qwen2.5-72B-Instruct');
    expect(qwen.model.numLayers).toBe(80);
    expect(qwen.model.attentionType).toBe('gqa');
    expect(qwen.model.isMoE).toBe(false);

    const ds = parseHuggingFaceConfig(HF_SAMPLE_CONFIGS[1].json, 'deepseek-ai/DeepSeek-R1');
    expect(ds.model.attentionType).toBe('mla');
    expect(ds.model.kvLoraRank).toBe(512);
    expect(ds.model.isMoE).toBe(true);
    expect(ds.model.numRoutedExperts).toBe(256);

    const gemma = parseHuggingFaceConfig(HF_SAMPLE_CONFIGS[2].json, 'google/gemma-3-27b-it');
    expect(gemma.model.numLayers).toBe(62);
    expect(gemma.model.attentionType).toBe('hybrid_swa');
    expect(gemma.model.slidingWindowSize).toBe(1024);
    expect(gemma.model.globalAttnLayerRatio).toBeCloseTo(1 / 6, 3);
  });

  it('rejects malformed or incomplete config.json cleanly', () => {
    expect(() => parseHuggingFaceConfig('{}')).toThrow(/Missing required fields/);
    expect(() => parseHuggingFaceConfig('[]')).toThrow(/expected a JSON object/);
  });
});

describe('A/B Multi-Scheme Comparison & $/1M Token Cost Engine', () => {
  it('evaluates all comparison presets and identifies best cost/throughput winners', () => {
    for (const preset of COMPARE_PRESETS) {
      const schemes = preset.buildSchemes();
      const summary = evaluateComparison(schemes);
      expect(summary.entries.length).toBeGreaterThanOrEqual(2);
      expect(summary.bestCostId).not.toBeNull();
      expect(summary.bestThroughputId).not.toBeNull();
      for (const e of summary.entries) {
        if (!e.calc.vram.isOOM) {
          expect(e.costPer1MOutputUsd).toBeGreaterThan(0);
          expect(Number.isFinite(e.costPer1MOutputUsd)).toBe(true);
        }
      }
    }
  });
});
