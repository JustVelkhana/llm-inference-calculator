import { describe, expect, it } from 'vitest';
import {
  calculateInference,
  calculateKvPerTokenBytes,
  calculateParameters,
  computeExpectedActiveExperts,
} from './calculator';
import { DEFAULT_WORKLOAD, HARDWARE_PRESETS, MODEL_PRESETS } from './presets';

const getHw = (id: string) => HARDWARE_PRESETS.find((h) => h.id === id)!;
const getModel = (id: string) => MODEL_PRESETS.find((m) => m.id === id)!;

describe('AI Infra Calculator Engine', () => {
  it('computes accurate parameter counts for Llama-3.1-70B (~70.6B)', () => {
    const params = calculateParameters(getModel('llama-3.1-70b'));
    const billions = params.totalParams / 1e9;
    expect(billions).toBeGreaterThan(70.0);
    expect(billions).toBeLessThan(71.0);
    expect(params.activeParamsPerToken).toBe(params.totalParams);
  });

  it('computes accurate total (~671B) and active (~37.5B) params for DeepSeek-V3 MLA+MoE', () => {
    const params = calculateParameters(getModel('deepseek-v3'));
    expect(params.totalParams / 1e9).toBeGreaterThan(668);
    expect(params.totalParams / 1e9).toBeLessThan(674);
    expect(params.activeParamsPerToken / 1e9).toBeGreaterThan(36.5);
    expect(params.activeParamsPerToken / 1e9).toBeLessThan(38.5);
  });

  it('computes accurate total (~235B) and active (~22.2B) params for Qwen3-235B-A22B', () => {
    const params = calculateParameters(getModel('qwen3-235b-a22b'));
    expect(params.totalParams / 1e9).toBeGreaterThan(233);
    expect(params.totalParams / 1e9).toBeLessThan(237);
    expect(params.activeParamsPerToken / 1e9).toBeGreaterThan(21.5);
    expect(params.activeParamsPerToken / 1e9).toBeLessThan(23.0);
  });

  it('computes exact GQA vs MLA KV cache per token in BF16', () => {
    // Llama-3.1-70B: 2 * 80 * 8 * 128 * 2 = 327,680 bytes (320 KiB)
    const llamaKv = calculateKvPerTokenBytes(getModel('llama-3.1-70b'), {
      ...DEFAULT_WORKLOAD,
      kvPrecision: 'bf16',
      tpSize: 4,
      ppSize: 1,
    });
    expect(llamaKv.totalBytes).toBe(327680);
    expect(llamaKv.perGpuBytes).toBe(327680 / 4);

    // DeepSeek-V3 MLA: 61 * (512 + 64) * 2 = 70,272 bytes (~68.6 KiB)
    const dsKv = calculateKvPerTokenBytes(getModel('deepseek-v3'), {
      ...DEFAULT_WORKLOAD,
      kvPrecision: 'bf16',
      tpSize: 8,
      ppSize: 1,
      mlaDpAttention: false,
    });
    expect(dsKv.totalBytes).toBe(70272);
    // Without DP-Attention, MLA KV is replicated across TP ranks
    expect(dsKv.perGpuBytes).toBe(70272);
  });

  it('calculates hardware ridge points accurately (H100 ~295, H20 ~37 in BF16)', () => {
    const h100Res = calculateInference(getHw('h100-sxm'), getModel('llama-3.1-70b'), {
      ...DEFAULT_WORKLOAD,
      batchSize: 1,
      usePracticalEfficiency: false,
    });
    expect(h100Res.hardwareRidgePoint).toBeCloseTo(989 / 3.35, 1);
    expect(h100Res.decode.bottleneck).toBe('memory_weights');
    expect(h100Res.prefill.bottleneck).toBe('compute');

    const h20Res = calculateInference(getHw('h20-96g'), getModel('qwen2.5-32b'), {
      ...DEFAULT_WORKLOAD,
      batchSize: 64,
      prefillLen: 1024,
      decodeLen: 512,
      tpSize: 1,
      usePracticalEfficiency: false,
    });
    expect(h20Res.hardwareRidgePoint).toBeCloseTo(148 / 4.0, 1);
    expect(h20Res.decode.bottleneck).toBe('compute');
    expect(h20Res.criticalBatchSize).toBeLessThan(64);
    expect(h20Res.vram.isOOM).toBe(false);
  });

  it('detects KV-cache memory bottleneck at very long context', () => {
    const res = calculateInference(getHw('h200-sxm'), getModel('llama-3.1-70b'), {
      ...DEFAULT_WORKLOAD,
      batchSize: 8,
      prefillLen: 60000,
      decodeLen: 5536,
      weightPrecision: 'fp8',
      kvPrecision: 'bf16',
      computePrecision: 'fp8',
      tpSize: 2,
      ppSize: 1,
    });
    expect(res.decode.bottleneck).toBe('memory_kv');
    expect(res.decode.kvTrafficSharePct).toBeGreaterThan(res.decode.weightTrafficSharePct);
  });

  it('models MoE expected active experts growth with batch size', () => {
    expect(computeExpectedActiveExperts(256, 8, 1)).toBe(8);
    const e32 = computeExpectedActiveExperts(256, 8, 32);
    expect(e32).toBeGreaterThan(150);
    expect(e32).toBeLessThan(180);
    const e256 = computeExpectedActiveExperts(256, 8, 256);
    expect(e256).toBeGreaterThan(255);
  });

  it('detects OOM when single-GPU VRAM exceeds hardware limit', () => {
    const res = calculateInference(getHw('rtx-4090'), getModel('llama-3.1-70b'), {
      ...DEFAULT_WORKLOAD,
      tpSize: 1,
      ppSize: 1,
      weightPrecision: 'bf16',
    });
    expect(res.vram.isOOM).toBe(true);
    expect(res.vram.freePerGpuGB).toBeLessThan(0);
  });

  it('validates extended model presets (Llama-4 Scout, Qwen3-30B-A3B, GLM-4-9B) and consumer GPU fit', () => {
    const scout = calculateParameters(getModel('llama-4-scout'));
    expect(scout.totalParams / 1e9).toBeGreaterThan(105);
    expect(scout.totalParams / 1e9).toBeLessThan(112);
    expect(scout.activeParamsPerToken / 1e9).toBeGreaterThan(16);
    expect(scout.activeParamsPerToken / 1e9).toBeLessThan(18.5);

    const qwen30b = calculateParameters(getModel('qwen3-30b-a3b'));
    expect(qwen30b.totalParams / 1e9).toBeGreaterThan(29.5);
    expect(qwen30b.totalParams / 1e9).toBeLessThan(31.5);
    expect(qwen30b.activeParamsPerToken / 1e9).toBeGreaterThan(2.8);
    expect(qwen30b.activeParamsPerToken / 1e9).toBeLessThan(3.8);

    const glm9b = calculateParameters(getModel('glm-4-9b'));
    expect(glm9b.totalParams / 1e9).toBeGreaterThan(9.0);
    expect(glm9b.totalParams / 1e9).toBeLessThan(9.8);

    // Single RTX 4060 Ti 16GB running Qwen2.5-7B INT4 fits easily
    const local7b = calculateInference(getHw('rtx-4060-ti-16g'), getModel('qwen2.5-7b'), {
      ...DEFAULT_WORKLOAD,
      batchSize: 1,
      prefillLen: 2048,
      decodeLen: 1024,
      weightPrecision: 'int4',
      kvPrecision: 'bf16',
      computePrecision: 'bf16',
      tpSize: 1,
      ppSize: 1,
      runtimeOverheadGB: 1.0,
    });
    expect(local7b.vram.isOOM).toBe(false);
    expect(local7b.decode.bottleneck).toBe('memory_weights');
  });
});
