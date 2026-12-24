import { describe, expect, it } from 'vitest';
import { calculateInference } from './calculator';
import { DEFAULT_WORKLOAD, HARDWARE_PRESETS, MODEL_PRESETS } from './presets';
import { generateInferenceReport } from './report';

const getHw = (id: string) => HARDWARE_PRESETS.find((h) => h.id === id)!;
const getModel = (id: string) => MODEL_PRESETS.find((m) => m.id === id)!;

describe('Friendly Inference Report Generator', () => {
  it('generates approachable Chinese and English reports with PNG filename and speed grade', () => {
    const hw = getHw('rtx-4090');
    const model = getModel('qwen2.5-32b');
    const wl = {
      ...DEFAULT_WORKLOAD,
      batchSize: 1,
      prefillLen: 2048,
      decodeLen: 512,
      weightPrecision: 'int4' as const,
      kvPrecision: 'fp8' as const,
      computePrecision: 'bf16' as const,
      tpSize: 1,
      ppSize: 1,
      runtimeOverheadGB: 1.2,
    };
    const res = calculateInference(hw, model, wl);

    const zh = generateInferenceReport(hw, model, wl, res, 'zh');
    expect(zh.title).toContain('Qwen2.5-32B');
    expect(zh.title).toContain('4090');
    expect(zh.speedGrade).not.toBe('oom');
    expect(zh.imageFilename.endsWith('.png')).toBe(true);
    expect(zh.tips.length).toBeGreaterThan(0);
    expect(zh.batchRows.some((r) => r.isCurrent && r.batchSize === 1)).toBe(true);

    const en = generateInferenceReport(hw, model, wl, res, 'en');
    expect(en.verdictSummary).toContain('tok/s');
    expect(en.imageFilename.endsWith('.png')).toBe(true);
  });

  it('flags OOM clearly in plain language when VRAM is insufficient', () => {
    const hw = getHw('rtx-3060-12g');
    const model = getModel('llama-3.1-70b');
    const wl = { ...DEFAULT_WORKLOAD, tpSize: 1, ppSize: 1, batchSize: 1 };
    const res = calculateInference(hw, model, wl);

    const zh = generateInferenceReport(hw, model, wl, res, 'zh');
    expect(zh.speedGrade).toBe('oom');
    expect(zh.verdictBadge).toContain('爆显存');
  });

  it('assigns warp speed tier for ultra-fast small MoE on 3090', () => {
    const hw = getHw('rtx-3090');
    const model = getModel('qwen3-30b-a3b');
    const wl = {
      ...DEFAULT_WORKLOAD,
      batchSize: 1,
      prefillLen: 2048,
      decodeLen: 512,
      weightPrecision: 'int4' as const,
      kvPrecision: 'bf16' as const,
      computePrecision: 'bf16' as const,
      tpSize: 1,
      ppSize: 1,
    };
    const res = calculateInference(hw, model, wl);
    const zh = generateInferenceReport(hw, model, wl, res, 'zh');
    expect(zh.speedGrade).toBe('warp');
    expect(zh.verdictBadge).toContain('光速喷字');
  });
});
