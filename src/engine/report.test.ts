import { describe, expect, it } from 'vitest';
import { calculateInference } from './calculator';
import { DEFAULT_WORKLOAD, HARDWARE_PRESETS, MODEL_PRESETS } from './presets';
import { generateInferenceReport } from './report';

const getHw = (id: string) => HARDWARE_PRESETS.find((h) => h.id === id)!;
const getModel = (id: string) => MODEL_PRESETS.find((m) => m.id === id)!;

describe('Inference Report Generator', () => {
  it('generates structured Chinese and English reports with speed metrics and batch table', () => {
    const hw = getHw('h100-sxm');
    const model = getModel('llama-3.1-70b');
    const res = calculateInference(hw, model, DEFAULT_WORKLOAD);

    const zh = generateInferenceReport(hw, model, DEFAULT_WORKLOAD, res, 'zh');
    expect(zh.title).toContain('Llama-3.1-70B');
    expect(zh.title).toContain('H100');
    expect(zh.markdown).toContain('Decode 总输出吞吐');
    expect(zh.markdown).toContain('首字延迟 (TTFT)');
    expect(zh.markdown).toContain('不同并发档位推理速度参考');
    expect(zh.batchRows.some((r) => r.isCurrent && r.batchSize === DEFAULT_WORKLOAD.batchSize)).toBe(true);
    expect(zh.recommendations.length).toBeGreaterThan(0);

    const en = generateInferenceReport(hw, model, DEFAULT_WORKLOAD, res, 'en');
    expect(en.markdown).toContain('Total Decode Throughput');
    expect(en.markdown).toContain('Speed Across Batch Sizes');
    expect(en.filename).toContain('llama-3');
  });
});
