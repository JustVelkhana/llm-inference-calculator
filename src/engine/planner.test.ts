import { describe, expect, it } from 'vitest';
import { runSlaPdPlanner } from './planner';
import { DEFAULT_WORKLOAD, HARDWARE_PRESETS, MODEL_PRESETS } from './presets';

const getHw = (id: string) => HARDWARE_PRESETS.find((h) => h.id === id)!;
const getModel = (id: string) => MODEL_PRESETS.find((m) => m.id === id)!;

describe('SLA Inverse Optimizer & PD Disaggregation Planner', () => {
  it('finds feasible PD disaggregated and colocated plans for Llama-3.1-70B on H100', () => {
    const plan = runSlaPdPlanner(
      getHw('h100-sxm'),
      getModel('llama-3.1-70b'),
      {
        ...DEFAULT_WORKLOAD,
        prefillLen: 4096,
        decodeLen: 512,
        weightPrecision: 'bf16',
        kvPrecision: 'bf16',
        computePrecision: 'bf16',
      },
      {
        targetQps: 10,
        maxTtftMs: 1000,
        maxTpotMs: 50,
        gpusPerNode: 8,
        kvTransferGBps: 50,
      }
    );

    expect(plan.bestPd).not.toBeNull();
    expect(plan.bestColocated).not.toBeNull();
    expect(plan.bestPd!.prefill.ttftMs).toBeLessThanOrEqual(1000);
    expect(plan.bestPd!.decode.tpotMs).toBeLessThanOrEqual(50);
    expect(plan.bestPd!.prefill.totalGpus).toBeGreaterThan(0);
    expect(plan.bestPd!.decode.totalGpus).toBeGreaterThan(0);
    expect(plan.bestPd!.prefill.nodesCeil).toBeGreaterThanOrEqual(1);
    expect(plan.bestPd!.decode.nodesCeil).toBeGreaterThanOrEqual(1);
  });

  it('demonstrates PD disaggregation advantage under long prefill + tight TPOT SLA', () => {
    const plan = runSlaPdPlanner(
      getHw('h100-sxm'),
      getModel('llama-3.1-70b'),
      {
        ...DEFAULT_WORKLOAD,
        prefillLen: 16384,
        decodeLen: 512,
        weightPrecision: 'fp8',
        kvPrecision: 'fp8',
        computePrecision: 'fp8',
      },
      {
        targetQps: 8,
        maxTtftMs: 1500,
        maxTpotMs: 25,
        gpusPerNode: 8,
        kvTransferGBps: 50,
      }
    );

    expect(plan.bestPd).not.toBeNull();
    if (plan.bestColocated) {
      expect(plan.bestPd!.totalGpus).toBeLessThanOrEqual(plan.bestColocated.totalGpus);
    } else {
      // Even better: PD succeeds where Colocated fails tight TPOT due to prefill interference!
      expect(plan.recommended).toBe('pd');
    }
  });

  it('diagnoses infeasible SLA when TTFT target is impossibly tight', () => {
    const plan = runSlaPdPlanner(
      getHw('rtx-4060-ti-16g'),
      getModel('qwen2.5-7b'),
      {
        ...DEFAULT_WORKLOAD,
        prefillLen: 8192,
        decodeLen: 512,
        weightPrecision: 'int4',
        kvPrecision: 'bf16',
        computePrecision: 'bf16',
      },
      {
        targetQps: 5,
        maxTtftMs: 10, // impossible on 4060 Ti for 8K prompt
        maxTpotMs: 40,
        gpusPerNode: 1,
        kvTransferGBps: 50,
      }
    );

    expect(plan.bestPd).toBeNull();
    expect(plan.infeasibleReasons.length).toBeGreaterThan(0);
  });
});
