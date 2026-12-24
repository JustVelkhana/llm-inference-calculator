import { calculateInference } from './calculator';
import { HardwareSpec, ModelSpec, WorkloadConfig } from './types';

export interface SlaTargets {
  targetQps: number;
  maxTtftMs: number;
  maxTpotMs: number;
  gpusPerNode: number;
  /** Inter-node RDMA / InfiniBand / RoCE bandwidth (GB/s) for KV Cache transfer from P to D */
  kvTransferGBps: number;
}

export interface InstancePlan {
  role: 'prefill' | 'decode' | 'colocated';
  tpSize: number;
  ppSize: number;
  epSize: number;
  gpusPerInstance: number;
  batchSize: number;
  ttftMs: number;
  tpotMs: number;
  kvTransferMs: number;
  vramUsedGB: number;
  vramLimitGB: number;
  qpsPerInstance: number;
  qpsPerGpu: number;
  outputTpsPerInstance: number;
  instancesNeeded: number;
  totalGpus: number;
  nodesExact: number;
  nodesCeil: number;
  /** Applied workload snapshot so user can one-click inspect in main calculator */
  workloadPatch: Partial<WorkloadConfig>;
}

export interface PdDisaggregatedPlan {
  prefill: InstancePlan;
  decode: InstancePlan;
  totalGpus: number;
  totalNodesCeil: number;
  totalNodesPacked: number;
  /** Simplified ratio string like "1P : 3D" based on GPU counts */
  pdGpuRatioLabel: string;
  pdNodeRatioLabel: string;
  clusterQpsPerGpu: number;
  kvPerRequestMB: number;
  kvTransferMs: number;
  endToEndTtftMs: number;
}

export interface PlannerResult {
  targets: SlaTargets;
  totalInputTps: number;
  totalOutputTps: number;
  bestPd: PdDisaggregatedPlan | null;
  bestColocated: InstancePlan | null;
  /** Recommended mode based on minimum total GPUs */
  recommended: 'pd' | 'colocated' | 'none';
  gpuSavingsPct: number;
  /** Top alternative Prefill & Decode & Colocated candidates for inspection */
  topPrefillCandidates: InstancePlan[];
  topDecodeCandidates: InstancePlan[];
  topColocatedCandidates: InstancePlan[];
  infeasibleReasons: { zh: string; en: string }[];
}

function gcd(a: number, b: number): number {
  let x = Math.abs(Math.round(a));
  let y = Math.abs(Math.round(b));
  while (y !== 0) {
    const t = y;
    y = x % y;
    x = t;
  }
  return x || 1;
}

function formatRatio(p: number, d: number): string {
  if (p <= 0 || d <= 0) return '—';
  const g = gcd(p, d);
  const rp = Math.round(p / g);
  const rd = Math.round(d / g);
  // If coprime large numbers like 17:29, present clean 1 : X.X ratio
  if (rp > 9 || rd > 9) {
    if (d >= p) return `1P : ${(d / p).toFixed(1)}D`;
    return `${(p / d).toFixed(1)}P : 1D`;
  }
  return `${rp}P : ${rd}D`;
}

interface TopologyCandidate {
  tpSize: number;
  ppSize: number;
  epSize: number;
  mlaDpAttention: boolean;
}

/**
 * Generate practical TP / PP / EP topologies for a given model and node size.
 */
function generateTopologies(
  model: ModelSpec,
  gpusPerNode: number,
  role: 'prefill' | 'decode' | 'colocated'
): TopologyCandidate[] {
  const maxIntraTp = Math.max(1, gpusPerNode);
  const tpOptions = [1, 2, 4, 8].filter((tp) => tp <= maxIntraTp);
  if (!tpOptions.includes(maxIntraTp) && maxIntraTp <= 16) {
    tpOptions.push(maxIntraTp);
  }
  const ppOptions = [1, 2, 4];

  const list: TopologyCandidate[] = [];
  const seen = new Set<string>();

  const add = (tpSize: number, ppSize: number, epSize: number, mlaDpAttention: boolean) => {
    const key = `${tpSize}-${ppSize}-${epSize}-${mlaDpAttention ? 1 : 0}`;
    if (!seen.has(key)) {
      seen.add(key);
      list.push({ tpSize, ppSize, epSize, mlaDpAttention });
    }
  };

  for (const pp of ppOptions) {
    for (const tp of tpOptions) {
      // Only consider PP > 1 when TP already fills the node (standard intra-node TP + inter-node PP)
      if (pp > 1 && tp < Math.min(8, maxIntraTp)) continue;

      const useMlaDp = model.attentionType === 'mla' && tp > 1 && role === 'decode';
      add(tp, pp, 1, useMlaDp);

      if (model.isMoE) {
        if (tp > 1) {
          add(tp, pp, tp, useMlaDp);
        }
        // For Decode on large MoE models, also evaluate wide EP across full node(s)
        if (role === 'decode' && maxIntraTp >= 4 && tp < maxIntraTp) {
          add(tp, pp, maxIntraTp, model.attentionType === 'mla');
        }
      }
    }
  }

  return list;
}

/**
 * Search best Prefill-only instances (P pool) meeting TTFT <= maxTtftMs (including KV transfer).
 */
function searchPrefillCandidates(
  hw: HardwareSpec,
  model: ModelSpec,
  baseWorkload: WorkloadConfig,
  targets: SlaTargets
): { candidates: InstancePlan[]; minObservedTtftMs: number; anyFitsVram: boolean } {
  const topologies = generateTopologies(model, targets.gpusPerNode, 'prefill');
  const candidates: InstancePlan[] = [];
  let minObservedTtftMs = Infinity;
  let anyFitsVram = false;

  const prefillBatches = [1, 2, 4, 8, 16];

  for (const topo of topologies) {
    let bestForTopo: InstancePlan | null = null;

    for (const batchSize of prefillBatches) {
      const wl: WorkloadConfig = {
        ...baseWorkload,
        batchSize,
        // Prefill instance only holds input prompt KV (decodeLen=0 on P node)
        decodeLen: 0,
        tpSize: topo.tpSize,
        ppSize: topo.ppSize,
        epSize: topo.epSize,
        mlaDpAttention: topo.mlaDpAttention,
      };
      const res = calculateInference(hw, model, wl);
      if (res.vram.isOOM) {
        if (batchSize === 1) break; // even B=1 OOMs for this topology
        continue;
      }
      anyFitsVram = true;

      // Time to transfer 1 request's prompt KV cache from P to D over RDMA/IB (ms)
      const kvPromptBytes = baseWorkload.prefillLen * res.vram.kvPerTokenBytes;
      const bwBytesPerSec = Math.max(1, targets.kvTransferGBps) * 1e9;
      // Add ~1ms RDMA control/handshake overhead
      const kvTransferMs = (kvPromptBytes / bwBytesPerSec) * 1000 + 1.0;
      const totalTtftMs = res.prefill.stepTimeMs + kvTransferMs;

      if (totalTtftMs < minObservedTtftMs) {
        minObservedTtftMs = totalTtftMs;
      }

      if (totalTtftMs <= targets.maxTtftMs) {
        // Prefill throughput in requests/sec for this P instance
        const qpsPerInstance = batchSize / (res.prefill.stepTimeMs / 1000);
        const gpusPerInstance = res.vram.totalGpus;
        const qpsPerGpu = qpsPerInstance / gpusPerInstance;
        const instancesNeeded = Math.max(1, Math.ceil(targets.targetQps / qpsPerInstance));
        const totalGpus = instancesNeeded * gpusPerInstance;

        const plan: InstancePlan = {
          role: 'prefill',
          tpSize: topo.tpSize,
          ppSize: topo.ppSize,
          epSize: topo.epSize,
          gpusPerInstance,
          batchSize,
          ttftMs: totalTtftMs,
          tpotMs: 0,
          kvTransferMs,
          vramUsedGB: res.vram.totalUsedPerGpuGB,
          vramLimitGB: hw.vramGB,
          qpsPerInstance,
          qpsPerGpu,
          outputTpsPerInstance: 0,
          instancesNeeded,
          totalGpus,
          nodesExact: totalGpus / targets.gpusPerNode,
          nodesCeil: Math.ceil(totalGpus / targets.gpusPerNode),
          workloadPatch: {
            batchSize,
            tpSize: topo.tpSize,
            ppSize: topo.ppSize,
            epSize: topo.epSize,
            mlaDpAttention: topo.mlaDpAttention,
          },
        };

        if (!bestForTopo || plan.totalGpus < bestForTopo.totalGpus || (plan.totalGpus === bestForTopo.totalGpus && plan.qpsPerGpu > bestForTopo.qpsPerGpu)) {
          bestForTopo = plan;
        }
      }
    }

    if (bestForTopo) {
      candidates.push(bestForTopo);
    }
  }

  candidates.sort((a, b) => a.totalGpus - b.totalGpus || b.qpsPerGpu - a.qpsPerGpu || a.ttftMs - b.ttftMs);
  return { candidates, minObservedTtftMs, anyFitsVram };
}

/**
 * Search best Decode-only instances (D pool) meeting TPOT <= maxTpotMs without OOM.
 * Uses binary search to find the exact maximum feasible Decode batch size B_D per topology!
 */
function searchDecodeCandidates(
  hw: HardwareSpec,
  model: ModelSpec,
  baseWorkload: WorkloadConfig,
  targets: SlaTargets
): { candidates: InstancePlan[]; minObservedTpotMs: number; anyFitsVram: boolean } {
  const topologies = generateTopologies(model, targets.gpusPerNode, 'decode');
  const candidates: InstancePlan[] = [];
  let minObservedTpotMs = Infinity;
  let anyFitsVram = false;
  const decodeLen = Math.max(1, baseWorkload.decodeLen);

  for (const topo of topologies) {
    const evalBatch = (batchSize: number) =>
      calculateInference(hw, model, {
        ...baseWorkload,
        batchSize,
        tpSize: topo.tpSize,
        ppSize: topo.ppSize,
        epSize: topo.epSize,
        mlaDpAttention: topo.mlaDpAttention,
      });

    const b1 = evalBatch(1);
    if (b1.vram.isOOM) continue;
    anyFitsVram = true;

    if (b1.decode.stepTimeMs < minObservedTpotMs) {
      minObservedTpotMs = b1.decode.stepTimeMs;
    }
    if (b1.decode.stepTimeMs > targets.maxTpotMs) continue;

    // Binary search max feasible batch size in [1, maxBatchUpper]
    const upperBound = Math.max(1, Math.min(2048, b1.vram.maxBatchSizeFit + 4));
    let lo = 1;
    let hi = upperBound;
    let bestB = 1;
    let bestRes = b1;

    while (lo <= hi) {
      const mid = Math.floor((lo + hi) / 2);
      const res = evalBatch(mid);
      if (!res.vram.isOOM && res.decode.stepTimeMs <= targets.maxTpotMs) {
        bestB = mid;
        bestRes = res;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }

    const outputTpsPerInstance = bestRes.decode.throughputTokPerSec;
    const qpsPerInstance = outputTpsPerInstance / decodeLen;
    const gpusPerInstance = bestRes.vram.totalGpus;
    const qpsPerGpu = qpsPerInstance / gpusPerInstance;
    const instancesNeeded = Math.max(1, Math.ceil(targets.targetQps / qpsPerInstance));
    const totalGpus = instancesNeeded * gpusPerInstance;

    candidates.push({
      role: 'decode',
      tpSize: topo.tpSize,
      ppSize: topo.ppSize,
      epSize: topo.epSize,
      gpusPerInstance,
      batchSize: bestB,
      ttftMs: 0,
      tpotMs: bestRes.decode.stepTimeMs,
      kvTransferMs: 0,
      vramUsedGB: bestRes.vram.totalUsedPerGpuGB,
      vramLimitGB: hw.vramGB,
      qpsPerInstance,
      qpsPerGpu,
      outputTpsPerInstance,
      instancesNeeded,
      totalGpus,
      nodesExact: totalGpus / targets.gpusPerNode,
      nodesCeil: Math.ceil(totalGpus / targets.gpusPerNode),
      workloadPatch: {
        batchSize: bestB,
        tpSize: topo.tpSize,
        ppSize: topo.ppSize,
        epSize: topo.epSize,
        mlaDpAttention: topo.mlaDpAttention,
      },
    });
  }

  candidates.sort((a, b) => a.totalGpus - b.totalGpus || b.qpsPerGpu - a.qpsPerGpu || a.tpotMs - b.tpotMs);
  return { candidates, minObservedTpotMs, anyFitsVram };
}

/**
 * Search best Colocated (PD mixed) instances accounting for Chunked Prefill time-sharing & interference:
 *   - Amortized GPU time per request = T_prefill(1) + S_out * (T_decode(B) / B)
 *   - Sustainable QPS_coloc(B) = 1 / (T_prefill(1) + S_out * T_decode(B) / B)
 *   - Prefill busy fraction rho_p = QPS_coloc(B) * T_prefill(1)
 *   - Effective TPOT_coloc(B) = T_decode(B) / (1 - rho_p)
 *   - Effective TTFT_coloc(B) = T_prefill(1) / (1 - rho_d_overhead) ≈ T_prefill(1) + T_decode(B) (1 decode step queuing)
 */
function searchColocatedCandidates(
  hw: HardwareSpec,
  model: ModelSpec,
  baseWorkload: WorkloadConfig,
  targets: SlaTargets
): InstancePlan[] {
  const topologies = generateTopologies(model, targets.gpusPerNode, 'colocated');
  const candidates: InstancePlan[] = [];
  const decodeLen = Math.max(1, baseWorkload.decodeLen);

  for (const topo of topologies) {
    const evalBatch = (batchSize: number) =>
      calculateInference(hw, model, {
        ...baseWorkload,
        batchSize,
        tpSize: topo.tpSize,
        ppSize: topo.ppSize,
        epSize: topo.epSize,
        mlaDpAttention: topo.mlaDpAttention,
      });

    const b1 = evalBatch(1);
    if (b1.vram.isOOM) continue;

    const singlePrefillSec = b1.prefill.stepTimeMs / 1000;

    const evaluateColocatedBatch = (batchSize: number) => {
      const res = batchSize === 1 ? b1 : evalBatch(batchSize);
      if (res.vram.isOOM) return null;

      const decodeStepSec = res.decode.stepTimeMs / 1000;
      const amortizedDecodePerReqSec = (decodeLen * decodeStepSec) / batchSize;
      const totalGpuTimePerReqSec = singlePrefillSec + amortizedDecodePerReqSec;
      const qpsPerInstance = 1 / Math.max(1e-9, totalGpuTimePerReqSec);

      const prefillFraction = Math.min(0.95, qpsPerInstance * singlePrefillSec);
      const effectiveTpotMs = res.decode.stepTimeMs / Math.max(0.05, 1 - prefillFraction);
      // With chunked prefill, a newly arriving request shares compute with ongoing decode steps
      const effectiveTtftMs = b1.prefill.stepTimeMs + res.decode.stepTimeMs;

      return {
        res,
        qpsPerInstance,
        effectiveTpotMs,
        effectiveTtftMs,
        ok: effectiveTtftMs <= targets.maxTtftMs && effectiveTpotMs <= targets.maxTpotMs,
      };
    };

    const check1 = evaluateColocatedBatch(1);
    if (!check1 || !check1.ok) continue;

    // Binary search max feasible colocated batch size
    const upperBound = Math.max(1, Math.min(2048, b1.vram.maxBatchSizeFit + 4));
    let lo = 1;
    let hi = upperBound;
    let bestB = 1;
    let bestEval = check1;

    while (lo <= hi) {
      const mid = Math.floor((lo + hi) / 2);
      const ev = evaluateColocatedBatch(mid);
      if (ev && ev.ok) {
        bestB = mid;
        bestEval = ev;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }

    const gpusPerInstance = bestEval.res.vram.totalGpus;
    const qpsPerGpu = bestEval.qpsPerInstance / gpusPerInstance;
    const instancesNeeded = Math.max(1, Math.ceil(targets.targetQps / bestEval.qpsPerInstance));
    const totalGpus = instancesNeeded * gpusPerInstance;

    candidates.push({
      role: 'colocated',
      tpSize: topo.tpSize,
      ppSize: topo.ppSize,
      epSize: topo.epSize,
      gpusPerInstance,
      batchSize: bestB,
      ttftMs: bestEval.effectiveTtftMs,
      tpotMs: bestEval.effectiveTpotMs,
      kvTransferMs: 0,
      vramUsedGB: bestEval.res.vram.totalUsedPerGpuGB,
      vramLimitGB: hw.vramGB,
      qpsPerInstance: bestEval.qpsPerInstance,
      qpsPerGpu,
      outputTpsPerInstance: bestEval.qpsPerInstance * decodeLen,
      instancesNeeded,
      totalGpus,
      nodesExact: totalGpus / targets.gpusPerNode,
      nodesCeil: Math.ceil(totalGpus / targets.gpusPerNode),
      workloadPatch: {
        batchSize: bestB,
        tpSize: topo.tpSize,
        ppSize: topo.ppSize,
        epSize: topo.epSize,
        mlaDpAttention: topo.mlaDpAttention,
      },
    });
  }

  candidates.sort((a, b) => a.totalGpus - b.totalGpus || b.qpsPerGpu - a.qpsPerGpu);
  return candidates;
}

/**
 * Run complete SLA inverse optimization + PD Disaggregation vs Colocated capacity planning.
 */
export function runSlaPdPlanner(
  hw: HardwareSpec,
  model: ModelSpec,
  baseWorkload: WorkloadConfig,
  targets: SlaTargets
): PlannerResult {
  const safeTargets: SlaTargets = {
    targetQps: Math.max(0.1, targets.targetQps),
    maxTtftMs: Math.max(1, targets.maxTtftMs),
    maxTpotMs: Math.max(0.5, targets.maxTpotMs),
    gpusPerNode: Math.max(1, Math.round(targets.gpusPerNode)),
    kvTransferGBps: Math.max(1, targets.kvTransferGBps),
  };

  const totalInputTps = safeTargets.targetQps * baseWorkload.prefillLen;
  const totalOutputTps = safeTargets.targetQps * Math.max(1, baseWorkload.decodeLen);

  const prefillSearch = searchPrefillCandidates(hw, model, baseWorkload, safeTargets);
  const decodeSearch = searchDecodeCandidates(hw, model, baseWorkload, safeTargets);
  const colocatedCandidates = searchColocatedCandidates(hw, model, baseWorkload, safeTargets);

  const bestP = prefillSearch.candidates[0] ?? null;
  const bestD = decodeSearch.candidates[0] ?? null;
  const bestColocated = colocatedCandidates[0] ?? null;

  let bestPd: PdDisaggregatedPlan | null = null;
  if (bestP && bestD) {
    const totalGpus = bestP.totalGpus + bestD.totalGpus;
    const kvBase = calculateInference(hw, model, { ...baseWorkload, batchSize: 1 });
    const kvPerRequestMB = (baseWorkload.prefillLen * kvBase.vram.kvPerTokenBytes) / (1024 ** 2);

    bestPd = {
      prefill: bestP,
      decode: bestD,
      totalGpus,
      totalNodesCeil: bestP.nodesCeil + bestD.nodesCeil,
      totalNodesPacked: Math.ceil(totalGpus / safeTargets.gpusPerNode),
      pdGpuRatioLabel: formatRatio(bestP.totalGpus, bestD.totalGpus),
      pdNodeRatioLabel: formatRatio(bestP.nodesCeil, bestD.nodesCeil),
      clusterQpsPerGpu: safeTargets.targetQps / totalGpus,
      kvPerRequestMB,
      kvTransferMs: bestP.kvTransferMs,
      endToEndTtftMs: bestP.ttftMs,
    };
  }

  let recommended: 'pd' | 'colocated' | 'none' = 'none';
  let gpuSavingsPct = 0;

  if (bestPd && bestColocated) {
    if (bestPd.totalGpus <= bestColocated.totalGpus) {
      recommended = 'pd';
      gpuSavingsPct =
        bestColocated.totalGpus > 0
          ? ((bestColocated.totalGpus - bestPd.totalGpus) / bestColocated.totalGpus) * 100
          : 0;
    } else {
      recommended = 'colocated';
      gpuSavingsPct =
        bestPd.totalGpus > 0
          ? ((bestPd.totalGpus - bestColocated.totalGpus) / bestPd.totalGpus) * 100
          : 0;
    }
  } else if (bestPd) {
    recommended = 'pd';
  } else if (bestColocated) {
    recommended = 'colocated';
  }

  const infeasibleReasons: { zh: string; en: string }[] = [];
  if (!prefillSearch.anyFitsVram || !decodeSearch.anyFitsVram) {
    infeasibleReasons.push({
      zh: `当前单节点最多 ${safeTargets.gpusPerNode} 卡（最高搜索到 PP=4）仍无法装下模型权重与 KV Cache，建议开启 FP8/W4A16 量化或换更大显存 GPU。`,
      en: `Model weights & KV Cache exceed VRAM across searched topologies (up to ${safeTargets.gpusPerNode} GPUs/node, PP=4). Try FP8/W4A16 quantization or higher-VRAM GPUs.`,
    });
  } else {
    if (!bestP) {
      infeasibleReasons.push({
        zh: `Prefill 无法满足 TTFT ≤ ${safeTargets.maxTtftMs} ms（最快单请求 TTFT 约 ${prefillSearch.minObservedTtftMs.toFixed(0)} ms，含 KV 传输）。建议放宽 TTFT、开启 FP8 算力或换更高算力卡。`,
        en: `No Prefill topology meets TTFT ≤ ${safeTargets.maxTtftMs} ms (fastest achievable ~${prefillSearch.minObservedTtftMs.toFixed(0)} ms incl. KV transfer). Relax TTFT, use FP8, or upgrade GPUs.`,
      });
    }
    if (!bestD) {
      infeasibleReasons.push({
        zh: `Decode 无法满足 TPOT ≤ ${safeTargets.maxTpotMs} ms（最快单请求 TPOT 约 ${decodeSearch.minObservedTpotMs.toFixed(1)} ms）。建议放宽 TPOT、权重量化（FP8/W4A16）或选用更高带宽卡。`,
        en: `No Decode topology meets TPOT ≤ ${safeTargets.maxTpotMs} ms (fastest achievable ~${decodeSearch.minObservedTpotMs.toFixed(1)} ms). Relax TPOT, quantize weights, or use higher-bandwidth GPUs.`,
      });
    }
  }

  return {
    targets: safeTargets,
    totalInputTps,
    totalOutputTps,
    bestPd,
    bestColocated,
    recommended,
    gpuSavingsPct,
    topPrefillCandidates: prefillSearch.candidates.slice(0, 5),
    topDecodeCandidates: decodeSearch.candidates.slice(0, 5),
    topColocatedCandidates: colocatedCandidates.slice(0, 5),
    infeasibleReasons,
  };
}
