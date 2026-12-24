import React, { useMemo, useState } from 'react';
import { AlertCircle, ArrowUpRight, CheckCircle2, Layers, Server } from 'lucide-react';
import { InstancePlan, runSlaPdPlanner, SlaTargets } from '../engine/planner';
import { HardwareSpec, ModelSpec, WorkloadConfig } from '../engine/types';
import { Lang } from '../i18n';
import { formatGB, formatMs, formatTps } from '../utils/format';

interface SlaPdPlannerProps {
  hw: HardwareSpec;
  model: ModelSpec;
  workload: WorkloadConfig;
  onApplyPlan: (patch: Partial<WorkloadConfig>) => void;
  lang: Lang;
}

function formatTopo(p: InstancePlan): string {
  const parts = [`TP${p.tpSize}`];
  if (p.ppSize > 1) parts.push(`PP${p.ppSize}`);
  if (p.epSize > 1) parts.push(`EP${p.epSize}`);
  return parts.join('·');
}

export const SlaPdPlanner: React.FC<SlaPdPlannerProps> = ({
  hw,
  model,
  workload,
  onApplyPlan,
  lang,
}) => {
  const [targets, setTargets] = useState<SlaTargets>({
    targetQps: 10,
    maxTtftMs: 1000,
    maxTpotMs: 50,
    gpusPerNode: 8,
    kvTransferGBps: 50,
  });

  const [candidateTab, setCandidateTab] = useState<'prefill' | 'decode' | 'colocated'>('prefill');

  const plan = useMemo(
    () => runSlaPdPlanner(hw, model, workload, targets),
    [hw, model, workload, targets]
  );

  const updateTarget = (patch: Partial<SlaTargets>) =>
    setTargets((prev) => ({ ...prev, ...patch }));

  const minTokPerUser = targets.maxTpotMs > 0 ? 1000 / targets.maxTpotMs : 0;

  const activeCandidates =
    candidateTab === 'prefill'
      ? plan.topPrefillCandidates
      : candidateTab === 'decode'
      ? plan.topDecodeCandidates
      : plan.topColocatedCandidates;

  return (
    <div className="space-y-5">
      {/* 1. Business SLA & Traffic Inputs */}
      <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-900">
              {lang === 'zh' ? '业务 SLA 与流量目标' : 'Business SLA & Traffic Targets'}
            </h4>
            <p className="text-xs text-slate-500">
              {lang === 'zh'
                ? `基于左侧已选 ${hw.name}、${model.name} 及序列长度 (S_in=${workload.prefillLen}, S_out=${workload.decodeLen}) 自动反向搜索最优拓扑与配比`
                : `Searches optimal TP/PP/EP, batch size, and P:D node ratio for ${hw.name} + ${model.name} (S_in=${workload.prefillLen}, S_out=${workload.decodeLen})`}
            </p>
          </div>
          <div className="text-xs text-slate-500 tabular-nums">
            {lang === 'zh' ? '等效吞吐' : 'Target Load'}:{' '}
            <strong className="text-slate-800">{formatTps(plan.totalInputTps)}</strong> in/s ·{' '}
            <strong className="text-slate-800">{formatTps(plan.totalOutputTps)}</strong> out/s
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
          <label className="block">
            <span className="mb-1 block text-xs text-slate-500">
              {lang === 'zh' ? '目标 QPS (req/s)' : 'Target QPS (req/s)'}
            </span>
            <input
              type="number"
              min={0.5}
              step={1}
              value={targets.targetQps}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (!Number.isNaN(v) && v > 0) updateTarget({ targetQps: v });
              }}
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-blue-600 tabular-nums outline-none focus:border-blue-500"
            />
          </label>

          <label className="block">
            <span className="mb-1 block text-xs text-slate-500">
              {lang === 'zh' ? 'TTFT 上限 (ms)' : 'Max TTFT (ms)'}
            </span>
            <input
              type="number"
              min={10}
              step={100}
              value={targets.maxTtftMs}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (!Number.isNaN(v) && v > 0) updateTarget({ maxTtftMs: v });
              }}
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-900 tabular-nums outline-none focus:border-blue-500"
            />
          </label>

          <label className="block">
            <span className="mb-1 flex items-center justify-between text-xs text-slate-500">
              <span>{lang === 'zh' ? 'TPOT 上限 (ms)' : 'Max TPOT (ms)'}</span>
              <span className="text-[10px] text-slate-400">≥{minTokPerUser.toFixed(0)} tok/s</span>
            </span>
            <input
              type="number"
              min={1}
              step={5}
              value={targets.maxTpotMs}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (!Number.isNaN(v) && v > 0) updateTarget({ maxTpotMs: v });
              }}
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-900 tabular-nums outline-none focus:border-blue-500"
            />
          </label>

          <label className="block">
            <span className="mb-1 block text-xs text-slate-500">
              {lang === 'zh' ? '单节点卡数' : 'GPUs / Node'}
            </span>
            <select
              value={targets.gpusPerNode}
              onChange={(e) => updateTarget({ gpusPerNode: parseInt(e.target.value, 10) })}
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-900 outline-none focus:border-blue-500"
            >
              <option value={1}>1 GPU / Node</option>
              <option value={2}>2 GPUs / Node</option>
              <option value={4}>4 GPUs / Node</option>
              <option value={8}>8 GPUs / Node</option>
            </select>
          </label>

          <label className="block">
            <span className="mb-1 block text-xs text-slate-500">
              {lang === 'zh' ? '跨机 KV 带宽 (GB/s)' : 'KV RDMA BW (GB/s)'}
            </span>
            <input
              type="number"
              min={1}
              step={10}
              value={targets.kvTransferGBps}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (!Number.isNaN(v) && v > 0) updateTarget({ kvTransferGBps: v });
              }}
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 tabular-nums outline-none focus:border-blue-500"
            />
          </label>
        </div>
      </div>

      {/* 2. Infeasible Diagnosis */}
      {plan.infeasibleReasons.length > 0 && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50/60 p-4 text-xs text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <div className="space-y-1">
            <div className="font-semibold">
              {lang === 'zh' ? '当前硬件与精度下无可行方案' : 'No Feasible Plan Under Current SLA'}
            </div>
            {plan.infeasibleReasons.map((r, i) => (
              <p key={i}>{r[lang]}</p>
            ))}
          </div>
        </div>
      )}

      {/* 3. Side-by-Side Optimal Comparison: PD Disaggregated vs Colocated */}
      {(plan.bestPd || plan.bestColocated) && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
          {/* PD Disaggregated Optimal Card */}
          <div
            className={`rounded-xl border p-4 xl:col-span-7 ${
              plan.recommended === 'pd'
                ? 'border-blue-300 bg-blue-50/20'
                : 'border-slate-200 bg-white'
            }`}
          >
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Server className="h-4 w-4 text-blue-600" />
                <h4 className="text-sm font-semibold text-slate-900">
                  {lang === 'zh' ? 'PD 分离最优方案 (Prefill / Decode 解耦)' : 'PD Disaggregated Plan'}
                </h4>
              </div>
              {plan.recommended === 'pd' && (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700">
                  <CheckCircle2 className="h-3 w-3" />
                  {plan.gpuSavingsPct >= 1
                    ? lang === 'zh'
                      ? `推荐 · 节省 ${plan.gpuSavingsPct.toFixed(0)}% 卡`
                      : `Recommended · Saves ${plan.gpuSavingsPct.toFixed(0)}% GPUs`
                    : lang === 'zh'
                    ? '推荐方案'
                    : 'Recommended'}
                </span>
              )}
            </div>

            {plan.bestPd ? (
              <div className="space-y-4">
                {/* Headline Metrics */}
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div className="tabular-nums">
                    <span className="text-2xl font-bold text-slate-900">
                      {plan.bestPd.totalGpus}
                    </span>
                    <span className="ml-1 text-xs text-slate-500">
                      {lang === 'zh' ? '卡总计' : 'GPUs total'}
                    </span>
                    <span className="ml-2 text-xs text-slate-500">
                      ({plan.bestPd.prefill.nodesCeil}P + {plan.bestPd.decode.nodesCeil}D ={' '}
                      <strong className="text-slate-800">{plan.bestPd.totalNodesCeil}</strong>{' '}
                      {lang === 'zh' ? '节点' : 'nodes'})
                    </span>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-blue-700 tabular-nums">
                    {lang === 'zh' ? '卡数配比' : 'GPU Ratio'} {plan.bestPd.pdGpuRatioLabel}
                  </div>
                </div>

                {/* Visual P:D GPU Split Bar */}
                <div>
                  <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-100">
                    <div
                      style={{
                        width: `${(plan.bestPd.prefill.totalGpus / plan.bestPd.totalGpus) * 100}%`,
                      }}
                      className="bg-blue-600 transition-all duration-300"
                    />
                    <div
                      style={{
                        width: `${(plan.bestPd.decode.totalGpus / plan.bestPd.totalGpus) * 100}%`,
                      }}
                      className="bg-amber-500 transition-all duration-300"
                    />
                  </div>
                  <div className="mt-1.5 flex justify-between text-[11px] text-slate-500 tabular-nums">
                    <span className="flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full bg-blue-600" />
                      Prefill: {plan.bestPd.prefill.totalGpus} {lang === 'zh' ? '卡' : 'GPUs'} (
                      {((plan.bestPd.prefill.totalGpus / plan.bestPd.totalGpus) * 100).toFixed(0)}%)
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2 w-2 rounded-full bg-amber-500" />
                      Decode: {plan.bestPd.decode.totalGpus} {lang === 'zh' ? '卡' : 'GPUs'} (
                      {((plan.bestPd.decode.totalGpus / plan.bestPd.totalGpus) * 100).toFixed(0)}%)
                    </span>
                  </div>
                </div>

                {/* P Pool & D Pool Detail Cards */}
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {/* Prefill Pool */}
                  <div className="rounded-lg border border-slate-200 bg-white p-3">
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-xs font-semibold text-blue-700">
                        Prefill {lang === 'zh' ? '节点池 (P)' : 'Pool (P)'}
                      </span>
                      <button
                        type="button"
                        onClick={() => onApplyPlan(plan.bestPd!.prefill.workloadPatch)}
                        className="inline-flex items-center gap-0.5 text-[11px] font-medium text-blue-600 hover:underline"
                      >
                        {lang === 'zh' ? '应用 P' : 'Apply P'}
                        <ArrowUpRight className="h-3 w-3" />
                      </button>
                    </div>
                    <div className="space-y-1 text-xs text-slate-600 tabular-nums">
                      <div className="flex justify-between">
                        <span className="text-slate-400">{lang === 'zh' ? '规模' : 'Sizing'}</span>
                        <strong className="text-slate-900">
                          {plan.bestPd.prefill.nodesCeil} {lang === 'zh' ? '节点' : 'nodes'} ·{' '}
                          {plan.bestPd.prefill.totalGpus} {lang === 'zh' ? '卡' : 'GPUs'}
                        </strong>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">{lang === 'zh' ? '实例配置' : 'Config'}</span>
                        <span>
                          {plan.bestPd.prefill.instancesNeeded}× ({formatTopo(plan.bestPd.prefill)}, B=
                          {plan.bestPd.prefill.batchSize})
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">TTFT ({lang === 'zh' ? '含传输' : 'incl. KV'})</span>
                        <strong className="text-slate-900">
                          {formatMs(plan.bestPd.prefill.ttftMs)}{' '}
                          <span className="font-normal text-slate-400">
                            (+{formatMs(plan.bestPd.kvTransferMs)})
                          </span>
                        </strong>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">{lang === 'zh' ? '单实例 QPS' : 'QPS / Inst'}</span>
                        <span>{plan.bestPd.prefill.qpsPerInstance.toFixed(1)} req/s</span>
                      </div>
                    </div>
                  </div>

                  {/* Decode Pool */}
                  <div className="rounded-lg border border-slate-200 bg-white p-3">
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-xs font-semibold text-amber-700">
                        Decode {lang === 'zh' ? '节点池 (D)' : 'Pool (D)'}
                      </span>
                      <button
                        type="button"
                        onClick={() => onApplyPlan(plan.bestPd!.decode.workloadPatch)}
                        className="inline-flex items-center gap-0.5 text-[11px] font-medium text-amber-700 hover:underline"
                      >
                        {lang === 'zh' ? '应用 D' : 'Apply D'}
                        <ArrowUpRight className="h-3 w-3" />
                      </button>
                    </div>
                    <div className="space-y-1 text-xs text-slate-600 tabular-nums">
                      <div className="flex justify-between">
                        <span className="text-slate-400">{lang === 'zh' ? '规模' : 'Sizing'}</span>
                        <strong className="text-slate-900">
                          {plan.bestPd.decode.nodesCeil} {lang === 'zh' ? '节点' : 'nodes'} ·{' '}
                          {plan.bestPd.decode.totalGpus} {lang === 'zh' ? '卡' : 'GPUs'}
                        </strong>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">{lang === 'zh' ? '实例配置' : 'Config'}</span>
                        <span>
                          {plan.bestPd.decode.instancesNeeded}× ({formatTopo(plan.bestPd.decode)}, B=
                          {plan.bestPd.decode.batchSize})
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">TPOT</span>
                        <strong className="text-slate-900">
                          {formatMs(plan.bestPd.decode.tpotMs)}{' '}
                          <span className="font-normal text-slate-400">
                            ({(1000 / Math.max(0.1, plan.bestPd.decode.tpotMs)).toFixed(0)} tok/s/u)
                          </span>
                        </strong>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">{lang === 'zh' ? '单卡显存' : 'VRAM/GPU'}</span>
                        <span>
                          {formatGB(plan.bestPd.decode.vramUsedGB)} / {plan.bestPd.decode.vramLimitGB}G
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-400">
                {lang === 'zh' ? '无法满足当前 SLA 约束' : 'Infeasible under current SLA'}
              </p>
            )}
          </div>

          {/* Colocated Optimal Card */}
          <div
            className={`rounded-xl border p-4 xl:col-span-5 ${
              plan.recommended === 'colocated'
                ? 'border-blue-300 bg-blue-50/20'
                : 'border-slate-200 bg-white'
            }`}
          >
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Layers className="h-4 w-4 text-slate-600" />
                <h4 className="text-sm font-semibold text-slate-900">
                  {lang === 'zh' ? 'PD 混部最优方案 (Colocated)' : 'Colocated Plan (Mixed P+D)'}
                </h4>
              </div>
              {plan.recommended === 'colocated' && (
                <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700">
                  <CheckCircle2 className="h-3 w-3" />
                  {plan.gpuSavingsPct >= 1
                    ? lang === 'zh'
                      ? `推荐 · 节省 ${plan.gpuSavingsPct.toFixed(0)}% 卡`
                      : `Recommended · Saves ${plan.gpuSavingsPct.toFixed(0)}% GPUs`
                    : lang === 'zh'
                    ? '推荐方案'
                    : 'Recommended'}
                </span>
              )}
            </div>

            {plan.bestColocated ? (
              <div className="space-y-3">
                <div className="flex items-baseline justify-between">
                  <div className="tabular-nums">
                    <span className="text-2xl font-bold text-slate-900">
                      {plan.bestColocated.totalGpus}
                    </span>
                    <span className="ml-1 text-xs text-slate-500">
                      {lang === 'zh' ? '卡总计' : 'GPUs total'}
                    </span>
                    <span className="ml-2 text-xs text-slate-500">
                      ({plan.bestColocated.nodesCeil} {lang === 'zh' ? '节点' : 'nodes'})
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => onApplyPlan(plan.bestColocated!.workloadPatch)}
                    className="inline-flex items-center gap-0.5 text-xs font-medium text-blue-600 hover:underline"
                  >
                    {lang === 'zh' ? '应用混部' : 'Apply'}
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  </button>
                </div>

                <div className="space-y-1.5 rounded-lg border border-slate-200 bg-white p-3 text-xs text-slate-600 tabular-nums">
                  <div className="flex justify-between">
                    <span className="text-slate-400">{lang === 'zh' ? '部署规格' : 'Deployment'}</span>
                    <strong className="text-slate-900">
                      {plan.bestColocated.instancesNeeded}× ({formatTopo(plan.bestColocated)}, B=
                      {plan.bestColocated.batchSize})
                    </strong>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">{lang === 'zh' ? '等效 TTFT' : 'Eff. TTFT'}</span>
                    <span>{formatMs(plan.bestColocated.ttftMs)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">
                      {lang === 'zh' ? '等效 TPOT (含 Prefill 干扰)' : 'Eff. TPOT (w/ Prefill)'}
                    </span>
                    <span>{formatMs(plan.bestColocated.tpotMs)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">{lang === 'zh' ? '单实例 QPS' : 'QPS / Inst'}</span>
                    <span>{plan.bestColocated.qpsPerInstance.toFixed(2)} req/s</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">{lang === 'zh' ? '单卡显存' : 'VRAM / GPU'}</span>
                    <span>
                      {formatGB(plan.bestColocated.vramUsedGB)} / {plan.bestColocated.vramLimitGB}G
                    </span>
                  </div>
                </div>

                <p className="text-[11px] leading-relaxed text-slate-400">
                  {lang === 'zh'
                    ? '注：混部模型已计入 Chunked Prefill 占用的时间片对 Decode TPOT 的拉伸效应。长输入或严格 TPOT 下，PD 分离通常优势更明显。'
                    : 'Note: Colocated accounts for Chunked Prefill time-sharing inflating Decode TPOT. PD separation shines under long prompts or tight TPOT SLAs.'}
                </p>
              </div>
            ) : (
              <div className="rounded-lg border border-amber-200 bg-amber-50/50 p-3 text-xs text-amber-800">
                {lang === 'zh'
                  ? '混部模式下 Prefill 干扰导致 TPOT 或 TTFT 无法同时满足 SLA，建议使用左侧 PD 分离方案。'
                  : 'Colocated mode fails SLA due to Prefill-Decode interference. Use the PD Disaggregated plan instead.'}
              </div>
            )}
          </div>
        </div>
      )}

      {/* 4. Top Candidate Topologies Comparison Table */}
      {(plan.topPrefillCandidates.length > 0 ||
        plan.topDecodeCandidates.length > 0 ||
        plan.topColocatedCandidates.length > 0) && (
        <div className="rounded-xl border border-slate-200 bg-white">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-2.5">
            <span className="text-xs font-semibold text-slate-800">
              {lang === 'zh' ? '候选拓扑搜索排行 (按总卡数升序)' : 'Top Searched Candidate Topologies'}
            </span>
            <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
              {(['prefill', 'decode', 'colocated'] as const).map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setCandidateTab(k)}
                  className={`rounded-md px-2.5 py-0.5 font-medium transition ${
                    candidateTab === k ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500'
                  }`}
                >
                  {k === 'prefill'
                    ? 'Prefill (P)'
                    : k === 'decode'
                    ? 'Decode (D)'
                    : lang === 'zh'
                    ? '混部'
                    : 'Colocated'}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-slate-100 text-[11px] text-slate-400">
                  <th className="px-4 py-2 font-medium">{lang === 'zh' ? '并行拓扑' : 'Topology'}</th>
                  <th className="px-3 py-2 font-medium">Batch</th>
                  <th className="px-3 py-2 font-medium">
                    {candidateTab === 'prefill'
                      ? 'TTFT'
                      : candidateTab === 'decode'
                      ? 'TPOT'
                      : 'TTFT / TPOT'}
                  </th>
                  <th className="px-3 py-2 font-medium">{lang === 'zh' ? '单卡 QPS' : 'QPS/GPU'}</th>
                  <th className="px-3 py-2 font-medium">{lang === 'zh' ? '实例 × 卡' : 'Inst × GPUs'}</th>
                  <th className="px-3 py-2 font-medium">{lang === 'zh' ? '总卡数 / 节点' : 'Total GPUs / Nodes'}</th>
                  <th className="px-4 py-2 text-right font-medium">{lang === 'zh' ? '操作' : 'Action'}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {activeCandidates.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="px-4 py-4 text-center text-slate-400">
                      {lang === 'zh' ? '无满足 SLA 的候选配置' : 'No feasible candidates'}
                    </td>
                  </tr>
                ) : (
                  activeCandidates.map((c, idx) => (
                    <tr key={`${formatTopo(c)}-${c.batchSize}-${idx}`} className="hover:bg-slate-50/70">
                      <td className="px-4 py-2 font-medium text-slate-900">
                        {formatTopo(c)}
                        {idx === 0 && (
                          <span className="ml-1.5 rounded bg-blue-50 px-1.5 py-0.5 text-[10px] text-blue-700">
                            {lang === 'zh' ? '最优' : 'Best'}
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2 text-slate-700">{c.batchSize}</td>
                      <td className="px-3 py-2 text-slate-700">
                        {candidateTab === 'prefill'
                          ? formatMs(c.ttftMs)
                          : candidateTab === 'decode'
                          ? formatMs(c.tpotMs)
                          : `${formatMs(c.ttftMs)} / ${formatMs(c.tpotMs)}`}
                      </td>
                      <td className="px-3 py-2 text-slate-700">{c.qpsPerGpu.toFixed(2)}</td>
                      <td className="px-3 py-2 text-slate-600">
                        {c.instancesNeeded} × {c.gpusPerInstance}
                      </td>
                      <td className="px-3 py-2 font-semibold text-slate-900">
                        {c.totalGpus} {lang === 'zh' ? '卡' : 'GPUs'}{' '}
                        <span className="font-normal text-slate-400">
                          ({c.nodesCeil} {lang === 'zh' ? '节点' : 'N'})
                        </span>
                      </td>
                      <td className="px-4 py-2 text-right">
                        <button
                          type="button"
                          onClick={() => onApplyPlan(c.workloadPatch)}
                          className="text-blue-600 hover:underline"
                        >
                          {lang === 'zh' ? '应用' : 'Apply'}
                        </button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
