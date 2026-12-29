import React, { useMemo, useState } from 'react';
import {
  ArrowRight,
  Camera,
  DollarSign,
  Plus,
  Trash2,
  Trophy,
  Zap,
} from 'lucide-react';
import {
  COMPARE_PRESETS,
  CompareScheme,
  evaluateComparison,
  getDefaultGpuHourlyCost,
} from '../engine/compare';
import { HARDWARE_PRESETS, MODEL_PRESETS } from '../engine/presets';
import { HardwareSpec, ModelSpec, PrecisionType, WorkloadConfig } from '../engine/types';
import { Lang } from '../i18n';
import { formatGB, formatMs, formatTps } from '../utils/format';

interface ComparePanelProps {
  currentHw: HardwareSpec;
  currentModel: ModelSpec;
  currentWorkload: WorkloadConfig;
  onApplyScheme: (hw: HardwareSpec, model: ModelSpec, workload: WorkloadConfig) => void;
  lang: Lang;
}

const SLOT_COLORS = [
  { border: 'border-blue-200', badge: 'bg-blue-50 text-blue-700', bar: 'bg-blue-600' },
  { border: 'border-emerald-200', badge: 'bg-emerald-50 text-emerald-700', bar: 'bg-emerald-600' },
  { border: 'border-amber-200', badge: 'bg-amber-50 text-amber-700', bar: 'bg-amber-500' },
  { border: 'border-violet-200', badge: 'bg-violet-50 text-violet-700', bar: 'bg-violet-600' },
];

export const ComparePanel: React.FC<ComparePanelProps> = ({
  currentHw,
  currentModel,
  currentWorkload,
  onApplyScheme,
  lang,
}) => {
  const [schemes, setSchemes] = useState<CompareScheme[]>(() =>
    COMPARE_PRESETS[0].buildSchemes()
  );
  const [activePresetId, setActivePresetId] = useState<string>(COMPARE_PRESETS[0].id);

  const summary = useMemo(() => evaluateComparison(schemes), [schemes]);

  const loadPreset = (presetId: string) => {
    const found = COMPARE_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    setSchemes(found.buildSchemes());
    setActivePresetId(presetId);
  };

  const snapshotCurrent = () => {
    const letter = String.fromCharCode(65 + schemes.length);
    const next: CompareScheme = {
      id: `snap-${Date.now()}`,
      label: `${letter}: ${currentWorkload.tpSize * currentWorkload.ppSize}×${currentHw.name.replace(
        /^NVIDIA\s+/i,
        ''
      )} (${currentWorkload.weightPrecision.toUpperCase()})`,
      hw: { ...currentHw },
      model: { ...currentModel },
      workload: { ...currentWorkload },
      hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(currentHw),
    };
    setActivePresetId('custom');
    setSchemes((prev) => (prev.length >= 4 ? [...prev.slice(0, 3), next] : [...prev, next]));
  };

  const updateScheme = (id: string, updater: (s: CompareScheme) => CompareScheme) => {
    setActivePresetId('custom');
    setSchemes((prev) => prev.map((s) => (s.id === id ? updater(s) : s)));
  };

  const removeScheme = (id: string) => {
    if (schemes.length <= 2) return;
    setActivePresetId('custom');
    setSchemes((prev) => prev.filter((s) => s.id !== id));
  };

  const maxThroughput = Math.max(
    1,
    ...summary.entries.map((e) => (e.calc.vram.isOOM ? 0 : e.calc.decode.throughputTokPerSec))
  );
  const maxCost = Math.max(
    0.01,
    ...summary.entries.map((e) => (Number.isFinite(e.costPer1MOutputUsd) ? e.costPer1MOutputUsd : 0))
  );

  return (
    <div className="space-y-5">
      {/* Preset Strip + Snapshot Button */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-xs text-slate-400">
            {lang === 'zh' ? '典型对比预设:' : 'Presets:'}
          </span>
          {COMPARE_PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => loadPreset(p.id)}
              title={lang === 'zh' ? p.descZh : p.descEn}
              className={`rounded-full border px-3 py-1 text-xs transition ${
                activePresetId === p.id
                  ? 'border-blue-300 bg-blue-50 font-medium text-blue-700'
                  : 'border-slate-200 bg-white text-slate-600 hover:border-slate-300 hover:bg-slate-50'
              }`}
            >
              {lang === 'zh' ? p.labelZh : p.labelEn}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={snapshotCurrent}
          className="flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-slate-800"
        >
          {schemes.length >= 4 ? <Camera className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
          {lang === 'zh'
            ? schemes.length >= 4
              ? '用当前配置替换最后一项'
              : '快照当前配置加入对比'
            : schemes.length >= 4
            ? 'Replace Last w/ Current'
            : 'Snapshot Current Config'}
        </button>
      </div>

      {/* Editable Scheme Cards Grid */}
      <div
        className={`grid grid-cols-1 gap-3 ${
          schemes.length === 2
            ? 'md:grid-cols-2'
            : schemes.length === 3
            ? 'md:grid-cols-3'
            : 'md:grid-cols-2 xl:grid-cols-4'
        }`}
      >
        {summary.entries.map((entry, idx) => {
          const { scheme, calc } = entry;
          const color = SLOT_COLORS[idx % SLOT_COLORS.length];
          const isBestCost = summary.bestCostId === scheme.id;
          const isBestTps = summary.bestThroughputId === scheme.id;
          const isBestTpot = summary.bestTpotId === scheme.id;

          return (
            <div
              key={scheme.id}
              className={`flex flex-col rounded-xl border bg-white p-3.5 ${
                calc.vram.isOOM ? 'border-rose-200 bg-rose-50/20' : color.border
              }`}
            >
              {/* Card Top */}
              <div className="mb-2.5 flex items-center justify-between gap-2">
                <input
                  type="text"
                  value={scheme.label}
                  onChange={(e) =>
                    updateScheme(scheme.id, (s) => ({ ...s, label: e.target.value }))
                  }
                  className={`min-w-0 flex-1 rounded-md px-2 py-0.5 text-xs font-semibold outline-none ${color.badge}`}
                />
                {schemes.length > 2 && (
                  <button
                    type="button"
                    onClick={() => removeScheme(scheme.id)}
                    className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-rose-600"
                    title={lang === 'zh' ? '移除方案' : 'Remove'}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>

              {/* Winner Badges */}
              <div className="mb-2.5 flex min-h-[20px] flex-wrap gap-1">
                {calc.vram.isOOM ? (
                  <span className="rounded bg-rose-100 px-1.5 py-0.5 text-[10px] font-semibold text-rose-700">
                    OOM ({calc.vram.utilizationPct.toFixed(0)}%)
                  </span>
                ) : (
                  <>
                    {isBestCost && (
                      <span className="inline-flex items-center gap-0.5 rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800">
                        <Trophy className="h-2.5 w-2.5" />
                        {lang === 'zh' ? '成本最优' : 'Lowest $/1M'}
                      </span>
                    )}
                    {isBestTps && (
                      <span className="inline-flex items-center gap-0.5 rounded bg-blue-100 px-1.5 py-0.5 text-[10px] font-semibold text-blue-800">
                        <Zap className="h-2.5 w-2.5" />
                        {lang === 'zh' ? '最高吞吐' : 'Top TPS'}
                      </span>
                    )}
                    {isBestTpot && (
                      <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                        {lang === 'zh' ? '最低 TPOT' : 'Fastest TPOT'}
                      </span>
                    )}
                  </>
                )}
              </div>

              {/* Quick Inline Controls */}
              <div className="mb-3 space-y-2 border-y border-slate-100 py-2.5 text-[11px]">
                <select
                  value={HARDWARE_PRESETS.some((h) => h.id === scheme.hw.id) ? scheme.hw.id : ''}
                  onChange={(e) => {
                    const found = HARDWARE_PRESETS.find((h) => h.id === e.target.value);
                    if (found) {
                      updateScheme(scheme.id, (s) => ({
                        ...s,
                        hw: { ...found },
                        hourlyCostPerGpuUsd: getDefaultGpuHourlyCost(found),
                      }));
                    }
                  }}
                  className="w-full rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] text-slate-800 outline-none focus:border-blue-500"
                >
                  {HARDWARE_PRESETS.map((h) => (
                    <option key={h.id} value={h.id}>
                      {h.name}
                    </option>
                  ))}
                  {!HARDWARE_PRESETS.some((h) => h.id === scheme.hw.id) && (
                    <option value="">{scheme.hw.name}</option>
                  )}
                </select>

                <select
                  value={MODEL_PRESETS.some((m) => m.id === scheme.model.id) ? scheme.model.id : ''}
                  onChange={(e) => {
                    const found = MODEL_PRESETS.find((m) => m.id === e.target.value);
                    if (found) {
                      updateScheme(scheme.id, (s) => ({ ...s, model: { ...found } }));
                    }
                  }}
                  className="w-full rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] text-slate-800 outline-none focus:border-blue-500"
                >
                  {MODEL_PRESETS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
                  {!MODEL_PRESETS.some((m) => m.id === scheme.model.id) && (
                    <option value="">{scheme.model.name}</option>
                  )}
                </select>

                <div className="grid grid-cols-3 gap-1.5">
                  <label className="block">
                    <span className="text-[10px] text-slate-400">TP</span>
                    <input
                      type="number"
                      min={1}
                      max={64}
                      value={scheme.workload.tpSize}
                      onChange={(e) => {
                        const v = Math.max(1, parseInt(e.target.value, 10) || 1);
                        updateScheme(scheme.id, (s) => ({
                          ...s,
                          workload: { ...s.workload, tpSize: v },
                        }));
                      }}
                      className="w-full rounded border border-slate-200 px-1.5 py-0.5 text-[11px] tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="text-[10px] text-slate-400">Batch</span>
                    <input
                      type="number"
                      min={1}
                      max={1024}
                      value={scheme.workload.batchSize}
                      onChange={(e) => {
                        const v = Math.max(1, parseInt(e.target.value, 10) || 1);
                        updateScheme(scheme.id, (s) => ({
                          ...s,
                          workload: { ...s.workload, batchSize: v },
                        }));
                      }}
                      className="w-full rounded border border-slate-200 px-1.5 py-0.5 text-[11px] tabular-nums"
                    />
                  </label>
                  <label className="block">
                    <span className="text-[10px] text-slate-400">Prec</span>
                    <select
                      value={scheme.workload.weightPrecision}
                      onChange={(e) => {
                        const wp = e.target.value as PrecisionType;
                        const cp: WorkloadConfig['computePrecision'] =
                          wp === 'fp8' ? 'fp8' : wp === 'int8' ? 'int8' : wp === 'fp4' ? 'fp4' : 'bf16';
                        updateScheme(scheme.id, (s) => ({
                          ...s,
                          workload: { ...s.workload, weightPrecision: wp, computePrecision: cp },
                        }));
                      }}
                      className="w-full rounded border border-slate-200 bg-white px-1 py-0.5 text-[11px]"
                    >
                      <option value="bf16">BF16</option>
                      <option value="fp8">FP8</option>
                      <option value="int4">W4A16</option>
                      <option value="fp4">FP4</option>
                    </select>
                  </label>
                </div>

                <label className="flex items-center justify-between gap-2 rounded-md bg-slate-50 px-2 py-1">
                  <span className="flex items-center gap-1 text-[10px] text-slate-500">
                    <DollarSign className="h-3 w-3 text-slate-400" />
                    {lang === 'zh' ? '单卡单价 ($/hr)' : 'GPU $/hr'}
                  </span>
                  <input
                    type="number"
                    min={0.05}
                    step={0.1}
                    value={scheme.hourlyCostPerGpuUsd}
                    onChange={(e) => {
                      const v = Math.max(0, parseFloat(e.target.value) || 0);
                      updateScheme(scheme.id, (s) => ({ ...s, hourlyCostPerGpuUsd: v }));
                    }}
                    className="w-16 rounded border border-slate-200 bg-white px-1.5 py-0.5 text-right text-[11px] font-medium tabular-nums"
                  />
                </label>
              </div>

              {/* Key Output Metrics */}
              <div className="mb-3 space-y-1.5 text-xs tabular-nums">
                <div className="flex items-baseline justify-between">
                  <span className="text-slate-500">{lang === 'zh' ? '百万输出成本' : '$/1M Output'}</span>
                  <span className="text-sm font-bold text-slate-900">
                    {Number.isFinite(entry.costPer1MOutputUsd)
                      ? `$${entry.costPer1MOutputUsd.toFixed(2)}`
                      : 'OOM'}
                    {idx > 0 && entry.costDeltaPctVsA !== null && (
                      <span
                        className={`ml-1 text-[10px] font-semibold ${
                          entry.costDeltaPctVsA <= 0 ? 'text-emerald-600' : 'text-rose-600'
                        }`}
                      >
                        ({entry.costDeltaPctVsA > 0 ? '+' : ''}
                        {entry.costDeltaPctVsA.toFixed(0)}%)
                      </span>
                    )}
                  </span>
                </div>
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-slate-500">{lang === 'zh' ? '总吞吐' : 'Throughput'}</span>
                  <span className="font-semibold text-slate-800">
                    {calc.vram.isOOM ? '—' : `${formatTps(calc.decode.throughputTokPerSec)} tok/s`}
                    {idx > 0 && !calc.vram.isOOM && (
                      <span className="ml-1 text-[10px] text-blue-600">
                        ({entry.throughputRatioVsA.toFixed(2)}×)
                      </span>
                    )}
                  </span>
                </div>
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-slate-500">TTFT / TPOT</span>
                  <span className="font-medium text-slate-700">
                    {formatMs(calc.prefill.stepTimeMs)} / {formatMs(calc.decode.stepTimeMs)}
                  </span>
                </div>
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-slate-500">{lang === 'zh' ? '单卡显存 (KV)' : 'VRAM (KV)'}</span>
                  <span className={calc.vram.isOOM ? 'font-semibold text-rose-600' : 'text-slate-700'}>
                    {formatGB(calc.vram.totalUsedPerGpuGB)} ({formatGB(calc.vram.kvCachePerGpuGB)})
                  </span>
                </div>
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-slate-500">{lang === 'zh' ? '集群卡数 / 时薪' : 'GPUs / $/hr'}</span>
                  <span className="text-slate-600">
                    {calc.vram.totalGpus} GPU · ${entry.hourlyClusterCostUsd.toFixed(2)}/h
                  </span>
                </div>
                {(scheme.workload.speculativeEnabled || (scheme.workload.prefixCacheHitPct ?? 0) > 0) && (
                  <div className="flex flex-wrap gap-1 pt-1">
                    {scheme.workload.speculativeEnabled && (
                      <span className="rounded bg-indigo-50 px-1.5 py-0.5 text-[10px] font-medium text-indigo-700">
                        MTP K={scheme.workload.speculativeSteps ?? 3} ({calc.speculative.speedupVsBaseline.toFixed(2)}×)
                      </span>
                    )}
                    {(scheme.workload.prefixCacheHitPct ?? 0) > 0 && (
                      <span className="rounded bg-teal-50 px-1.5 py-0.5 text-[10px] font-medium text-teal-700">
                        Prefix {scheme.workload.prefixCacheHitPct}% ({calc.prefixCache.ttftSpeedup.toFixed(1)}× TTFT)
                      </span>
                    )}
                  </div>
                )}
              </div>

              <button
                type="button"
                onClick={() => onApplyScheme(scheme.hw, scheme.model, scheme.workload)}
                className="mt-auto flex items-center justify-center gap-1 rounded-lg border border-slate-200 bg-slate-50 py-1.5 text-[11px] font-medium text-slate-700 transition hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700"
              >
                {lang === 'zh' ? '载入主计算器详查' : 'Inspect in Calculator'}
                <ArrowRight className="h-3 w-3" />
              </button>
            </div>
          );
        })}
      </div>

      {/* Visual Side-by-Side Comparison Bars */}
      <div className="grid grid-cols-1 gap-4 rounded-xl border border-slate-200 bg-slate-50/60 p-4 md:grid-cols-2">
        <div>
          <h4 className="mb-2.5 text-xs font-semibold text-slate-800">
            {lang === 'zh' ? '每百万输出 Token 成本对比 ($/1M tok，越低越省)' : 'Cost per 1M Output Tokens ($, Lower is Better)'}
          </h4>
          <div className="space-y-2">
            {summary.entries.map((entry, idx) => {
              const color = SLOT_COLORS[idx % SLOT_COLORS.length];
              const isOom = entry.calc.vram.isOOM || !Number.isFinite(entry.costPer1MOutputUsd);
              const pct = isOom ? 0 : Math.max(4, (entry.costPer1MOutputUsd / maxCost) * 100);
              return (
                <div key={entry.scheme.id} className="space-y-1 text-[11px]">
                  <div className="flex justify-between tabular-nums">
                    <span className="truncate font-medium text-slate-700">{entry.scheme.label}</span>
                    <span className="font-semibold text-slate-900">
                      {isOom ? 'OOM' : `$${entry.costPer1MOutputUsd.toFixed(2)} / 1M`}
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-white ring-1 ring-slate-200/80">
                    <div
                      style={{ width: `${pct}%` }}
                      className={`h-full rounded-full transition-all duration-300 ${
                        isOom ? 'bg-rose-300' : color.bar
                      }`}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div>
          <h4 className="mb-2.5 text-xs font-semibold text-slate-800">
            {lang === 'zh' ? '集群总 Decode 吞吐对比 (tok/s，越高越快)' : 'Cluster Decode Throughput (tok/s, Higher is Better)'}
          </h4>
          <div className="space-y-2">
            {summary.entries.map((entry, idx) => {
              const color = SLOT_COLORS[idx % SLOT_COLORS.length];
              const isOom = entry.calc.vram.isOOM;
              const pct = isOom
                ? 0
                : Math.max(4, (entry.calc.decode.throughputTokPerSec / maxThroughput) * 100);
              return (
                <div key={entry.scheme.id} className="space-y-1 text-[11px]">
                  <div className="flex justify-between tabular-nums">
                    <span className="truncate font-medium text-slate-700">{entry.scheme.label}</span>
                    <span className="font-semibold text-slate-900">
                      {isOom ? 'OOM' : `${formatTps(entry.calc.decode.throughputTokPerSec)} tok/s`}
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-white ring-1 ring-slate-200/80">
                    <div
                      style={{ width: `${pct}%` }}
                      className={`h-full rounded-full transition-all duration-300 ${
                        isOom ? 'bg-rose-300' : color.bar
                      }`}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
