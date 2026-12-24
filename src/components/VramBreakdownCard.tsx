import React from 'react';
import { CalculationResult, ModelSpec, WorkloadConfig } from '../engine/types';
import { Lang, TEXT } from '../i18n';
import { formatBytes, formatGB } from '../utils/format';

interface VramBreakdownCardProps {
  result: CalculationResult;
  model: ModelSpec;
  workload: WorkloadConfig;
  lang: Lang;
}

export const VramBreakdownCard: React.FC<VramBreakdownCardProps> = ({
  result,
  model,
  workload,
  lang,
}) => {
  const t = TEXT[lang];
  const { vram } = result;
  const maxBar = Math.max(vram.vramLimitPerGpuGB, vram.totalUsedPerGpuGB, 0.1);

  const segments = [
    {
      key: 'weights',
      label: t.weights,
      gb: vram.weightsPerGpuGB,
      pctOfLimit: (vram.weightsPerGpuGB / vram.vramLimitPerGpuGB) * 100,
      barPct: (vram.weightsPerGpuGB / maxBar) * 100,
      color: 'bg-blue-600',
      dot: 'bg-blue-600',
    },
    {
      key: 'kv',
      label: t.kvCache,
      gb: vram.kvCachePerGpuGB,
      pctOfLimit: (vram.kvCachePerGpuGB / vram.vramLimitPerGpuGB) * 100,
      barPct: (vram.kvCachePerGpuGB / maxBar) * 100,
      color: 'bg-amber-500',
      dot: 'bg-amber-500',
    },
    {
      key: 'act',
      label: t.activations,
      gb: vram.activationsPerGpuGB,
      pctOfLimit: (vram.activationsPerGpuGB / vram.vramLimitPerGpuGB) * 100,
      barPct: (vram.activationsPerGpuGB / maxBar) * 100,
      color: 'bg-violet-500',
      dot: 'bg-violet-500',
    },
    {
      key: 'overhead',
      label: t.overhead,
      gb: vram.runtimeOverheadGB,
      pctOfLimit: (vram.runtimeOverheadGB / vram.vramLimitPerGpuGB) * 100,
      barPct: (vram.runtimeOverheadGB / maxBar) * 100,
      color: 'bg-slate-400',
      dot: 'bg-slate-400',
    },
  ];

  const limitLinePct = (vram.vramLimitPerGpuGB / maxBar) * 100;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <h3 className="text-sm font-semibold text-slate-900">{t.vramTitle}</h3>
          <span className="text-xs text-slate-400 tabular-nums">
            {vram.totalGpus} {t.gpusUnit}
          </span>
        </div>
        <span
          className={`rounded-full border px-2.5 py-0.5 text-xs font-medium tabular-nums ${
            vram.isOOM
              ? 'border-rose-200 bg-rose-50 text-rose-700'
              : 'border-emerald-200 bg-emerald-50 text-emerald-700'
          }`}
        >
          {formatGB(vram.totalUsedPerGpuGB)} / {vram.vramLimitPerGpuGB} GB ({vram.utilizationPct.toFixed(1)}%)
        </span>
      </div>

      {/* Stacked Bar */}
      <div className="relative mb-4">
        <div className="flex h-3.5 w-full overflow-hidden rounded-full bg-slate-100">
          {segments.map((seg) => (
            <div
              key={seg.key}
              style={{ width: `${Math.max(0, seg.barPct)}%` }}
              className={`${seg.color} transition-all duration-300`}
              title={`${seg.label}: ${formatGB(seg.gb)} (${seg.pctOfLimit.toFixed(1)}%)`}
            />
          ))}
        </div>
        {vram.isOOM && (
          <div
            style={{ left: `${limitLinePct}%` }}
            className="pointer-events-none absolute -top-0.5 -bottom-0.5 w-0.5 bg-rose-600"
            title={`VRAM Limit: ${vram.vramLimitPerGpuGB} GB`}
          />
        )}
      </div>

      {/* Inline Legend Strip */}
      <div className="mb-4 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs tabular-nums">
        {segments.map((seg) => (
          <div key={seg.key} className="flex items-center gap-1.5">
            <span className={`h-2 w-2 rounded-full ${seg.dot}`} />
            <span className="text-slate-500">{seg.label}</span>
            <span className="font-semibold text-slate-900">{formatGB(seg.gb)}</span>
            <span className="text-slate-400">({seg.pctOfLimit.toFixed(0)}%)</span>
          </div>
        ))}
        <div className="flex items-center gap-1.5">
          <span
            className={`h-2 w-2 rounded-full ${vram.isOOM ? 'bg-rose-500' : 'bg-emerald-500'}`}
          />
          <span className="text-slate-500">{vram.isOOM ? 'OOM' : t.freeSpace}</span>
          <span className={`font-semibold ${vram.isOOM ? 'text-rose-600' : 'text-emerald-700'}`}>
            {vram.freePerGpuGB >= 0
              ? formatGB(vram.freePerGpuGB)
              : `-${formatGB(Math.abs(vram.freePerGpuGB))}`}
          </span>
        </div>
      </div>

      {/* Compact KV Cache Row */}
      <div className="grid grid-cols-2 gap-3 border-t border-slate-100 pt-3.5 text-xs sm:grid-cols-4">
        <div>
          <div className="text-slate-400">{t.perTokenKv}</div>
          <div className="mt-0.5 font-semibold text-slate-900 tabular-nums">
            {formatBytes(vram.kvPerTokenBytes)}
            <span className="ml-1 font-normal text-slate-400">
              ({model.attentionType.toUpperCase()} {workload.kvPrecision.toUpperCase()})
            </span>
          </div>
        </div>
        <div>
          <div className="text-slate-400">{t.perReqKv}</div>
          <div className="mt-0.5 font-semibold text-slate-900 tabular-nums">
            {vram.kvPerRequestMB >= 1024
              ? `${(vram.kvPerRequestMB / 1024).toFixed(2)} GB`
              : `${vram.kvPerRequestMB.toFixed(1)} MB`}
          </div>
        </div>
        <div>
          <div className="text-slate-400">{t.maxBatchFit}</div>
          <div className="mt-0.5 font-semibold text-slate-900 tabular-nums">
            {vram.maxBatchSizeFit > 0 ? vram.maxBatchSizeFit.toLocaleString() : '0 (OOM)'}
          </div>
        </div>
        <div>
          <div className="text-slate-400">{t.maxCtxFit}</div>
          <div className="mt-0.5 font-semibold text-slate-900 tabular-nums">
            {vram.maxContextLenFit > 0
              ? vram.maxContextLenFit >= 1024
                ? `${(vram.maxContextLenFit / 1024).toFixed(1)}K`
                : vram.maxContextLenFit.toLocaleString()
              : '0 (OOM)'}
          </div>
        </div>
      </div>
    </div>
  );
};
