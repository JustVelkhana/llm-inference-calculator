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
      color: 'bg-cyan-500',
      dot: 'bg-cyan-400',
    },
    {
      key: 'kv',
      label: t.kvCache,
      gb: vram.kvCachePerGpuGB,
      pctOfLimit: (vram.kvCachePerGpuGB / vram.vramLimitPerGpuGB) * 100,
      barPct: (vram.kvCachePerGpuGB / maxBar) * 100,
      color: 'bg-amber-500',
      dot: 'bg-amber-400',
    },
    {
      key: 'act',
      label: t.activations,
      gb: vram.activationsPerGpuGB,
      pctOfLimit: (vram.activationsPerGpuGB / vram.vramLimitPerGpuGB) * 100,
      barPct: (vram.activationsPerGpuGB / maxBar) * 100,
      color: 'bg-violet-500',
      dot: 'bg-violet-400',
    },
    {
      key: 'overhead',
      label: t.overhead,
      gb: vram.runtimeOverheadGB,
      pctOfLimit: (vram.runtimeOverheadGB / vram.vramLimitPerGpuGB) * 100,
      barPct: (vram.runtimeOverheadGB / maxBar) * 100,
      color: 'bg-slate-500',
      dot: 'bg-slate-400',
    },
  ];

  const limitLinePct = (vram.vramLimitPerGpuGB / maxBar) * 100;

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-100">{t.vramTitle}</h3>
        <span
          className={`rounded-full px-2.5 py-0.5 text-xs font-semibold tabular-nums ${
            vram.isOOM
              ? 'border border-rose-500/40 bg-rose-500/15 text-rose-300'
              : 'border border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
          }`}
        >
          {vram.isOOM ? t.oomAlert : t.healthy} · {vram.utilizationPct.toFixed(1)}%
        </span>
      </div>

      {/* Stacked Bar */}
      <div className="relative mb-4">
        <div className="flex h-6 w-full overflow-hidden rounded-lg bg-slate-950 ring-1 ring-slate-800">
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
            className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-rose-400 shadow-[0_0_8px_#fb7185]"
            title={`VRAM Limit: ${vram.vramLimitPerGpuGB} GB`}
          />
        )}
        <div className="mt-1.5 flex justify-between text-[11px] text-slate-400 tabular-nums">
          <span>0 GB</span>
          <span>
            {lang === 'zh' ? '单卡已用' : 'Used'}:{' '}
            <strong className={vram.isOOM ? 'text-rose-400' : 'text-slate-200'}>
              {formatGB(vram.totalUsedPerGpuGB)}
            </strong>{' '}
            / {vram.vramLimitPerGpuGB} GB ({vram.totalGpus} {t.gpusUnit})
          </span>
        </div>
      </div>

      {/* Breakdown Grid */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
        {segments.map((seg) => (
          <div
            key={seg.key}
            className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-2.5"
          >
            <div className="mb-1 flex items-center gap-1.5 text-[11px] text-slate-400">
              <span className={`h-2 w-2 rounded-full ${seg.dot}`} />
              <span className="truncate">{seg.label}</span>
            </div>
            <div className="text-sm font-semibold text-slate-100 tabular-nums">
              {formatGB(seg.gb)}
            </div>
            <div className="text-[11px] text-slate-500 tabular-nums">
              {seg.pctOfLimit.toFixed(1)}%
            </div>
          </div>
        ))}
        <div className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-2.5">
          <div className="mb-1 flex items-center gap-1.5 text-[11px] text-slate-400">
            <span
              className={`h-2 w-2 rounded-full ${vram.isOOM ? 'bg-rose-500' : 'bg-emerald-500'}`}
            />
            <span className="truncate">{vram.isOOM ? 'OOM' : t.freeSpace}</span>
          </div>
          <div
            className={`text-sm font-semibold tabular-nums ${
              vram.isOOM ? 'text-rose-400' : 'text-emerald-400'
            }`}
          >
            {vram.freePerGpuGB >= 0
              ? formatGB(vram.freePerGpuGB)
              : `-${formatGB(Math.abs(vram.freePerGpuGB))}`}
          </div>
          <div className="text-[11px] text-slate-500 tabular-nums">
            {((vram.freePerGpuGB / vram.vramLimitPerGpuGB) * 100).toFixed(1)}%
          </div>
        </div>
      </div>

      {/* KV Cache Deep-Dive Strip */}
      <div className="mt-3 grid grid-cols-2 gap-2 rounded-lg border border-amber-500/20 bg-amber-500/5 p-3 sm:grid-cols-4">
        <div>
          <div className="text-[11px] text-amber-200/70">{t.perTokenKv} ({t.clusterTotal})</div>
          <div className="text-sm font-semibold text-amber-300 tabular-nums">
            {formatBytes(vram.kvPerTokenBytes)}
          </div>
          <div className="text-[10px] text-slate-400">
            {model.attentionType === 'mla' ? 'MLA Latent' : `GQA n_kv=${model.numKeyValueHeads}`} · {workload.kvPrecision.toUpperCase()}
          </div>
        </div>
        <div>
          <div className="text-[11px] text-amber-200/70">{t.perReqKv} (S={result.totalSeqLen.toLocaleString()})</div>
          <div className="text-sm font-semibold text-amber-300 tabular-nums">
            {vram.kvPerRequestMB >= 1024
              ? `${(vram.kvPerRequestMB / 1024).toFixed(2)} GB`
              : `${vram.kvPerRequestMB.toFixed(1)} MB`}
          </div>
          <div className="text-[10px] text-slate-400">
            {t.clusterTotal}: {formatGB(vram.kvCacheTotalGB)}
          </div>
        </div>
        <div>
          <div className="text-[11px] text-slate-400">{t.maxBatchFit}</div>
          <div className="text-sm font-semibold text-slate-100 tabular-nums">
            {vram.maxBatchSizeFit > 0 ? vram.maxBatchSizeFit.toLocaleString() : '0 (OOM)'}
          </div>
          <div className="text-[10px] text-slate-500">
            @ S={result.totalSeqLen.toLocaleString()}
          </div>
        </div>
        <div>
          <div className="text-[11px] text-slate-400">{t.maxCtxFit}</div>
          <div className="text-sm font-semibold text-slate-100 tabular-nums">
            {vram.maxContextLenFit > 0
              ? vram.maxContextLenFit >= 1024
                ? `${(vram.maxContextLenFit / 1024).toFixed(1)}K`
                : vram.maxContextLenFit.toLocaleString()
              : '0 (OOM)'}
          </div>
          <div className="text-[10px] text-slate-500">@ B={workload.batchSize}</div>
        </div>
      </div>
    </div>
  );
};
