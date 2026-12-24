import React from 'react';
import { BottleneckType, CalculationResult, ModelSpec, PhaseMetrics } from '../engine/types';
import { Lang, TEXT } from '../i18n';
import { formatBytes, formatFlops, formatMs, formatTps } from '../utils/format';

interface BottleneckPanelProps {
  result: CalculationResult;
  model: ModelSpec;
  lang: Lang;
}

export function getBottleneckStyle(bn: BottleneckType) {
  switch (bn) {
    case 'compute':
      return {
        badge: 'border-blue-200 bg-blue-50 text-blue-700',
        bar: 'bg-blue-600',
      };
    case 'memory_weights':
      return {
        badge: 'border-amber-200 bg-amber-50 text-amber-800',
        bar: 'bg-amber-500',
      };
    case 'memory_kv':
      return {
        badge: 'border-rose-200 bg-rose-50 text-rose-700',
        bar: 'bg-rose-500',
      };
    case 'balanced':
      return {
        badge: 'border-emerald-200 bg-emerald-50 text-emerald-700',
        bar: 'bg-emerald-600',
      };
  }
}

export function getBottleneckLabel(bn: BottleneckType, lang: Lang): string {
  const t = TEXT[lang];
  switch (bn) {
    case 'compute':
      return t.bnCompute;
    case 'memory_weights':
      return t.bnWeights;
    case 'memory_kv':
      return t.bnKv;
    case 'balanced':
      return t.bnBalanced;
  }
}

const PhaseCard: React.FC<{
  phase: PhaseMetrics;
  model: ModelSpec;
  lang: Lang;
  title: string;
  latencyLabel: string;
}> = ({ phase, model, lang, title, latencyLabel }) => {
  const t = TEXT[lang];
  const style = getBottleneckStyle(phase.bottleneck);
  const actTrafficShare = Math.max(0, 100 - phase.weightTrafficSharePct - phase.kvTrafficSharePct);
  const maxTime = Math.max(phase.computeTimeMs, phase.memoryTimeMs, phase.commTimeMs, 1e-6);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
          <p className="text-xs text-slate-500 tabular-nums">
            AI <strong className="text-slate-900">{phase.arithmeticIntensity.toFixed(1)}</strong> vs{' '}
            {t.ridgePoint} <strong className="text-slate-900">{phase.ridgePoint.toFixed(1)}</strong> FLOPs/B
          </p>
        </div>
        <span className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${style.badge}`}>
          {getBottleneckLabel(phase.bottleneck, lang)}
        </span>
      </div>

      {/* HBM Traffic Split */}
      <div className="mb-4">
        <div className="mb-1.5 flex items-center justify-between text-xs">
          <span className="text-slate-500">{t.hbmTrafficSplit}</span>
          <span className="font-medium text-slate-700 tabular-nums">
            {formatBytes(phase.totalBytesPerGpu)}
          </span>
        </div>
        <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
          <div
            style={{ width: `${phase.weightTrafficSharePct}%` }}
            className="bg-amber-500 transition-all duration-300"
          />
          <div
            style={{ width: `${phase.kvTrafficSharePct}%` }}
            className="bg-rose-500 transition-all duration-300"
          />
          <div
            style={{ width: `${actTrafficShare}%` }}
            className="bg-violet-400 transition-all duration-300"
          />
        </div>
        <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-xs tabular-nums">
          <span className="flex items-center gap-1.5 text-slate-600">
            <span className="h-2 w-2 rounded-full bg-amber-500" />
            {t.readWeights} <strong className="text-slate-900">{phase.weightTrafficSharePct.toFixed(1)}%</strong> ({formatBytes(phase.weightBytesPerGpu)})
          </span>
          <span className="flex items-center gap-1.5 text-slate-600">
            <span className="h-2 w-2 rounded-full bg-rose-500" />
            {t.rwKvCache} <strong className="text-slate-900">{phase.kvTrafficSharePct.toFixed(1)}%</strong> ({formatBytes(phase.kvBytesPerGpu)})
          </span>
        </div>
      </div>

      {/* Time Split Bars */}
      <div className="mb-4 space-y-2">
        <div>
          <div className="mb-0.5 flex justify-between text-xs tabular-nums">
            <span className="text-slate-600">{t.computeTime}</span>
            <span className="font-medium text-slate-900">{formatMs(phase.computeTimeMs)}</span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
            <div
              style={{ width: `${(phase.computeTimeMs / maxTime) * 100}%` }}
              className="h-full rounded-full bg-blue-600 transition-all duration-300"
            />
          </div>
        </div>

        <div>
          <div className="mb-0.5 flex justify-between text-xs tabular-nums">
            <span className="text-slate-600">{t.memoryTime}</span>
            <span className="font-medium text-slate-900">{formatMs(phase.memoryTimeMs)}</span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
            <div
              style={{ width: `${(phase.memoryTimeMs / maxTime) * 100}%` }}
              className="h-full rounded-full bg-amber-500 transition-all duration-300"
            />
          </div>
        </div>

        {phase.commTimeMs > 0 && (
          <div>
            <div className="mb-0.5 flex justify-between text-xs tabular-nums">
              <span className="text-slate-600">{t.commTime}</span>
              <span className="font-medium text-slate-900">{formatMs(phase.commTimeMs)}</span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                style={{ width: `${(phase.commTimeMs / maxTime) * 100}%` }}
                className="h-full rounded-full bg-indigo-500 transition-all duration-300"
              />
            </div>
          </div>
        )}
      </div>

      {/* Summary Footer */}
      <div className="grid grid-cols-3 gap-2 border-t border-slate-100 pt-3 text-xs tabular-nums">
        <div>
          <div className="text-slate-400">{latencyLabel}</div>
          <div className="mt-0.5 font-semibold text-slate-900">{formatMs(phase.stepTimeMs)}</div>
        </div>
        <div>
          <div className="text-slate-400">FLOPs / GPU</div>
          <div className="mt-0.5 font-semibold text-slate-900">
            {formatFlops(phase.totalFlopsPerGpu)}
          </div>
        </div>
        <div>
          <div className="text-slate-400">
            {phase.phase === 'decode' ? t.decodeTps : t.prefillTps}
          </div>
          <div className="mt-0.5 font-semibold text-emerald-700">
            {formatTps(phase.throughputTokPerSec)} tok/s
          </div>
          {model.isMoE && phase.phase === 'decode' && (
            <div className="text-[11px] text-slate-400">
              MoE {phase.expectedActiveExperts.toFixed(1)}/{model.numRoutedExperts}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export const BottleneckPanel: React.FC<BottleneckPanelProps> = ({ result, model, lang }) => {
  const t = TEXT[lang];
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      <PhaseCard
        phase={result.decode}
        model={model}
        lang={lang}
        title={lang === 'zh' ? `Decode 阶段 (S=${result.decodeContextLen.toLocaleString()})` : `Decode Phase (S=${result.decodeContextLen.toLocaleString()})`}
        latencyLabel={t.tpotLabel}
      />
      <PhaseCard
        phase={result.prefill}
        model={model}
        lang={lang}
        title={lang === 'zh' ? 'Prefill 阶段 (首字计算)' : 'Prefill Phase (Prompt)'}
        latencyLabel={t.ttftLabel}
      />
    </div>
  );
};
