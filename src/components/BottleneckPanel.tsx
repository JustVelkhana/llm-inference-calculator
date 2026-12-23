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
        badge: 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300',
        bar: 'bg-cyan-500',
      };
    case 'memory_weights':
      return {
        badge: 'border-amber-500/40 bg-amber-500/15 text-amber-300',
        bar: 'bg-amber-500',
      };
    case 'memory_kv':
      return {
        badge: 'border-rose-500/40 bg-rose-500/15 text-rose-300',
        bar: 'bg-rose-500',
      };
    case 'balanced':
      return {
        badge: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300',
        bar: 'bg-emerald-500',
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
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-sm font-semibold text-slate-100">{title}</h4>
          <p className="text-[11px] text-slate-400 tabular-nums">
            AI = <strong className="text-slate-200">{phase.arithmeticIntensity.toFixed(1)}</strong> FLOPs/B vs{' '}
            {t.ridgePoint} <strong className="text-slate-200">{phase.ridgePoint.toFixed(1)}</strong> FLOPs/B
          </p>
        </div>
        <span className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${style.badge}`}>
          {getBottleneckLabel(phase.bottleneck, lang)}
        </span>
      </div>

      {/* HBM Traffic Split: Weights vs KV Cache */}
      <div className="mb-4">
        <div className="mb-1 flex items-center justify-between text-[11px]">
          <span className="text-slate-400">{t.hbmTrafficSplit}</span>
          <span className="font-medium text-slate-300 tabular-nums">
            {formatBytes(phase.totalBytesPerGpu)} / {lang === 'zh' ? '卡·步' : 'GPU·step'}
          </span>
        </div>
        <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-950 ring-1 ring-slate-800">
          <div
            style={{ width: `${phase.weightTrafficSharePct}%` }}
            className="bg-amber-400 transition-all duration-300"
            title={`${t.readWeights}: ${phase.weightTrafficSharePct.toFixed(1)}%`}
          />
          <div
            style={{ width: `${phase.kvTrafficSharePct}%` }}
            className="bg-rose-400 transition-all duration-300"
            title={`${t.rwKvCache}: ${phase.kvTrafficSharePct.toFixed(1)}%`}
          />
          <div
            style={{ width: `${actTrafficShare}%` }}
            className="bg-violet-400 transition-all duration-300"
            title={`${t.actTraffic}: ${actTrafficShare.toFixed(1)}%`}
          />
        </div>
        <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px] tabular-nums">
          <span className="flex items-center gap-1 text-amber-300">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            {t.readWeights}: {formatBytes(phase.weightBytesPerGpu)} ({phase.weightTrafficSharePct.toFixed(1)}%)
          </span>
          <span className="flex items-center gap-1 text-rose-300">
            <span className="h-2 w-2 rounded-full bg-rose-400" />
            {t.rwKvCache}: {formatBytes(phase.kvBytesPerGpu)} ({phase.kvTrafficSharePct.toFixed(1)}%)
          </span>
        </div>
      </div>

      {/* Time Split Bars: Compute vs Memory vs TP Comm */}
      <div className="mb-3 space-y-2">
        <div className="text-[11px] text-slate-400">{t.timeSplit}</div>

        <div>
          <div className="mb-0.5 flex justify-between text-[11px] tabular-nums">
            <span className="text-cyan-300">{t.computeTime}</span>
            <span className="text-slate-200">{formatMs(phase.computeTimeMs)}</span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-950">
            <div
              style={{ width: `${(phase.computeTimeMs / maxTime) * 100}%` }}
              className="h-full rounded-full bg-cyan-500 transition-all duration-300"
            />
          </div>
        </div>

        <div>
          <div className="mb-0.5 flex justify-between text-[11px] tabular-nums">
            <span className="text-amber-300">{t.memoryTime}</span>
            <span className="text-slate-200">{formatMs(phase.memoryTimeMs)}</span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-950">
            <div
              style={{ width: `${(phase.memoryTimeMs / maxTime) * 100}%` }}
              className="h-full rounded-full bg-amber-500 transition-all duration-300"
            />
          </div>
        </div>

        {phase.commTimeMs > 0 && (
          <div>
            <div className="mb-0.5 flex justify-between text-[11px] tabular-nums">
              <span className="text-indigo-300">{t.commTime}</span>
              <span className="text-slate-200">{formatMs(phase.commTimeMs)}</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-950">
              <div
                style={{ width: `${(phase.commTimeMs / maxTime) * 100}%` }}
                className="h-full rounded-full bg-indigo-500 transition-all duration-300"
              />
            </div>
          </div>
        )}
      </div>

      {/* Bottom Summary Metrics */}
      <div className="grid grid-cols-3 gap-2 border-t border-slate-800/80 pt-3 text-[11px] tabular-nums">
        <div>
          <div className="text-slate-500">{latencyLabel}</div>
          <div className="text-sm font-semibold text-slate-100">{formatMs(phase.stepTimeMs)}</div>
        </div>
        <div>
          <div className="text-slate-500">FLOPs / GPU</div>
          <div className="text-sm font-semibold text-slate-100">
            {formatFlops(phase.totalFlopsPerGpu)}
          </div>
          <div className="text-[10px] text-slate-500">
            Attn {((phase.attentionFlopsPerGpu / Math.max(1, phase.totalFlopsPerGpu)) * 100).toFixed(0)}%
          </div>
        </div>
        <div>
          <div className="text-slate-500">
            {phase.phase === 'decode' ? t.decodeTps : t.prefillTps}
          </div>
          <div className="text-sm font-semibold text-emerald-300">
            {formatTps(phase.throughputTokPerSec)} <span className="text-[10px] font-normal">tok/s</span>
          </div>
          {model.isMoE && phase.phase === 'decode' && (
            <div className="text-[10px] text-slate-400">
              MoE: {phase.expectedActiveExperts.toFixed(1)}/{model.numRoutedExperts}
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
        title={lang === 'zh' ? `Decode 阶段 (单步生成 B 个 Token @ S=${result.decodeContextLen.toLocaleString()})` : `Decode Phase (1 Step @ Context=${result.decodeContextLen.toLocaleString()})`}
        latencyLabel={t.tpotLabel}
      />
      <PhaseCard
        phase={result.prefill}
        model={model}
        lang={lang}
        title={lang === 'zh' ? 'Prefill 阶段 (首字计算 B × S_in)' : 'Prefill Phase (Prompt Processing)'}
        latencyLabel={t.ttftLabel}
      />
    </div>
  );
};
