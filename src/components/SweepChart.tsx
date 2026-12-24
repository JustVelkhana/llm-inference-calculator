import React, { useState } from 'react';
import { BatchSweepPoint, CalculationResult, SeqSweepPoint } from '../engine/types';
import { Lang, TEXT } from '../i18n';
import { formatGB, formatMs, formatTps } from '../utils/format';

interface SweepChartProps {
  result: CalculationResult;
  batchSweep: BatchSweepPoint[];
  seqSweep: SeqSweepPoint[];
  currentBatch: number;
  lang: Lang;
}

export const SweepChart: React.FC<SweepChartProps> = ({
  result,
  batchSweep,
  seqSweep,
  currentBatch,
  lang,
}) => {
  const t = TEXT[lang];
  const [tab, setTab] = useState<'batch' | 'seq'>('batch');
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 680;
  const height = 250;
  const pad = { top: 24, right: 56, bottom: 38, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const SubTabs = (
    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
      <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
        <button
          type="button"
          onClick={() => { setTab('batch'); setHoverIdx(null); }}
          className={`rounded-md px-2.5 py-1 font-medium transition ${
            tab === 'batch' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500 hover:text-slate-800'
          }`}
        >
          {t.sweepBatchTab}
        </button>
        <button
          type="button"
          onClick={() => { setTab('seq'); setHoverIdx(null); }}
          className={`rounded-md px-2.5 py-1 font-medium transition ${
            tab === 'seq' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500 hover:text-slate-800'
          }`}
        >
          {t.sweepSeqTab}
        </button>
      </div>
    </div>
  );

  if (tab === 'batch') {
    const maxTps = Math.max(...batchSweep.map((p) => p.throughputTokPerSec), 1) * 1.12;
    const maxTpot = Math.max(...batchSweep.map((p) => p.tpotMs), 1) * 1.15;
    const xStep = batchSweep.length > 1 ? plotW / (batchSweep.length - 1) : plotW;

    const getX = (i: number) => pad.left + i * xStep;
    const getYTps = (v: number) => pad.top + plotH - (v / maxTps) * plotH;
    const getYTpot = (v: number) => pad.top + plotH - (v / maxTpot) * plotH;

    const tpsPath = batchSweep
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${getYTps(p.throughputTokPerSec).toFixed(1)}`)
      .join(' ');
    const tpotPath = batchSweep
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${getYTpot(p.tpotMs).toFixed(1)}`)
      .join(' ');

    const hovered = hoverIdx !== null ? batchSweep[hoverIdx] : null;

    return (
      <div>
        {SubTabs}
        <div className="mb-2 flex flex-wrap items-center gap-4 text-xs text-slate-500">
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-3.5 bg-emerald-600" />
            {t.decodeTps} (tok/s)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-0.5 w-3.5 bg-amber-500" />
            TPOT (ms)
          </span>
          <span className="flex items-center gap-1.5 text-rose-600">
            <span className="h-2 w-2 rounded-full border border-rose-500 bg-white" />
            {lang === 'zh' ? '空心红点 = OOM' : 'Hollow Red = OOM'}
          </span>
        </div>

        <div className="overflow-x-auto">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="h-auto w-full min-w-[460px] select-none"
            onMouseLeave={() => setHoverIdx(null)}
          >
            {[0, 0.25, 0.5, 0.75, 1].map((f) => {
              const y = pad.top + plotH * (1 - f);
              return (
                <g key={f}>
                  <line x1={pad.left} y1={y} x2={pad.left + plotW} y2={y} stroke="#f1f5f9" strokeWidth="1" />
                  <text x={pad.left - 8} y={y + 3} textAnchor="end" className="fill-emerald-700 text-[9.5px]">
                    {formatTps(maxTps * f)}
                  </text>
                  <text x={pad.left + plotW + 8} y={y + 3} textAnchor="start" className="fill-amber-700 text-[9.5px]">
                    {(maxTpot * f).toFixed(0)}ms
                  </text>
                </g>
              );
            })}

            <path d={tpsPath} fill="none" stroke="#059669" strokeWidth="2.2" />
            <path d={tpotPath} fill="none" stroke="#d97706" strokeWidth="1.8" strokeDasharray="4 3" />

            {batchSweep.map((p, i) => {
              const cx = getX(i);
              const cyTps = getYTps(p.throughputTokPerSec);
              const cyTpot = getYTpot(p.tpotMs);
              const isCurrent = p.batchSize === currentBatch;
              const showLabel = batchSweep.length <= 12 || i % 2 === 0 || isCurrent;
              return (
                <g key={p.batchSize}>
                  {isCurrent && (
                    <line
                      x1={cx}
                      y1={pad.top}
                      x2={cx}
                      y2={pad.top + plotH}
                      stroke="#2563eb"
                      strokeWidth="1"
                      strokeDasharray="3 3"
                    />
                  )}
                  <circle
                    cx={cx}
                    cy={cyTps}
                    r={isCurrent ? 5 : 3.2}
                    fill={p.isOOM ? '#ffffff' : '#059669'}
                    stroke={p.isOOM ? '#e11d48' : '#ffffff'}
                    strokeWidth="1.6"
                  />
                  <circle cx={cx} cy={cyTpot} r={isCurrent ? 4 : 2.5} fill="#d97706" />
                  {showLabel && (
                    <text
                      x={cx}
                      y={pad.top + plotH + 16}
                      textAnchor="middle"
                      className={`text-[9.5px] ${isCurrent ? 'fill-blue-700 font-bold' : 'fill-slate-400'}`}
                    >
                      {p.batchSize}
                    </text>
                  )}
                  <rect
                    x={cx - xStep / 2}
                    y={pad.top}
                    width={xStep}
                    height={plotH}
                    fill="transparent"
                    className="cursor-crosshair"
                    onMouseEnter={() => setHoverIdx(i)}
                  />
                </g>
              );
            })}

            <text x={pad.left + plotW / 2} y={height - 4} textAnchor="middle" className="fill-slate-500 text-[10.5px]">
              Batch Size (B)
            </text>

            {hovered && hoverIdx !== null && (
              <g
                transform={`translate(${Math.min(width - 210, Math.max(pad.left + 8, getX(hoverIdx) + 10))}, ${pad.top + 4})`}
              >
                <rect width="198" height="64" rx="8" fill="#ffffff" stroke="#cbd5e1" strokeWidth="1" />
                <text x="10" y="16" className="fill-slate-900 text-[10px] font-semibold">
                  Batch = {hovered.batchSize} {hovered.isOOM ? '· OOM!' : `· ${hovered.bottleneck === 'compute' ? 'Compute' : 'Memory'}`}
                </text>
                <text x="10" y="31" className="fill-emerald-700 text-[10px]">
                  {t.decodeTps}: {formatTps(hovered.throughputTokPerSec)} tok/s ({hovered.perUserTokPerSec.toFixed(1)}/u)
                </text>
                <text x="10" y="45" className="fill-amber-700 text-[10px]">
                  TPOT: {formatMs(hovered.tpotMs)} · AI: {hovered.decodeAI.toFixed(1)}
                </text>
                <text x="10" y="58" className="fill-slate-500 text-[9.5px]">
                  VRAM: {formatGB(hovered.vramUsedGB)} (KV {formatGB(hovered.kvCacheGB)})
                </text>
              </g>
            )}
          </svg>
        </div>
      </div>
    );
  }

  // Context Length Sweep
  const maxVram = Math.max(...seqSweep.map((p) => p.vramUsedGB), result.vram.vramLimitPerGpuGB * 1.1);
  const xStep = seqSweep.length > 1 ? plotW / (seqSweep.length - 1) : plotW;
  const getX = (i: number) => pad.left + i * xStep;
  const getYPct = (pct: number) => pad.top + plotH - (pct / 100) * plotH;
  const getYVram = (gb: number) => pad.top + plotH - (gb / maxVram) * plotH;

  const kvSharePath = seqSweep
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${getYPct(p.kvTrafficSharePct).toFixed(1)}`)
    .join(' ');
  const wtSharePath = seqSweep
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${getYPct(p.weightTrafficSharePct).toFixed(1)}`)
    .join(' ');
  const vramPath = seqSweep
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${getX(i).toFixed(1)} ${getYVram(p.vramUsedGB).toFixed(1)}`)
    .join(' ');

  const hovered = hoverIdx !== null ? seqSweep[hoverIdx] : null;
  const limitY = getYVram(result.vram.vramLimitPerGpuGB);

  return (
    <div>
      {SubTabs}
      <div className="mb-2 flex flex-wrap items-center gap-4 text-xs text-slate-500">
        <span className="flex items-center gap-1.5">
          <span className="h-0.5 w-3.5 bg-rose-600" />
          {lang === 'zh' ? 'KV 访存占比 %' : 'KV Traffic Share %'}
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-0.5 w-3.5 bg-amber-500" />
          {lang === 'zh' ? '读权重占比 %' : 'Weight Traffic Share %'}
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-0.5 w-3.5 bg-blue-600" />
          {lang === 'zh' ? '单卡显存 GB' : 'VRAM / GPU GB'}
        </span>
      </div>

      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-auto w-full min-w-[460px] select-none"
          onMouseLeave={() => setHoverIdx(null)}
        >
          {[0, 25, 50, 75, 100].map((pct) => {
            const y = getYPct(pct);
            return (
              <g key={pct}>
                <line x1={pad.left} y1={y} x2={pad.left + plotW} y2={y} stroke="#f1f5f9" strokeWidth="1" />
                <text x={pad.left - 8} y={y + 3} textAnchor="end" className="fill-slate-400 text-[9.5px]">
                  {pct}%
                </text>
                <text x={pad.left + plotW + 8} y={y + 3} textAnchor="start" className="fill-blue-700 text-[9.5px]">
                  {((maxVram * pct) / 100).toFixed(0)}G
                </text>
              </g>
            );
          })}

          <line
            x1={pad.left}
            y1={limitY}
            x2={pad.left + plotW}
            y2={limitY}
            stroke="#e11d48"
            strokeWidth="1"
            strokeDasharray="4 4"
            opacity="0.7"
          />
          <text x={pad.left + plotW - 4} y={limitY - 4} textAnchor="end" className="fill-rose-600 text-[9px] font-medium">
            VRAM {result.vram.vramLimitPerGpuGB}GB
          </text>

          <path d={wtSharePath} fill="none" stroke="#d97706" strokeWidth="2" />
          <path d={kvSharePath} fill="none" stroke="#e11d48" strokeWidth="2.2" />
          <path d={vramPath} fill="none" stroke="#2563eb" strokeWidth="1.6" strokeDasharray="4 3" />

          {seqSweep.map((p, i) => {
            const cx = getX(i);
            const label = p.seqLen >= 1024 ? `${(p.seqLen / 1024).toFixed(p.seqLen % 1024 === 0 ? 0 : 1)}K` : `${p.seqLen}`;
            return (
              <g key={p.seqLen}>
                <circle cx={cx} cy={getYPct(p.kvTrafficSharePct)} r={3} fill="#e11d48" />
                <circle
                  cx={cx}
                  cy={getYVram(p.vramUsedGB)}
                  r={3}
                  fill={p.isOOM ? '#ffffff' : '#2563eb'}
                  stroke={p.isOOM ? '#e11d48' : '#ffffff'}
                  strokeWidth="1.4"
                />
                <text x={cx} y={pad.top + plotH + 16} textAnchor="middle" className="fill-slate-400 text-[9.5px]">
                  {label}
                </text>
                <rect
                  x={cx - xStep / 2}
                  y={pad.top}
                  width={xStep}
                  height={plotH}
                  fill="transparent"
                  className="cursor-crosshair"
                  onMouseEnter={() => setHoverIdx(i)}
                />
              </g>
            );
          })}

          <text x={pad.left + plotW / 2} y={height - 4} textAnchor="middle" className="fill-slate-500 text-[10.5px]">
            {lang === 'zh' ? '总上下文长度 (S_in + S_out)' : 'Total Context Length (S_in + S_out)'}
          </text>

          {hovered && hoverIdx !== null && (
            <g
              transform={`translate(${Math.min(width - 210, Math.max(pad.left + 8, getX(hoverIdx) + 10))}, ${pad.top + 4})`}
            >
              <rect width="198" height="64" rx="8" fill="#ffffff" stroke="#cbd5e1" strokeWidth="1" />
              <text x="10" y="16" className="fill-slate-900 text-[10px] font-semibold">
                Seq = {hovered.seqLen.toLocaleString()} {hovered.isOOM ? '· OOM!' : ''}
              </text>
              <text x="10" y="31" className="fill-rose-700 text-[10px]">
                KV: {hovered.kvTrafficSharePct.toFixed(1)}% · Weights: {hovered.weightTrafficSharePct.toFixed(1)}%
              </text>
              <text x="10" y="45" className="fill-blue-700 text-[10px]">
                KV VRAM: {formatGB(hovered.kvCachePerGpuGB)} / Total {formatGB(hovered.vramUsedGB)}
              </text>
              <text x="10" y="58" className="fill-slate-500 text-[9.5px]">
                TPOT: {formatMs(hovered.tpotMs)} · TTFT: {formatMs(hovered.ttftMs)}
              </text>
            </g>
          )}
        </svg>
      </div>
    </div>
  );
};
