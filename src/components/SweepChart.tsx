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
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-100">{t.sweepTitle}</h3>
          <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
            <button
              onClick={() => { setTab('batch'); setHoverIdx(null); }}
              className="rounded-md bg-cyan-500/20 px-2.5 py-1 font-medium text-cyan-300"
            >
              {t.sweepBatchTab}
            </button>
            <button
              onClick={() => { setTab('seq'); setHoverIdx(null); }}
              className="rounded-md px-2.5 py-1 text-slate-400 hover:text-slate-200"
            >
              {t.sweepSeqTab}
            </button>
          </div>
        </div>

        <div className="mb-2 flex flex-wrap items-center gap-4 text-[11px] text-slate-400">
          <span className="flex items-center gap-1.5 text-emerald-300">
            <span className="h-0.5 w-3.5 bg-emerald-400" />
            {t.decodeTps} (tok/s, {lang === 'zh' ? '左轴' : 'Left'})
          </span>
          <span className="flex items-center gap-1.5 text-amber-300">
            <span className="h-0.5 w-3.5 bg-amber-400" />
            TPOT (ms, {lang === 'zh' ? '右轴' : 'Right'})
          </span>
          <span className="flex items-center gap-1.5 text-rose-400">
            <span className="h-2 w-2 rounded-full border border-rose-400 bg-rose-500/30" />
            {lang === 'zh' ? '红色空心点 = OOM' : 'Hollow Red = OOM'}
          </span>
        </div>

        <div className="overflow-x-auto">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="h-auto w-full min-w-[480px] select-none"
            onMouseLeave={() => setHoverIdx(null)}
          >
            {/* Horizontal grid */}
            {[0, 0.25, 0.5, 0.75, 1].map((f) => {
              const y = pad.top + plotH * (1 - f);
              return (
                <g key={f}>
                  <line x1={pad.left} y1={y} x2={pad.left + plotW} y2={y} stroke="#1e293b" strokeWidth="1" />
                  <text x={pad.left - 8} y={y + 3} textAnchor="end" className="fill-emerald-400/80 text-[9.5px]">
                    {formatTps(maxTps * f)}
                  </text>
                  <text x={pad.left + plotW + 8} y={y + 3} textAnchor="start" className="fill-amber-400/80 text-[9.5px]">
                    {(maxTpot * f).toFixed(0)}ms
                  </text>
                </g>
              );
            })}

            {/* Lines */}
            <path d={tpsPath} fill="none" stroke="#34d399" strokeWidth="2.2" />
            <path d={tpotPath} fill="none" stroke="#fbbf24" strokeWidth="1.8" strokeDasharray="4 3" />

            {/* Points & X labels */}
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
                      stroke="#38bdf8"
                      strokeWidth="1"
                      strokeDasharray="3 3"
                    />
                  )}
                  <circle
                    cx={cx}
                    cy={cyTps}
                    r={isCurrent ? 5 : 3.2}
                    fill={p.isOOM ? '#0f172a' : '#34d399'}
                    stroke={p.isOOM ? '#f43f5e' : isCurrent ? '#ffffff' : '#064e3b'}
                    strokeWidth="1.6"
                  />
                  <circle
                    cx={cx}
                    cy={cyTpot}
                    r={isCurrent ? 4 : 2.5}
                    fill="#fbbf24"
                  />
                  {showLabel && (
                    <text
                      x={cx}
                      y={pad.top + plotH + 16}
                      textAnchor="middle"
                      className={`text-[9.5px] ${isCurrent ? 'fill-cyan-300 font-bold' : 'fill-slate-400'}`}
                    >
                      {p.batchSize}
                    </text>
                  )}
                  {/* Invisible hover column */}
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

            <text x={pad.left + plotW / 2} y={height - 4} textAnchor="middle" className="fill-slate-400 text-[10.5px]">
              Batch Size (B)
            </text>

            {hovered && hoverIdx !== null && (
              <g
                transform={`translate(${Math.min(width - 210, Math.max(pad.left + 8, getX(hoverIdx) + 10))}, ${pad.top + 4})`}
              >
                <rect width="198" height="64" rx="6" fill="#0f172a" stroke="#38bdf8" strokeWidth="1" opacity="0.96" />
                <text x="10" y="16" className="fill-slate-100 text-[10px] font-semibold">
                  Batch = {hovered.batchSize} {hovered.isOOM ? '· OOM!' : `· ${hovered.bottleneck === 'compute' ? 'Compute' : 'Memory'}`}
                </text>
                <text x="10" y="31" className="fill-emerald-300 text-[10px]">
                  {t.decodeTps}: {formatTps(hovered.throughputTokPerSec)} tok/s ({hovered.perUserTokPerSec.toFixed(1)}/u)
                </text>
                <text x="10" y="45" className="fill-amber-300 text-[10px]">
                  TPOT: {formatMs(hovered.tpotMs)} · AI: {hovered.decodeAI.toFixed(1)}
                </text>
                <text x="10" y="58" className="fill-slate-400 text-[9.5px]">
                  VRAM: {formatGB(hovered.vramUsedGB)} (KV {formatGB(hovered.kvCacheGB)})
                </text>
              </g>
            )}
          </svg>
        </div>
      </div>
    );
  }

  // Context Length Sweep Tab: KV Traffic Share % vs Weight Traffic Share % + VRAM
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
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-100">{t.sweepTitle}</h3>
        <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
          <button
            onClick={() => { setTab('batch'); setHoverIdx(null); }}
            className="rounded-md px-2.5 py-1 text-slate-400 hover:text-slate-200"
          >
            {t.sweepBatchTab}
          </button>
          <button
            onClick={() => { setTab('seq'); setHoverIdx(null); }}
            className="rounded-md bg-cyan-500/20 px-2.5 py-1 font-medium text-cyan-300"
          >
            {t.sweepSeqTab}
          </button>
        </div>
      </div>

      <div className="mb-2 flex flex-wrap items-center gap-4 text-[11px] text-slate-400">
        <span className="flex items-center gap-1.5 text-rose-300">
          <span className="h-0.5 w-3.5 bg-rose-400" />
          {lang === 'zh' ? 'KV 访存占比 % (左轴)' : 'KV Traffic Share % (Left)'}
        </span>
        <span className="flex items-center gap-1.5 text-amber-300">
          <span className="h-0.5 w-3.5 bg-amber-400" />
          {lang === 'zh' ? '读权重占比 % (左轴)' : 'Weight Traffic Share % (Left)'}
        </span>
        <span className="flex items-center gap-1.5 text-cyan-300">
          <span className="h-0.5 w-3.5 bg-cyan-400" />
          {lang === 'zh' ? '单卡显存 GB (右轴)' : 'VRAM / GPU GB (Right)'}
        </span>
      </div>

      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-auto w-full min-w-[480px] select-none"
          onMouseLeave={() => setHoverIdx(null)}
        >
          {[0, 25, 50, 75, 100].map((pct) => {
            const y = getYPct(pct);
            return (
              <g key={pct}>
                <line x1={pad.left} y1={y} x2={pad.left + plotW} y2={y} stroke="#1e293b" strokeWidth="1" />
                <text x={pad.left - 8} y={y + 3} textAnchor="end" className="fill-slate-400 text-[9.5px]">
                  {pct}%
                </text>
                <text x={pad.left + plotW + 8} y={y + 3} textAnchor="start" className="fill-cyan-400/80 text-[9.5px]">
                  {((maxVram * pct) / 100).toFixed(0)}G
                </text>
              </g>
            );
          })}

          {/* VRAM Limit Line */}
          <line
            x1={pad.left}
            y1={limitY}
            x2={pad.left + plotW}
            y2={limitY}
            stroke="#f43f5e"
            strokeWidth="1"
            strokeDasharray="4 4"
            opacity="0.7"
          />
          <text x={pad.left + plotW - 4} y={limitY - 4} textAnchor="end" className="fill-rose-400 text-[9px]">
            VRAM {result.vram.vramLimitPerGpuGB}GB
          </text>

          <path d={wtSharePath} fill="none" stroke="#fbbf24" strokeWidth="2" />
          <path d={kvSharePath} fill="none" stroke="#fb7185" strokeWidth="2.2" />
          <path d={vramPath} fill="none" stroke="#22d3ee" strokeWidth="1.6" strokeDasharray="4 3" />

          {seqSweep.map((p, i) => {
            const cx = getX(i);
            const label = p.seqLen >= 1024 ? `${(p.seqLen / 1024).toFixed(p.seqLen % 1024 === 0 ? 0 : 1)}K` : `${p.seqLen}`;
            return (
              <g key={p.seqLen}>
                <circle cx={cx} cy={getYPct(p.kvTrafficSharePct)} r={3.2} fill="#fb7185" />
                <circle
                  cx={cx}
                  cy={getYVram(p.vramUsedGB)}
                  r={3}
                  fill={p.isOOM ? '#0f172a' : '#22d3ee'}
                  stroke={p.isOOM ? '#f43f5e' : '#083344'}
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

          <text x={pad.left + plotW / 2} y={height - 4} textAnchor="middle" className="fill-slate-400 text-[10.5px]">
            {lang === 'zh' ? '总上下文长度 (S_in + S_out)' : 'Total Context Length (S_in + S_out)'}
          </text>

          {hovered && hoverIdx !== null && (
            <g
              transform={`translate(${Math.min(width - 210, Math.max(pad.left + 8, getX(hoverIdx) + 10))}, ${pad.top + 4})`}
            >
              <rect width="198" height="64" rx="6" fill="#0f172a" stroke="#fb7185" strokeWidth="1" opacity="0.96" />
              <text x="10" y="16" className="fill-slate-100 text-[10px] font-semibold">
                Seq = {hovered.seqLen.toLocaleString()} {hovered.isOOM ? '· OOM!' : ''}
              </text>
              <text x="10" y="31" className="fill-rose-300 text-[10px]">
                KV Traffic: {hovered.kvTrafficSharePct.toFixed(1)}% · Weights: {hovered.weightTrafficSharePct.toFixed(1)}%
              </text>
              <text x="10" y="45" className="fill-cyan-300 text-[10px]">
                KV VRAM: {formatGB(hovered.kvCachePerGpuGB)} / Total {formatGB(hovered.vramUsedGB)}
              </text>
              <text x="10" y="58" className="fill-slate-400 text-[9.5px]">
                TPOT: {formatMs(hovered.tpotMs)} · TTFT: {formatMs(hovered.ttftMs)}
              </text>
            </g>
          )}
        </svg>
      </div>
    </div>
  );
};
