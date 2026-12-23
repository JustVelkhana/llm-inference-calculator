import React, { useState } from 'react';
import { BatchSweepPoint, CalculationResult } from '../engine/types';
import { Lang, TEXT } from '../i18n';

interface RooflineChartProps {
  result: CalculationResult;
  batchSweep: BatchSweepPoint[];
  lang: Lang;
}

export const RooflineChart: React.FC<RooflineChartProps> = ({
  result,
  batchSweep,
  lang,
}) => {
  const t = TEXT[lang];
  const [hovered, setHovered] = useState<{
    label: string;
    ai: number;
    tflops: number;
    extra?: string;
    x: number;
    y: number;
  } | null>(null);

  const width = 680;
  const height = 310;
  const pad = { top: 28, right: 28, bottom: 44, left: 60 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const ridge = Math.max(1, result.hardwareRidgePoint);
  const peakTflops = Math.max(1, result.effectiveTflopsPerGpu);
  const bw = Math.max(0.01, result.effectiveBandwidthTBps);

  // Log10 domains
  const minAI = 0.2;
  const maxAI = Math.max(10000, result.prefill.arithmeticIntensity * 2.5, ridge * 20);
  const minLogX = Math.log10(minAI);
  const maxLogX = Math.log10(maxAI);

  const minPerf = Math.max(0.1, minAI * bw);
  const maxPerf = peakTflops * 2.0;
  const minLogY = Math.log10(minPerf);
  const maxLogY = Math.log10(maxPerf);

  const toX = (ai: number) => {
    const clamped = Math.max(minAI, Math.min(maxAI, ai));
    return pad.left + ((Math.log10(clamped) - minLogX) / (maxLogX - minLogX)) * plotW;
  };
  const toY = (perf: number) => {
    const clamped = Math.max(minPerf, Math.min(maxPerf, perf));
    return pad.top + plotH - ((Math.log10(clamped) - minLogY) / (maxLogY - minLogY)) * plotH;
  };

  // Roofline polygon points
  const roofStart = { x: toX(minAI), y: toY(Math.min(peakTflops, minAI * bw)) };
  const roofKnee = { x: toX(ridge), y: toY(peakTflops) };
  const roofEnd = { x: toX(maxAI), y: toY(peakTflops) };

  // Axis ticks (powers of 10)
  const xTicks = [0.2, 1, 10, 100, 1000, 10000].filter((v) => v >= minAI && v <= maxAI);
  const yTicks = [0.1, 1, 10, 100, 1000, 10000].filter((v) => v >= minPerf && v <= maxPerf);

  // Batch trajectory path
  const sweepPath = batchSweep
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toX(pt.decodeAI).toFixed(1)} ${toY(pt.achievedTflops).toFixed(1)}`)
    .join(' ');

  const decodeX = toX(result.decode.arithmeticIntensity);
  const decodeY = toY(result.decode.achievedTflopsPerGpu);
  const prefillX = toX(result.prefill.arithmeticIntensity);
  const prefillY = toY(result.prefill.achievedTflopsPerGpu);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">{t.rooflineTitle}</h3>
          <p className="text-xs text-slate-400">{t.rooflineDesc}</p>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-300">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-amber-400 ring-2 ring-amber-400/30" />
            Decode (B={result.vram.isOOM ? 'OOM' : ''}{batchSweep.find((p) => Math.abs(p.decodeAI - result.decode.arithmeticIntensity) < 1e-6)?.batchSize ?? ''})
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-indigo-400 ring-2 ring-indigo-400/30" />
            Prefill
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 bg-cyan-400" />
            {lang === 'zh' ? '硬件上限' : 'HW Ceiling'}
          </span>
        </div>
      </div>

      <div className="relative w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-auto w-full min-w-[480px] select-none"
          onMouseLeave={() => setHovered(null)}
        >
          <defs>
            <linearGradient id="memRegionGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#f59e0b" stopOpacity="0.14" />
              <stop offset="100%" stopColor="#f59e0b" stopOpacity="0.01" />
            </linearGradient>
            <linearGradient id="compRegionGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#06b6d4" stopOpacity="0.14" />
              <stop offset="100%" stopColor="#06b6d4" stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {/* Grid lines */}
          {xTicks.map((v) => {
            const x = toX(v);
            return (
              <g key={`x-${v}`}>
                <line x1={x} y1={pad.top} x2={x} y2={pad.top + plotH} stroke="#1e293b" strokeWidth="1" />
                <text x={x} y={pad.top + plotH + 16} textAnchor="middle" className="fill-slate-400 text-[10px]">
                  {v >= 1 ? v : v.toFixed(1)}
                </text>
              </g>
            );
          })}
          {yTicks.map((v) => {
            const y = toY(v);
            return (
              <g key={`y-${v}`}>
                <line x1={pad.left} y1={y} x2={pad.left + plotW} y2={y} stroke="#1e293b" strokeWidth="1" />
                <text x={pad.left - 8} y={y + 3.5} textAnchor="end" className="fill-slate-400 text-[10px]">
                  {v >= 1 ? v : v.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* Shaded Memory-Bound vs Compute-Bound regions under roofline */}
          <polygon
            points={`${roofStart.x},${pad.top + plotH} ${roofStart.x},${roofStart.y} ${roofKnee.x},${roofKnee.y} ${roofKnee.x},${pad.top + plotH}`}
            fill="url(#memRegionGrad)"
          />
          <polygon
            points={`${roofKnee.x},${pad.top + plotH} ${roofKnee.x},${roofKnee.y} ${roofEnd.x},${roofEnd.y} ${roofEnd.x},${pad.top + plotH}`}
            fill="url(#compRegionGrad)"
          />

          {/* Region Labels */}
          <text
            x={(roofStart.x + roofKnee.x) / 2}
            y={pad.top + plotH - 12}
            textAnchor="middle"
            className="fill-amber-400/70 text-[10px] font-medium"
          >
            {lang === 'zh' ? '← 访存瓶颈区 (Memory-Bound)' : '← Memory-Bandwidth Bound'}
          </text>
          <text
            x={(roofKnee.x + roofEnd.x) / 2}
            y={pad.top + plotH - 12}
            textAnchor="middle"
            className="fill-cyan-400/70 text-[10px] font-medium"
          >
            {lang === 'zh' ? '算力瓶颈区 (Compute-Bound) →' : 'Compute-Bound →'}
          </text>

          {/* Ridge Point Vertical Line */}
          <line
            x1={roofKnee.x}
            y1={pad.top}
            x2={roofKnee.x}
            y2={pad.top + plotH}
            stroke="#38bdf8"
            strokeWidth="1.2"
            strokeDasharray="4 4"
            opacity="0.7"
          />
          <text
            x={roofKnee.x}
            y={pad.top - 8}
            textAnchor="middle"
            className="fill-sky-300 text-[10px] font-semibold"
          >
            {lang === 'zh' ? `拐点 ${ridge.toFixed(0)} FLOPs/B` : `Ridge ${ridge.toFixed(0)} FLOPs/B`}
          </text>

          {/* Roofline Ceiling Line */}
          <polyline
            points={`${roofStart.x},${roofStart.y} ${roofKnee.x},${roofKnee.y} ${roofEnd.x},${roofEnd.y}`}
            fill="none"
            stroke="#22d3ee"
            strokeWidth="2.4"
            strokeLinejoin="round"
          />

          {/* Ceiling Annotations */}
          <text
            x={roofEnd.x - 4}
            y={roofEnd.y - 7}
            textAnchor="end"
            className="fill-cyan-300 text-[10px] font-medium"
          >
            {peakTflops.toFixed(0)} TFLOPS
          </text>
          <text
            x={roofStart.x + 8}
            y={Math.min(pad.top + plotH - 34, roofStart.y - 10)}
            className="fill-amber-300 text-[10px] font-medium"
          >
            {bw.toFixed(2)} TB/s
          </text>

          {/* Batch Size Sweep Trajectory */}
          <path d={sweepPath} fill="none" stroke="#94a3b8" strokeWidth="1.3" strokeDasharray="3 3" opacity="0.75" />
          {batchSweep.map((pt) => {
            const cx = toX(pt.decodeAI);
            const cy = toY(pt.achievedTflops);
            return (
              <circle
                key={`b-${pt.batchSize}`}
                cx={cx}
                cy={cy}
                r={3.2}
                className="cursor-pointer transition-all"
                fill={pt.isOOM ? '#0f172a' : '#cbd5e1'}
                stroke={pt.isOOM ? '#f43f5e' : '#334155'}
                strokeWidth="1.5"
                onMouseEnter={() =>
                  setHovered({
                    label: `Decode B=${pt.batchSize}${pt.isOOM ? ' (OOM)' : ''}`,
                    ai: pt.decodeAI,
                    tflops: pt.achievedTflops,
                    extra: `TPOT ${pt.tpotMs.toFixed(1)} ms · ${Math.round(pt.throughputTokPerSec)} tok/s`,
                    x: cx,
                    y: cy,
                  })
                }
              />
            );
          })}

          {/* Prefill Point */}
          <g
            className="cursor-pointer"
            onMouseEnter={() =>
              setHovered({
                label: 'Prefill',
                ai: result.prefill.arithmeticIntensity,
                tflops: result.prefill.achievedTflopsPerGpu,
                extra: `TTFT ${result.prefill.stepTimeMs.toFixed(1)} ms`,
                x: prefillX,
                y: prefillY,
              })
            }
          >
            <circle cx={prefillX} cy={prefillY} r="10" fill="#818cf8" opacity="0.22" />
            <circle cx={prefillX} cy={prefillY} r="5.5" fill="#818cf8" stroke="#e0e7ff" strokeWidth="1.8" />
            <text
              x={prefillX}
              y={prefillY + 19}
              textAnchor="middle"
              className="fill-indigo-300 text-[10px] font-semibold"
            >
              Prefill ({result.prefill.arithmeticIntensity.toFixed(0)})
            </text>
          </g>

          {/* Current Decode Point */}
          <g
            className="cursor-pointer"
            onMouseEnter={() =>
              setHovered({
                label: 'Decode (Current)',
                ai: result.decode.arithmeticIntensity,
                tflops: result.decode.achievedTflopsPerGpu,
                extra: `TPOT ${result.decode.stepTimeMs.toFixed(1)} ms`,
                x: decodeX,
                y: decodeY,
              })
            }
          >
            <circle cx={decodeX} cy={decodeY} r="11" fill="#f59e0b" opacity="0.24" />
            <circle cx={decodeX} cy={decodeY} r="6" fill="#fbbf24" stroke="#fef3c7" strokeWidth="2" />
            <text
              x={decodeX}
              y={decodeY - 12}
              textAnchor="middle"
              className="fill-amber-300 text-[10px] font-semibold"
            >
              Decode ({result.decode.arithmeticIntensity.toFixed(1)})
            </text>
          </g>

          {/* Axes Titles */}
          <text
            x={pad.left + plotW / 2}
            y={height - 6}
            textAnchor="middle"
            className="fill-slate-400 text-[11px]"
          >
            {lang === 'zh'
              ? '计算强度 Arithmetic Intensity (FLOPs / Byte, 对数)'
              : 'Arithmetic Intensity (FLOPs / Byte, log scale)'}
          </text>
          <text
            x={16}
            y={pad.top + plotH / 2}
            textAnchor="middle"
            transform={`rotate(-90 16 ${pad.top + plotH / 2})`}
            className="fill-slate-400 text-[11px]"
          >
            {lang === 'zh' ? '达成算力 (TFLOPS / 卡)' : 'Attainable Perf (TFLOPS / GPU)'}
          </text>

          {/* Hover Tooltip */}
          {hovered && (
            <g
              transform={`translate(${Math.min(width - 195, Math.max(pad.left + 6, hovered.x + 10))}, ${Math.max(
                pad.top + 4,
                hovered.y - 54
              )})`}
            >
              <rect
                width="184"
                height="50"
                rx="6"
                fill="#0f172a"
                stroke="#38bdf8"
                strokeWidth="1"
                opacity="0.96"
              />
              <text x="10" y="16" className="fill-slate-100 text-[10px] font-semibold">
                {hovered.label}
              </text>
              <text x="10" y="30" className="fill-cyan-300 text-[10px]">
                AI: {hovered.ai.toFixed(1)} FLOPs/B · {hovered.tflops.toFixed(1)} TFLOPS
              </text>
              {hovered.extra && (
                <text x="10" y="43" className="fill-slate-400 text-[9.5px]">
                  {hovered.extra}
                </text>
              )}
            </g>
          )}
        </svg>
      </div>
    </div>
  );
};
