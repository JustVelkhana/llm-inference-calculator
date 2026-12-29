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
  const height = 300;
  const pad = { top: 28, right: 28, bottom: 44, left: 60 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const ridge = Math.max(1, result.hardwareRidgePoint);
  const peakTflops = Math.max(1, result.effectiveTflopsPerGpu);
  const bw = Math.max(0.01, result.effectiveBandwidthTBps);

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

  const roofStart = { x: toX(minAI), y: toY(Math.min(peakTflops, minAI * bw)) };
  const roofKnee = { x: toX(ridge), y: toY(peakTflops) };
  const roofEnd = { x: toX(maxAI), y: toY(peakTflops) };

  const xTicks = [0.2, 1, 10, 100, 1000, 10000].filter((v) => v >= minAI && v <= maxAI);
  const yTicks = [0.1, 1, 10, 100, 1000, 10000].filter((v) => v >= minPerf && v <= maxPerf);

  const sweepPath = batchSweep
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${toX(pt.decodeAI).toFixed(1)} ${toY(pt.achievedTflops).toFixed(1)}`)
    .join(' ');

  const decodeX = toX(result.decode.arithmeticIntensity);
  const decodeY = toY(result.decode.achievedTflopsPerGpu);
  const prefillX = toX(result.prefill.arithmeticIntensity);
  const prefillY = toY(result.prefill.achievedTflopsPerGpu);

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-slate-500">{t.rooflineDesc}</p>
        <div className="flex flex-wrap items-center gap-3.5 text-xs text-slate-600">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-amber-500" />
            Decode
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-indigo-600" />
            Prefill
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 bg-blue-600" />
            {lang === 'zh' ? '硬件上限' : 'HW Ceiling'}
          </span>
        </div>
      </div>

      <div className="relative w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-auto w-full min-w-[460px] select-none"
          onMouseLeave={() => setHovered(null)}
        >
          <defs>
            <linearGradient id="memRegionLight" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#f59e0b" stopOpacity="0.12" />
              <stop offset="100%" stopColor="#f59e0b" stopOpacity="0.01" />
            </linearGradient>
            <linearGradient id="compRegionLight" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#2563eb" stopOpacity="0.10" />
              <stop offset="100%" stopColor="#2563eb" stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {/* Grid lines */}
          {xTicks.map((v) => {
            const x = toX(v);
            return (
              <g key={`x-${v}`}>
                <line x1={x} y1={pad.top} x2={x} y2={pad.top + plotH} stroke="#f1f5f9" strokeWidth="1" />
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
                <line x1={pad.left} y1={y} x2={pad.left + plotW} y2={y} stroke="#f1f5f9" strokeWidth="1" />
                <text x={pad.left - 8} y={y + 3.5} textAnchor="end" className="fill-slate-400 text-[10px]">
                  {v >= 1 ? v : v.toFixed(1)}
                </text>
              </g>
            );
          })}

          {/* Axes border */}
          <line x1={pad.left} y1={pad.top + plotH} x2={pad.left + plotW} y2={pad.top + plotH} stroke="#e2e8f0" strokeWidth="1" />
          <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + plotH} stroke="#e2e8f0" strokeWidth="1" />

          {/* Regions */}
          <polygon
            points={`${roofStart.x},${pad.top + plotH} ${roofStart.x},${roofStart.y} ${roofKnee.x},${roofKnee.y} ${roofKnee.x},${pad.top + plotH}`}
            fill="url(#memRegionLight)"
          />
          <polygon
            points={`${roofKnee.x},${pad.top + plotH} ${roofKnee.x},${roofKnee.y} ${roofEnd.x},${roofEnd.y} ${roofEnd.x},${pad.top + plotH}`}
            fill="url(#compRegionLight)"
          />

          {/* Region labels */}
          <text
            x={(roofStart.x + roofKnee.x) / 2}
            y={pad.top + plotH - 12}
            textAnchor="middle"
            className="fill-amber-700/75 text-[10px] font-medium"
          >
            {lang === 'zh' ? '← 访存瓶颈区' : '← Memory-Bound'}
          </text>
          <text
            x={(roofKnee.x + roofEnd.x) / 2}
            y={pad.top + plotH - 12}
            textAnchor="middle"
            className="fill-blue-700/75 text-[10px] font-medium"
          >
            {lang === 'zh' ? '算力瓶颈区 →' : 'Compute-Bound →'}
          </text>

          {/* Ridge Point Line */}
          <line
            x1={roofKnee.x}
            y1={pad.top}
            x2={roofKnee.x}
            y2={pad.top + plotH}
            stroke="#94a3b8"
            strokeWidth="1"
            strokeDasharray="4 4"
          />
          <text
            x={roofKnee.x}
            y={pad.top - 8}
            textAnchor="middle"
            className="fill-slate-600 text-[10px] font-semibold"
          >
            {lang === 'zh' ? `拐点 ${ridge.toFixed(0)} FLOPs/B` : `Ridge ${ridge.toFixed(0)} FLOPs/B`}
          </text>

          {/* Roofline Ceiling */}
          <polyline
            points={`${roofStart.x},${roofStart.y} ${roofKnee.x},${roofKnee.y} ${roofEnd.x},${roofEnd.y}`}
            fill="none"
            stroke="#2563eb"
            strokeWidth="2.2"
            strokeLinejoin="round"
          />

          <text x={roofEnd.x - 4} y={roofEnd.y - 7} textAnchor="end" className="fill-blue-700 text-[10px] font-medium">
            {peakTflops.toFixed(0)} TFLOPS
          </text>
          <text
            x={roofStart.x + 8}
            y={Math.min(pad.top + plotH - 34, roofStart.y - 10)}
            className="fill-amber-700 text-[10px] font-medium"
          >
            {bw.toFixed(2)} TB/s
          </text>

          {/* Batch Trajectory */}
          <path d={sweepPath} fill="none" stroke="#94a3b8" strokeWidth="1.2" strokeDasharray="3 3" />
          {batchSweep.map((pt) => {
            const cx = toX(pt.decodeAI);
            const cy = toY(pt.achievedTflops);
            return (
              <circle
                key={`b-${pt.batchSize}`}
                cx={cx}
                cy={cy}
                r={3}
                className="cursor-pointer"
                fill={pt.isOOM ? '#ffffff' : '#64748b'}
                stroke={pt.isOOM ? '#e11d48' : '#ffffff'}
                strokeWidth="1.4"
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
            <circle cx={prefillX} cy={prefillY} r="9" fill="#4f46e5" opacity="0.14" />
            <circle cx={prefillX} cy={prefillY} r="5" fill="#4f46e5" stroke="#ffffff" strokeWidth="1.8" />
            <text x={prefillX} y={prefillY + 18} textAnchor="middle" className="fill-indigo-700 text-[10px] font-semibold">
              Prefill ({result.prefill.arithmeticIntensity.toFixed(0)})
            </text>
          </g>

          {/* Decode Point */}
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
            <circle cx={decodeX} cy={decodeY} r="10" fill="#f59e0b" opacity="0.18" />
            <circle cx={decodeX} cy={decodeY} r="5.5" fill="#d97706" stroke="#ffffff" strokeWidth="2" />
            <text
              x={decodeX}
              y={decodeY - 14}
              textAnchor="middle"
              stroke="#ffffff"
              strokeWidth="3.5"
              paintOrder="stroke"
              className="fill-amber-700 text-[10px] font-semibold"
            >
              Decode ({result.decode.arithmeticIntensity.toFixed(1)})
            </text>
          </g>

          {/* Axes Titles */}
          <text x={pad.left + plotW / 2} y={height - 6} textAnchor="middle" className="fill-slate-500 text-[11px]">
            {lang === 'zh'
              ? '计算强度 Arithmetic Intensity (FLOPs / Byte)'
              : 'Arithmetic Intensity (FLOPs / Byte)'}
          </text>
          <text
            x={16}
            y={pad.top + plotH / 2}
            textAnchor="middle"
            transform={`rotate(-90 16 ${pad.top + plotH / 2})`}
            className="fill-slate-500 text-[11px]"
          >
            {lang === 'zh' ? '达成算力 (TFLOPS / 卡)' : 'Attainable Perf (TFLOPS / GPU)'}
          </text>

          {/* Tooltip */}
          {hovered && (
            <g
              transform={`translate(${Math.min(width - 196, Math.max(pad.left + 6, hovered.x + 10))}, ${Math.max(
                pad.top + 4,
                hovered.y - 54
              )})`}
            >
              <rect width="186" height="50" rx="8" fill="#ffffff" stroke="#cbd5e1" strokeWidth="1" />
              <text x="10" y="16" className="fill-slate-900 text-[10px] font-semibold">
                {hovered.label}
              </text>
              <text x="10" y="30" className="fill-blue-700 text-[10px]">
                AI: {hovered.ai.toFixed(1)} FLOPs/B · {hovered.tflops.toFixed(1)} TFLOPS
              </text>
              {hovered.extra && (
                <text x="10" y="43" className="fill-slate-500 text-[9.5px]">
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
