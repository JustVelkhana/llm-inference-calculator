import React, { useMemo, useState } from 'react';
import { Check, Copy, ImageDown, Printer, Sparkles, X } from 'lucide-react';
import { generateInferenceReport, SpeedGrade } from '../engine/report';
import {
  CalculationResult,
  HardwareSpec,
  ModelSpec,
  WorkloadConfig,
} from '../engine/types';
import { Lang } from '../i18n';
import { formatGB, formatMs, formatTps } from '../utils/format';
import { renderReportToBlob } from '../utils/renderReportImage';

interface ReportModalProps {
  open: boolean;
  onClose: () => void;
  hw: HardwareSpec;
  model: ModelSpec;
  workload: WorkloadConfig;
  result: CalculationResult;
  lang: Lang;
}

function getGradeBadgeClass(grade: SpeedGrade): string {
  switch (grade) {
    case 'quantum':
      return 'border-amber-400 bg-gradient-to-r from-amber-50 via-yellow-50 to-amber-100 text-amber-800 shadow-xs';
    case 'blackhole':
      return 'border-rose-500 bg-slate-900 text-rose-300 shadow-xs';
    case 'tightrope':
      return 'border-orange-300 bg-gradient-to-r from-orange-50 to-rose-50 text-orange-800 shadow-xs';
    case 'geologic':
      return 'border-slate-400 bg-slate-100 text-slate-700 shadow-xs';
    case 'warp':
      return 'border-violet-200 bg-violet-50 text-violet-700';
    case 'rocket':
    case 'blazing':
      return 'border-emerald-200 bg-emerald-50 text-emerald-700';
    case 'smooth':
      return 'border-teal-200 bg-teal-50 text-teal-700';
    case 'ok':
      return 'border-blue-200 bg-blue-50 text-blue-700';
    case 'typewriter':
      return 'border-sky-200 bg-sky-50 text-sky-700';
    case 'slow':
      return 'border-amber-200 bg-amber-50 text-amber-800';
    case 'laggy':
    case 'oom':
      return 'border-rose-200 bg-rose-50 text-rose-700';
  }
}

export const ReportModal: React.FC<ReportModalProps> = ({
  open,
  onClose,
  hw,
  model,
  workload,
  result,
  lang,
}) => {
  const [saving, setSaving] = useState(false);
  const [copiedImg, setCopiedImg] = useState<'idle' | 'ok' | 'unsupported'>('idle');

  const report = useMemo(
    () => generateInferenceReport(hw, model, workload, result, lang),
    [hw, model, workload, result, lang]
  );

  if (!open) return null;

  const handleDownloadImage = async () => {
    try {
      setSaving(true);
      const blob = await renderReportToBlob(report, hw, workload, result, lang);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = report.imageFilename;
      a.click();
      URL.revokeObjectURL(url);
    } finally {
      setSaving(false);
    }
  };

  const handleCopyImage = async () => {
    try {
      const blob = await renderReportToBlob(report, hw, workload, result, lang);
      if (navigator.clipboard && 'ClipboardItem' in window) {
        await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
        setCopiedImg('ok');
        setTimeout(() => setCopiedImg('idle'), 2000);
      } else {
        setCopiedImg('unsupported');
        setTimeout(() => setCopiedImg('idle'), 2400);
      }
    } catch {
      setCopiedImg('unsupported');
      setTimeout(() => setCopiedImg('idle'), 2400);
    }
  };

  const maxVramBar = Math.max(hw.vramGB, result.vram.totalUsedPerGpuGB, 0.1);
  const vramSegs = [
    {
      label: lang === 'zh' ? '模型本体' : 'Model',
      gb: result.vram.weightsPerGpuGB,
      pct: (result.vram.weightsPerGpuGB / maxVramBar) * 100,
      color: 'bg-blue-600',
    },
    {
      label: lang === 'zh' ? '对话记忆 (KV)' : 'Memory (KV)',
      gb: result.vram.kvCachePerGpuGB,
      pct: (result.vram.kvCachePerGpuGB / maxVramBar) * 100,
      color: 'bg-amber-500',
    },
    {
      label: lang === 'zh' ? '运行预留' : 'System',
      gb: result.vram.activationsPerGpuGB + result.vram.runtimeOverheadGB,
      pct: ((result.vram.activationsPerGpuGB + result.vram.runtimeOverheadGB) / maxVramBar) * 100,
      color: 'bg-slate-400',
    },
  ];

  return (
    <div
      className="report-modal-backdrop fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="report-sheet flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Top Action Bar (hidden when printing) */}
        <div className="no-print flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-blue-600" />
            <span className="text-sm font-semibold text-slate-900">
              {lang === 'zh' ? '部署速度评估报告' : 'Deployment Speed Report'}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={saving}
              onClick={handleDownloadImage}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-slate-800 disabled:opacity-60"
            >
              <ImageDown className="h-3.5 w-3.5" />
              {saving
                ? lang === 'zh'
                  ? '生成中...'
                  : 'Saving...'
                : lang === 'zh'
                ? '保存为图片 (PNG)'
                : 'Save PNG'}
            </button>
            <button
              type="button"
              onClick={handleCopyImage}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              {copiedImg === 'ok' ? (
                <Check className="h-3.5 w-3.5 text-emerald-600" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              {copiedImg === 'ok'
                ? lang === 'zh'
                  ? '已复制图片'
                  : 'Image Copied'
                : copiedImg === 'unsupported'
                ? lang === 'zh'
                  ? '请点击保存图片'
                  : 'Use Save PNG'
                : lang === 'zh'
                ? '复制图片'
                : 'Copy Image'}
            </button>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              <Printer className="h-3.5 w-3.5" />
              {lang === 'zh' ? '打印 / PDF' : 'Print / PDF'}
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close"
              className="ml-1 rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Friendly Visual Report Card Body */}
        <div className="overflow-y-auto px-6 py-5">
          <div className="space-y-4 text-slate-800">
            {/* Title + Verdict Badge */}
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-xs text-slate-400">{report.subtitle}</p>
                <h2 className="mt-0.5 text-xl font-bold tracking-tight text-slate-900">
                  {report.title}
                </h2>
                <p className="mt-0.5 text-[11px] text-slate-400 tabular-nums">
                  {report.generatedAt} · {report.efficiencyNote}
                </p>
              </div>
              <span
                className={`rounded-full border px-3 py-1 text-xs font-semibold ${getGradeBadgeClass(
                  report.speedGrade
                )}`}
              >
                {report.verdictBadge}
              </span>
            </div>

            {/* Plain-Language Summary */}
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 text-xs leading-relaxed text-slate-700">
              {report.verdictSummary}
            </div>

            {/* 4 Easy-to-Understand Metric Cards */}
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                <div className="text-xs text-slate-500">
                  {lang === 'zh' ? '单人生成速度' : 'Per-User Speed'}
                </div>
                <div
                  className={`mt-1 text-xl font-bold tabular-nums ${
                    result.vram.isOOM ? 'text-rose-600' : 'text-blue-600'
                  }`}
                >
                  {result.vram.isOOM ? '—' : result.decode.perUserTokPerSec.toFixed(1)}
                  {!result.vram.isOOM && (
                    <span className="ml-1 text-xs font-normal text-slate-400">tok/s</span>
                  )}
                </div>
                <div className="mt-1 text-[11px] text-slate-400">{report.readingPaceNote}</div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                <div className="text-xs text-slate-500">
                  {lang === 'zh' ? '首字等待时间' : 'First Token Wait'}
                </div>
                <div className="mt-1 text-xl font-bold text-slate-900 tabular-nums">
                  {result.vram.isOOM ? '—' : formatMs(result.prefill.stepTimeMs)}
                </div>
                <div className="mt-1 text-[11px] text-slate-400 tabular-nums">
                  {lang === 'zh'
                    ? `完整输出约 ${formatMs(report.e2eLatencyMs)}`
                    : `Full reply ~${formatMs(report.e2eLatencyMs)}`}
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                <div className="text-xs text-slate-500">
                  {lang === 'zh'
                    ? `${workload.batchSize} 路并发总速度`
                    : `Total (${workload.batchSize} users)`}
                </div>
                <div className="mt-1 text-xl font-bold text-emerald-700 tabular-nums">
                  {result.vram.isOOM ? '—' : formatTps(result.decode.throughputTokPerSec)}
                  {!result.vram.isOOM && (
                    <span className="ml-1 text-xs font-normal text-slate-400">tok/s</span>
                  )}
                </div>
                <div className="mt-1 text-[11px] text-slate-400 tabular-nums">
                  {lang === 'zh'
                    ? `单字耗时 ${formatMs(result.decode.stepTimeMs)}`
                    : `${formatMs(result.decode.stepTimeMs)} / token`}
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-3.5">
                <div className="text-xs text-slate-500">
                  {lang === 'zh' ? '单卡显存占用' : 'VRAM per GPU'}
                </div>
                <div
                  className={`mt-1 text-xl font-bold tabular-nums ${
                    result.vram.isOOM ? 'text-rose-600' : 'text-slate-900'
                  }`}
                >
                  {formatGB(result.vram.totalUsedPerGpuGB)}
                  <span className="ml-1 text-xs font-normal text-slate-400">/ {hw.vramGB}G</span>
                </div>
                <div className="mt-1 text-[11px] text-slate-400 tabular-nums">
                  {report.vramStatusLabel} ({result.vram.utilizationPct.toFixed(0)}%)
                </div>
              </div>
            </div>

            {/* Clean Config Summary */}
            <div className="grid grid-cols-1 gap-x-6 gap-y-2 rounded-xl border border-slate-200 bg-white p-3.5 text-xs sm:grid-cols-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400">{lang === 'zh' ? '硬件设备' : 'Hardware'}</span>
                <span className="font-medium text-slate-900">{report.hardwareSummary}</span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400">{lang === 'zh' ? '模型规模' : 'Model'}</span>
                <span className="font-medium text-slate-900">{report.modelSummary}</span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400">{lang === 'zh' ? '对话负载' : 'Workload'}</span>
                <span className="font-medium text-slate-900">{report.workloadSummary}</span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400">{lang === 'zh' ? '量化精度' : 'Precision'}</span>
                <span className="font-medium text-slate-900">{report.precisionSummary}</span>
              </div>
            </div>

            {/* Visual Memory Bar */}
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <div className="mb-2 flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-900">
                  {lang === 'zh' ? '单卡显存分布' : 'Per-GPU Memory Breakdown'}
                </span>
                <span
                  className={`font-semibold tabular-nums ${
                    result.vram.isOOM ? 'text-rose-600' : 'text-emerald-700'
                  }`}
                >
                  {formatGB(result.vram.totalUsedPerGpuGB)} / {hw.vramGB} GB
                </span>
              </div>
              <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-100">
                {vramSegs.map((s) => (
                  <div
                    key={s.label}
                    style={{ width: `${Math.max(0, s.pct)}%` }}
                    className={s.color}
                  />
                ))}
              </div>
              <div className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1 text-xs text-slate-600 tabular-nums">
                {vramSegs.map((s) => (
                  <span key={s.label} className="flex items-center gap-1.5">
                    <span className={`h-2 w-2 rounded-full ${s.color}`} />
                    {s.label} <strong className="text-slate-900">{formatGB(s.gb)}</strong>
                  </span>
                ))}
              </div>
            </div>

            {/* Plain-Language Bottleneck Explanation */}
            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <div className="text-xs font-semibold text-slate-900">{report.bottleneckTitle}</div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                {report.bottleneckExplain}
              </p>
            </div>

            {/* Multi-User Speed Reference Table */}
            <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
              <div className="border-b border-slate-100 px-4 py-2.5 text-xs font-semibold text-slate-900">
                {lang === 'zh' ? '不同同时使用人数下的速度参考' : 'Speed Across Concurrent Users'}
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs tabular-nums">
                  <thead>
                    <tr className="border-b border-slate-100 text-[11px] text-slate-400">
                      <th className="px-4 py-2 font-medium">
                        {lang === 'zh' ? '同时使用人数' : 'Users'}
                      </th>
                      <th className="px-3 py-2 font-medium">
                        {lang === 'zh' ? '单卡显存' : 'VRAM / GPU'}
                      </th>
                      <th className="px-3 py-2 font-medium">
                        {lang === 'zh' ? '单人速度' : 'Per-User'}
                      </th>
                      <th className="px-3 py-2 font-medium">
                        {lang === 'zh' ? '总输出速度' : 'Total Speed'}
                      </th>
                      <th className="px-4 py-2 font-medium">
                        {lang === 'zh' ? '体验评价' : 'Experience'}
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {report.batchRows.map((row) => (
                      <tr
                        key={row.batchSize}
                        className={row.isCurrent ? 'bg-blue-50/50 font-medium' : ''}
                      >
                        <td className="px-4 py-2 text-slate-900">
                          {lang === 'zh' ? `${row.batchSize} 人` : row.batchSize}
                          {row.isCurrent && (
                            <span className="ml-1.5 rounded bg-blue-100 px-1.5 py-0.5 text-[10px] text-blue-700">
                              {lang === 'zh' ? '当前' : 'Now'}
                            </span>
                          )}
                        </td>
                        <td className={`px-3 py-2 ${row.isOOM ? 'text-rose-600' : 'text-slate-700'}`}>
                          {formatGB(row.vramUsedGB)}
                        </td>
                        <td className="px-3 py-2 font-semibold text-blue-600">
                          {row.isOOM ? '—' : `${row.perUserTps.toFixed(1)} tok/s`}
                        </td>
                        <td className="px-3 py-2 font-semibold text-slate-900">
                          {row.isOOM ? '—' : `${formatTps(row.totalTps)} tok/s`}
                        </td>
                        <td
                          className={`px-4 py-2 ${
                            row.isOOM ? 'font-medium text-rose-600' : 'text-slate-600'
                          }`}
                        >
                          {row.statusLabel}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Practical Tips */}
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
              <div className="mb-1.5 text-xs font-semibold text-slate-900">
                {lang === 'zh' ? '实用建议' : 'Practical Tips'}
              </div>
              <ul className="space-y-1 text-xs leading-relaxed text-slate-600">
                {report.tips.map((tip, i) => (
                  <li key={i} className="flex gap-2">
                    <span className="text-blue-600">•</span>
                    <span>{tip}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
