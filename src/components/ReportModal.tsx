import React, { useMemo, useState } from 'react';
import { Check, Copy, Download, FileText, Printer, X } from 'lucide-react';
import { generateInferenceReport } from '../engine/report';
import {
  CalculationResult,
  HardwareSpec,
  ModelSpec,
  WorkloadConfig,
} from '../engine/types';
import { Lang } from '../i18n';
import { formatBytes, formatGB, formatMs, formatParams, formatTps } from '../utils/format';

interface ReportModalProps {
  open: boolean;
  onClose: () => void;
  hw: HardwareSpec;
  model: ModelSpec;
  workload: WorkloadConfig;
  result: CalculationResult;
  lang: Lang;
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
  const [copied, setCopied] = useState(false);
  const [viewMode, setViewMode] = useState<'preview' | 'markdown'>('preview');

  const report = useMemo(
    () => generateInferenceReport(hw, model, workload, result, lang),
    [hw, model, workload, result, lang]
  );

  if (!open) return null;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(report.markdown);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback
    }
  };

  const handleDownload = () => {
    const blob = new Blob([report.markdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = report.filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handlePrint = () => {
    setViewMode('preview');
    setTimeout(() => window.print(), 60);
  };

  const topoStr = [
    `TP=${workload.tpSize}`,
    workload.ppSize > 1 ? `PP=${workload.ppSize}` : null,
    model.isMoE && workload.epSize > 1 ? `EP=${workload.epSize}` : null,
  ]
    .filter(Boolean)
    .join(' · ');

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
            <FileText className="h-4 w-4 text-blue-600" />
            <span className="text-sm font-semibold text-slate-900">
              {lang === 'zh' ? '推理性能评估报告' : 'Inference Performance Report'}
            </span>
            <div className="ml-2 inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
              <button
                type="button"
                onClick={() => setViewMode('preview')}
                className={`rounded-md px-2 py-0.5 font-medium transition ${
                  viewMode === 'preview' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500'
                }`}
              >
                {lang === 'zh' ? '报告视图' : 'Preview'}
              </button>
              <button
                type="button"
                onClick={() => setViewMode('markdown')}
                className={`rounded-md px-2 py-0.5 font-medium transition ${
                  viewMode === 'markdown' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500'
                }`}
              >
                Markdown
              </button>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-slate-800"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
              {copied
                ? lang === 'zh'
                  ? '已复制'
                  : 'Copied'
                : lang === 'zh'
                ? '复制 Markdown'
                : 'Copy MD'}
            </button>
            <button
              type="button"
              onClick={handleDownload}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" />
              .md
            </button>
            <button
              type="button"
              onClick={handlePrint}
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

        {/* Report Body */}
        <div className="overflow-y-auto px-6 py-5">
          {viewMode === 'markdown' ? (
            <pre className="overflow-x-auto rounded-xl border border-slate-200 bg-slate-50 p-4 font-mono text-xs leading-relaxed text-slate-800 whitespace-pre-wrap">
              {report.markdown}
            </pre>
          ) : (
            <div className="space-y-5 text-slate-800">
              {/* Header & Summary */}
              <div className="border-b border-slate-100 pb-4">
                <h2 className="text-lg font-bold tracking-tight text-slate-900">{report.title}</h2>
                <p className="mt-1 text-xs text-slate-400 tabular-nums">
                  {lang === 'zh' ? '生成时间' : 'Generated'}: {report.generatedAt} ·{' '}
                  {workload.usePracticalEfficiency
                    ? `MFU ${workload.computeUtilPct}% / MBU ${workload.memoryUtilPct}%`
                    : lang === 'zh'
                    ? '理论峰值 (100%)'
                    : 'Theoretical Peak (100%)'}
                </p>
                <p className="mt-3 rounded-xl bg-slate-50 p-3.5 text-xs leading-relaxed text-slate-700">
                  {report.summaryLine}
                </p>
              </div>

              {/* 4 Speed & Latency Highlight Cards */}
              <div>
                <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
                  {lang === 'zh' ? '1. 推理速度核心指标' : '1. Inference Speed Highlights'}
                </h3>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-xl border border-slate-200 p-3">
                    <div className="text-[11px] text-slate-400">
                      {lang === 'zh' ? 'Decode 总吞吐' : 'Total Decode TPS'}
                    </div>
                    <div className="mt-1 text-lg font-bold text-slate-900 tabular-nums">
                      {formatTps(result.decode.throughputTokPerSec)}
                      <span className="ml-1 text-[11px] font-normal text-slate-400">tok/s</span>
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 p-3">
                    <div className="text-[11px] text-slate-400">
                      {lang === 'zh' ? '单用户生成速度' : 'Per-User Speed'}
                    </div>
                    <div className="mt-1 text-lg font-bold text-blue-600 tabular-nums">
                      {result.decode.perUserTokPerSec.toFixed(1)}
                      <span className="ml-1 text-[11px] font-normal text-slate-400">tok/s</span>
                    </div>
                    <div className="text-[10.5px] text-slate-400 tabular-nums">
                      TPOT {formatMs(result.decode.stepTimeMs)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 p-3">
                    <div className="text-[11px] text-slate-400">
                      {lang === 'zh' ? '首字延迟 (TTFT)' : 'TTFT'}
                    </div>
                    <div className="mt-1 text-lg font-bold text-slate-900 tabular-nums">
                      {formatMs(result.prefill.stepTimeMs)}
                    </div>
                    <div className="text-[10.5px] text-slate-400 tabular-nums">
                      Prefill {formatTps(result.prefill.throughputTokPerSec)} tok/s
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-200 p-3">
                    <div className="text-[11px] text-slate-400">
                      {lang === 'zh' ? '单请求完整耗时' : 'End-to-End Time'}
                    </div>
                    <div className="mt-1 text-lg font-bold text-slate-900 tabular-nums">
                      {formatMs(report.e2eLatencyMs)}
                    </div>
                    <div className="text-[10.5px] text-slate-400 tabular-nums">
                      {workload.decodeLen} tokens
                    </div>
                  </div>
                </div>
              </div>

              {/* Config & VRAM Summary */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div className="rounded-xl border border-slate-200 p-3.5 text-xs">
                  <h3 className="mb-2 font-semibold text-slate-900">
                    {lang === 'zh' ? '2. 部署配置' : '2. Configuration'}
                  </h3>
                  <dl className="space-y-1.5 text-slate-600 tabular-nums">
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-400">{lang === 'zh' ? '模型' : 'Model'}</dt>
                      <dd className="text-right font-medium text-slate-900">
                        {model.name} ({formatParams(result.params.totalParams)})
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-400">{lang === 'zh' ? '硬件集群' : 'Cluster'}</dt>
                      <dd className="text-right font-medium text-slate-900">
                        {result.vram.totalGpus}× {hw.name} ({topoStr})
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-400">{lang === 'zh' ? '负载' : 'Workload'}</dt>
                      <dd className="text-right">
                        B={workload.batchSize} · S={workload.prefillLen}+{workload.decodeLen}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-400">{lang === 'zh' ? '量化精度' : 'Precision'}</dt>
                      <dd className="text-right">
                        W:{workload.weightPrecision.toUpperCase()} / KV:{workload.kvPrecision.toUpperCase()} / C:
                        {workload.computePrecision.toUpperCase()}
                      </dd>
                    </div>
                  </dl>
                </div>

                <div className="rounded-xl border border-slate-200 p-3.5 text-xs">
                  <h3 className="mb-2 font-semibold text-slate-900">
                    {lang === 'zh' ? '3. 显存与瓶颈判定' : '3. VRAM & Bottleneck'}
                  </h3>
                  <dl className="space-y-1.5 text-slate-600 tabular-nums">
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-400">{lang === 'zh' ? 'Decode 瓶颈' : 'Decode'}</dt>
                      <dd className="text-right font-semibold text-slate-900">
                        {report.decodeBottleneckLabel}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-400">{lang === 'zh' ? '单卡显存' : 'VRAM/GPU'}</dt>
                      <dd
                        className={`text-right font-semibold ${
                          result.vram.isOOM ? 'text-rose-600' : 'text-emerald-700'
                        }`}
                      >
                        {formatGB(result.vram.totalUsedPerGpuGB)} / {hw.vramGB} GB (
                        {result.vram.utilizationPct.toFixed(0)}%)
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-400">KV Cache</dt>
                      <dd className="text-right">
                        {formatGB(result.vram.kvCachePerGpuGB)} / {lang === 'zh' ? '卡' : 'GPU'} (
                        {formatBytes(result.vram.kvPerTokenBytes)}/tok)
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-400">{lang === 'zh' ? '流量占比' : 'HBM Split'}</dt>
                      <dd className="text-right">
                        {lang === 'zh' ? '读权重' : 'W'} {result.decode.weightTrafficSharePct.toFixed(0)}% · KV{' '}
                        {result.decode.kvTrafficSharePct.toFixed(0)}%
                      </dd>
                    </div>
                  </dl>
                </div>
              </div>

              {/* Batch Speed Reference Table */}
              <div>
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                  {lang === 'zh' ? '4. 不同并发档位速度参考' : '4. Speed Across Batch Sizes'}
                </h3>
                <div className="overflow-x-auto rounded-xl border border-slate-200">
                  <table className="w-full text-left text-xs tabular-nums">
                    <thead>
                      <tr className="border-b border-slate-100 bg-slate-50/70 text-[11px] text-slate-500">
                        <th className="px-3 py-2 font-medium">Batch</th>
                        <th className="px-3 py-2 font-medium">{lang === 'zh' ? '单卡显存' : 'VRAM'}</th>
                        <th className="px-3 py-2 font-medium">TPOT</th>
                        <th className="px-3 py-2 font-medium">{lang === 'zh' ? '单用户速度' : 'Per-User'}</th>
                        <th className="px-3 py-2 font-medium">{lang === 'zh' ? '总输出吞吐' : 'Total TPS'}</th>
                        <th className="px-3 py-2 font-medium">{lang === 'zh' ? 'Decode 瓶颈' : 'Bottleneck'}</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {report.batchRows.map((row) => (
                        <tr
                          key={row.batchSize}
                          className={row.isCurrent ? 'bg-blue-50/50 font-medium' : ''}
                        >
                          <td className="px-3 py-2 text-slate-900">
                            {row.batchSize}
                            {row.isCurrent && (
                              <span className="ml-1.5 rounded bg-blue-100 px-1 py-0.5 text-[10px] text-blue-700">
                                {lang === 'zh' ? '当前' : 'Now'}
                              </span>
                            )}
                          </td>
                          <td className={`px-3 py-2 ${row.isOOM ? 'text-rose-600' : 'text-slate-700'}`}>
                            {formatGB(row.vramUsedGB)} {row.isOOM ? '(OOM)' : ''}
                          </td>
                          <td className="px-3 py-2 text-slate-700">{formatMs(row.tpotMs)}</td>
                          <td className="px-3 py-2 text-slate-700">{row.perUserTps.toFixed(1)} tok/s</td>
                          <td className="px-3 py-2 font-semibold text-slate-900">
                            {formatTps(row.totalTps)} tok/s
                          </td>
                          <td className="px-3 py-2 text-slate-600">{row.bottleneckLabel}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Actionable Recommendations */}
              <div>
                <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                  {lang === 'zh' ? '5. 优化建议' : '5. Optimization Recommendations'}
                </h3>
                <ul className="space-y-1.5 rounded-xl border border-slate-200 bg-slate-50/50 p-3.5 text-xs leading-relaxed text-slate-700">
                  {report.recommendations.map((rec, i) => (
                    <li key={i} className="flex gap-2">
                      <span className="text-blue-600">•</span>
                      <span>{rec}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
