import React, { useMemo, useState } from 'react';
import { CheckCircle2, CloudDownload, FileJson, Loader2, Sparkles, X } from 'lucide-react';
import { calculateParameters } from '../engine/calculator';
import {
  fetchHuggingFaceConfig,
  HF_SAMPLE_CONFIGS,
  HfParseResult,
  parseHuggingFaceConfig,
} from '../engine/hfParser';
import { ModelSpec } from '../engine/types';
import { Lang } from '../i18n';
import { formatParams } from '../utils/format';

interface HfImportModalProps {
  open: boolean;
  onClose: () => void;
  onImport: (model: ModelSpec) => void;
  lang: Lang;
}

export const HfImportModal: React.FC<HfImportModalProps> = ({
  open,
  onClose,
  onImport,
  lang,
}) => {
  const [repoId, setRepoId] = useState('Qwen/Qwen2.5-72B-Instruct');
  const [rawJson, setRawJson] = useState(HF_SAMPLE_CONFIGS[0].json);
  const [customName, setCustomName] = useState('Qwen/Qwen2.5-72B-Instruct');
  const [loading, setLoading] = useState(false);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [fetchedFrom, setFetchedFrom] = useState<string | null>(null);

  const preview = useMemo<{ ok: true; data: HfParseResult } | { ok: false; error: string }>(() => {
    try {
      const data = parseHuggingFaceConfig(rawJson, customName || repoId);
      return { ok: true, data };
    } catch (err) {
      return {
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }, [rawJson, customName, repoId]);

  const previewParams = useMemo(() => {
    if (!preview.ok) return null;
    return calculateParameters(preview.data.model);
  }, [preview]);

  if (!open) return null;

  const handleFetch = async () => {
    setLoading(true);
    setFetchError(null);
    setFetchedFrom(null);
    try {
      const res = await fetchHuggingFaceConfig(repoId);
      setRawJson(res.rawText);
      setCustomName(res.parsed.model.name);
      setFetchedFrom(res.sourceUrl);
    } catch (err) {
      setFetchError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const handleApply = () => {
    if (!preview.ok) return;
    onImport(preview.data.model);
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="flex max-h-[90vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-blue-50 text-blue-600">
              <FileJson className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                {lang === 'zh' ? '从 Hugging Face 导入 config.json' : 'Import Hugging Face config.json'}
              </h3>
              <p className="text-[11px] text-slate-500">
                {lang === 'zh'
                  ? '自动拉取（支持 hf-mirror 回退）或直接粘贴 JSON，自动识别 GQA / MLA / MoE / SWA / 线性混合'
                  : 'Auto-fetch (with mirror fallback) or paste JSON — auto-detects GQA / MLA / MoE / SWA / Linear'}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-700"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          {/* Online fetch bar */}
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-700">
              {lang === 'zh' ? '方式一：输入 Hugging Face 仓库 ID 一键拉取' : 'Option 1: Fetch by Hugging Face Repo ID'}
            </label>
            <div className="flex gap-2">
              <input
                type="text"
                value={repoId}
                onChange={(e) => setRepoId(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') handleFetch();
                }}
                placeholder="e.g. Qwen/Qwen2.5-72B-Instruct or deepseek-ai/DeepSeek-R1"
                className="flex-1 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-500/10"
              />
              <button
                type="button"
                onClick={handleFetch}
                disabled={loading}
                className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-medium text-white transition hover:bg-blue-700 disabled:opacity-60"
              >
                {loading ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <CloudDownload className="h-3.5 w-3.5" />
                )}
                {lang === 'zh' ? '拉取配置' : 'Fetch'}
              </button>
            </div>
            {fetchedFrom && (
              <p className="mt-1.5 text-[11px] text-emerald-700">
                ✓ {lang === 'zh' ? '已成功拉取：' : 'Fetched from: '}
                <span className="font-mono">{fetchedFrom}</span>
              </p>
            )}
            {fetchError && (
              <p className="mt-1.5 rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-800">
                {fetchError}
              </p>
            )}
          </div>

          {/* Sample quick-fill pills */}
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="flex items-center gap-1 text-[11px] text-slate-400">
              <Sparkles className="h-3 w-3" />
              {lang === 'zh' ? '离线示例模板：' : 'Offline Samples:'}
            </span>
            {HF_SAMPLE_CONFIGS.map((sample) => (
              <button
                key={sample.id}
                type="button"
                onClick={() => {
                  setRawJson(sample.json);
                  setCustomName(sample.label.split(' ')[0]);
                  setRepoId(sample.label.split(' ')[0]);
                  setFetchError(null);
                  setFetchedFrom(null);
                }}
                className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-[11px] text-slate-600 transition hover:border-blue-300 hover:bg-blue-50 hover:text-blue-700"
              >
                {sample.label}
              </button>
            ))}
          </div>

          {/* Paste JSON */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label className="text-xs font-medium text-slate-700">
                {lang === 'zh' ? '方式二：直接粘贴 / 编辑 config.json' : 'Option 2: Paste or Edit config.json'}
              </label>
              <input
                type="text"
                value={customName}
                onChange={(e) => setCustomName(e.target.value)}
                placeholder={lang === 'zh' ? '自定义模型显示名' : 'Display name'}
                className="w-52 rounded-md border border-slate-200 px-2 py-0.5 text-[11px] text-slate-700 outline-none focus:border-blue-500"
              />
            </div>
            <textarea
              value={rawJson}
              onChange={(e) => setRawJson(e.target.value)}
              rows={8}
              spellCheck={false}
              className="w-full rounded-xl border border-slate-200 bg-slate-50/70 p-3 font-mono text-[11px] leading-relaxed text-slate-800 outline-none focus:border-blue-500 focus:bg-white"
            />
          </div>

          {/* Live Parsed Preview */}
          {preview.ok && previewParams ? (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-3.5 text-xs">
              <div className="mb-2 flex items-center justify-between">
                <span className="flex items-center gap-1.5 font-semibold text-emerald-900">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  {lang === 'zh' ? '解析成功' : 'Parsed Successfully'} · {preview.data.detectedArch}
                </span>
                <span className="font-mono text-[11px] font-semibold text-emerald-800 tabular-nums">
                  {formatParams(previewParams.totalParams)}
                  {preview.data.model.isMoE
                    ? ` (Active ${formatParams(previewParams.activeParamsPerToken)})`
                    : ''}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-[11px] text-slate-700 sm:grid-cols-4 tabular-nums">
                <div>
                  <span className="text-slate-400">Layers: </span>
                  <strong>{preview.data.model.numLayers}</strong>
                </div>
                <div>
                  <span className="text-slate-400">Hidden: </span>
                  <strong>{preview.data.model.hiddenSize}</strong>
                </div>
                <div>
                  <span className="text-slate-400">Heads: </span>
                  <strong>
                    {preview.data.model.numAttentionHeads}Q / {preview.data.model.numKeyValueHeads}KV
                  </strong>
                </div>
                <div>
                  <span className="text-slate-400">Attn: </span>
                  <strong className="uppercase">{preview.data.model.attentionType}</strong>
                </div>
              </div>
              {preview.data.notes.length > 0 && (
                <ul className="mt-2 space-y-0.5 border-t border-emerald-200/70 pt-2 text-[11px] text-emerald-800">
                  {preview.data.notes.map((n, idx) => (
                    <li key={idx}>• {n}</li>
                  ))}
                </ul>
              )}
            </div>
          ) : (
            <div className="rounded-xl border border-rose-200 bg-rose-50/60 p-3 text-xs text-rose-700">
              {!preview.ok ? preview.error : ''}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2 border-t border-slate-200 bg-slate-50/60 px-5 py-3">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50"
          >
            {lang === 'zh' ? '取消' : 'Cancel'}
          </button>
          <button
            type="button"
            onClick={handleApply}
            disabled={!preview.ok}
            className="rounded-lg bg-slate-900 px-4 py-1.5 text-xs font-medium text-white transition hover:bg-slate-800 disabled:opacity-40"
          >
            {lang === 'zh' ? '应用到计算器' : 'Apply to Calculator'}
          </button>
        </div>
      </div>
    </div>
  );
};
