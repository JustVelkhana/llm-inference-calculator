import React, { useEffect, useState } from 'react';
import { ChevronDown, ChevronRight, FileJson, SlidersHorizontal, Sparkles } from 'lucide-react';
import { computeSpeculativeExpectedTokens } from '../engine/calculator';
import { HARDWARE_PRESETS, MODEL_PRESETS } from '../engine/presets';
import { AttentionType, HardwareSpec, ModelSpec, PrecisionType, WorkloadConfig } from '../engine/types';
import { Lang, TEXT } from '../i18n';

interface ConfigSidebarProps {
  hw: HardwareSpec;
  setHw: (hw: HardwareSpec) => void;
  model: ModelSpec;
  setModel: (m: ModelSpec) => void;
  workload: WorkloadConfig;
  setWorkload: (w: WorkloadConfig) => void;
  onOpenHfImport: () => void;
  lang: Lang;
}

const NumberInput: React.FC<{
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  onChange: (v: number) => void;
}> = ({ label, value, min = 0, max, step = 1, onChange }) => (
  <label className="block">
    <span className="mb-1 block text-xs text-slate-500">{label}</span>
    <input
      type="number"
      value={value}
      min={min}
      max={max}
      step={step}
      onChange={(e) => {
        const parsed = parseFloat(e.target.value);
        if (!Number.isNaN(parsed)) onChange(parsed);
      }}
      className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 tabular-nums outline-none transition focus:border-blue-500 focus:ring-2 focus:ring-blue-500/10"
    />
  </label>
);

export const ConfigSidebar: React.FC<ConfigSidebarProps> = ({
  hw,
  setHw,
  model,
  setModel,
  workload,
  setWorkload,
  onOpenHfImport,
  lang,
}) => {
  const t = TEXT[lang];
  const [showHwCustom, setShowHwCustom] = useState(false);
  const [showModelCustom, setShowModelCustom] = useState(false);
  const [showFrontierOpt, setShowFrontierOpt] = useState(
    () => Boolean(workload.speculativeEnabled) || (workload.prefixCacheHitPct ?? 0) > 0
  );
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [isDraggingBatch, setIsDraggingBatch] = useState(false);
  const [batchText, setBatchText] = useState(String(workload.batchSize));

  useEffect(() => {
    setBatchText(String(workload.batchSize));
  }, [workload.batchSize]);

  const BATCH_STOPS = [1, 4, 8, 16, 32, 64, 128, 256, 512];
  const maxBatchIdx = BATCH_STOPS.length - 1;

  // Piecewise-linear mapping so manual values (e.g. 2, 3, 5, 24, 48) glide smoothly between stops
  const batchToSliderPos = (b: number): number => {
    if (b <= BATCH_STOPS[0]) return 0;
    if (b >= BATCH_STOPS[maxBatchIdx]) return maxBatchIdx;
    for (let i = 0; i < maxBatchIdx; i++) {
      const lo = BATCH_STOPS[i];
      const hi = BATCH_STOPS[i + 1];
      if (b >= lo && b <= hi) {
        return i + (b - lo) / (hi - lo);
      }
    }
    return 0;
  };

  const sliderPosToBatch = (pos: number): number => {
    const clamped = Math.max(0, Math.min(maxBatchIdx, pos));
    const nearest = Math.round(clamped);
    // Gentle magnetic snap onto common stops
    if (Math.abs(clamped - nearest) < 0.14) {
      return BATCH_STOPS[nearest];
    }
    const i = Math.min(maxBatchIdx - 1, Math.floor(clamped));
    const frac = clamped - i;
    return Math.max(1, Math.round(BATCH_STOPS[i] + frac * (BATCH_STOPS[i + 1] - BATCH_STOPS[i])));
  };

  const sliderPos = batchToSliderPos(workload.batchSize);
  const sliderFrac = sliderPos / maxBatchIdx;

  // Group presets by category/family preserving defined order
  const hwGroups = Array.from(
    HARDWARE_PRESETS.reduce((map, item) => {
      const groupKey = item.category ?? item.vendor;
      const list = map.get(groupKey) ?? [];
      list.push(item);
      map.set(groupKey, list);
      return map;
    }, new Map<string, HardwareSpec[]>())
  );

  const modelGroups = Array.from(
    MODEL_PRESETS.reduce((map, item) => {
      const list = map.get(item.family) ?? [];
      list.push(item);
      map.set(item.family, list);
      return map;
    }, new Map<string, ModelSpec[]>())
  );

  const updateHw = (patch: Partial<HardwareSpec>) =>
    setHw({ ...hw, ...patch, id: 'custom' });

  const updateModel = (patch: Partial<ModelSpec>) =>
    setModel({ ...model, ...patch, id: 'custom' });

  const updateWorkload = (patch: Partial<WorkloadConfig>) =>
    setWorkload({ ...workload, ...patch });

  const activeTflopsKey =
    workload.computePrecision === 'bf16'
      ? 'tflopsBF16'
      : workload.computePrecision === 'fp8'
      ? 'tflopsFP8'
      : workload.computePrecision === 'int8'
      ? 'topsINT8'
      : 'tflopsFP4';

  const handleWeightPrecisionChange = (p: PrecisionType) => {
    let nextCompute = workload.computePrecision;
    if (p === 'bf16' || p === 'fp32') nextCompute = 'bf16';
    else if (p === 'fp8') nextCompute = 'fp8';
    else if (p === 'int8') nextCompute = 'int8';
    else if (p === 'int4') nextCompute = 'bf16';
    else if (p === 'fp4') nextCompute = 'fp4';
    updateWorkload({ weightPrecision: p, computePrecision: nextCompute });
  };

  return (
    <aside className="space-y-4">
      {/* 1. Hardware */}
      <section className="rounded-xl border border-slate-200 bg-white p-4">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-xs font-semibold tracking-wide text-slate-900 uppercase">
            {t.hardwareSection}
          </h2>
          <span className="text-[11px] text-slate-400 tabular-nums">
            {hw.vramGB}G · {hw.hbmBandwidthTBps} TB/s
          </span>
        </div>

        <div className="space-y-3">
          <label className="block">
            <span className="mb-1 block text-xs text-slate-500">{t.gpuPreset}</span>
            <select
              value={HARDWARE_PRESETS.some((h) => h.id === hw.id) ? hw.id : 'custom'}
              onChange={(e) => {
                const found = HARDWARE_PRESETS.find((h) => h.id === e.target.value);
                if (found) setHw({ ...found });
              }}
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 outline-none transition focus:border-blue-500 focus:ring-2 focus:ring-blue-500/10"
            >
              {hwGroups.map(([vendor, items]) => (
                <optgroup key={vendor} label={vendor}>
                  {items.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.name}
                    </option>
                  ))}
                </optgroup>
              ))}
              {!HARDWARE_PRESETS.some((h) => h.id === hw.id) && (
                <option value="custom">Custom Hardware</option>
              )}
            </select>
          </label>

          <div className="grid grid-cols-3 gap-2">
            <NumberInput
              label="TP"
              value={workload.tpSize}
              min={1}
              max={64}
              onChange={(v) => updateWorkload({ tpSize: Math.max(1, Math.round(v)) })}
            />
            <NumberInput
              label="PP"
              value={workload.ppSize}
              min={1}
              max={64}
              onChange={(v) => updateWorkload({ ppSize: Math.max(1, Math.round(v)) })}
            />
            <NumberInput
              label={model.isMoE ? 'EP' : 'EP (—)'}
              value={model.isMoE ? workload.epSize : 1}
              min={1}
              max={256}
              onChange={(v) =>
                model.isMoE && updateWorkload({ epSize: Math.max(1, Math.round(v)) })
              }
            />
          </div>

          <button
            type="button"
            onClick={() => setShowHwCustom((v) => !v)}
            className="flex w-full items-center justify-between rounded-lg bg-slate-50 px-2.5 py-1.5 text-xs text-slate-600 transition hover:bg-slate-100"
          >
            <span className="flex items-center gap-1.5">
              <SlidersHorizontal className="h-3 w-3 text-slate-400" />
              {lang === 'zh' ? '自定义硬件参数 & MFU/MBU' : 'Custom Hardware & MFU/MBU'}
            </span>
            {showHwCustom ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          </button>

          {showHwCustom && (
            <div className="space-y-3 border-t border-slate-100 pt-3">
              <div className="grid grid-cols-2 gap-2">
                <NumberInput
                  label={t.vramPerGpu}
                  value={hw.vramGB}
                  min={1}
                  step={1}
                  onChange={(v) => updateHw({ vramGB: v })}
                />
                <NumberInput
                  label={t.hbmBw}
                  value={hw.hbmBandwidthTBps}
                  min={0.05}
                  step={0.1}
                  onChange={(v) => updateHw({ hbmBandwidthTBps: v })}
                />
                <NumberInput
                  label={`${t.peakTflops} (${workload.computePrecision.toUpperCase()})`}
                  value={hw[activeTflopsKey]}
                  min={1}
                  step={10}
                  onChange={(v) => updateHw({ [activeTflopsKey]: v })}
                />
                <NumberInput
                  label={t.interconnect}
                  value={hw.interconnectGBps}
                  min={1}
                  step={16}
                  onChange={(v) => updateHw({ interconnectGBps: v })}
                />
              </div>

              <div className="rounded-lg bg-slate-50 p-2.5">
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs text-slate-600">{t.efficiencyMode}</span>
                  <button
                    type="button"
                    onClick={() =>
                      updateWorkload({ usePracticalEfficiency: !workload.usePracticalEfficiency })
                    }
                    className={`rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                      workload.usePracticalEfficiency
                        ? 'bg-amber-100 text-amber-800'
                        : 'bg-blue-50 text-blue-700'
                    }`}
                  >
                    {workload.usePracticalEfficiency ? t.practical : t.theoretical}
                  </button>
                </div>
                {workload.usePracticalEfficiency && (
                  <div className="grid grid-cols-2 gap-2">
                    <NumberInput
                      label={t.computeUtil}
                      value={workload.computeUtilPct}
                      min={5}
                      max={100}
                      step={5}
                      onChange={(v) => updateWorkload({ computeUtilPct: v })}
                    />
                    <NumberInput
                      label={t.memUtil}
                      value={workload.memoryUtilPct}
                      min={5}
                      max={100}
                      step={5}
                      onChange={(v) => updateWorkload({ memoryUtilPct: v })}
                    />
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </section>

      {/* 2. Model */}
      <section className="rounded-xl border border-slate-200 bg-white p-4">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-xs font-semibold tracking-wide text-slate-900 uppercase">
            {t.modelSection}
          </h2>
          <span className="text-[11px] text-slate-400 tabular-nums">
            L={model.numLayers} · h={model.hiddenSize}
          </span>
        </div>

        <div className="space-y-3">
          <div>
            <div className="mb-1 flex items-center justify-between">
              <span className="text-xs text-slate-500">{t.modelPreset}</span>
              <button
                type="button"
                onClick={onOpenHfImport}
                className="flex items-center gap-1 rounded-md border border-blue-200 bg-blue-50/70 px-2 py-0.5 text-[11px] font-medium text-blue-700 transition hover:bg-blue-100"
              >
                <FileJson className="h-3 w-3" />
                {lang === 'zh' ? 'HF config 导入' : 'HF Import'}
              </button>
            </div>
            <select
              value={MODEL_PRESETS.some((m) => m.id === model.id) ? model.id : 'custom'}
              onChange={(e) => {
                const found = MODEL_PRESETS.find((m) => m.id === e.target.value);
                if (found) setModel({ ...found });
              }}
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs font-medium text-slate-900 outline-none transition focus:border-blue-500 focus:ring-2 focus:ring-blue-500/10"
            >
              {modelGroups.map(([family, items]) => (
                <optgroup key={family} label={family}>
                  {items.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.name}
                    </option>
                  ))}
                </optgroup>
              ))}
              {!MODEL_PRESETS.some((m) => m.id === model.id) && (
                <option value="custom">{model.name || 'Custom Model'}</option>
              )}
            </select>
          </div>

          {model.attentionType === 'mla' && workload.tpSize > 1 && (
            <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={workload.mlaDpAttention}
                onChange={(e) => updateWorkload({ mlaDpAttention: e.target.checked })}
                className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
              />
              <span>{t.mlaDpAttn}</span>
            </label>
          )}

          <button
            type="button"
            onClick={() => setShowModelCustom((v) => !v)}
            className="flex w-full items-center justify-between rounded-lg bg-slate-50 px-2.5 py-1.5 text-xs text-slate-600 transition hover:bg-slate-100"
          >
            <span className="flex items-center gap-1.5">
              <SlidersHorizontal className="h-3 w-3 text-slate-400" />
              {lang === 'zh' ? '自定义模型维度 (L / h / GQA / MLA / MoE)' : 'Custom Dimensions (L / h / GQA / MLA / MoE)'}
            </span>
            {showModelCustom ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          </button>

          {showModelCustom && (
            <div className="space-y-3 border-t border-slate-100 pt-3">
              <div>
                <span className="mb-1.5 block text-xs text-slate-500">{t.attnType}</span>
                <div className="grid grid-cols-2 gap-1 rounded-lg border border-slate-200 bg-slate-50 p-1 text-[11px]">
                  {(
                    [
                      { id: 'gqa', zh: 'GQA / MHA', en: 'GQA / MHA' },
                      { id: 'mla', zh: 'DeepSeek MLA', en: 'DeepSeek MLA' },
                      { id: 'hybrid_swa', zh: 'SWA 滑动窗口', en: 'Hybrid SWA' },
                      { id: 'hybrid_linear', zh: '线性/GLA 混合', en: 'Hybrid Linear' },
                    ] as { id: AttentionType; zh: string; en: string }[]
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => updateModel({ attentionType: opt.id })}
                      className={`rounded-md px-2 py-1 font-medium transition ${
                        model.attentionType === opt.id
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-500 hover:text-slate-800'
                      }`}
                    >
                      {lang === 'zh' ? opt.zh : opt.en}
                    </button>
                  ))}
                </div>
              </div>

              {model.attentionType === 'hybrid_swa' && (
                <div className="grid grid-cols-2 gap-2 rounded-lg border border-blue-100 bg-blue-50/40 p-2.5">
                  <NumberInput
                    label={lang === 'zh' ? '滑动窗口 W' : 'Window Size W'}
                    value={model.slidingWindowSize ?? 1024}
                    min={64}
                    step={256}
                    onChange={(v) => updateModel({ slidingWindowSize: Math.max(64, Math.round(v)) })}
                  />
                  <NumberInput
                    label={lang === 'zh' ? '全局层占比 (%)' : 'Global Layer (%)'}
                    value={Math.round((model.globalAttnLayerRatio ?? 1 / 6) * 100)}
                    min={0}
                    max={100}
                    step={5}
                    onChange={(v) =>
                      updateModel({ globalAttnLayerRatio: Math.max(0, Math.min(1, v / 100)) })
                    }
                  />
                </div>
              )}

              {model.attentionType === 'hybrid_linear' && (
                <div className="grid grid-cols-2 gap-2 rounded-lg border border-teal-100 bg-teal-50/40 p-2.5">
                  <NumberInput
                    label={lang === 'zh' ? 'Full Attn 占比 (%)' : 'Full Attn (%)'}
                    value={Math.round((model.globalAttnLayerRatio ?? 0.25) * 100)}
                    min={0}
                    max={100}
                    step={5}
                    onChange={(v) =>
                      updateModel({ globalAttnLayerRatio: Math.max(0, Math.min(1, v / 100)) })
                    }
                  />
                  <NumberInput
                    label={lang === 'zh' ? '线性状态维度 d_s' : 'Linear State Dim'}
                    value={model.linearStateDim ?? model.headDim}
                    min={16}
                    step={16}
                    onChange={(v) => updateModel({ linearStateDim: Math.max(16, Math.round(v)) })}
                  />
                </div>
              )}

              <div className="grid grid-cols-2 gap-2">
                <NumberInput
                  label={t.layers}
                  value={model.numLayers}
                  min={1}
                  onChange={(v) => updateModel({ numLayers: Math.max(1, Math.round(v)) })}
                />
                <NumberInput
                  label={t.hiddenSize}
                  value={model.hiddenSize}
                  min={64}
                  step={256}
                  onChange={(v) => updateModel({ hiddenSize: Math.max(64, Math.round(v)) })}
                />
                <NumberInput
                  label={t.numHeads}
                  value={model.numAttentionHeads}
                  min={1}
                  onChange={(v) => updateModel({ numAttentionHeads: Math.max(1, Math.round(v)) })}
                />
                {model.attentionType !== 'mla' ? (
                  <>
                    <NumberInput
                      label={t.kvHeads}
                      value={model.numKeyValueHeads}
                      min={1}
                      onChange={(v) => updateModel({ numKeyValueHeads: Math.max(1, Math.round(v)) })}
                    />
                    <NumberInput
                      label={t.headDim}
                      value={model.headDim}
                      min={16}
                      step={16}
                      onChange={(v) => updateModel({ headDim: Math.max(16, Math.round(v)) })}
                    />
                  </>
                ) : (
                  <>
                    <NumberInput
                      label="kv_lora_rank"
                      value={model.kvLoraRank}
                      min={16}
                      step={64}
                      onChange={(v) => updateModel({ kvLoraRank: Math.max(16, Math.round(v)) })}
                    />
                    <NumberInput
                      label="qk_rope_dim"
                      value={model.qkRopeHeadDim}
                      min={16}
                      step={16}
                      onChange={(v) => updateModel({ qkRopeHeadDim: Math.max(16, Math.round(v)) })}
                    />
                    <NumberInput
                      label="qk_nope_dim"
                      value={model.qkNopeHeadDim}
                      min={16}
                      step={16}
                      onChange={(v) => updateModel({ qkNopeHeadDim: Math.max(16, Math.round(v)) })}
                    />
                    <NumberInput
                      label="v_head_dim"
                      value={model.vHeadDim}
                      min={16}
                      step={16}
                      onChange={(v) => updateModel({ vHeadDim: Math.max(16, Math.round(v)) })}
                    />
                    <NumberInput
                      label="q_lora_rank"
                      value={model.qLoraRank}
                      min={0}
                      step={128}
                      onChange={(v) => updateModel({ qLoraRank: Math.max(0, Math.round(v)) })}
                    />
                  </>
                )}
                <NumberInput
                  label={t.ffnDim}
                  value={model.intermediateSize}
                  min={64}
                  step={512}
                  onChange={(v) => updateModel({ intermediateSize: Math.max(64, Math.round(v)) })}
                />
                <NumberInput
                  label={t.vocabSize}
                  value={model.vocabSize}
                  min={1000}
                  step={1024}
                  onChange={(v) => updateModel({ vocabSize: Math.max(1000, Math.round(v)) })}
                />
              </div>

              <div className="flex flex-wrap gap-3 pt-1">
                <label className="flex cursor-pointer items-center gap-1.5 text-xs text-slate-600">
                  <input
                    type="checkbox"
                    checked={model.mlpGated}
                    onChange={(e) => updateModel({ mlpGated: e.target.checked })}
                    className="rounded border-slate-300"
                  />
                  {t.swiglu}
                </label>
                <label className="flex cursor-pointer items-center gap-1.5 text-xs text-slate-600">
                  <input
                    type="checkbox"
                    checked={model.tieWordEmbeddings}
                    onChange={(e) => updateModel({ tieWordEmbeddings: e.target.checked })}
                    className="rounded border-slate-300"
                  />
                  {t.tieEmbed}
                </label>
                <label className="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-amber-700">
                  <input
                    type="checkbox"
                    checked={model.isMoE}
                    onChange={(e) => updateModel({ isMoE: e.target.checked })}
                    className="rounded border-slate-300"
                  />
                  {t.moeEnabled}
                </label>
              </div>

              {model.isMoE && (
                <div className="grid grid-cols-2 gap-2 rounded-lg border border-amber-200 bg-amber-50/50 p-2.5">
                  <NumberInput
                    label={t.routedExperts}
                    value={model.numRoutedExperts}
                    min={2}
                    onChange={(v) => updateModel({ numRoutedExperts: Math.max(2, Math.round(v)) })}
                  />
                  <NumberInput
                    label={t.activeExperts}
                    value={model.numActiveExperts}
                    min={1}
                    max={model.numRoutedExperts}
                    onChange={(v) => updateModel({ numActiveExperts: Math.max(1, Math.round(v)) })}
                  />
                  <NumberInput
                    label={t.moeDim}
                    value={model.moeIntermediateSize}
                    min={64}
                    step={256}
                    onChange={(v) => updateModel({ moeIntermediateSize: Math.max(64, Math.round(v)) })}
                  />
                  <NumberInput
                    label={t.sharedExperts}
                    value={model.numSharedExperts}
                    min={0}
                    onChange={(v) => updateModel({ numSharedExperts: Math.max(0, Math.round(v)) })}
                  />
                  <NumberInput
                    label={t.denseLayers}
                    value={model.numDenseLayers}
                    min={0}
                    max={model.numLayers}
                    onChange={(v) => updateModel({ numDenseLayers: Math.max(0, Math.round(v)) })}
                  />
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      {/* 3. Workload & Quantization */}
      <section className="rounded-xl border border-slate-200 bg-white p-4">
        <h2 className="mb-3 text-xs font-semibold tracking-wide text-slate-900 uppercase">
          {t.workloadSection}
        </h2>

        <div className="space-y-3">
          {/* Batch Size */}
          <div>
            <div className="mb-2 flex items-center justify-between gap-2">
              <span className="text-xs text-slate-500">{t.batchSize}</span>
              <input
                type="number"
                min={1}
                max={4096}
                value={batchText}
                onChange={(e) => {
                  const raw = e.target.value;
                  setBatchText(raw);
                  const v = parseInt(raw, 10);
                  if (!Number.isNaN(v) && v >= 1) {
                    updateWorkload({ batchSize: Math.min(4096, v) });
                  }
                }}
                onBlur={() => setBatchText(String(workload.batchSize))}
                className="w-16 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-right text-xs font-semibold text-blue-600 tabular-nums outline-none focus:border-blue-500"
              />
            </div>

            <div className="px-1">
              {/* Custom silky-smooth slider visual backed by accessible native range input */}
              <div className="relative flex h-5 items-center">
                {/* Base track */}
                <div className="pointer-events-none h-1 w-full rounded-full bg-slate-200" />
                {/* Active blue fill */}
                <div
                  style={{ width: `calc(8px + (100% - 16px) * ${sliderFrac})` }}
                  className={`pointer-events-none absolute left-0 h-1 rounded-full bg-blue-600 ${
                    isDraggingBatch ? '' : 'transition-[width] duration-150 ease-out'
                  }`}
                />
                {/* Smoothly gliding 16px thumb */}
                <div
                  style={{ left: `calc(8px + (100% - 16px) * ${sliderFrac})` }}
                  className={`pointer-events-none absolute h-4 w-4 -translate-x-1/2 rounded-full border-2 border-white bg-blue-600 shadow-sm ring-1 ring-blue-600/20 ${
                    isDraggingBatch ? 'scale-110' : 'transition-[left,transform] duration-150 ease-out'
                  }`}
                />
                {/* Native invisible range input for silky mouse/touch/keyboard interaction */}
                <input
                  type="range"
                  min={0}
                  max={maxBatchIdx}
                  step={0.01}
                  value={sliderPos}
                  onPointerDown={() => setIsDraggingBatch(true)}
                  onPointerUp={() => setIsDraggingBatch(false)}
                  onPointerCancel={() => setIsDraggingBatch(false)}
                  onBlur={() => setIsDraggingBatch(false)}
                  onChange={(e) => {
                    const pos = parseFloat(e.target.value);
                    updateWorkload({ batchSize: sliderPosToBatch(pos) });
                  }}
                  aria-label="Batch Size"
                  className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
                />
              </div>

              {/* Pixel-aligned tick marks & clickable labels matching thumb centers */}
              <div className="relative mt-1 h-5 select-none">
                {BATCH_STOPS.map((v, idx) => {
                  const frac = idx / maxBatchIdx;
                  const isActive = workload.batchSize === v;
                  return (
                    <button
                      key={v}
                      type="button"
                      onClick={() => updateWorkload({ batchSize: v })}
                      style={{ left: `calc(8px + (100% - 16px) * ${frac})` }}
                      className={`absolute top-0 flex -translate-x-1/2 flex-col items-center text-[10px] leading-none tabular-nums transition hover:text-blue-600 ${
                        isActive ? 'font-semibold text-blue-600' : 'text-slate-400'
                      }`}
                    >
                      <span
                        className={`mb-1 h-1 w-px ${
                          isActive ? 'bg-blue-500' : 'bg-slate-300'
                        }`}
                      />
                      <span>{v}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <NumberInput
              label={t.prefillLen}
              value={workload.prefillLen}
              min={1}
              step={512}
              onChange={(v) => updateWorkload({ prefillLen: Math.max(1, Math.round(v)) })}
            />
            <NumberInput
              label={t.decodeLen}
              value={workload.decodeLen}
              min={0}
              step={256}
              onChange={(v) => updateWorkload({ decodeLen: Math.max(0, Math.round(v)) })}
            />
          </div>

          <div className="grid grid-cols-3 gap-2">
            <label className="block">
              <span className="mb-1 block text-xs text-slate-500">{t.weightPrec}</span>
              <select
                value={workload.weightPrecision}
                onChange={(e) => handleWeightPrecisionChange(e.target.value as PrecisionType)}
                className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-900 outline-none focus:border-blue-500"
              >
                <option value="bf16">BF16</option>
                <option value="fp8">FP8</option>
                <option value="int8">INT8</option>
                <option value="int4">INT4</option>
                <option value="fp4">FP4</option>
                <option value="fp32">FP32</option>
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-xs text-slate-500">{t.kvPrec}</span>
              <select
                value={workload.kvPrecision}
                onChange={(e) =>
                  updateWorkload({ kvPrecision: e.target.value as PrecisionType })
                }
                className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-900 outline-none focus:border-blue-500"
              >
                <option value="bf16">BF16</option>
                <option value="fp8">FP8</option>
                <option value="int8">INT8</option>
                <option value="int4">INT4</option>
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-xs text-slate-500">{lang === 'zh' ? '计算精度' : 'Compute'}</span>
              <select
                value={workload.computePrecision}
                onChange={(e) =>
                  updateWorkload({
                    computePrecision: e.target.value as WorkloadConfig['computePrecision'],
                  })
                }
                className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-900 outline-none focus:border-blue-500"
              >
                <option value="bf16">BF16</option>
                <option value="fp8">FP8</option>
                <option value="int8">INT8</option>
                <option value="fp4">FP4</option>
              </select>
            </label>
          </div>

          {/* Frontier Optimizations: Speculative Decoding / MTP & Prefix Caching */}
          <button
            type="button"
            onClick={() => setShowFrontierOpt((v) => !v)}
            className="flex w-full items-center justify-between rounded-lg border border-indigo-100 bg-indigo-50/50 px-2.5 py-1.5 text-xs font-medium text-indigo-800 transition hover:bg-indigo-50"
          >
            <span className="flex items-center gap-1.5">
              <Sparkles className="h-3.5 w-3.5 text-indigo-600" />
              {lang === 'zh' ? '前沿加速 (MTP / Prefix Cache)' : 'Frontier Opts (MTP / Prefix)'}
            </span>
            <span className="flex items-center gap-1">
              {(workload.speculativeEnabled || (workload.prefixCacheHitPct ?? 0) > 0) && (
                <span className="rounded bg-indigo-600 px-1.5 py-0.2 text-[10px] text-white">
                  ON
                </span>
              )}
              {showFrontierOpt ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            </span>
          </button>

          {showFrontierOpt && (
            <div className="space-y-3 rounded-lg border border-indigo-100 bg-indigo-50/25 p-3">
              {/* Prefix Caching */}
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="text-slate-600">
                    {lang === 'zh' ? 'Prefix Cache 命中率' : 'Prefix Cache Hit Rate'}
                  </span>
                  <span className="font-semibold text-teal-700 tabular-nums">
                    {workload.prefixCacheHitPct ?? 0}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={95}
                  step={5}
                  value={workload.prefixCacheHitPct ?? 0}
                  onChange={(e) =>
                    updateWorkload({ prefixCacheHitPct: parseInt(e.target.value, 10) || 0 })
                  }
                  className="h-1.5 w-full cursor-pointer accent-teal-600"
                />
              </div>

              {/* Speculative Decoding / MTP */}
              <div className="border-t border-indigo-100 pt-2.5">
                <label className="flex cursor-pointer items-center justify-between text-xs">
                  <span className="font-medium text-slate-700">
                    {lang === 'zh' ? '投机解码 / DeepSeek MTP' : 'Speculative / DeepSeek MTP'}
                  </span>
                  <input
                    type="checkbox"
                    checked={Boolean(workload.speculativeEnabled)}
                    onChange={(e) => updateWorkload({ speculativeEnabled: e.target.checked })}
                    className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                  />
                </label>

                {workload.speculativeEnabled && (
                  <div className="mt-2.5 space-y-2">
                    <div className="grid grid-cols-2 gap-2">
                      <NumberInput
                        label={lang === 'zh' ? '预测步数 K' : 'Draft Steps K'}
                        value={workload.speculativeSteps ?? 3}
                        min={1}
                        max={8}
                        step={1}
                        onChange={(v) =>
                          updateWorkload({ speculativeSteps: Math.max(1, Math.min(8, Math.round(v))) })
                        }
                      />
                      <NumberInput
                        label={lang === 'zh' ? '接受率 α' : 'Accept Rate α'}
                        value={workload.speculativeAcceptRate ?? 0.75}
                        min={0.1}
                        max={0.99}
                        step={0.05}
                        onChange={(v) =>
                          updateWorkload({
                            speculativeAcceptRate: Math.max(0.1, Math.min(0.99, v)),
                          })
                        }
                      />
                    </div>
                    <div className="flex items-center justify-between rounded bg-white/80 px-2 py-1 text-[11px] text-indigo-700 tabular-nums">
                      <span>{lang === 'zh' ? '期望每步产出 E[tok]' : 'Expected E[tok]/step'}</span>
                      <strong>
                        {computeSpeculativeExpectedTokens(
                          workload.speculativeSteps ?? 3,
                          workload.speculativeAcceptRate ?? 0.75
                        ).toFixed(2)}{' '}
                        tok
                      </strong>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          <button
            type="button"
            onClick={() => setShowAdvanced((v) => !v)}
            className="flex w-full items-center justify-between rounded-lg bg-slate-50 px-2.5 py-1.5 text-xs text-slate-600 transition hover:bg-slate-100"
          >
            <span>{lang === 'zh' ? '更多选项 (评估位置 / 预留显存)' : 'More Options (Context Mode / Reserve)'}</span>
            {showAdvanced ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          </button>

          {showAdvanced && (
            <div className="grid grid-cols-2 gap-2 border-t border-slate-100 pt-3">
              <label className="block">
                <span className="mb-1 block text-xs text-slate-500">{t.decodeCtxEval}</span>
                <select
                  value={workload.decodeContextMode}
                  onChange={(e) =>
                    updateWorkload({
                      decodeContextMode: e.target.value as 'peak' | 'average',
                    })
                  }
                  className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-900 outline-none"
                >
                  <option value="peak">{t.ctxPeak}</option>
                  <option value="average">{t.ctxAvg}</option>
                </select>
              </label>
              <NumberInput
                label={t.runtimeReserve}
                value={workload.runtimeOverheadGB}
                min={0}
                step={0.5}
                onChange={(v) => updateWorkload({ runtimeOverheadGB: Math.max(0, v) })}
              />
            </div>
          )}
        </div>
      </section>
    </aside>
  );
};
