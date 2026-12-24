import React, { useState } from 'react';
import { ChevronDown, ChevronRight, SlidersHorizontal } from 'lucide-react';
import { HARDWARE_PRESETS, MODEL_PRESETS } from '../engine/presets';
import { HardwareSpec, ModelSpec, PrecisionType, WorkloadConfig } from '../engine/types';
import { Lang, TEXT } from '../i18n';

interface ConfigSidebarProps {
  hw: HardwareSpec;
  setHw: (hw: HardwareSpec) => void;
  model: ModelSpec;
  setModel: (m: ModelSpec) => void;
  workload: WorkloadConfig;
  setWorkload: (w: WorkloadConfig) => void;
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
  lang,
}) => {
  const t = TEXT[lang];
  const [showHwCustom, setShowHwCustom] = useState(false);
  const [showModelCustom, setShowModelCustom] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [batchSliderMode, setBatchSliderMode] = useState<'power' | 'fine'>('power');
  const [fineWindow, setFineWindow] = useState<{ min: number; max: number }>({ min: 1, max: 32 });

  const POWER_STOPS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
  const POWER_TICKS = [1, 4, 16, 64, 256, 1024];

  const computeFineWindow = (b: number): { min: number; max: number } => {
    if (b <= 24) return { min: 1, max: 32 };
    if (b <= 96) return { min: 16, max: 128 };
    if (b <= 384) return { min: 64, max: 512 };
    return { min: 256, max: Math.max(1024, b) };
  };
  const fineRange =
    workload.batchSize < fineWindow.min || workload.batchSize > fineWindow.max
      ? computeFineWindow(workload.batchSize)
      : fineWindow;

  // Group presets by family/vendor preserving defined order
  const hwGroups = Array.from(
    HARDWARE_PRESETS.reduce((map, item) => {
      const list = map.get(item.vendor) ?? [];
      list.push(item);
      map.set(item.vendor, list);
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
          <label className="block">
            <span className="mb-1 block text-xs text-slate-500">{t.modelPreset}</span>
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
                <option value="custom">Custom Model</option>
              )}
            </select>
          </label>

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
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs text-slate-500">{t.attnType}</span>
                <div className="flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
                  <button
                    type="button"
                    onClick={() => updateModel({ attentionType: 'gqa' })}
                    className={`rounded-md px-2.5 py-0.5 font-medium transition ${
                      model.attentionType === 'gqa'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-500'
                    }`}
                  >
                    GQA / MHA
                  </button>
                  <button
                    type="button"
                    onClick={() => updateModel({ attentionType: 'mla' })}
                    className={`rounded-md px-2.5 py-0.5 font-medium transition ${
                      model.attentionType === 'mla'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-500'
                    }`}
                  >
                    MLA
                  </button>
                </div>
              </div>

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
                {model.attentionType === 'gqa' ? (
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
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <span className="text-xs text-slate-500">{t.batchSize}</span>
              <div className="flex items-center gap-1.5">
                <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 text-[10.5px]">
                  <button
                    type="button"
                    onClick={() => setBatchSliderMode('power')}
                    className={`rounded px-1.5 py-0.5 font-medium transition ${
                      batchSliderMode === 'power'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-500 hover:text-slate-800'
                    }`}
                    title={lang === 'zh' ? '按常用 2 的幂次滑动 (1, 2, 4, 8...)' : 'Snap to powers of 2'}
                  >
                    {lang === 'zh' ? '幂次' : '2ⁿ'}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setFineWindow(computeFineWindow(workload.batchSize));
                      setBatchSliderMode('fine');
                    }}
                    className={`rounded px-1.5 py-0.5 font-medium transition ${
                      batchSliderMode === 'fine'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-500 hover:text-slate-800'
                    }`}
                    title={lang === 'zh' ? '逐一精细滑动 (如 3, 5, 12)' : 'Fine ±1 integer sliding'}
                  >
                    {lang === 'zh' ? '精细' : 'Fine'}
                  </button>
                </div>
                <input
                  type="number"
                  min={1}
                  max={4096}
                  value={workload.batchSize}
                  onChange={(e) => {
                    const v = parseInt(e.target.value, 10);
                    if (!Number.isNaN(v)) updateWorkload({ batchSize: Math.max(1, v) });
                  }}
                  className="w-16 rounded-md border border-slate-200 bg-white px-2 py-0.5 text-right text-xs font-semibold text-blue-600 tabular-nums outline-none focus:border-blue-500"
                />
              </div>
            </div>

            {batchSliderMode === 'power' ? (
              <>
                <input
                  type="range"
                  min={0}
                  max={POWER_STOPS.length - 1}
                  step={1}
                  value={Math.max(
                    0,
                    Math.min(
                      POWER_STOPS.length - 1,
                      Math.round(Math.log2(Math.max(1, workload.batchSize)))
                    )
                  )}
                  onChange={(e) => {
                    const idx = parseInt(e.target.value, 10);
                    updateWorkload({ batchSize: POWER_STOPS[idx] ?? 1 });
                  }}
                  className="w-full accent-blue-600"
                />
                <div className="flex justify-between text-[10px] text-slate-400 tabular-nums">
                  {POWER_TICKS.map((v) => (
                    <button
                      key={v}
                      type="button"
                      onClick={() => updateWorkload({ batchSize: v })}
                      className={`transition hover:text-blue-600 ${
                        workload.batchSize === v ? 'font-semibold text-blue-600' : ''
                      }`}
                    >
                      {v}
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <>
                <input
                  type="range"
                  min={fineRange.min}
                  max={fineRange.max}
                  step={1}
                  value={Math.max(fineRange.min, Math.min(fineRange.max, workload.batchSize))}
                  onChange={(e) => {
                    const v = parseInt(e.target.value, 10);
                    if (!Number.isNaN(v)) updateWorkload({ batchSize: Math.max(1, v) });
                  }}
                  className="w-full accent-blue-600"
                />
                <div className="flex justify-between text-[10px] text-slate-400 tabular-nums">
                  <span>{fineRange.min}</span>
                  <span>{Math.round((fineRange.min + fineRange.max) / 2)}</span>
                  <span>{fineRange.max}</span>
                </div>
              </>
            )}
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
