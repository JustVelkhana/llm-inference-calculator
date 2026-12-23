import React, { useState } from 'react';
import { Cpu, Layers, Sliders, ChevronDown, ChevronRight } from 'lucide-react';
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
    <span className="mb-1 block text-[11px] text-slate-400">{label}</span>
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
      className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 tabular-nums outline-none focus:border-cyan-500"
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
  const [openSec, setOpenSec] = useState({ hw: true, model: true, workload: true });

  const updateHw = (patch: Partial<HardwareSpec>) =>
    setHw({ ...hw, ...patch, id: 'custom' });

  const updateModel = (patch: Partial<ModelSpec>) =>
    setModel({ ...model, ...patch, id: 'custom' });

  const updateWorkload = (patch: Partial<WorkloadConfig>) =>
    setWorkload({ ...workload, ...patch });

  // Active TFLOPS field helper
  const activeTflopsKey =
    workload.computePrecision === 'bf16'
      ? 'tflopsBF16'
      : workload.computePrecision === 'fp8'
      ? 'tflopsFP8'
      : workload.computePrecision === 'int8'
      ? 'topsINT8'
      : 'tflopsFP4';

  const handleWeightPrecisionChange = (p: PrecisionType) => {
    // Smartly auto-select compute precision (W4A16 defaults to BF16 compute, FP8 -> FP8, INT8 -> INT8)
    let nextCompute = workload.computePrecision;
    if (p === 'bf16' || p === 'fp32') nextCompute = 'bf16';
    else if (p === 'fp8') nextCompute = 'fp8';
    else if (p === 'int8') nextCompute = 'int8';
    else if (p === 'int4') nextCompute = 'bf16'; // W4A16 standard
    else if (p === 'fp4') nextCompute = 'fp4';
    updateWorkload({ weightPrecision: p, computePrecision: nextCompute });
  };

  return (
    <aside className="space-y-3">
      {/* 1. Hardware & Cluster */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70">
        <button
          onClick={() => setOpenSec((s) => ({ ...s, hw: !s.hw }))}
          className="flex w-full items-center justify-between px-3.5 py-2.5 text-left"
        >
          <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-cyan-300">
            <Cpu className="h-3.5 w-3.5" />
            {t.hardwareSection}
          </span>
          {openSec.hw ? (
            <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
          )}
        </button>

        {openSec.hw && (
          <div className="space-y-3 border-t border-slate-800/80 p-3.5">
            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">{t.gpuPreset}</span>
              <select
                value={HARDWARE_PRESETS.some((h) => h.id === hw.id) ? hw.id : 'custom'}
                onChange={(e) => {
                  const found = HARDWARE_PRESETS.find((h) => h.id === e.target.value);
                  if (found) setHw({ ...found });
                }}
                className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500"
              >
                {HARDWARE_PRESETS.map((preset) => (
                  <option key={preset.id} value={preset.id}>
                    {preset.name}
                  </option>
                ))}
                {!HARDWARE_PRESETS.some((h) => h.id === hw.id) && (
                  <option value="custom">Custom Hardware</option>
                )}
              </select>
            </label>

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

            {/* Parallelism */}
            <div>
              <span className="mb-1.5 block text-[11px] text-slate-400">{t.parallelism}</span>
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
                  label={model.isMoE ? 'EP (MoE)' : 'EP (N/A)'}
                  value={model.isMoE ? workload.epSize : 1}
                  min={1}
                  max={256}
                  onChange={(v) =>
                    model.isMoE && updateWorkload({ epSize: Math.max(1, Math.round(v)) })
                  }
                />
              </div>
            </div>

            {model.attentionType === 'mla' && workload.tpSize > 1 && (
              <label className="flex cursor-pointer items-center gap-2 text-[11px] text-slate-300">
                <input
                  type="checkbox"
                  checked={workload.mlaDpAttention}
                  onChange={(e) => updateWorkload({ mlaDpAttention: e.target.checked })}
                  className="rounded border-slate-700 bg-slate-950 text-cyan-500"
                />
                <span>{t.mlaDpAttn}</span>
              </label>
            )}

            {/* Efficiency Mode Toggle */}
            <div className="rounded-lg border border-slate-800/80 bg-slate-950/60 p-2.5">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-[11px] text-slate-400">{t.efficiencyMode}</span>
                <button
                  onClick={() =>
                    updateWorkload({ usePracticalEfficiency: !workload.usePracticalEfficiency })
                  }
                  className={`rounded-md px-2 py-0.5 text-[10.5px] font-medium transition ${
                    workload.usePracticalEfficiency
                      ? 'bg-amber-500/20 text-amber-300'
                      : 'bg-cyan-500/20 text-cyan-300'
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

      {/* 2. Model Architecture */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70">
        <button
          onClick={() => setOpenSec((s) => ({ ...s, model: !s.model }))}
          className="flex w-full items-center justify-between px-3.5 py-2.5 text-left"
        >
          <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-indigo-300">
            <Layers className="h-3.5 w-3.5" />
            {t.modelSection}
          </span>
          {openSec.model ? (
            <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
          )}
        </button>

        {openSec.model && (
          <div className="space-y-3 border-t border-slate-800/80 p-3.5">
            <label className="block">
              <span className="mb-1 block text-[11px] text-slate-400">{t.modelPreset}</span>
              <select
                value={MODEL_PRESETS.some((m) => m.id === model.id) ? model.id : 'custom'}
                onChange={(e) => {
                  const found = MODEL_PRESETS.find((m) => m.id === e.target.value);
                  if (found) setModel({ ...found });
                }}
                className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-indigo-500"
              >
                {MODEL_PRESETS.map((preset) => (
                  <option key={preset.id} value={preset.id}>
                    {preset.name}
                  </option>
                ))}
                {!MODEL_PRESETS.some((m) => m.id === model.id) && (
                  <option value="custom">Custom Model</option>
                )}
              </select>
            </label>

            {/* Attention Mechanism Switch */}
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] text-slate-400">{t.attnType}</span>
              <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-[11px]">
                <button
                  onClick={() => updateModel({ attentionType: 'gqa' })}
                  className={`rounded-md px-2.5 py-0.5 font-medium ${
                    model.attentionType === 'gqa'
                      ? 'bg-indigo-500/25 text-indigo-200'
                      : 'text-slate-400'
                  }`}
                >
                  GQA / MHA
                </button>
                <button
                  onClick={() => updateModel({ attentionType: 'mla' })}
                  className={`rounded-md px-2.5 py-0.5 font-medium ${
                    model.attentionType === 'mla'
                      ? 'bg-indigo-500/25 text-indigo-200'
                      : 'text-slate-400'
                  }`}
                >
                  MLA (DeepSeek)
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
                    label="kv_lora_rank (d_c)"
                    value={model.kvLoraRank}
                    min={16}
                    step={64}
                    onChange={(v) => updateModel({ kvLoraRank: Math.max(16, Math.round(v)) })}
                  />
                  <NumberInput
                    label="qk_rope_dim (d_R)"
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

            <div className="flex flex-wrap gap-4 pt-1">
              <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-300">
                <input
                  type="checkbox"
                  checked={model.mlpGated}
                  onChange={(e) => updateModel({ mlpGated: e.target.checked })}
                  className="rounded border-slate-700 bg-slate-950"
                />
                {t.swiglu}
              </label>
              <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-300">
                <input
                  type="checkbox"
                  checked={model.tieWordEmbeddings}
                  onChange={(e) => updateModel({ tieWordEmbeddings: e.target.checked })}
                  className="rounded border-slate-700 bg-slate-950"
                />
                {t.tieEmbed}
              </label>
              <label className="flex cursor-pointer items-center gap-1.5 text-[11px] font-medium text-amber-300">
                <input
                  type="checkbox"
                  checked={model.isMoE}
                  onChange={(e) => updateModel({ isMoE: e.target.checked })}
                  className="rounded border-slate-700 bg-slate-950"
                />
                {t.moeEnabled}
              </label>
            </div>

            {model.isMoE && (
              <div className="grid grid-cols-2 gap-2 rounded-lg border border-amber-500/20 bg-amber-500/5 p-2.5">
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

      {/* 3. Workload & Precision */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70">
        <button
          onClick={() => setOpenSec((s) => ({ ...s, workload: !s.workload }))}
          className="flex w-full items-center justify-between px-3.5 py-2.5 text-left"
        >
          <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-amber-300">
            <Sliders className="h-3.5 w-3.5" />
            {t.workloadSection}
          </span>
          {openSec.workload ? (
            <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
          )}
        </button>

        {openSec.workload && (
          <div className="space-y-3 border-t border-slate-800/80 p-3.5">
            {/* Batch Size Slider + Input */}
            <div>
              <div className="mb-1 flex items-center justify-between">
                <span className="text-[11px] text-slate-400">{t.batchSize}</span>
                <input
                  type="number"
                  min={1}
                  max={4096}
                  value={workload.batchSize}
                  onChange={(e) => {
                    const v = parseInt(e.target.value, 10);
                    if (!Number.isNaN(v)) updateWorkload({ batchSize: Math.max(1, v) });
                  }}
                  className="w-20 rounded border border-slate-800 bg-slate-950 px-2 py-0.5 text-right text-xs font-semibold text-amber-300 tabular-nums outline-none focus:border-amber-500"
                />
              </div>
              <input
                type="range"
                min={0}
                max={9}
                step={0.05}
                value={Math.min(9, Math.log2(Math.max(1, workload.batchSize)))}
                onChange={(e) => {
                  const val = Math.round(Math.pow(2, parseFloat(e.target.value)));
                  updateWorkload({ batchSize: Math.max(1, val) });
                }}
                className="w-full accent-amber-400"
              />
              <div className="flex justify-between text-[10px] text-slate-500 tabular-nums">
                <span>1</span>
                <span>8</span>
                <span>32</span>
                <span>128</span>
                <span>512</span>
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

            {/* Precision Selectors */}
            <div className="grid grid-cols-3 gap-2">
              <label className="block">
                <span className="mb-1 block text-[11px] text-slate-400">{t.weightPrec}</span>
                <select
                  value={workload.weightPrecision}
                  onChange={(e) => handleWeightPrecisionChange(e.target.value as PrecisionType)}
                  className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 outline-none focus:border-amber-500"
                >
                  <option value="bf16">BF16/FP16</option>
                  <option value="fp8">FP8</option>
                  <option value="int8">INT8</option>
                  <option value="int4">INT4 (AWQ)</option>
                  <option value="fp4">FP4</option>
                  <option value="fp32">FP32</option>
                </select>
              </label>

              <label className="block">
                <span className="mb-1 block text-[11px] text-slate-400">{t.kvPrec}</span>
                <select
                  value={workload.kvPrecision}
                  onChange={(e) =>
                    updateWorkload({ kvPrecision: e.target.value as PrecisionType })
                  }
                  className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 outline-none focus:border-amber-500"
                >
                  <option value="bf16">BF16/FP16</option>
                  <option value="fp8">FP8</option>
                  <option value="int8">INT8</option>
                  <option value="int4">INT4</option>
                </select>
              </label>

              <label className="block">
                <span className="mb-1 block text-[11px] text-slate-400">{t.computePrec}</span>
                <select
                  value={workload.computePrecision}
                  onChange={(e) =>
                    updateWorkload({
                      computePrecision: e.target.value as WorkloadConfig['computePrecision'],
                    })
                  }
                  className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 outline-none focus:border-amber-500"
                >
                  <option value="bf16">BF16/FP16</option>
                  <option value="fp8">FP8</option>
                  <option value="int8">INT8</option>
                  <option value="fp4">FP4</option>
                </select>
              </label>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="block">
                <span className="mb-1 block text-[11px] text-slate-400">{t.decodeCtxEval}</span>
                <select
                  value={workload.decodeContextMode}
                  onChange={(e) =>
                    updateWorkload({
                      decodeContextMode: e.target.value as 'peak' | 'average',
                    })
                  }
                  className="w-full rounded-lg border border-slate-800 bg-slate-950 px-2 py-1.5 text-xs text-slate-100 outline-none"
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
          </div>
        )}
      </div>
    </aside>
  );
};
