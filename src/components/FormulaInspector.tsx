import React, { useState } from 'react';
import { ChevronDown, ChevronUp, Calculator } from 'lucide-react';
import { CalculationResult, ModelSpec, WorkloadConfig } from '../engine/types';
import { getPrecisionBytes } from '../engine/calculator';
import { Lang, TEXT } from '../i18n';
import { formatBytes, formatParams } from '../utils/format';

interface FormulaInspectorProps {
  result: CalculationResult;
  model: ModelSpec;
  workload: WorkloadConfig;
  lang: Lang;
}

export const FormulaInspector: React.FC<FormulaInspectorProps> = ({
  result,
  model,
  workload,
  lang,
}) => {
  const t = TEXT[lang];
  const [open, setOpen] = useState(false);

  const wBytes = getPrecisionBytes(workload.weightPrecision, true);
  const kvBytes = getPrecisionBytes(workload.kvPrecision, false);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70">
      <button
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between px-4 py-3 text-left transition hover:bg-slate-800/40"
      >
        <div className="flex items-center gap-2">
          <Calculator className="h-4 w-4 text-cyan-400" />
          <span className="text-sm font-semibold text-slate-100">{t.formulaTitle}</span>
        </div>
        {open ? (
          <ChevronUp className="h-4 w-4 text-slate-400" />
        ) : (
          <ChevronDown className="h-4 w-4 text-slate-400" />
        )}
      </button>

      {open && (
        <div className="space-y-3 border-t border-slate-800 p-4 text-xs text-slate-300">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            <div className="rounded-lg bg-slate-950/70 p-3 ring-1 ring-slate-800">
              <div className="mb-1.5 font-semibold text-cyan-300">
                1. {lang === 'zh' ? '参数量拆解' : 'Parameter Breakdown'}
              </div>
              <ul className="space-y-1 font-mono text-[11px] text-slate-300 tabular-nums">
                <li>Total Params = {formatParams(result.params.totalParams)}</li>
                <li>Active / Token = {formatParams(result.params.activeParamsPerToken)}</li>
                <li>Embed + LM Head = {formatParams(result.params.embeddingParams)}</li>
                <li>Attention ({model.attentionType.toUpperCase()}) = {formatParams(result.params.attentionParams)}</li>
                {model.isMoE ? (
                  <>
                    <li>Routed Experts ({model.numRoutedExperts}E, k={model.numActiveExperts}) = {formatParams(result.params.routedExpertParams)}</li>
                    <li>
                      Decode E_active(B={workload.batchSize}) = E·(1-(1-k/E)^B) ={' '}
                      <strong className="text-amber-300">{result.decode.expectedActiveExperts.toFixed(1)}</strong>
                    </li>
                  </>
                ) : (
                  <li>Dense FFN ({model.mlpGated ? 'SwiGLU 3x' : '2x'}) = {formatParams(result.params.denseFfnParams)}</li>
                )}
              </ul>
            </div>

            <div className="rounded-lg bg-slate-950/70 p-3 ring-1 ring-slate-800">
              <div className="mb-1.5 font-semibold text-amber-300">
                2. KV Cache {lang === 'zh' ? '计算公式' : 'Formula'}
              </div>
              <div className="space-y-1 font-mono text-[11px] text-slate-300 tabular-nums">
                {model.attentionType === 'mla' ? (
                  <>
                    <div>KV_tok = L × (d_c + d_R) × bytes_kv</div>
                    <div>
                      = {model.numLayers} × ({model.kvLoraRank} + {model.qkRopeHeadDim}) × {kvBytes}B ={' '}
                      <strong className="text-amber-300">{formatBytes(result.vram.kvPerTokenBytes)}/tok</strong>
                    </div>
                  </>
                ) : (
                  <>
                    <div>KV_tok = 2 × L × n_kv × d_h × bytes_kv</div>
                    <div>
                      = 2 × {model.numLayers} × {model.numKeyValueHeads} × {model.headDim} × {kvBytes}B ={' '}
                      <strong className="text-amber-300">{formatBytes(result.vram.kvPerTokenBytes)}/tok</strong>
                    </div>
                  </>
                )}
                <div>
                  KV_total = B({workload.batchSize}) × S({result.totalSeqLen}) × KV_tok ={' '}
                  <strong className="text-amber-300">{result.vram.kvCacheTotalGB.toFixed(2)} GB</strong>
                </div>
                <div>
                  Weights_total = {formatParams(result.params.totalParams)} × {wBytes}B ={' '}
                  <strong className="text-cyan-300">{result.vram.weightsTotalGB.toFixed(2)} GB</strong>
                </div>
              </div>
            </div>

            <div className="rounded-lg bg-slate-950/70 p-3 ring-1 ring-slate-800 md:col-span-2">
              <div className="mb-1.5 font-semibold text-emerald-300">
                3. Roofline & {lang === 'zh' ? '算力/访存瓶颈判定' : 'Bottleneck Criterion'}
              </div>
              <div className="grid grid-cols-1 gap-2 font-mono text-[11px] text-slate-300 tabular-nums md:grid-cols-2">
                <div>
                  <div>Ridge Point = Effective_TFLOPS / Effective_HBM_BW</div>
                  <div>
                    = {result.effectiveTflopsPerGpu.toFixed(1)} / {result.effectiveBandwidthTBps.toFixed(2)} ={' '}
                    <strong className="text-cyan-300">{result.hardwareRidgePoint.toFixed(1)} FLOPs/Byte</strong>
                  </div>
                </div>
                <div>
                  <div>Decode AI = FLOPs_per_GPU / (Bytes_W + Bytes_KV + Bytes_Act)</div>
                  <div>
                    = <strong className="text-amber-300">{result.decode.arithmeticIntensity.toFixed(1)} FLOPs/Byte</strong>{' '}
                    ({result.decode.arithmeticIntensity < result.hardwareRidgePoint ? '< Ridge → Memory-Bound' : '≥ Ridge → Compute-Bound'})
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
