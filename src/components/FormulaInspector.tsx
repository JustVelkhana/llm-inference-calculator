import React from 'react';
import { CalculationResult, ModelSpec, WorkloadConfig } from '../engine/types';
import { getPrecisionBytes } from '../engine/calculator';
import { Lang } from '../i18n';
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
  const wBytes = getPrecisionBytes(workload.weightPrecision, true);
  const kvBytes = getPrecisionBytes(workload.kvPrecision, false);

  return (
    <div className="grid grid-cols-1 gap-3 text-xs text-slate-700 md:grid-cols-2">
      <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3.5">
        <div className="mb-2 font-semibold text-slate-900">
          1. {lang === 'zh' ? '参数量拆解' : 'Parameter Breakdown'}
        </div>
        <ul className="space-y-1 font-mono text-[11px] text-slate-600 tabular-nums">
          <li>Total Params = <strong className="text-slate-900">{formatParams(result.params.totalParams)}</strong></li>
          <li>Active / Token = <strong className="text-slate-900">{formatParams(result.params.activeParamsPerToken)}</strong></li>
          <li>Embed + LM Head = {formatParams(result.params.embeddingParams)}</li>
          <li>Attention ({model.attentionType.toUpperCase()}) = {formatParams(result.params.attentionParams)}</li>
          {model.isMoE ? (
            <>
              <li>Routed Experts ({model.numRoutedExperts}E, k={model.numActiveExperts}) = {formatParams(result.params.routedExpertParams)}</li>
              <li>
                Decode E_active(B={workload.batchSize}) ={' '}
                <strong className="text-amber-700">{result.decode.expectedActiveExperts.toFixed(1)}</strong>
              </li>
            </>
          ) : (
            <li>Dense FFN ({model.mlpGated ? 'SwiGLU 3x' : '2x'}) = {formatParams(result.params.denseFfnParams)}</li>
          )}
        </ul>
      </div>

      <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3.5">
        <div className="mb-2 font-semibold text-slate-900">
          2. KV Cache {lang === 'zh' ? '计算公式' : 'Formula'}
        </div>
        <div className="space-y-1 font-mono text-[11px] text-slate-600 tabular-nums">
          {model.attentionType === 'mla' ? (
            <>
              <div>KV_tok = L × (d_c + d_R) × bytes_kv</div>
              <div>
                = {model.numLayers} × ({model.kvLoraRank} + {model.qkRopeHeadDim}) × {kvBytes}B ={' '}
                <strong className="text-amber-700">{formatBytes(result.vram.kvPerTokenBytes)}/tok</strong>
              </div>
            </>
          ) : (
            <>
              <div>KV_tok = 2 × L × n_kv × d_h × bytes_kv</div>
              <div>
                = 2 × {model.numLayers} × {model.numKeyValueHeads} × {model.headDim} × {kvBytes}B ={' '}
                <strong className="text-amber-700">{formatBytes(result.vram.kvPerTokenBytes)}/tok</strong>
              </div>
            </>
          )}
          <div>
            KV_total = B({workload.batchSize}) × S({result.totalSeqLen}) × KV_tok ={' '}
            <strong className="text-amber-700">{result.vram.kvCacheTotalGB.toFixed(2)} GB</strong>
          </div>
          <div>
            Weights_total = {formatParams(result.params.totalParams)} × {wBytes}B ={' '}
            <strong className="text-blue-700">{result.vram.weightsTotalGB.toFixed(2)} GB</strong>
          </div>
        </div>
      </div>

      <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3.5 md:col-span-2">
        <div className="mb-2 font-semibold text-slate-900">
          3. Roofline & {lang === 'zh' ? '瓶颈判定准则' : 'Bottleneck Criterion'}
        </div>
        <div className="grid grid-cols-1 gap-2 font-mono text-[11px] text-slate-600 tabular-nums md:grid-cols-2">
          <div>
            <div>Ridge Point = Effective_TFLOPS / Effective_HBM_BW</div>
            <div>
              = {result.effectiveTflopsPerGpu.toFixed(1)} / {result.effectiveBandwidthTBps.toFixed(2)} ={' '}
              <strong className="text-blue-700">{result.hardwareRidgePoint.toFixed(1)} FLOPs/Byte</strong>
            </div>
          </div>
          <div>
            <div>Decode AI = FLOPs_per_GPU / (Bytes_W + Bytes_KV + Bytes_Act)</div>
            <div>
              = <strong className="text-amber-700">{result.decode.arithmeticIntensity.toFixed(1)} FLOPs/Byte</strong>{' '}
              ({result.decode.arithmeticIntensity < result.hardwareRidgePoint ? '< Ridge → Memory-Bound' : '≥ Ridge → Compute-Bound'})
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
