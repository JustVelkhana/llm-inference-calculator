import { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Check,
  Cpu,
  Database,
  Gauge,
  Github,
  Languages,
  Share2,
  Zap,
} from 'lucide-react';
import {
  calculateInference,
  generateBatchSweep,
  generateSeqSweep,
} from './engine/calculator';
import {
  DEFAULT_WORKLOAD,
  HARDWARE_PRESETS,
  MODEL_PRESETS,
  QUICK_SCENARIOS,
} from './engine/presets';
import { HardwareSpec, ModelSpec, QuickScenario, WorkloadConfig } from './engine/types';
import { Lang, TEXT } from './i18n';
import { formatBytes, formatGB, formatMs, formatParams, formatTps } from './utils/format';
import { ConfigSidebar } from './components/ConfigSidebar';
import { RooflineChart } from './components/RooflineChart';
import { VramBreakdownCard } from './components/VramBreakdownCard';
import {
  BottleneckPanel,
  getBottleneckLabel,
  getBottleneckStyle,
} from './components/BottleneckPanel';
import { SweepChart } from './components/SweepChart';
import { FormulaInspector } from './components/FormulaInspector';

function loadInitialState(): {
  hw: HardwareSpec;
  model: ModelSpec;
  workload: WorkloadConfig;
  lang: Lang;
} {
  const defaultHw = HARDWARE_PRESETS[0];
  const defaultModel = MODEL_PRESETS[0];
  try {
    const params = new URLSearchParams(window.location.search);
    const hwId = params.get('hw');
    const modelId = params.get('model');
    const langParam = params.get('lang');
    const lang: Lang = langParam === 'en' ? 'en' : 'zh';
    const hw = HARDWARE_PRESETS.find((h) => h.id === hwId) ?? defaultHw;
    const model = MODEL_PRESETS.find((m) => m.id === modelId) ?? defaultModel;
    const workload: WorkloadConfig = {
      ...DEFAULT_WORKLOAD,
      ...(params.get('b') ? { batchSize: Math.max(1, Number(params.get('b'))) } : {}),
      ...(params.get('sin') ? { prefillLen: Math.max(1, Number(params.get('sin'))) } : {}),
      ...(params.get('sout') ? { decodeLen: Math.max(0, Number(params.get('sout'))) } : {}),
      ...(params.get('tp') ? { tpSize: Math.max(1, Number(params.get('tp'))) } : {}),
      ...(params.get('pp') ? { ppSize: Math.max(1, Number(params.get('pp'))) } : {}),
      ...(params.get('ep') ? { epSize: Math.max(1, Number(params.get('ep'))) } : {}),
      ...(params.get('wp') ? { weightPrecision: params.get('wp') as WorkloadConfig['weightPrecision'] } : {}),
      ...(params.get('kvp') ? { kvPrecision: params.get('kvp') as WorkloadConfig['kvPrecision'] } : {}),
      ...(params.get('cp') ? { computePrecision: params.get('cp') as WorkloadConfig['computePrecision'] } : {}),
    };
    return { hw: { ...hw }, model: { ...model }, workload, lang };
  } catch {
    return {
      hw: { ...defaultHw },
      model: { ...defaultModel },
      workload: { ...DEFAULT_WORKLOAD },
      lang: 'zh',
    };
  }
}

export default function App() {
  const initial = useMemo(() => loadInitialState(), []);
  const [lang, setLang] = useState<Lang>(initial.lang);
  const [hw, setHw] = useState<HardwareSpec>(initial.hw);
  const [model, setModel] = useState<ModelSpec>(initial.model);
  const [workload, setWorkload] = useState<WorkloadConfig>(initial.workload);
  const [copied, setCopied] = useState(false);

  const t = TEXT[lang];

  const result = useMemo(
    () => calculateInference(hw, model, workload),
    [hw, model, workload]
  );

  const batchSweep = useMemo(
    () => generateBatchSweep(hw, model, workload),
    [hw, model, workload]
  );

  const seqSweep = useMemo(
    () => generateSeqSweep(hw, model, workload),
    [hw, model, workload]
  );

  const applyScenario = (sc: QuickScenario) => {
    const nextHw = HARDWARE_PRESETS.find((h) => h.id === sc.hardwareId);
    const nextModel = MODEL_PRESETS.find((m) => m.id === sc.modelId);
    if (nextHw) setHw({ ...nextHw });
    if (nextModel) setModel({ ...nextModel });
    setWorkload({ ...DEFAULT_WORKLOAD, ...sc.workload });
  };

  const copyShareUrl = () => {
    const url = new URL(window.location.href);
    url.searchParams.set('hw', hw.id);
    url.searchParams.set('model', model.id);
    url.searchParams.set('b', String(workload.batchSize));
    url.searchParams.set('sin', String(workload.prefillLen));
    url.searchParams.set('sout', String(workload.decodeLen));
    url.searchParams.set('tp', String(workload.tpSize));
    url.searchParams.set('pp', String(workload.ppSize));
    url.searchParams.set('ep', String(workload.epSize));
    url.searchParams.set('wp', workload.weightPrecision);
    url.searchParams.set('kvp', workload.kvPrecision);
    url.searchParams.set('cp', workload.computePrecision);
    url.searchParams.set('lang', lang);
    window.history.replaceState({}, '', url.toString());
    navigator.clipboard?.writeText(url.toString());
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const decodeStyle = getBottleneckStyle(result.decode.bottleneck);
  const prefillStyle = getBottleneckStyle(result.prefill.bottleneck);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-500 to-indigo-600 shadow-lg shadow-cyan-500/20">
              <Cpu className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-white">{t.title}</h1>
                <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                  {formatParams(result.params.totalParams)}
                  {model.isMoE ? ` (A${formatParams(result.params.activeParamsPerToken)})` : ''}
                </span>
              </div>
              <p className="text-xs text-slate-400">{t.subtitle}</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={copyShareUrl}
              className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-200"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Share2 className="h-3.5 w-3.5" />}
              {copied ? t.copied : t.shareLink}
            </button>
            <button
              onClick={() => setLang((l) => (l === 'zh' ? 'en' : 'zh'))}
              className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 transition hover:border-slate-700"
            >
              <Languages className="h-3.5 w-3.5 text-cyan-400" />
              {lang === 'zh' ? 'EN' : '中文'}
            </button>
            <a
              href="https://github.com/JustVelkhana/llm-inference-optimizer-calc"
              target="_blank"
              rel="noreferrer"
              className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300 transition hover:border-slate-700 hover:text-white"
              title="GitHub Repository"
            >
              <Github className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">GitHub</span>
            </a>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] px-4 py-4">
        {/* Quick Scenarios Bar */}
        <div className="mb-4 flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
            {t.scenarios}:
          </span>
          {QUICK_SCENARIOS.map((sc) => (
            <button
              key={sc.id}
              onClick={() => applyScenario(sc)}
              title={lang === 'zh' ? sc.descZh : sc.descEn}
              className="rounded-full border border-slate-800 bg-slate-900/80 px-3 py-1 text-[11px] text-slate-300 transition hover:border-cyan-500/50 hover:bg-slate-800 hover:text-cyan-200"
            >
              {lang === 'zh' ? sc.labelZh : sc.labelEn}
            </button>
          ))}
        </div>

        {/* Main 2-Column Layout */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Left Config Sidebar */}
          <div className="lg:col-span-4 xl:col-span-3">
            <ConfigSidebar
              hw={hw}
              setHw={setHw}
              model={model}
              setModel={setModel}
              workload={workload}
              setWorkload={setWorkload}
              lang={lang}
            />
          </div>

          {/* Right Dashboard */}
          <div className="space-y-4 lg:col-span-8 xl:col-span-9">
            {/* Hero Verdict Cards */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
              {/* 1. Decode Bottleneck Verdict */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
                <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
                  <span className="flex items-center gap-1.5">
                    <Gauge className="h-3.5 w-3.5 text-amber-400" />
                    {t.decodeBottleneck}
                  </span>
                  <span className="font-mono text-slate-500">
                    B*={Number.isFinite(result.criticalBatchSize) ? result.criticalBatchSize : '∞'}
                  </span>
                </div>
                <div className={`mb-2 inline-block rounded-md border px-2 py-0.5 text-xs font-semibold ${decodeStyle.badge}`}>
                  {getBottleneckLabel(result.decode.bottleneck, lang)}
                </div>
                <div className="flex items-baseline justify-between text-[11px] text-slate-400 tabular-nums">
                  <span>
                    AI <strong className="text-slate-100">{result.decode.arithmeticIntensity.toFixed(1)}</strong> / {result.hardwareRidgePoint.toFixed(0)}
                  </span>
                  <span>
                    {t.readWeights} {result.decode.weightTrafficSharePct.toFixed(0)}% · KV {result.decode.kvTrafficSharePct.toFixed(0)}%
                  </span>
                </div>
              </div>

              {/* 2. Prefill Bottleneck Verdict */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
                <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
                  <span className="flex items-center gap-1.5">
                    <Zap className="h-3.5 w-3.5 text-indigo-400" />
                    {t.prefillBottleneck}
                  </span>
                  <span className="font-mono text-slate-500">
                    AI {result.prefill.arithmeticIntensity.toFixed(0)}
                  </span>
                </div>
                <div className={`mb-2 inline-block rounded-md border px-2 py-0.5 text-xs font-semibold ${prefillStyle.badge}`}>
                  {getBottleneckLabel(result.prefill.bottleneck, lang)}
                </div>
                <div className="flex items-baseline justify-between text-[11px] text-slate-400 tabular-nums">
                  <span>
                    {t.ttftLabel}: <strong className="text-slate-100">{formatMs(result.prefill.stepTimeMs)}</strong>
                  </span>
                  <span>{formatTps(result.prefill.throughputTokPerSec)} tok/s</span>
                </div>
              </div>

              {/* 3. KV Cache Footprint */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
                <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-400">
                  <span className="flex items-center gap-1.5">
                    <Database className="h-3.5 w-3.5 text-amber-400" />
                    {t.kvCacheCard}
                  </span>
                  <span className="font-mono text-amber-300/80">
                    {formatBytes(result.vram.kvPerTokenBytes)}/tok
                  </span>
                </div>
                <div className="mb-1 text-xl font-bold text-amber-300 tabular-nums">
                  {formatGB(result.vram.kvCachePerGpuGB)}{' '}
                  <span className="text-xs font-normal text-slate-400">/ {t.perGpu}</span>
                </div>
                <div className="flex justify-between text-[11px] text-slate-400 tabular-nums">
                  <span>
                    {t.clusterTotal}: <strong className="text-slate-200">{formatGB(result.vram.kvCacheTotalGB)}</strong>
                  </span>
                  <span>
                    Max B: <strong className="text-slate-200">{result.vram.maxBatchSizeFit}</strong>
                  </span>
                </div>
              </div>

              {/* 4. VRAM Status & Decode Throughput */}
              <div
                className={`rounded-xl border p-3.5 ${
                  result.vram.isOOM
                    ? 'border-rose-500/50 bg-rose-950/25'
                    : 'border-slate-800 bg-slate-900/80'
                }`}
              >
                <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-400">
                  <span className="flex items-center gap-1.5">
                    <Activity className="h-3.5 w-3.5 text-emerald-400" />
                    {t.vramStatusCard}
                  </span>
                  <span className={result.vram.isOOM ? 'font-bold text-rose-400' : 'text-emerald-400'}>
                    {result.vram.utilizationPct.toFixed(0)}%
                  </span>
                </div>
                <div className="mb-1 text-xl font-bold tabular-nums">
                  <span className={result.vram.isOOM ? 'text-rose-400' : 'text-slate-100'}>
                    {formatGB(result.vram.totalUsedPerGpuGB)}
                  </span>{' '}
                  <span className="text-xs font-normal text-slate-400">/ {hw.vramGB} GB</span>
                </div>
                <div className="flex justify-between text-[11px] text-slate-400 tabular-nums">
                  <span>
                    TPOT <strong className="text-slate-200">{formatMs(result.decode.stepTimeMs)}</strong>
                  </span>
                  <span className="text-emerald-300">
                    {formatTps(result.decode.throughputTokPerSec)} tok/s
                  </span>
                </div>
              </div>
            </div>

            {/* Warnings Strip */}
            {result.warnings.length > 0 && (
              <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5">
                <div className="mb-1 flex items-center gap-1.5 text-xs font-semibold text-amber-300">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  {t.warningsTitle}
                </div>
                <ul className="space-y-0.5 text-xs text-amber-100/90">
                  {result.warnings.map((w, i) => (
                    <li key={i}>• {w[lang]}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* VRAM & KV Cache Breakdown */}
            <VramBreakdownCard
              result={result}
              model={model}
              workload={workload}
              lang={lang}
            />

            {/* Roofline Chart */}
            <RooflineChart result={result} batchSweep={batchSweep} lang={lang} />

            {/* Phase Comparison: Decode vs Prefill Traffic & Latency */}
            <BottleneckPanel result={result} model={model} lang={lang} />

            {/* Sensitivity Sweep Charts */}
            <SweepChart
              result={result}
              batchSweep={batchSweep}
              seqSweep={seqSweep}
              currentBatch={workload.batchSize}
              lang={lang}
            />

            {/* Formula Inspector */}
            <FormulaInspector
              result={result}
              model={model}
              workload={workload}
              lang={lang}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
