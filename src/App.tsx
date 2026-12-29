import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  Cpu,
  FileText,
  Github,
  Languages,
  Layers,
  Share2,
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
import { SlaPdPlanner } from './components/SlaPdPlanner';
import { ComparePanel } from './components/ComparePanel';
import { HfImportModal } from './components/HfImportModal';
import { ReportModal } from './components/ReportModal';

type AnalysisTab = 'roofline' | 'phases' | 'sweep' | 'planner' | 'compare' | 'formulas';

function loadInitialState(): {
  hw: HardwareSpec;
  model: ModelSpec;
  workload: WorkloadConfig;
  lang: Lang;
} {
  const defaultHw = HARDWARE_PRESETS.find((h) => h.id === 'h100-sxm') ?? HARDWARE_PRESETS[0];
  const defaultModel = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-70b') ?? MODEL_PRESETS[0];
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
      ...(params.get('pc') ? { prefixCacheHitPct: Math.max(0, Math.min(95, Number(params.get('pc')))) } : {}),
      ...(params.get('spec') === '1' ? { speculativeEnabled: true } : {}),
      ...(params.get('k') ? { speculativeSteps: Math.max(1, Math.min(8, Number(params.get('k')))) } : {}),
      ...(params.get('alpha') ? { speculativeAcceptRate: Math.max(0.1, Math.min(0.99, Number(params.get('alpha')))) } : {}),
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
  const [activeTab, setActiveTab] = useState<AnalysisTab>('roofline');
  const [reportOpen, setReportOpen] = useState(false);
  const [hfModalOpen, setHfModalOpen] = useState(false);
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
    if ((workload.prefixCacheHitPct ?? 0) > 0) {
      url.searchParams.set('pc', String(workload.prefixCacheHitPct));
    } else {
      url.searchParams.delete('pc');
    }
    if (workload.speculativeEnabled) {
      url.searchParams.set('spec', '1');
      url.searchParams.set('k', String(workload.speculativeSteps ?? 3));
      url.searchParams.set('alpha', String(workload.speculativeAcceptRate ?? 0.75));
    } else {
      url.searchParams.delete('spec');
      url.searchParams.delete('k');
      url.searchParams.delete('alpha');
    }
    url.searchParams.set('lang', lang);
    window.history.replaceState({}, '', url.toString());
    navigator.clipboard?.writeText(url.toString());
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const decodeStyle = getBottleneckStyle(result.decode.bottleneck);

  const tabs: { id: AnalysisTab; label: string }[] = [
    { id: 'roofline', label: lang === 'zh' ? 'Roofline 屋顶线' : 'Roofline' },
    { id: 'phases', label: lang === 'zh' ? 'Prefill / Decode 拆解' : 'Prefill vs Decode' },
    { id: 'sweep', label: lang === 'zh' ? 'Batch / 长度扫描' : 'Sensitivity Sweep' },
    { id: 'planner', label: lang === 'zh' ? 'SLA 寻优 & PD 分离' : 'SLA & PD Planner' },
    { id: 'compare', label: lang === 'zh' ? 'A/B 方案对比 & 成本' : 'A/B Compare & Cost' },
    { id: 'formulas', label: lang === 'zh' ? '计算公式' : 'Formulas' },
  ];

  const handleApplyPlannerPatch = (patch: Partial<WorkloadConfig>) => {
    setWorkload((prev) => ({ ...prev, ...patch }));
    setActiveTab('roofline');
  };

  const handleApplyCompareScheme = (
    nextHw: HardwareSpec,
    nextModel: ModelSpec,
    nextWorkload: WorkloadConfig
  ) => {
    setHw({ ...nextHw });
    setModel({ ...nextModel });
    setWorkload({ ...nextWorkload });
    setActiveTab('roofline');
  };

  return (
    <div className="min-h-screen bg-white text-slate-900">
      {/* Minimal White Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-3 px-5 py-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white">
              <Cpu className="h-4 w-4" />
            </div>
            <div className="flex items-baseline gap-2.5">
              <h1 className="text-base font-semibold tracking-tight text-slate-900">{t.title}</h1>
              <span className="hidden text-xs text-slate-400 sm:inline tabular-nums">
                {formatParams(result.params.totalParams)}
                {model.isMoE ? ` / A${formatParams(result.params.activeParamsPerToken)}` : ''}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <a
              href="https://justvelkhana.github.io/llm-engine-simulator/"
              target="_blank"
              rel="noreferrer"
              className="hidden items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50/70 px-2.5 py-1.5 text-xs font-medium text-indigo-700 transition hover:bg-indigo-100 sm:flex"
              title={lang === 'zh' ? '配套项目：vLLM 调度 & PagedAttention 交互式模拟器' : 'Companion: vLLM Engine & PagedAttention Interactive Simulator'}
            >
              <Layers className="h-3.5 w-3.5" />
              {lang === 'zh' ? '引擎模拟器' : 'Engine Sim'}
            </a>
            <button
              type="button"
              onClick={() => setReportOpen(true)}
              className="flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-slate-800"
            >
              <FileText className="h-3.5 w-3.5" />
              {lang === 'zh' ? '生成报告' : 'Report'}
            </button>
            <button
              type="button"
              onClick={copyShareUrl}
              className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-600 transition hover:bg-slate-50 hover:text-slate-900"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Share2 className="h-3.5 w-3.5" />}
              {copied ? t.copied : t.shareLink}
            </button>
            <button
              type="button"
              onClick={() => setLang((l) => (l === 'zh' ? 'en' : 'zh'))}
              className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-600 transition hover:bg-slate-50 hover:text-slate-900"
            >
              <Languages className="h-3.5 w-3.5" />
              {lang === 'zh' ? 'EN' : '中文'}
            </button>
            <a
              href="https://github.com/JustVelkhana/llm-inference-calculator"
              target="_blank"
              rel="noreferrer"
              className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-600 transition hover:bg-slate-50 hover:text-slate-900"
              title="GitHub"
            >
              <Github className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1360px] px-5 py-5">
        {/* Quick Scenarios (2 clean rows: Cluster / Data Center + Single-GPU Local Quantized) */}
        <div className="mb-5 space-y-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="w-24 shrink-0 text-xs text-slate-400">
              {lang === 'zh' ? '集群典型场景:' : 'Data Center:'}
            </span>
            {QUICK_SCENARIOS.filter((s) => s.group === 'cluster').map((sc) => (
              <button
                key={sc.id}
                type="button"
                onClick={() => applyScenario(sc)}
                title={lang === 'zh' ? sc.descZh : sc.descEn}
                className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs text-slate-600 transition hover:border-blue-300 hover:bg-blue-50/50 hover:text-blue-700"
              >
                {lang === 'zh' ? sc.labelZh : sc.labelEn}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="w-24 shrink-0 text-xs text-slate-400">
              {lang === 'zh' ? '单卡量化场景:' : 'Single-GPU:'}
            </span>
            {QUICK_SCENARIOS.filter((s) => s.group === 'local').map((sc) => (
              <button
                key={sc.id}
                type="button"
                onClick={() => applyScenario(sc)}
                title={lang === 'zh' ? sc.descZh : sc.descEn}
                className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs text-slate-600 transition hover:border-blue-300 hover:bg-blue-50/50 hover:text-blue-700"
              >
                {lang === 'zh' ? sc.labelZh : sc.labelEn}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left Config Sidebar */}
          <div className="lg:col-span-4 xl:col-span-3">
            <ConfigSidebar
              hw={hw}
              setHw={setHw}
              model={model}
              setModel={setModel}
              workload={workload}
              setWorkload={setWorkload}
              onOpenHfImport={() => setHfModalOpen(true)}
              lang={lang}
            />
          </div>

          {/* Right Main Content */}
          <div className="space-y-4 lg:col-span-8 xl:col-span-9">
            {/* 4 Clean KPI Cards */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
              {/* 1. Decode Bottleneck */}
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="mb-2 flex items-center justify-between text-xs text-slate-500">
                  <span>{t.decodeBottleneck}</span>
                  <span className="font-mono text-[11px] text-slate-400">
                    B*={Number.isFinite(result.criticalBatchSize) ? result.criticalBatchSize : '∞'}
                  </span>
                </div>
                <div className={`mb-2 inline-block rounded-md border px-2 py-0.5 text-xs font-semibold ${decodeStyle.badge}`}>
                  {getBottleneckLabel(result.decode.bottleneck, lang)}
                </div>
                <div className="text-xs text-slate-500 tabular-nums">
                  {t.readWeights} <strong className="text-slate-900">{result.decode.weightTrafficSharePct.toFixed(0)}%</strong> · KV <strong className="text-slate-900">{result.decode.kvTrafficSharePct.toFixed(0)}%</strong>
                </div>
              </div>

              {/* 2. KV Cache */}
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="mb-1.5 flex items-center justify-between text-xs text-slate-500">
                  <span>{t.kvCacheCard}</span>
                  <span className="font-mono text-[11px] text-slate-400">
                    {formatBytes(result.vram.kvPerTokenBytes)}/tok
                  </span>
                </div>
                <div className="mb-1 text-2xl font-semibold tracking-tight text-slate-900 tabular-nums">
                  {formatGB(result.vram.kvCachePerGpuGB)}
                  <span className="ml-1 text-xs font-normal text-slate-400">/ {t.perGpu}</span>
                </div>
                <div className="text-xs text-slate-500 tabular-nums">
                  {t.clusterTotal}: <strong className="text-slate-800">{formatGB(result.vram.kvCacheTotalGB)}</strong>
                </div>
              </div>

              {/* 3. VRAM Total */}
              <div
                className={`rounded-xl border p-4 ${
                  result.vram.isOOM
                    ? 'border-rose-200 bg-rose-50/40'
                    : 'border-slate-200 bg-white'
                }`}
              >
                <div className="mb-1.5 flex items-center justify-between text-xs text-slate-500">
                  <span>{lang === 'zh' ? '单卡总显存' : 'VRAM / GPU'}</span>
                  <span className={`font-medium tabular-nums ${result.vram.isOOM ? 'text-rose-600' : 'text-emerald-600'}`}>
                    {result.vram.utilizationPct.toFixed(0)}%
                  </span>
                </div>
                <div className="mb-1 text-2xl font-semibold tracking-tight tabular-nums">
                  <span className={result.vram.isOOM ? 'text-rose-600' : 'text-slate-900'}>
                    {formatGB(result.vram.totalUsedPerGpuGB)}
                  </span>
                  <span className="ml-1 text-xs font-normal text-slate-400">/ {hw.vramGB} GB</span>
                </div>
                <div className="text-xs text-slate-500 tabular-nums">
                  {t.maxBatchFit}: <strong className="text-slate-800">{result.vram.maxBatchSizeFit}</strong>
                </div>
              </div>

              {/* 4. Speed & Latency */}
              <div className="rounded-xl border border-slate-200 bg-white p-4">
                <div className="mb-1.5 flex items-center justify-between text-xs text-slate-500">
                  <span>{lang === 'zh' ? '推理吞吐 & 延迟' : 'Speed & Latency'}</span>
                  <span className="font-mono text-[11px] text-slate-400">
                    TTFT {formatMs(result.prefill.stepTimeMs)}
                  </span>
                </div>
                <div className="mb-1 text-2xl font-semibold tracking-tight text-slate-900 tabular-nums">
                  {formatTps(result.decode.throughputTokPerSec)}
                  <span className="ml-1 text-xs font-normal text-slate-400">tok/s</span>
                </div>
                <div className="text-xs text-slate-500 tabular-nums">
                  TPOT <strong className="text-slate-800">{formatMs(result.decode.stepTimeMs)}</strong> · {result.decode.perUserTokPerSec.toFixed(1)} tok/s/u
                  {(result.speculative.enabled || result.prefixCache.hitPct > 0) && (
                    <div className="mt-1 flex flex-wrap gap-1">
                      {result.speculative.enabled && (
                        <span className="rounded bg-indigo-50 px-1.5 py-0.5 text-[10px] font-medium text-indigo-700">
                          MTP {result.speculative.speedupVsBaseline.toFixed(2)}×
                        </span>
                      )}
                      {result.prefixCache.hitPct > 0 && (
                        <span className="rounded bg-teal-50 px-1.5 py-0.5 text-[10px] font-medium text-teal-700">
                          Prefix {result.prefixCache.ttftSpeedup.toFixed(1)}× TTFT
                        </span>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Warnings (only when present, subtle light amber) */}
            {result.warnings.length > 0 && (
              <div className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50/60 px-4 py-3 text-xs text-amber-900">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                <ul className="space-y-0.5">
                  {result.warnings.map((w, i) => (
                    <li key={i}>{w[lang]}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* VRAM & KV Cache Bar */}
            <VramBreakdownCard
              result={result}
              model={model}
              workload={workload}
              lang={lang}
            />

            {/* Unified Tabbed Analysis Panel */}
            <div className="rounded-xl border border-slate-200 bg-white">
              <div className="flex flex-wrap items-center gap-1 border-b border-slate-200 px-4 pt-3">
                {tabs.map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveTab(tab.id)}
                    className={`-mb-px border-b-2 px-3 pb-2.5 text-xs font-medium transition ${
                      activeTab === tab.id
                        ? 'border-blue-600 text-blue-600'
                        : 'border-transparent text-slate-500 hover:text-slate-900'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              <div className="p-5">
                {activeTab === 'roofline' && (
                  <RooflineChart result={result} batchSweep={batchSweep} lang={lang} />
                )}
                {activeTab === 'phases' && (
                  <BottleneckPanel result={result} model={model} lang={lang} />
                )}
                {activeTab === 'sweep' && (
                  <SweepChart
                    result={result}
                    batchSweep={batchSweep}
                    seqSweep={seqSweep}
                    currentBatch={workload.batchSize}
                    lang={lang}
                  />
                )}
                {activeTab === 'planner' && (
                  <SlaPdPlanner
                    hw={hw}
                    model={model}
                    workload={workload}
                    onApplyPlan={handleApplyPlannerPatch}
                    lang={lang}
                  />
                )}
                {activeTab === 'compare' && (
                  <ComparePanel
                    currentHw={hw}
                    currentModel={model}
                    currentWorkload={workload}
                    onApplyScheme={handleApplyCompareScheme}
                    lang={lang}
                  />
                )}
                {activeTab === 'formulas' && (
                  <FormulaInspector
                    result={result}
                    model={model}
                    workload={workload}
                    lang={lang}
                  />
                )}
              </div>
            </div>
          </div>
        </div>
      </main>

      <ReportModal
        open={reportOpen}
        onClose={() => setReportOpen(false)}
        hw={hw}
        model={model}
        workload={workload}
        result={result}
        lang={lang}
      />

      <HfImportModal
        open={hfModalOpen}
        onClose={() => setHfModalOpen(false)}
        onImport={(imported) => setModel(imported)}
        lang={lang}
      />
    </div>
  );
}
