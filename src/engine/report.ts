import { calculateInference } from './calculator';
import {
  CalculationResult,
  HardwareSpec,
  ModelSpec,
  WorkloadConfig,
} from './types';
import { Lang } from '../i18n';
import { formatGB, formatMs, formatParams, formatTps } from '../utils/format';

export type SpeedGrade =
  | 'blackhole'
  | 'oom'
  | 'tightrope'
  | 'quantum'
  | 'warp'
  | 'rocket'
  | 'blazing'
  | 'smooth'
  | 'ok'
  | 'typewriter'
  | 'slow'
  | 'laggy'
  | 'geologic';

export interface ReportBatchRow {
  batchSize: number;
  isCurrent: boolean;
  vramUsedGB: number;
  isOOM: boolean;
  perUserTps: number;
  totalTps: number;
  statusLabel: string;
}

export interface InferenceReport {
  generatedAt: string;
  title: string;
  subtitle: string;
  speedGrade: SpeedGrade;
  isSecretBadge: boolean;
  verdictBadge: string;
  verdictSummary: string;
  readingPaceNote: string;
  e2eLatencyMs: number;
  bottleneckTitle: string;
  bottleneckExplain: string;
  vramStatusLabel: string;
  tips: string[];
  batchRows: ReportBatchRow[];
  imageFilename: string;
  /** Compact metadata lines for rendering */
  hardwareSummary: string;
  modelSummary: string;
  workloadSummary: string;
  precisionSummary: string;
  efficiencyNote: string;
}

function evaluateSpeedGrade(
  result: CalculationResult,
  lang: Lang
): { grade: SpeedGrade; isSecret: boolean; badge: string; shortLabel: string; paceNote: string } {
  if (result.vram.isOOM) {
    // Hidden Easter Egg 1: Extreme 10x+ VRAM overflow ("VRAM Black Hole")
    if (result.vram.utilizationPct >= 1000) {
      return {
        grade: 'blackhole',
        isSecret: true,
        badge:
          lang === 'zh'
            ? '🕳️ [隐藏] 显存黑洞 · 显卡已报警'
            : '🕳️ [Secret] VRAM Black Hole · GPU Calling 911',
        shortLabel: lang === 'zh' ? '🕳️ 显存黑洞' : '🕳️ Black Hole',
        paceNote:
          lang === 'zh'
            ? `单卡已超载 ${(result.vram.utilizationPct / 100).toFixed(0)} 倍，显卡连夜买站票跑路了`
            : `${(result.vram.utilizationPct / 100).toFixed(0)}× over VRAM limit — GPU has left the chat`,
      };
    }
    return {
      grade: 'oom',
      isSecret: false,
      badge: lang === 'zh' ? '💥 爆显存了 · 装不下' : "💥 VRAM Exploded · Won't Fit",
      shortLabel: lang === 'zh' ? '💥 爆显存了' : '💥 OOM',
      paceNote: lang === 'zh' ? '显卡表示装不下，快量化或加卡' : 'GPU says nope — quantize or add cards',
    };
  }

  // Hidden Easter Egg 2: Knife-edge VRAM utilization (98% - 100% without OOM!)
  if (result.vram.utilizationPct >= 98) {
    return {
      grade: 'tightrope',
      isSecret: true,
      badge:
        lang === 'zh'
          ? '🎪 [隐藏] 显存走钢丝 · 刀尖跳舞'
          : '🎪 [Secret] Living on the Edge · 98%+ VRAM',
      shortLabel: lang === 'zh' ? '🎪 显存走钢丝' : '🎪 On the Edge',
      paceNote:
        lang === 'zh'
          ? `显存吃满 ${result.vram.utilizationPct.toFixed(1)}% 居然没爆，多打一个字都悬！`
          : `${result.vram.utilizationPct.toFixed(1)}% VRAM full — one extra word and boom!`,
    };
  }

  const tps = result.decode.perUserTokPerSec;

  // Hidden Easter Egg 3: Extreme overkill speed (>= 1000 tok/s per user)
  if (tps >= 1000) {
    return {
      grade: 'quantum',
      isSecret: true,
      badge:
        lang === 'zh'
          ? '👑 [隐藏] 杀鸡用牛刀 · 曲率跃迁'
          : '👑 [Secret] Total Overkill · Time Travel',
      shortLabel: lang === 'zh' ? '👑 曲率跃迁' : '👑 Time Travel',
      paceNote:
        lang === 'zh'
          ? '算力严重溢出，你甚至还没来得及松开回车键'
          : 'Finished answering before your finger left Enter',
    };
  }

  // Hidden Easter Egg 4: Geological era (< 0.5 tok/s while still fitting in VRAM)
  if (tps < 0.5) {
    return {
      grade: 'geologic',
      isSecret: true,
      badge:
        lang === 'zh'
          ? '🦕 [隐藏] 地质纪元 · 下辈子再看'
          : '🦕 [Secret] Geological Era · Next Century',
      shortLabel: lang === 'zh' ? '🦕 地质纪元' : '🦕 Fossil Pace',
      paceNote:
        lang === 'zh'
          ? '每秒不到半个字，建议先睡一觉明早再收结果'
          : 'Under 0.5 tok/s — go take a nap and check tomorrow',
    };
  }

  if (tps >= 200) {
    return {
      grade: 'warp',
      isSecret: false,
      badge: lang === 'zh' ? '🚀 光速喷字 · 根本看不清' : '🚀 Warp Speed · Blink & Missed It',
      shortLabel: lang === 'zh' ? '🚀 光速喷字' : '🚀 Warp Speed',
      paceNote: lang === 'zh' ? '眨一下眼，小作文已经写完了' : 'Whole essay done before you blink',
    };
  }
  if (tps >= 100) {
    return {
      grade: 'rocket',
      isSecret: false,
      badge: lang === 'zh' ? '⚡ 贴地飞行 · 刷屏级快感' : '⚡ Supersonic · Scrollbar Panic',
      shortLabel: lang === 'zh' ? '⚡ 贴地飞行' : '⚡ Supersonic',
      paceNote: lang === 'zh' ? '生成快到滚动条跟不上，极度舒适' : 'Faster than your eyes can scroll',
    };
  }
  if (tps >= 60) {
    return {
      grade: 'blazing',
      isSecret: false,
      badge: lang === 'zh' ? '🔥 丝滑起飞 · 秒出大片' : '🔥 Butter Smooth · Instant Flow',
      shortLabel: lang === 'zh' ? '🔥 丝滑起飞' : '🔥 Butter Smooth',
      paceNote: lang === 'zh' ? '远超人类阅读速度，体验拉满' : 'Way faster than human reading',
    };
  }
  if (tps >= 30) {
    return {
      grade: 'smooth',
      isSecret: false,
      badge: lang === 'zh' ? '✨ 德芙般丝滑 · 毫无卡顿' : '✨ Silky Smooth · Daily Driver',
      shortLabel: lang === 'zh' ? '✨ 德芙般丝滑' : '✨ Silky Smooth',
      paceNote: lang === 'zh' ? '比速读还快一截，主力日常极佳' : 'Comfortably outruns fast reading',
    };
  }
  if (tps >= 15) {
    return {
      grade: 'ok',
      isSecret: false,
      badge: lang === 'zh' ? '☕ 稳稳跟读 · 舒适节奏' : '☕ Cozy Pace · Syncs With Eyes',
      shortLabel: lang === 'zh' ? '☕ 稳稳跟读' : '☕ Cozy Pace',
      paceNote: lang === 'zh' ? '刚好同步人眼阅读，边出边看很舒服' : 'Matches comfortable reading speed',
    };
  }
  if (tps >= 8) {
    return {
      grade: 'typewriter',
      isSecret: false,
      badge: lang === 'zh' ? '⌨️ 复古打字机 · 勉强能追' : '⌨️ Vintage Typewriter · Usable',
      shortLabel: lang === 'zh' ? '⌨️ 复古打字机' : '⌨️ Typewriter',
      paceNote: lang === 'zh' ? '像真人打字一样一字字蹦，稍微等等' : 'Like watching a fast human type',
    };
  }
  if (tps >= 3) {
    return {
      grade: 'slow',
      isSecret: false,
      badge: lang === 'zh' ? '🐢 树懒思考中 · 慢慢等' : '🐢 Sloth Mode · Sip Some Coffee',
      shortLabel: lang === 'zh' ? '🐢 树懒思考中' : '🐢 Sloth Mode',
      paceNote: lang === 'zh' ? '足够你喝口咖啡再回头看下一句' : 'Time to take a sip between words',
    };
  }
  return {
    grade: 'laggy',
    isSecret: false,
    badge: lang === 'zh' ? '🗿 PPT 级蹦字 · 急死强迫症' : '🗿 Slideshow Speed · Send Help',
    shortLabel: lang === 'zh' ? '🗿 PPT 级蹦字' : '🗿 Slideshow',
    paceNote: lang === 'zh' ? '一个字等半天，建议赶紧开量化！' : 'Painfully slow — quantize ASAP!',
  };
}

function getFriendlyBottleneck(
  result: CalculationResult,
  lang: Lang
): { title: string; explain: string } {
  if (result.vram.isOOM) {
    return lang === 'zh'
      ? {
          title: '卡在「显存容量不够」',
          explain: `模型和对话记忆一共需要约 ${formatGB(result.vram.totalUsedPerGpuGB)} 显存，超出了单卡 ${result.vram.vramLimitPerGpuGB} GB 上限，暂时无法直接启动。`,
        }
      : {
          title: 'Limited by VRAM Capacity',
          explain: `Model weights and conversation memory require ~${formatGB(result.vram.totalUsedPerGpuGB)} per GPU, exceeding the ${result.vram.vramLimitPerGpuGB} GB limit.`,
        };
  }

  switch (result.decode.bottleneck) {
    case 'memory_weights':
      return lang === 'zh'
        ? {
            title: '主要卡在「显存读取模型速度」',
            explain: `每生成一个字，显卡都要把模型参数从显存搬进计算核心一次（占搬运总量的 ${result.decode.weightTrafficSharePct.toFixed(0)}%）。此时显卡算力还有富余，显存带宽越大的卡跑得越快。`,
          }
        : {
            title: 'Limited by Reading Model Weights',
            explain: `For every generated token, the GPU reads model weights from memory (${result.decode.weightTrafficSharePct.toFixed(0)}% of memory traffic). Compute units still have spare headroom—higher memory bandwidth means faster output.`,
          };
    case 'memory_kv':
      return lang === 'zh'
        ? {
            title: '主要卡在「对话历史太长（KV 记忆读取）」',
            explain: `因为输入很长或同时聊的人很多，显卡有 ${result.decode.kvTrafficSharePct.toFixed(0)}% 的显存带宽都花在翻看“对话记忆”上，拖慢了生成速度。`,
          }
        : {
            title: 'Limited by Long Conversation Memory (KV)',
            explain: `With long prompts or many concurrent users, ${result.decode.kvTrafficSharePct.toFixed(0)}% of memory traffic goes to reading cached context history rather than model weights.`,
          };
    case 'compute':
      return lang === 'zh'
        ? {
            title: '主要卡在「显卡算力已跑满」',
            explain: `显卡的计算核心已经满负荷运转，硬件性能基本吃满。想继续提速需要换算力更强的卡、多卡分担，或开启更轻量的量化精度。`,
          }
        : {
            title: 'Limited by GPU Compute Power',
            explain: `The GPU's compute cores are fully saturated. To go faster, use stronger GPUs, add more cards, or switch to lower-bit precision (e.g., FP8/FP4).`,
          };
    case 'balanced':
      return lang === 'zh'
        ? {
            title: '「算力与显存带宽」刚好平衡',
            explain: `显卡的算力和显存带宽发挥得非常均衡，几乎没有资源浪费，已经处在很高效的工作区间。`,
          }
        : {
            title: 'Balanced Compute & Memory Bandwidth',
            explain: `Compute power and memory bandwidth are well balanced, operating near peak hardware efficiency.`,
          };
  }
}

function buildFriendlyTips(
  hw: HardwareSpec,
  workload: WorkloadConfig,
  result: CalculationResult,
  lang: Lang
): string[] {
  const tips: string[] = [];

  if (result.vram.isOOM) {
    const over = (result.vram.totalUsedPerGpuGB - hw.vramGB).toFixed(1);
    tips.push(
      lang === 'zh'
        ? `显存超出了 ${over} GB：建议把权重精度调成 4-bit（INT4）或 FP8，或者增加显卡数量分担显存。`
        : `VRAM is short by ${over} GB: try 4-bit (INT4) or FP8 quantization, or split the model across more GPUs.`
    );
  } else {
    if (result.decode.bottleneck === 'memory_weights') {
      if (workload.weightPrecision === 'bf16' || workload.weightPrecision === 'fp32') {
        tips.push(
          lang === 'zh'
            ? '把模型压缩到 FP8 或 4-bit（W4A16）量化，不仅省一半以上显存，单人生成速度也能明显变快。'
            : 'Quantizing weights to FP8 or 4-bit (W4A16) cuts VRAM usage in half or more and speeds up generation noticeably.'
        );
      }
      if (result.vram.maxBatchSizeFit > workload.batchSize * 2) {
        tips.push(
          lang === 'zh'
            ? `当前显存还很充裕，最多可同时支持约 ${result.vram.maxBatchSizeFit} 路并发，多人共用一台机器性价比更高。`
            : `Plenty of VRAM headroom left—this setup can handle up to ~${result.vram.maxBatchSizeFit} concurrent requests at much better cost efficiency.`
        );
      }
    } else if (result.decode.bottleneck === 'memory_kv') {
      tips.push(
        lang === 'zh'
          ? '把「KV Cache 精度」调成 FP8 或 INT8，可以直接把对话记忆占用减半，长文本场景提速非常明显。'
          : 'Switch KV Cache precision to FP8 or INT8 to halve conversation memory usage and speed up long-context chats.'
      );
    } else if (result.decode.bottleneck === 'compute') {
      tips.push(
        lang === 'zh'
          ? '当前算力已经跑满，如果多人同时用感觉变慢，建议减少单卡并发数、开启 FP8 算力，或多加几张卡分摊。'
          : 'Compute is saturated—reduce concurrency per GPU, enable FP8 compute, or add GPUs to keep response speed snappy.'
      );
    }
  }

  if (!workload.usePracticalEfficiency) {
    tips.push(
      lang === 'zh'
        ? '以上为显卡理想峰值测算；实际部署受软件框架和系统开销影响，真实速度通常约为理想值的 60%–80%。'
        : 'Figures reflect ideal peak hardware speed; real-world serving typically achieves ~60%–80% depending on framework overhead.'
    );
  }

  return tips;
}

function getPrecisionLabel(workload: WorkloadConfig, lang: Lang): string {
  const w = workload.weightPrecision.toUpperCase();
  const kv = workload.kvPrecision.toUpperCase();
  if (workload.weightPrecision === 'int4' && workload.computePrecision === 'bf16') {
    return lang === 'zh' ? `W4A16 (4-bit 量化) · KV ${kv}` : `W4A16 (4-bit) · KV ${kv}`;
  }
  return lang === 'zh' ? `权重 ${w} · KV ${kv}` : `Weights ${w} · KV ${kv}`;
}

export function generateInferenceReport(
  hw: HardwareSpec,
  model: ModelSpec,
  workload: WorkloadConfig,
  result: CalculationResult,
  lang: Lang
): InferenceReport {
  const now = new Date();
  const generatedAt = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(
    now.getDate()
  ).padStart(2, '0')} ${String(now.getHours()).padStart(2, '0')}:${String(
    now.getMinutes()
  ).padStart(2, '0')}`;

  const e2eLatencyMs =
    result.prefill.stepTimeMs + workload.decodeLen * result.decode.stepTimeMs;

  const { grade, isSecret, badge, paceNote } = evaluateSpeedGrade(result, lang);
  const bn = getFriendlyBottleneck(result, lang);
  const tips = buildFriendlyTips(hw, workload, result, lang);
  const precisionSummary = getPrecisionLabel(workload, lang);

  const gpuCountLabel =
    result.vram.totalGpus > 1
      ? `${result.vram.totalGpus}× ${hw.name}`
      : hw.name;

  const title =
    lang === 'zh'
      ? `${model.name} × ${gpuCountLabel}`
      : `${model.name} on ${gpuCountLabel}`;

  const subtitle =
    lang === 'zh'
      ? '大模型本地 / 集群部署速度与显存评估卡片'
      : 'LLM Deployment Speed & Memory Assessment Card';

  const verdictSummary = result.vram.isOOM
    ? lang === 'zh'
      ? `在当前配置下，单卡需要 ${formatGB(result.vram.totalUsedPerGpuGB)} 显存，超过 ${hw.vramGB} GB 上限，无法直接运行。`
      : `Requires ${formatGB(result.vram.totalUsedPerGpuGB)} per GPU, exceeding the ${hw.vramGB} GB VRAM limit.`
    : lang === 'zh'
    ? `单人阅读体验约 ${result.decode.perUserTokPerSec.toFixed(1)} token/秒，发问后约 ${formatMs(
        result.prefill.stepTimeMs
      )} 看到第一个字；${workload.batchSize} 路并发总输出约 ${formatTps(
        result.decode.throughputTokPerSec
      )} token/秒，单卡显存占用 ${result.vram.utilizationPct.toFixed(0)}%。`
    : `Generates ~${result.decode.perUserTokPerSec.toFixed(1)} tok/s per user with first token in ${formatMs(
        result.prefill.stepTimeMs
      )}. Across ${workload.batchSize} concurrent user(s), total throughput is ~${formatTps(
        result.decode.throughputTokPerSec
      )} tok/s using ${result.vram.utilizationPct.toFixed(0)}% VRAM.`;

  const vramStatusLabel = result.vram.isOOM
    ? lang === 'zh'
      ? '显存不足 (OOM)'
      : 'Out of Memory'
    : result.vram.utilizationPct >= 88
    ? lang === 'zh'
      ? '显存偏紧'
      : 'Tight Fit'
    : lang === 'zh'
    ? '显存充裕'
    : 'Fits Comfortably';

  // Reference concurrency rows (1, 4, 16, 64 + current)
  const batchCandidates = Array.from(new Set([1, 4, 16, 64, workload.batchSize]))
    .filter((b) => b >= 1)
    .sort((a, b) => a - b)
    .slice(0, 5);

  const batchRows: ReportBatchRow[] = batchCandidates.map((b) => {
    const r = b === workload.batchSize ? result : calculateInference(hw, model, { ...workload, batchSize: b });
    const rowGrade = evaluateSpeedGrade(r, lang);
    return {
      batchSize: b,
      isCurrent: b === workload.batchSize,
      vramUsedGB: r.vram.totalUsedPerGpuGB,
      isOOM: r.vram.isOOM,
      perUserTps: r.decode.perUserTokPerSec,
      totalTps: r.decode.throughputTokPerSec,
      statusLabel: rowGrade.shortLabel,
    };
  });

  const hardwareSummary = `${gpuCountLabel} (${hw.vramGB}GB · ${hw.hbmBandwidthTBps} TB/s)`;
  const modelSummary = `${model.name} (${formatParams(result.params.totalParams)}${
    model.isMoE ? `, ${lang === 'zh' ? '激活' : 'Active'} ${formatParams(result.params.activeParamsPerToken)}` : ''
  })`;
  const workloadSummary =
    lang === 'zh'
      ? `${workload.batchSize} 路并发 · 输入 ${workload.prefillLen} / 输出 ${workload.decodeLen} tokens`
      : `Batch ${workload.batchSize} · Prompt ${workload.prefillLen} / Output ${workload.decodeLen} tokens`;
  const efficiencyNote = workload.usePracticalEfficiency
    ? lang === 'zh'
      ? `实测折算 (算力 ${workload.computeUtilPct}% / 带宽 ${workload.memoryUtilPct}%)`
      : `Practical (${workload.computeUtilPct}% compute / ${workload.memoryUtilPct}% BW)`
    : lang === 'zh'
    ? '硬件理想峰值估算'
    : 'Theoretical Peak Estimate';

  const safeModelSlug = model.id.replace(/[^a-zA-Z0-9-_]/g, '');
  const safeHwSlug = hw.id.replace(/[^a-zA-Z0-9-_]/g, '');
  const imageFilename = `${safeModelSlug}_${result.vram.totalGpus}x${safeHwSlug}_report.png`;

  return {
    generatedAt,
    title,
    subtitle,
    speedGrade: grade,
    isSecretBadge: isSecret,
    verdictBadge: badge,
    verdictSummary,
    readingPaceNote: paceNote,
    e2eLatencyMs,
    bottleneckTitle: bn.title,
    bottleneckExplain: bn.explain,
    vramStatusLabel,
    tips,
    batchRows,
    imageFilename,
    hardwareSummary,
    modelSummary,
    workloadSummary,
    precisionSummary,
    efficiencyNote,
  };
}
