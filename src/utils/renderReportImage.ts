import { InferenceReport, SpeedGrade } from '../engine/report';
import { CalculationResult, HardwareSpec, WorkloadConfig } from '../engine/types';
import { Lang } from '../i18n';
import { formatGB, formatMs, formatTps } from './format';

const FONT_STACK =
  '-apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", Roboto, sans-serif';

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function wrapText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number
): string[] {
  const lines: string[] = [];
  let current = '';
  for (const ch of text) {
    const next = current + ch;
    if (ctx.measureText(next).width > maxWidth && current.length > 0) {
      lines.push(current);
      current = ch === ' ' ? '' : ch;
    } else {
      current = next;
    }
  }
  if (current) lines.push(current);
  return lines;
}

function getGradePalette(grade: SpeedGrade) {
  switch (grade) {
    case 'quantum':
      return { bg: '#fefce8', border: '#eab308', text: '#a16207' };
    case 'blackhole':
      return { bg: '#0f172a', border: '#f43f5e', text: '#fda4af' };
    case 'tightrope':
      return { bg: '#fff7ed', border: '#fb923c', text: '#c2410c' };
    case 'geologic':
      return { bg: '#f1f5f9', border: '#64748b', text: '#334155' };
    case 'warp':
      return { bg: '#f5f3ff', border: '#ddd6fe', text: '#6d28d9' };
    case 'rocket':
    case 'blazing':
      return { bg: '#ecfdf5', border: '#a7f3d0', text: '#047857' };
    case 'smooth':
      return { bg: '#f0fdfa', border: '#99f6e4', text: '#0f766e' };
    case 'ok':
      return { bg: '#eff6ff', border: '#bfdbfe', text: '#1d4ed8' };
    case 'typewriter':
      return { bg: '#f0f9ff', border: '#bae6fd', text: '#0369a1' };
    case 'slow':
      return { bg: '#fffbeb', border: '#fde68a', text: '#b45309' };
    case 'laggy':
    case 'oom':
      return { bg: '#fff1f2', border: '#fecdd3', text: '#be123c' };
  }
}

/**
 * Render a crisp 2x-DPI pure-white shareable PNG report card natively via HTML5 Canvas.
 * Zero third-party DOM screenshot libraries (immune to Tailwind v4 oklch CSS parsing bugs).
 */
export async function renderReportToBlob(
  report: InferenceReport,
  hw: HardwareSpec,
  workload: WorkloadConfig,
  result: CalculationResult,
  lang: Lang
): Promise<Blob> {
  const scale = 2; // Retina 2x sharpness
  const W = 820;
  const padX = 36;
  const innerW = W - padX * 2;

  // Measure dynamic height first using a scratch canvas
  const scratch = document.createElement('canvas');
  const mctx = scratch.getContext('2d')!;

  mctx.font = `400 13.5px ${FONT_STACK}`;
  const summaryLines = wrapText(mctx, report.verdictSummary, innerW - 32);
  const bnLines = wrapText(mctx, report.bottleneckExplain, innerW - 32);
  const tipWrapped = report.tips.map((tip) => wrapText(mctx, `•  ${tip}`, innerW - 32));
  const totalTipLines = tipWrapped.reduce((acc, arr) => acc + arr.length, 0);

  // Layout height budget
  let H = 36; // top padding
  H += 94; // header subtitle + title + fun badge row
  H += 22 + summaryLines.length * 21 + 24; // summary box
  H += 16;
  H += 108; // 4 KPI boxes
  H += 18;
  H += 94; // config pills strip
  H += 18;
  H += 108; // VRAM bar card
  H += 18;
  H += 44 + bnLines.length * 20 + 18; // bottleneck explanation card
  H += 18;
  H += 44 + report.batchRows.length * 34 + 12; // multi-user speed table
  H += 18;
  H += 42 + totalTipLines * 20 + report.tips.length * 6 + 16; // tips box
  H += 46; // footer

  const canvas = document.createElement('canvas');
  canvas.width = W * scale;
  canvas.height = H * scale;
  const ctx = canvas.getContext('2d')!;
  ctx.scale(scale, scale);

  // Pure white background
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);

  // Subtle top accent bar
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, W, 5);

  let y = 32;

  // 1. Header
  ctx.fillStyle = '#64748b';
  ctx.font = `500 12px ${FONT_STACK}`;
  ctx.fillText(report.subtitle, padX, y + 12);

  // Right timestamp
  ctx.textAlign = 'right';
  ctx.fillStyle = '#94a3b8';
  ctx.font = `400 11.5px ${FONT_STACK}`;
  ctx.fillText(`${report.generatedAt} · ${report.efficiencyNote}`, W - padX, y + 12);
  ctx.textAlign = 'left';

  // Main Title (auto-fit font size for long model+GPU names)
  ctx.fillStyle = '#0f172a';
  let titleSize = 21;
  ctx.font = `700 ${titleSize}px ${FONT_STACK}`;
  while (titleSize > 15 && ctx.measureText(report.title).width > innerW) {
    titleSize -= 1;
    ctx.font = `700 ${titleSize}px ${FONT_STACK}`;
  }
  ctx.fillText(report.title, padX, y + 40);

  // Fun Verdict Badge on its own clean row below title (zero collision!)
  const palette = getGradePalette(report.speedGrade);
  ctx.font = `600 12.5px ${FONT_STACK}`;
  const badgeTextW = ctx.measureText(report.verdictBadge).width;
  const badgeW = badgeTextW + 24;
  const badgeH = 28;
  const badgeX = padX;
  const badgeY = y + 52;
  roundRect(ctx, badgeX, badgeY, badgeW, badgeH, 14);
  ctx.fillStyle = palette.bg;
  ctx.fill();
  ctx.strokeStyle = palette.border;
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = palette.text;
  ctx.textAlign = 'center';
  ctx.fillText(report.verdictBadge, badgeX + badgeW / 2, badgeY + 18.5);
  ctx.textAlign = 'left';

  // Reading pace note right beside the badge
  ctx.fillStyle = '#64748b';
  ctx.font = `400 12px ${FONT_STACK}`;
  ctx.fillText(report.readingPaceNote, badgeX + badgeW + 12, badgeY + 18.5);

  y += 94;

  // 2. Plain-Language Summary Box
  const sumH = summaryLines.length * 21 + 26;
  roundRect(ctx, padX, y, innerW, sumH, 12);
  ctx.fillStyle = '#f8fafc';
  ctx.fill();
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = '#334155';
  ctx.font = `400 13.5px ${FONT_STACK}`;
  summaryLines.forEach((line, i) => {
    ctx.fillText(line, padX + 16, y + 24 + i * 21);
  });
  y += sumH + 18;

  // 3. 4 Big Metric Cards
  const cardGap = 12;
  const cardW = (innerW - cardGap * 3) / 4;
  const cardH = 104;

  const kpis = [
    {
      label: lang === 'zh' ? '单人生成速度' : 'Per-User Speed',
      value: result.vram.isOOM ? '—' : `${result.decode.perUserTokPerSec.toFixed(1)}`,
      unit: result.vram.isOOM ? '' : 'tok/s',
      sub: report.readingPaceNote,
      accent: result.vram.isOOM ? '#e11d48' : '#2563eb',
    },
    {
      label: lang === 'zh' ? '首字等待时间' : 'First Token Wait',
      value: result.vram.isOOM ? '—' : formatMs(result.prefill.stepTimeMs),
      unit: '',
      sub:
        lang === 'zh'
          ? `完整输出约 ${formatMs(report.e2eLatencyMs)}`
          : `Full reply ~${formatMs(report.e2eLatencyMs)}`,
      accent: '#0f172a',
    },
    {
      label: lang === 'zh' ? `${workload.batchSize} 路并发总速度` : `Total (${workload.batchSize} users)`,
      value: result.vram.isOOM ? '—' : formatTps(result.decode.throughputTokPerSec),
      unit: result.vram.isOOM ? '' : 'tok/s',
      sub:
        lang === 'zh'
          ? `单字耗时 ${formatMs(result.decode.stepTimeMs)}`
          : `${formatMs(result.decode.stepTimeMs)} / token`,
      accent: '#059669',
    },
    {
      label: lang === 'zh' ? '单卡显存占用' : 'VRAM per GPU',
      value: formatGB(result.vram.totalUsedPerGpuGB),
      unit: `/ ${hw.vramGB}G`,
      sub: `${report.vramStatusLabel} (${result.vram.utilizationPct.toFixed(0)}%)`,
      accent: result.vram.isOOM ? '#e11d48' : '#0f172a',
    },
  ];

  kpis.forEach((k, idx) => {
    const cx = padX + idx * (cardW + cardGap);
    roundRect(ctx, cx, y, cardW, cardH, 12);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = '#64748b';
    ctx.font = `500 11.5px ${FONT_STACK}`;
    ctx.fillText(k.label, cx + 14, y + 24);

    ctx.fillStyle = k.accent;
    ctx.font = `700 22px ${FONT_STACK}`;
    ctx.fillText(k.value, cx + 14, y + 58);
    if (k.unit) {
      const vw = ctx.measureText(k.value).width;
      ctx.fillStyle = '#94a3b8';
      ctx.font = `500 11.5px ${FONT_STACK}`;
      ctx.fillText(k.unit, cx + 18 + vw, y + 58);
    }

    ctx.fillStyle = '#64748b';
    ctx.font = `400 10.5px ${FONT_STACK}`;
    const subLines = wrapText(ctx, k.sub, cardW - 24);
    ctx.fillText(subLines[0] ?? '', cx + 14, y + 84);
  });

  y += cardH + 18;

  // 4. Configuration Strip
  const cfgH = 88;
  roundRect(ctx, padX, y, innerW, cfgH, 12);
  ctx.fillStyle = '#ffffff';
  ctx.fill();
  ctx.strokeStyle = '#e2e8f0';
  ctx.stroke();

  const cfgRows = [
    [lang === 'zh' ? '硬件设备' : 'Hardware', report.hardwareSummary],
    [lang === 'zh' ? '模型规模' : 'Model', report.modelSummary],
    [lang === 'zh' ? '对话负载' : 'Workload', report.workloadSummary],
    [lang === 'zh' ? '量化精度' : 'Precision', report.precisionSummary],
  ];
  const halfW = (innerW - 32) / 2;
  cfgRows.forEach(([k, v], i) => {
    const col = i % 2;
    const row = Math.floor(i / 2);
    const rx = padX + 16 + col * halfW;
    const ry = y + 30 + row * 34;
    ctx.fillStyle = '#94a3b8';
    ctx.font = `500 11px ${FONT_STACK}`;
    ctx.fillText(k, rx, ry);
    ctx.fillStyle = '#0f172a';
    ctx.font = `500 12px ${FONT_STACK}`;
    ctx.fillText(v, rx + 62, ry);
  });

  y += cfgH + 18;

  // 5. Visual VRAM Breakdown Card
  const vramH = 104;
  roundRect(ctx, padX, y, innerW, vramH, 12);
  ctx.fillStyle = '#ffffff';
  ctx.fill();
  ctx.strokeStyle = '#e2e8f0';
  ctx.stroke();

  ctx.fillStyle = '#0f172a';
  ctx.font = `600 13px ${FONT_STACK}`;
  ctx.fillText(lang === 'zh' ? '单卡显存分布' : 'Per-GPU Memory Breakdown', padX + 16, y + 26);

  ctx.textAlign = 'right';
  ctx.fillStyle = result.vram.isOOM ? '#e11d48' : '#059669';
  ctx.font = `600 12px ${FONT_STACK}`;
  ctx.fillText(
    `${formatGB(result.vram.totalUsedPerGpuGB)} / ${hw.vramGB} GB`,
    W - padX - 16,
    y + 26
  );
  ctx.textAlign = 'left';

  // Bar
  const barX = padX + 16;
  const barY = y + 42;
  const barW = innerW - 32;
  const barH = 14;
  const maxVal = Math.max(hw.vramGB, result.vram.totalUsedPerGpuGB, 0.1);

  roundRect(ctx, barX, barY, barW, barH, 7);
  ctx.fillStyle = '#f1f5f9';
  ctx.fill();

  const segs = [
    { label: lang === 'zh' ? '模型本体' : 'Model', gb: result.vram.weightsPerGpuGB, color: '#2563eb' },
    { label: lang === 'zh' ? '对话记忆 (KV)' : 'Memory (KV)', gb: result.vram.kvCachePerGpuGB, color: '#f59e0b' },
    {
      label: lang === 'zh' ? '运行预留' : 'System',
      gb: result.vram.activationsPerGpuGB + result.vram.runtimeOverheadGB,
      color: '#94a3b8',
    },
  ];

  ctx.save();
  roundRect(ctx, barX, barY, barW, barH, 7);
  ctx.clip();
  let curX = barX;
  for (const s of segs) {
    const sw = Math.max(0, (s.gb / maxVal) * barW);
    ctx.fillStyle = s.color;
    ctx.fillRect(curX, barY, sw, barH);
    curX += sw;
  }
  ctx.restore();

  // Legend row
  let legX = barX;
  const legY = y + 80;
  for (const s of segs) {
    ctx.fillStyle = s.color;
    ctx.beginPath();
    ctx.arc(legX + 4, legY - 4, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#475569';
    ctx.font = `400 11.5px ${FONT_STACK}`;
    const txt = `${s.label} ${formatGB(s.gb)}`;
    ctx.fillText(txt, legX + 13, legY);
    legX += ctx.measureText(txt).width + 32;
  }

  y += vramH + 18;

  // 6. Plain-Language Bottleneck Box
  const bnH = 44 + bnLines.length * 20 + 14;
  roundRect(ctx, padX, y, innerW, bnH, 12);
  ctx.fillStyle = '#ffffff';
  ctx.fill();
  ctx.strokeStyle = '#e2e8f0';
  ctx.stroke();

  ctx.fillStyle = '#0f172a';
  ctx.font = `600 13.5px ${FONT_STACK}`;
  ctx.fillText(report.bottleneckTitle, padX + 16, y + 26);

  ctx.fillStyle = '#475569';
  ctx.font = `400 12.5px ${FONT_STACK}`;
  bnLines.forEach((line, i) => {
    ctx.fillText(line, padX + 16, y + 48 + i * 20);
  });

  y += bnH + 18;

  // 7. Multi-User Speed Reference Table
  const tableH = 44 + report.batchRows.length * 34 + 8;
  roundRect(ctx, padX, y, innerW, tableH, 12);
  ctx.fillStyle = '#ffffff';
  ctx.fill();
  ctx.strokeStyle = '#e2e8f0';
  ctx.stroke();

  ctx.fillStyle = '#0f172a';
  ctx.font = `600 13px ${FONT_STACK}`;
  ctx.fillText(
    lang === 'zh' ? '不同同时使用人数下的速度参考' : 'Speed Across Concurrent Users',
    padX + 16,
    y + 24
  );

  const cols = [padX + 16, padX + 160, padX + 310, padX + 470, padX + 630];
  const headers =
    lang === 'zh'
      ? ['同时使用人数', '单卡显存', '单人速度', '总输出速度', '体验评价']
      : ['Users', 'VRAM / GPU', 'Per-User', 'Total Speed', 'Experience'];

  let ty = y + 46;
  ctx.fillStyle = '#94a3b8';
  ctx.font = `500 11px ${FONT_STACK}`;
  headers.forEach((h, i) => ctx.fillText(h, cols[i], ty));

  ty += 8;
  report.batchRows.forEach((row) => {
    if (row.isCurrent) {
      ctx.fillStyle = '#eff6ff';
      ctx.fillRect(padX + 1, ty, innerW - 2, 32);
    }
    ctx.strokeStyle = '#f1f5f9';
    ctx.beginPath();
    ctx.moveTo(padX + 12, ty);
    ctx.lineTo(W - padX - 12, ty);
    ctx.stroke();

    const textY = ty + 21;
    ctx.fillStyle = '#0f172a';
    ctx.font = `${row.isCurrent ? '600' : '400'} 12px ${FONT_STACK}`;
    const userLabel =
      lang === 'zh'
        ? `${row.batchSize} 人${row.isCurrent ? ' (当前)' : ''}`
        : `${row.batchSize}${row.isCurrent ? ' (Now)' : ''}`;
    ctx.fillText(userLabel, cols[0], textY);

    ctx.fillStyle = row.isOOM ? '#e11d48' : '#334155';
    ctx.fillText(formatGB(row.vramUsedGB), cols[1], textY);

    ctx.fillStyle = row.isOOM ? '#94a3b8' : '#2563eb';
    ctx.font = `600 12px ${FONT_STACK}`;
    ctx.fillText(row.isOOM ? '—' : `${row.perUserTps.toFixed(1)} tok/s`, cols[2], textY);

    ctx.fillStyle = row.isOOM ? '#94a3b8' : '#0f172a';
    ctx.fillText(row.isOOM ? '—' : `${formatTps(row.totalTps)} tok/s`, cols[3], textY);

    ctx.fillStyle = row.isOOM ? '#e11d48' : '#475569';
    ctx.font = `500 11.5px ${FONT_STACK}`;
    ctx.fillText(row.statusLabel, cols[4], textY);

    ty += 34;
  });

  y += tableH + 18;

  // 8. Practical Tips
  const tipBoxH = 40 + totalTipLines * 20 + report.tips.length * 6 + 12;
  roundRect(ctx, padX, y, innerW, tipBoxH, 12);
  ctx.fillStyle = '#f8fafc';
  ctx.fill();
  ctx.strokeStyle = '#e2e8f0';
  ctx.stroke();

  ctx.fillStyle = '#0f172a';
  ctx.font = `600 13px ${FONT_STACK}`;
  ctx.fillText(lang === 'zh' ? '实用建议' : 'Practical Tips', padX + 16, y + 25);

  let tipY = y + 46;
  ctx.fillStyle = '#475569';
  ctx.font = `400 12px ${FONT_STACK}`;
  tipWrapped.forEach((lines) => {
    lines.forEach((line) => {
      ctx.fillText(line, padX + 16, tipY);
      tipY += 20;
    });
    tipY += 6;
  });

  y += tipBoxH + 26;

  // 9. Footer
  ctx.fillStyle = '#94a3b8';
  ctx.font = `400 11px ${FONT_STACK}`;
  ctx.fillText(
    lang === 'zh'
      ? '由「LLM 推理优化计算器」生成 · justvelkhana.github.io/llm-inference-calculator'
      : 'Generated by LLM Inference Optimization Calculator · justvelkhana.github.io/llm-inference-calculator',
    padX,
    y
  );

  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('Failed to render PNG blob'));
    }, 'image/png');
  });
}
