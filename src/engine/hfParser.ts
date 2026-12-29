import { AttentionType, ModelSpec } from './types';

export interface HfParseResult {
  model: ModelSpec;
  detectedArch: string;
  notes: string[];
}

export interface HfSampleConfig {
  id: string;
  label: string;
  json: string;
}

export const HF_SAMPLE_CONFIGS: HfSampleConfig[] = [
  {
    id: 'qwen2.5-72b',
    label: 'Qwen/Qwen2.5-72B-Instruct',
    json: JSON.stringify(
      {
        architectures: ['Qwen2ForCausalLM'],
        model_type: 'qwen2',
        hidden_size: 8192,
        intermediate_size: 29568,
        num_hidden_layers: 80,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        vocab_size: 152064,
        tie_word_embeddings: false,
      },
      null,
      2
    ),
  },
  {
    id: 'deepseek-r1',
    label: 'deepseek-ai/DeepSeek-R1',
    json: JSON.stringify(
      {
        architectures: ['DeepseekV3ForCausalLM'],
        model_type: 'deepseek_v3',
        hidden_size: 7168,
        intermediate_size: 18432,
        moe_intermediate_size: 2048,
        num_hidden_layers: 61,
        num_attention_heads: 128,
        num_key_value_heads: 128,
        q_lora_rank: 1536,
        kv_lora_rank: 512,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        n_routed_experts: 256,
        n_shared_experts: 1,
        num_experts_per_tok: 8,
        first_k_dense_replace: 3,
        vocab_size: 129280,
        tie_word_embeddings: false,
      },
      null,
      2
    ),
  },
  {
    id: 'gemma-3-27b-hybrid',
    label: 'google/gemma-3-27b-it (Multimodal text_config + SWA)',
    json: JSON.stringify(
      {
        architectures: ['Gemma3ForConditionalGeneration'],
        model_type: 'gemma3',
        text_config: {
          hidden_size: 5376,
          intermediate_size: 21504,
          num_hidden_layers: 62,
          num_attention_heads: 32,
          num_key_value_heads: 16,
          head_dim: 128,
          sliding_window: 1024,
          sliding_window_pattern: 6,
          vocab_size: 262208,
          tie_word_embeddings: true,
        },
      },
      null,
      2
    ),
  },
];

function num(obj: Record<string, unknown>, keys: string[], fallback?: number): number | undefined {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  return fallback;
}

function bool(obj: Record<string, unknown>, keys: string[], fallback: boolean): boolean {
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'boolean') return v;
  }
  return fallback;
}

/**
 * Parse a Hugging Face `config.json` object (or JSON string) into a first-principles ModelSpec.
 * Supports Llama, Qwen2/3 (Dense & MoE), DeepSeek-V2/V3/R1 (MLA+MoE), Mistral/Mixtral,
 * Gemma2/3 (nested text_config + SWA), GLM-4, MiniMax/Jamba/GLA Hybrid Linear models.
 */
export function parseHuggingFaceConfig(
  input: string | Record<string, unknown>,
  sourceName?: string
): HfParseResult {
  const raw = typeof input === 'string' ? JSON.parse(input) : input;
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('Invalid config.json: expected a JSON object.');
  }

  const root = raw as Record<string, unknown>;
  // Unwrap multimodal models (Gemma-3, Llama-4, Qwen2-VL, etc.) that nest LLM fields inside `text_config` or `llm_config`
  const nested =
    (root.text_config && typeof root.text_config === 'object'
      ? (root.text_config as Record<string, unknown>)
      : null) ??
    (root.llm_config && typeof root.llm_config === 'object'
      ? (root.llm_config as Record<string, unknown>)
      : null);

  const cfg: Record<string, unknown> = nested ? { ...root, ...nested } : root;
  const notes: string[] = [];
  if (nested) {
    notes.push('Unwrapped nested text_config / llm_config from multimodal config.');
  }

  const modelType = String(cfg.model_type ?? root.model_type ?? 'custom').toLowerCase();
  const architectures = Array.isArray(root.architectures)
    ? root.architectures.map(String)
    : Array.isArray(cfg.architectures)
    ? cfg.architectures.map(String)
    : [];
  const detectedArch = architectures[0] ?? modelType;

  const numLayers = num(cfg, ['num_hidden_layers', 'n_layer', 'num_layers']);
  const hiddenSize = num(cfg, ['hidden_size', 'd_model', 'n_embd']);
  const numAttentionHeads = num(cfg, ['num_attention_heads', 'n_head', 'num_heads']);

  if (!numLayers || !hiddenSize || !numAttentionHeads) {
    throw new Error(
      'Missing required fields: expected num_hidden_layers, hidden_size, and num_attention_heads.'
    );
  }

  const numKeyValueHeads =
    num(cfg, ['num_key_value_heads', 'num_kv_heads', 'n_head_kv']) ?? numAttentionHeads;
  const headDim =
    num(cfg, ['head_dim', 'kv_channels']) ?? Math.max(16, Math.round(hiddenSize / numAttentionHeads));
  const intermediateSize =
    num(cfg, ['intermediate_size', 'ffn_hidden_size', 'n_inner', 'd_ff']) ?? hiddenSize * 4;
  const vocabSize = num(cfg, ['vocab_size']) ?? 128256;
  const tieWordEmbeddings = bool(cfg, ['tie_word_embeddings'], false);

  const hiddenAct = String(cfg.hidden_act ?? cfg.activation_function ?? 'silu').toLowerCase();
  const mlpGated = !(
    hiddenAct === 'gelu' &&
    (modelType.includes('gpt') || modelType.includes('opt') || modelType.includes('bloom'))
  );

  // Detect Attention Type: MLA vs Hybrid Linear vs Hybrid SWA vs Standard GQA
  const kvLoraRank = num(cfg, ['kv_lora_rank']) ?? 0;
  const qLoraRank = num(cfg, ['q_lora_rank']) ?? 0;
  const qkNopeHeadDim = num(cfg, ['qk_nope_head_dim']) ?? headDim;
  const qkRopeHeadDim = num(cfg, ['qk_rope_head_dim']) ?? 64;
  const vHeadDim = num(cfg, ['v_head_dim']) ?? headDim;

  let attentionType: AttentionType = 'gqa';
  let slidingWindowSize: number | undefined;
  let globalAttnLayerRatio: number | undefined;
  let linearStateDim: number | undefined;

  if (kvLoraRank > 0) {
    attentionType = 'mla';
    notes.push(`Detected DeepSeek MLA (kv_lora_rank=${kvLoraRank}, qk_rope_dim=${qkRopeHeadDim}).`);
  } else if (
    modelType.includes('gla') ||
    modelType.includes('mamba') ||
    modelType.includes('jamba') ||
    modelType.includes('minimax') ||
    modelType.includes('rwkv') ||
    modelType.includes('linear') ||
    Array.isArray(cfg.attn_type_list)
  ) {
    attentionType = 'hybrid_linear';
    if (Array.isArray(cfg.attn_type_list) && cfg.attn_type_list.length > 0) {
      const fullCount = cfg.attn_type_list.filter((x) => x === 1 || x === 'full' || x === 'softmax').length;
      globalAttnLayerRatio = fullCount / cfg.attn_type_list.length;
    } else if (typeof cfg.attn_layer_period === 'number' && cfg.attn_layer_period > 0) {
      globalAttnLayerRatio = 1 / cfg.attn_layer_period;
    } else if (modelType.includes('mamba') && !modelType.includes('hybrid') && !modelType.includes('jamba')) {
      globalAttnLayerRatio = 0;
    } else {
      globalAttnLayerRatio = 0.25;
    }
    linearStateDim = num(cfg, ['state_size', 'ssm_state_size', 'linear_state_dim']) ?? headDim;
    notes.push(
      `Detected Hybrid/Linear Attention (${Math.round((globalAttnLayerRatio ?? 0) * 100)}% full layers).`
    );
  } else if (
    typeof cfg.sliding_window === 'number' &&
    cfg.sliding_window > 0 &&
    (typeof cfg.sliding_window_pattern === 'number' ||
      Array.isArray(cfg.layer_types) ||
      modelType.includes('gemma3') ||
      modelType.includes('gemma2'))
  ) {
    attentionType = 'hybrid_swa';
    slidingWindowSize = cfg.sliding_window;
    if (Array.isArray(cfg.layer_types) && cfg.layer_types.length > 0) {
      const fullCount = cfg.layer_types.filter((t) => String(t).includes('full')).length;
      globalAttnLayerRatio = fullCount / cfg.layer_types.length;
    } else if (typeof cfg.sliding_window_pattern === 'number' && cfg.sliding_window_pattern > 0) {
      globalAttnLayerRatio = 1 / cfg.sliding_window_pattern;
    } else if (modelType.includes('gemma2')) {
      globalAttnLayerRatio = 0.5;
    } else {
      globalAttnLayerRatio = 1 / 6;
    }
    notes.push(
      `Detected Hybrid Sliding-Window Attention (W=${slidingWindowSize}, global=${Math.round((globalAttnLayerRatio ?? 0) * 100)}%).`
    );
  }

  // Detect MoE
  const numRoutedExperts =
    num(cfg, ['n_routed_experts', 'num_local_experts', 'num_experts', 'moe_num_experts']) ?? 1;
  const isMoE = numRoutedExperts > 1;
  const numActiveExperts = isMoE
    ? num(cfg, ['num_experts_per_tok', 'num_selected_experts', 'top_k', 'moe_top_k']) ?? 2
    : 1;
  const moeIntermediateSize = isMoE
    ? num(cfg, ['moe_intermediate_size', 'expert_intermediate_size']) ?? intermediateSize
    : intermediateSize;
  const numSharedExperts = isMoE
    ? num(cfg, ['n_shared_experts', 'num_shared_experts']) ??
      (num(cfg, ['shared_expert_intermediate_size']) ? 1 : 0)
    : 0;
  const numDenseLayers = isMoE
    ? num(cfg, ['first_k_dense_replace', 'num_dense_layers']) ?? 0
    : numLayers;

  if (isMoE) {
    notes.push(
      `Detected MoE: ${numRoutedExperts} routed experts (top-${numActiveExperts})${
        numSharedExperts > 0 ? ` + ${numSharedExperts} shared` : ''
      }.`
    );
  }

  const cleanName =
    sourceName?.trim() ||
    String(cfg._name_or_path ?? architectures[0] ?? `HF-${modelType}`);

  const model: ModelSpec = {
    id: `hf-${cleanName.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'custom'}`,
    name: cleanName,
    family: 'Hugging Face Imported',
    attentionType,
    numLayers,
    hiddenSize,
    numAttentionHeads,
    numKeyValueHeads,
    headDim,
    intermediateSize,
    vocabSize,
    tieWordEmbeddings,
    mlpGated,
    qLoraRank,
    kvLoraRank: kvLoraRank || 512,
    qkNopeHeadDim,
    qkRopeHeadDim,
    vHeadDim,
    slidingWindowSize,
    globalAttnLayerRatio,
    linearStateDim,
    isMoE,
    numRoutedExperts,
    numActiveExperts,
    moeIntermediateSize,
    numSharedExperts,
    numDenseLayers,
  };

  return { model, detectedArch, notes };
}

/**
 * Fetch config.json directly from Hugging Face (with automatic hf-mirror.com fallback).
 */
export async function fetchHuggingFaceConfig(modelId: string): Promise<{
  rawText: string;
  parsed: HfParseResult;
  sourceUrl: string;
}> {
  const cleaned = modelId
    .trim()
    .replace(/^https?:\/\/(huggingface\.co|hf-mirror\.com)\//i, '')
    .replace(/\/(blob|raw)\/main\/config\.json$/i, '')
    .replace(/\/+$/, '');

  if (!cleaned || !cleaned.includes('/')) {
    throw new Error('Please enter a valid Hugging Face repo ID like "Qwen/Qwen2.5-72B-Instruct".');
  }

  const urls = [
    `https://huggingface.co/${cleaned}/raw/main/config.json`,
    `https://hf-mirror.com/${cleaned}/raw/main/config.json`,
  ];

  let lastError = 'Network error';
  for (const url of urls) {
    try {
      const resp = await fetch(url, { mode: 'cors' });
      if (!resp.ok) {
        lastError = `HTTP ${resp.status} (${url})`;
        continue;
      }
      const rawText = await resp.text();
      const parsed = parseHuggingFaceConfig(rawText, cleaned);
      return { rawText, parsed, sourceUrl: url };
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
    }
  }

  throw new Error(
    `Could not fetch config.json automatically (${lastError}). For gated models or offline use, paste config.json directly below.`
  );
}
