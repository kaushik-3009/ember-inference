# ADR-0004: Models — Qwen2.5-0.5B (dev/CI), Llama-3.2-1B (primary), 7B/8B deferred

- Status: **Superseded** by [ADR-0005](0005-model-selection-qwen3.5.md) (2026-11-17). The user
  preferred a current-generation model. This record is kept for the reasoning history.

## Context
The spec suggests Llama-3.2-1B or Qwen2.5-1.5B, then 7B/8B. The GPU has 4096 MiB, of which about
220 MiB is used by the desktop compositor. The CUDA context costs roughly 300–400 MiB more.

| Model | Params | fp16 weights | KV / token (fp16) | Fits with useful KV? |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.49 B | ~0.99 GB | 12 KiB (24 L × 2 kv × 64 d) | yes, ~2 GB KV ≈ 170k tokens |
| Llama-3.2-1B-Instruct | 1.24 B | ~2.47 GB | 32 KiB (16 L × 8 kv × 64 d) | yes, ~0.8–1 GB KV ≈ 25–30k tokens |
| Qwen2.5-1.5B-Instruct | 1.54 B | ~3.09 GB | 28 KiB | no in fp16; yes in INT8 (M6) |
| Llama-3.1-8B | 8.0 B | ~16 GB | 128 KiB | no (even INT4 ≈ 4.5–5 GB) |

(The KV numbers come from the published `config.json` values. They will be re-derived from the
actual downloaded configs in M1.)

## Decision
- **Llama-3.2-1B-Instruct is the primary model.** It is one of the spec's named targets, and it
  exercises the `llama3` RoPE scaling variant and GQA with 4:1 grouping.
- **Qwen2.5-0.5B-Instruct is the dev/CI model.** It is ungated and small enough for fast golden
  runs, and it differs architecturally (qkv bias, rope_theta = 1e6, head grouping 7:1), which
  keeps the decoder config-driven.
- **Speculative decoding with a draft model** uses Qwen2.5-0.5B → Qwen2.5-1.5B-INT8, which share a
  tokenizer and fit together. The Llama-3.2-1B target uses prompt-lookup/n-gram drafting.
- **7B/8B** (Llama-3.1-8B or Qwen2.5-7B) runs are scripted and executed only on rented
  ≥16–24 GB hardware. Until then they are PENDING in EVIDENCE.md.

## Consequences
- Llama-3.2 is gated on Hugging Face, so the user must accept Meta's license and supply an HF
  token. M1 starts with Qwen2.5-0.5B and stays unblocked.
- Batch sizes and context lengths in the benchmarks are bounded by ~1 GB of KV for the primary
  model. This favours memory-efficiency features (paging, prefix sharing, INT8), which is the
  point of the project.
