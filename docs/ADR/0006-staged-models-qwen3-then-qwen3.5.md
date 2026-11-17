# ADR-0006: Staged models — Qwen3-0.6B first (M1–M3), Qwen3.5-0.8B hybrid added in M3.5

- Status: Accepted (2026-11-17)
- Amends: [ADR-0005](0005-model-selection-qwen3.5.md). Its analysis of the hybrid model still
  holds; only the *ordering* changes.

## Context
ADR-0005 made the hybrid Qwen3.5-0.8B the primary model from M1 onward. That would mean building
the attention path, the Gated DeltaNet path, two state pools and the hybrid-specific prefix
caching and speculative rollback all at once, before any of them is proven. It would also bet
the vLLM baseline on hybrid kernels running on sm_75. The brief says to get each milestone working
end to end and to avoid building every layer at once.

Qwen3-0.6B, from `config.json` and the HF safetensors API (fetched 2026-11-17):
released 2025-04, Apache-2.0, not gated. Dense decoder: 28 layers, hidden 1024, 16 q heads /
8 kv heads (GQA 2:1), head_dim 128, **QK-norm** (RMSNorm on q and k per head), SwiGLU with
intermediate 3072, RoPE θ = 1e6 with no scaling, vocab 151,936, tied embeddings, no qkv bias.
The checkpoint holds 751,632,384 BF16 params, because the tied 155.6 M embedding is stored twice.
In memory with tying that is ≈ 596 M params ≈ **1.19 GB fp16**. KV cache:
28 × 8 × 128 × 2 × 2 B = **112 KiB/token**.

## Decision
1. **M1–M3 target Qwen3-0.6B.** These milestones are the forward pass and golden tests, naive
   batching with the HTTP API and baselines, and the paged KV cache with continuous batching.
2. **M3.5 adds Qwen3.5-0.8B (text path).** The engine is extended rather than rewritten.
   - Qwen3.5's full-attention layer is Qwen3's attention plus a sigmoid output gate and partial
     interleaved mRoPE. The attention code is reused and parameterized.
   - New in M3.5: the Gated DeltaNet layer (recurrent PyTorch reference), causal conv1d, the
     `StateSlotPool`, two-pool admission control, and golden tests for Qwen3.5.
   - Exit: Qwen3.5 golden tests pass, and both models serve through the same paged
     continuous-batching engine.
3. From M4 on, **both models are kept green**. Qwen3.5-0.8B is the headline model for the final
   report. Qwen3-0.6B stays as the pure-transformer control, which keeps the comparison honest:
   a hybrid-specific win is shown next to a model that cannot have it.
4. The M6 targets are unchanged: Qwen3.5-2B INT8 for "bigger model" and speculative decoding,
   plus INT8/INT4 for Qwen3-0.6B.

## Why this ordering is defensible
- **Risk is front-loaded onto well-understood problems.** Paged attention, continuous batching
  and prefix caching are first proven on a textbook architecture, with likely-working
  baselines (vLLM and llama.cpp both support Qwen3).
- **Qwen3's KV cache is heavy** (112 KiB/token, about 9× Qwen3.5's 12 KiB), so the paging and
  prefix-sharing gains are large and easy to measure. Qwen3.5 then shows the opposite regime:
  a small KV cache but ~19.5 MB of fixed state per sequence. The two models together tell a
  better memory-management story than either alone.
- QK-norm is a real "modern" feature that Llama/Qwen2.5 lack. It forces a correct implementation
  of per-head norms before RoPE.

## Consequences
- The decoder must be config-driven from M1 (`layer_types`, optional output gate,
  `partial_rotary_factor`). In M1 that is only *shape* abstraction, not speculative code.
  Qwen3.5 features are implemented in M3.5, not stubbed earlier.
- The golden fixture directory is keyed by model ID. `gate.sh` runs both models' golden suites
  from M3.5 on, which costs more gate time.
- Derived decode ceiling for Qwen3-0.6B at batch 1: 1.19 GB / 192 GB/s ≈ 6.2 ms → ≈ 160 tok/s
  (calculated, not measured).
