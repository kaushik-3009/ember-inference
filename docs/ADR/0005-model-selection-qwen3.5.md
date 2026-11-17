# ADR-0005: Primary model is Qwen3.5-0.8B (hybrid Gated DeltaNet + attention); supersedes ADR-0004

- Status: Accepted (2026-11-17). **Ordering amended by
  [ADR-0006](0006-staged-models-qwen3-then-qwen3.5.md)**: Qwen3-0.6B comes first (M1–M3), and
  Qwen3.5-0.8B is added in M3.5. The rest of this analysis stands.
- Supersedes: [ADR-0004](0004-model-selection.md)

## Context
The user asked for a current-generation model instead of Llama-3.2 / Qwen2.5 (both from 2024).
The 4 GB GTX 1650 Ti constraint from ADR-0002 still applies. Candidates surveyed on 2026-11-17:

| Model | Released | Total params (HF safetensors API) | fp16 size | Architecture | Fits? |
|---|---|---|---|---|---|
| **Qwen3.5-0.8B** | 2026-02 | 873,438,784 (includes vision tower + MTP head) | ~1.75 GB (~1.5 GB text-only) | hybrid: 18 Gated DeltaNet + 6 gated full-attention layers | **yes, comfortably** |
| Qwen3.5-2B | 2026-02 | 2,274,069,824 | ~4.5 GB | same hybrid, hidden 2048 | fp16 no; **INT8 ~2.3 GB yes (M6)** |
| Gemma 4 E2B | 2026-04 | 5.1 B incl. per-layer embeddings (2.3 B "effective") | ~10 GB | sliding/global hybrid, PLE, KV sharing | no, not without offloading PLE to CPU |
| Qwen3-0.6B / 1.7B | 2025-04 | 0.6 B / 1.7 B | 1.2 / 3.4 GB | dense GQA + QK-norm | 0.6B yes; older, pure transformer |
| Llama-3.2-1B, Qwen2.5-0.5B | 2024 | — | — | dense GQA | yes; rejected as outdated |

Text config of Qwen3.5-0.8B, from `config.json` downloaded 2026-11-17:
hidden 1024, 24 layers, `layer_types` = 3 × `linear_attention` then 1 × `full_attention`, repeated
6 times. Full attention: 8 q heads, 2 kv heads, head_dim 256, sigmoid output gate
(`attn_output_gate`), partial RoPE (factor 0.25 → 64 rotary dims), interleaved mRoPE with sections
[11, 11, 10] and θ = 1e7. Gated DeltaNet: 16 QK heads and 16 V heads, head dim 128, causal conv1d
kernel 4, recurrent state kept in fp32 (`mamba_ssm_dtype`). MLP: SwiGLU, intermediate 3584.
Vocab 248,320, tied embeddings. One MTP (multi-token prediction) layer.

## Decision
- **Qwen3.5-0.8B (text path only) is the primary model.** The vision tower weights are not loaded.
- **Qwen3.5-2B in INT8 is the "bigger model" target** in M6, where it is also the speculative
  decoding target with Qwen3.5-0.8B or the built-in MTP head as the draft. The two share a
  tokenizer.
- 7B/8B-class runs (e.g. Qwen3.5 9B) stay PENDING on rented hardware, as before.

## Why hybrid is worth the extra work
This choice changes the serving problem in ways a pure transformer would not. Those differences
make for the best interview material in the project:
1. **Two kinds of per-sequence state.**
   - The 6 attention layers have a KV cache that grows with length. At
     6 × 2 kv × 256 d × 2 (K, V) × 2 B it costs **12 KiB/token**.
   - The 18 DeltaNet layers have a **fixed-size recurrent state**:
     18 × 16 heads × 128 × 128 × 4 B (fp32) ≈ **18.9 MB/sequence**, plus a ≈0.66 MB conv state.
   - The memory manager therefore needs a paged KV pool *and* a slot pool for states, and the
     scheduler's admission control must account for both. This is the same problem vLLM's
     hybrid KV-cache manager solves.
2. **Prefix caching is harder.** KV blocks can be shared per block, but a recurrent state exists
   only for one exact prefix length. Sharing a prefix requires **snapshotting the DeltaNet state
   at block boundaries** and storing it with the block hash. That trades memory for TTFT, with an
   explicit snapshot interval.
3. **Speculative decoding needs rollback.** Rejected draft tokens have already been folded into
   the recurrent state, which can't be "un-applied". Verification has to keep per-position
   intermediate states, or re-run from a checkpoint. The MTP head offers a built-in draft model.
4. **Decode roofline changes.** Each sequence reads and writes ~38 MB of fp32 state per step. At
   batch 32 that is about as much traffic as reading the weights. Batching amortizes the weights
   but not the state.
5. **Prefill kernels differ.** The DeltaNet prefill uses a chunked delta-rule algorithm
   (WY/UT-transform form), not FlashAttention. Decode is a per-head rank-1 state update.

## Consequences / costs
- M1 grows. It needs Gated DeltaNet (a recurrent PyTorch reference first: correct but O(T)
  sequential), causal conv1d, gated attention, partial interleaved mRoPE (for text-only input
  the three position components are identical; we verify that this reduces to 1-D RoPE), and
  Qwen3.5's norm variants. All are checked against HF `transformers`.
- M4 gains two kernels: a chunked gated-delta-rule prefill and a fused recurrent decode step.
  This is in addition to paged attention and flash prefill.
- The fp32 reference for golden tests (about 3.5 GB) fits in WSL's 7 GiB RAM on CPU. The 0.8B
  model makes the CPU fp32 gate much cheaper than Llama-1B would have been.
- Risk: fp16 overflow in a model trained in bf16. The DeltaNet state stays fp32 as the config
  specifies, and ADR-0003's fallback (fp32 residual stream) still applies.
- Risk: vLLM and llama.cpp support for Qwen3.5 on sm_75 needs checking in M2. Hybrid-model
  kernels in those projects may require newer GPUs. If so, the failure is recorded in
  EVIDENCE.md as a finding.
