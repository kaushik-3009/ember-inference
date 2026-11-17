# ADR-0010: Per-sequence hybrid state for Qwen3.5 (KV blocks + a fixed DeltaNet state slot)

- Status: Accepted (2026-11-17), M3.5b (model) / M3.5c (serving)
- Builds on: ADR-0005 (why Qwen3.5), ADR-0006 (staging), ADR-0009 (paged KV, scheduler)

## Context
Qwen3.5-0.8B has 24 layers: 18 Gated DeltaNet ("linear attention") layers and 6 full-attention
layers ([DeltaNet ×3, Attention] ×6). The two layer kinds need different per-sequence memory:

| | full attention (6 layers) | Gated DeltaNet (18 layers) |
|---|---|---|
| what it stores | K and V of every past token | one matrix per head summarising the whole prefix, plus the last 3 conv inputs |
| size | grows: 6 × 2 × 2 heads × 256 × 2 B = **12 KiB/token** (fp16) | fixed: 16 × 128 × 128 × 4 B = 1 MiB recurrent + 72 KiB conv per layer → **≈19.3 MiB/sequence** (fp32) |
| can be cut back to position p? | yes (drop blocks after p) | **no**: the state at p is gone once it has been overwritten |

## Decisions

### Model (M3.5b)
1. **One state object per sequence.** The reference path (`HybridState`) holds a contiguous KV
   for the attention layers and `recurrent [18, 16, 128, 128]` fp32 plus `conv [18, 6144, 3]`.
   The serving path (M3.5c) stores KV in the paged pool (ADR-0009, unchanged, but only 6
   layers) and the DeltaNet state in a **`StateSlotPool`**: one preallocated tensor with
   `max_num_seqs` slots, indexed by slot id.
2. **Recurrent state stays fp32**, even when KV and weights are fp16. The checkpoint asks for
   this (`mamba_ssm_dtype: float32`). The state is a running sum over the whole sequence, so
   rounding error builds up across thousands of updates. KV entries are each written once.
3. **Prefill uses the chunked (UT-transform) delta rule. Decode uses the token-by-token
   recurrence.** Both have the same operation order as the Hugging Face reference. The two
   forms are mathematically identical but round differently, and matching the reference's
   choice is what allows exact fp32 greedy agreement (ADR-0003).
4. **Zero-centred RMSNorm** (`y = norm(x)·(1 + w)`) is handled by folding `+1` into the weight
   at load time, in fp32 (exact: the product is commutative and `1 + w` is computed once in
   both implementations). The DeltaNet output norm is a plain RMSNorm with a SiLU gate and is
   not folded.
5. **RoPE.** The checkpoint's "interleaved mRoPE" with sections [11, 11, 10] reduces to plain
   1-D RoPE on the first 64 of 256 dims when all three position axes are equal, which is
   always true for text. We implement 1-D partial RoPE and test it against the reference.
   Vision inputs are a non-goal.
6. **Skipped weights:** `model.visual.*` (vision tower) and `mtp.*` (multi-token-prediction
   head; a candidate speculative-decoding drafter for M6).

### Serving (M3.5c)
7. **Admission needs both resources:** enough free KV blocks (as in ADR-0009) **and** a free
   state slot. The scheduler's sequence cap becomes `min(max_num_seqs, num_state_slots)`. The
   slot count is sized at startup like the KV pool: the state pool is carved out of the memory
   budget first, then the KV pool gets the rest.
8. **Preemption frees both** the blocks and the slot, then recomputes from the prompt (the
   ADR-0009 policy). Swapping the state out to host memory is possible (19 MB/sequence) but is
   deferred, like KV swap.
9. **Invariant I4b:** every running sequence holds exactly one state slot, no slot is held by
   two sequences, and free slots + held slots = total. It is checked by `Scheduler.check()`.
10. **A slot is zeroed when it is assigned**, not when it is freed, so a preempted-and-recomputed
    sequence always starts from a clean state. Implemented (M3.5c) in the model, not the
    scheduler (which stays pure Python): any chunk with `start == 0` lists its slot in
    `StepInputs.state.reset_slots`, and `forward_paged` zeroes those slots before layer 0.
11. **Serving forward (M3.5c).** Decode rows (one token continuing a sequence) are batched in
    the DeltaNet layers: one gather of their slots' conv and recurrent state per layer, one
    recurrent step for the whole batch, one scatter back. Prompts and recomputes run one at a
    time through the same chunked code as the single-sequence path, in place on their slot.
    The pool is layer-major (`recurrent[layer, slot]`) so that gather is a single index.

## Consequences
- **Capacity changes shape.** For Qwen3-0.6B, KV per token is the binding limit. For
  Qwen3.5-0.8B at chat lengths (~500 tokens) a sequence needs 19.3 MiB of state + 6 MiB of KV,
  so the **state slots** are the binding limit and long contexts are cheap. This is measured in
  M3.5c.
- **Prefix caching (M5) is harder for hybrids.** A shared prefix needs the DeltaNet state *at
  the end of the prefix*, which must be snapshotted at block boundaries during prefill
  (19 MB per snapshot). This is deferred to M5 and noted as a known limitation.
- **Decode traffic.** Each decode step reads and writes 2 × 19.3 MiB of state per sequence,
  which is not amortised by batching. DESIGN §1.2 predicts this matches the weight traffic at
  batch ≈ 40.

## Alternatives considered
- **Store the recurrent state in fp16** to halve it. Rejected: the checkpoint specifies fp32,
  and drift accumulates over the sequence. It can be revisited with evidence (a perplexity
  delta) in M6.
- **Use only the recurrent form, also for prefill** (simpler). Rejected: it is O(T) sequential
  tiny kernels per layer (a 500-token prompt is ~9,000 steps across 18 layers), and its
  rounding differs from the reference's prefill.
- **Put the state in KV-style blocks.** Pointless: the state does not grow, so paging buys
  nothing.
