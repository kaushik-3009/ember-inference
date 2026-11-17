# ADR-0009: Paged KV cache (16-token blocks) + iteration-level continuous batching; preempt by recompute

- Status: Accepted (2026-11-17), M3
- Evidence motivating it: E-8 (static batching: p99 TTFT 25 s at 0.25 req/s; a 529 MiB budget
  reserved per batch as max(prompt + max_tokens) × rows)

## Context
M2's static batching reserves a contiguous `[rows, max_len]` KV slab per batch and runs the
batch until every member finishes. Two wastes follow:
1. **Memory.** Each row reserves the batch's longest possible length. Finished rows keep their
   slab.
2. **Time.** New requests wait for the whole batch (head-of-line blocking).

## Decisions

### KV storage: a global pool of fixed-size blocks
- One tensor per K and V: `[num_layers, num_blocks, block_size, num_kv_heads, head_dim]`.
  Viewed per layer as `[num_blocks * block_size, KV, D]`, a token's KV lives at
  **slot = block_id × block_size + offset**.
- **Block size 16 tokens.** This trades internal fragmentation (on average half a block wasted
  per sequence, ≤ 15 tokens) against block-table length and gather granularity. 16 is vLLM's
  default. An ablation over 8/16/32 is cheap and planned with the M4 kernel, where block size
  affects the kernel's memory-access pattern.
- **Pool size** is computed at startup: free VRAM − a measured activation reserve for the
  per-step token budget. Every block is allocated once and reused forever: no per-request
  `torch` allocations, no allocator fragmentation.
- **KV dtype is a config option.** fp32 (the default for the golden/exact tier, matches HF fp32)
  or fp16 (halves KV memory). fp16 KV is judged by ADR-0003's tolerance + counted-tie rule, not
  exact equality.

### Allocator
A free list (deque) plus a per-block reference count. O(1) allocate and free. Reference counts
exist from day one because M5's prefix caching shares blocks (refcount > 1 ⇒ copy-on-write). In
M3 every count is 0 or 1. Invariant I1 (conservation) is checked in tests.

### Scheduler: iteration-level (continuous) batching, FCFS
Every engine step:
1. **Running sequences each get 1 decode token.** If a sequence's last block is full, allocate
   a new one. If the pool is empty, **preempt** the most recently admitted running sequence
   (LIFO victim, the same choice as vLLM) until the allocation succeeds.
2. **Admit waiting sequences in FCFS order** while (a) the step's token budget
   (`max_num_batched_tokens`) and `max_num_seqs` allow, and (b) enough free blocks exist for
   the whole prompt **plus one block of headroom**. The headroom makes an immediate preemption
   on the next decode less likely. No skipping ahead of a head-of-line request that doesn't fit:
   FCFS fairness over packing efficiency, measured later against other policies in M5.
3. Prefill and decode tokens run in **one forward pass** (a ragged, flattened token batch), so
   a new request's prefill does not wait for the running decodes, or the reverse.

Without chunked prefill (M5), a prompt must fit the token budget in one step, so
`max_num_batched_tokens ≥ max_model_len`.

### Preemption: recompute, not swap (in M3)
A preempted sequence frees all its blocks and returns to the **front** of the waiting queue,
keeping its generated tokens. On re-admission it prefills prompt + generated tokens and
continues. Positions are absolute, so the continuation is identical (I5, tested).
- *Why recompute first:* no CPU-side pool and no transfer code, and on this GPU a prefill of a
  few hundred tokens costs well under a second.
- *Swap* (copy blocks to pinned CPU memory and back) is implemented and compared in M5/M6,
  as the brief requires. WSL2 reports pinned host memory as unavailable to vLLM (E-8 log), which
  makes swap's bandwidth itself a measurement question.

### Attention over paged KV (M3 reference)
Each step builds an index tensor `[rows, S_max]` of slot ids from the block tables and gathers
K/V into a padded batch, then reuses the M2 batched attention (masking by context length and
causal position). This is **correct but copies the KV it reads**. The M4 Triton paged-attention
kernel reads through the block table in place. The gather is kept as the reference that kernel
is tested against.

## Consequences
- Memory is reserved per *16 tokens actually used* instead of per *maximum possible length*.
  Expected effect: many more concurrent sequences. Measured in M3 (capacity harness + serving
  rerun).
- TTFT no longer waits for whole batches. Measured against E-8 at the same rates.
- The per-step KV gather costs about 2× the KV bytes read (the M1 `repeat_interleave` issue,
  now larger). Expect long-context decode to get *slower* until M4. Reported, not hidden.
- Scheduling becomes stateful and bug-prone. Hence the invariant checks (I1, I4, I6, I9) in
  property/simulation tests that run without a GPU.
