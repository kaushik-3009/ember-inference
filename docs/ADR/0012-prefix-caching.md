# ADR-0012: Prefix caching with chain-hashed KV blocks and DeltaNet state snapshots

- Status: Accepted (2026-11-26), M5
- Evidence: E-23 (exactness on real weights; serving A/B in three runs)

## Context
Many requests start with the same tokens: a system prompt, a RAG context, the earlier turns of
a conversation. Without a cache every request recomputes them, so the prefill of a 450-token
shared context dominates the first-token latency and, offline, the throughput.

Ember's two models make this two problems:
- **Attention layers** keep per-token K/V in paged blocks (ADR-0009). A block that holds the
  same tokens at the same positions after the same prefix has the same K/V, so it can be shared.
- **DeltaNet layers** (Qwen3.5, ADR-0010) keep one fixed-size state per sequence that summarizes
  *all* tokens so far. It cannot be rebuilt from blocks; to start a sequence at position p we
  need a copy of every DeltaNet layer's state taken after exactly those p tokens. On
  Qwen3.5-0.8B one such snapshot is 19.3 MiB (18 layers x 16 x 128 x 128 fp32 + conv inputs),
  1,250x a 16-token KV block of the 6 attention layers.

## Decisions

### 1. Chain-hashed full blocks, refcounts, LRU of cached blocks
- A full block's key is H(key of the previous block, its 16 token ids), BLAKE2b-128. Equal keys
  mean equal whole prefixes (invariant I3); a collision needs ~2^64 blocks (F14).
- Once a block's K/V is computed (after the step), it is published under its key. Partial
  blocks are never shared, so no copy-on-write is needed: a sequence only ever writes positions
  at or after its own `num_computed`, which is past every shared block (I2).
- A block is free, in use (ref >= 1), or **cached** (ref 0, hashed, in an LRU). Cached blocks
  count as free for admission; an allocation takes a plain free block first, then evicts the
  least recently used cached one.
- Admission looks up the longest run of leading cached blocks, takes references to them, and
  starts the sequence after them. It always leaves at least one token to compute so the last
  chunk produces logits.
- Generated tokens are hashed too, so the next turn of a conversation finds its own history;
  and a sequence preempted by recompute finds its own blocks still cached.

### 2. DeltaNet state snapshots, taken in the middle of a prefill
- Snapshot slots are extra slots at the end of the state pool (after the sequence slots and the
  CUDA-graph scratch slot). A hit on a hybrid model is cut back to the longest cached prefix
  that also has a snapshot; the snapshot is *copied* into the sequence's own slot before the
  first layer (I4b: never an alias).
- **Where to snapshot.** The scheduler reserves up to two per new prefill:
  - the **branch point**: where the KV cache stops matching. The cache proves another sequence
    had those same tokens, so the next prompt with this prefix will likely stop there too;
  - the **last block boundary** of the sequence: a later turn of the same conversation starts
    with it.
  A prompt whose prefix was cached but had no snapshot therefore misses once and creates the
  snapshot; every later prompt with that prefix hits.
- **How.** The DeltaNet layers already run each prefill sequence on its own. At a snapshot
  point the layer splits that sequence's pass and copies its state out before continuing. No
  extra step, no extra weight read: two extra kernel launches per layer and a 19 MiB copy.
- **Eviction (changed after E-23 run 2).** Plain LRU thrashed with few slots: in a step that
  admits several prompts, each hits the branch snapshot and reserves its own end-of-prompt
  snapshot, and the second reservation evicted the branch snapshot. Now a snapshot is *proven*
  (branch point, or hit at least once) or *speculative* (end of prompt). A speculative
  reservation evicts only speculative snapshots; snapshots used this step are pinned. With this,
  1, 2 and 8 slots hit equally often on the shared workload's real prompts.
- **How many.** Default 2 (39 MiB). Run 1 used 8 (154 MiB): the KV pool shrank from 1,157 to
  335 blocks and the chat workload (nothing shared) lost 21% throughput to preemptions. With 2
  it keeps 951 blocks and chat is unchanged.

### 3. On by default in the server
`--prefix-caching` (default on; `--no-prefix-caching`). The engine API keeps `prefix_caching`
off unless asked, so tests opt in explicitly. With caching off the allocator never hashes a
block and the scheduler is exactly the M5a one.

## Consequences
- On the shared-prefix workload (E-23 run 3): offline throughput 2.8x and TTFT p99 8.4 s ->
  1.08 s; at 0.5 req/s TTFT p50 290 -> 110 ms. Chat (no sharing): no measurable change.
- Exactness holds on real weights: follow-up turns that reuse cached blocks and restore
  snapshots match HF greedy 50/50, with whole prompts and with chunked prefill.
- The fused DeltaNet prefill kernel now also runs on segments that start at a snapshot point.
  That changes the floating-point grouping slightly (like chunked prefill); greedy tokens are
  unchanged on the golden set.
- Multi-turn (E-24): at light load follow-up TTFT p50 −63%; with 8 live conversations little
  reuse (each needs its own snapshot between turns; 8 slots shrink the KV pool so histories are
  evicted). Qwen3.5's template drops the empty think block from past replies, so replies are
  never reused. A host-memory snapshot tier is the next step.
- KV usage metrics now count only referenced blocks; cached blocks are reported separately
  (`ember_prefix_cache_blocks`, `_snapshots`, `_hit_tokens_total`, `_hit_rate`).

## Alternatives considered
- **Radix tree (SGLang-style)** instead of a hash table: finds the same longest prefix, and it
  makes branch points explicit, which is exactly what snapshot placement wants. More code, and
  hashing full blocks gives the same reuse at block granularity. Revisit if partial-block reuse
  or multi-branch eviction policies become worth it.
- **Snapshot every N blocks**: predictable, but at 19 MiB per snapshot a 4 GB GPU can afford a
  handful, and fixed intervals land on the branch point only by luck.
- **Extra step to snapshot** (end a chunk at the boundary): simpler model code, but an extra
  full weight read per new prompt (the E-22 cost of chunking), paid even when no one reuses it.
- **Recompute DeltaNet layers on a hit, reuse only attention KV**: DeltaNet is 18 of 24 layers;
  almost no saving.
