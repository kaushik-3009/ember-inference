# ADR-0011: Paged decode-attention kernel + CUDA graphs for decode steps

- Status: Accepted (2026-11-18), M4
- Evidence motivating it: E-11 (the decode step is host-bound: ~1,800 device ops, GPU busy
  30-50%), E-12 (W16A32 adds ~32 us of host cost per linear), E-15 (Qwen3.5 decode step before
  M4: 69-96 ms of wall time, of which the GPU is busy 32-87%)

## Context
A decode step does very little GPU work per row (one token through the network), but it is
built out of ~1,700 small kernels, each launched from Python. On this laptop CPU each launch
costs ~30-40 us of host time, so the GPU waits for the host: at one row, a Qwen3.5 step is
~70 ms of wall time for ~15 ms of GPU work. Two things stand in the way of fixing that with
CUDA graphs:
1. **Attention shapes change every step.** The M3 path gathers each row's context into a padded
   `[B, S, KV, D]` tensor whose S is the longest context in the step. A CUDA graph replays fixed
   shapes and fixed addresses only.
2. **The batch size changes every step** (requests arrive and finish).

## Decisions

### 1. A Triton paged decode-attention kernel (decode rows only)
- One program per (row, KV head, context partition). It reads the row's block table and context
  length *on the device* and walks the context in tiles, keeping an online softmax (running max
  `m`, running sum `l`, running weighted V `acc`, all fp32). K/V are upcast from fp16 on load.
- **Split context ("flash-decoding").** With few rows there are too few programs to fill 16 SMs,
  so the context is cut into partitions, each with its own partial (m, l, acc), merged by a
  second small kernel. The partition count depends only on the launch shape (rows, KV heads,
  table width), so it is fixed inside a graph.
- **GQA without padding.** The G query heads sharing a KV head are handled by one program, as a
  multiply-and-reduce over a `[G, T, D]` product. `tl.dot` needs at least 16 rows; padding G=2..4
  to 16 wastes 4-8x the FMA work on a GPU without tensor cores, and was 1.5-15x slower in the
  sweep. The dot form stays available (`use_dot=True`) and tested.
- Prefill keeps the M3 gather path (it is GPU-bound and runs eagerly; a flash-prefill kernel is
  a later M4 item).
- `--attention {auto,kernel,reference}` keeps the reference path for ablation and CPU tests.

### 2. CUDA graphs for pure-decode steps, bucketed by batch size
- One graph per bucket in (1, 2, 4, 8, 12, 16, 24, 32, ...) up to the running-sequence cap. A
  step with n decode rows replays the smallest bucket >= n. Padding rows are real rows of the
  graph, so they must be harmless:
  - they write K/V to a **scratch block** (`num_blocks`, outside the allocator's range) and
    attend to that one token;
  - hybrid models give them a **scratch DeltaNet state slot** (`num_slots`, also outside the
    allocator's range). Duplicate scratch writes are fine: nobody reads them.
- **Static inputs.** Token ids, positions, KV write slots, context lengths, state slots and
  block tables live in one int64 device buffer. Each step fills a pinned host mirror and does a
  single non-blocking host->device copy. Reusing the pinned buffer is safe because the previous
  step's `.tolist()` already synchronised.
- **One shared logits buffer** `[max_rows, vocab]`. Each graph copies its output into it, so the
  intermediate tensors of every bucket can share one private memory pool (largest bucket
  captured first).
- **Memory.** The graphs' private pool stays reserved next to the eager steps' activations. The
  engine captures the graphs once against a scratch pool at startup to measure it and takes it
  out of the KV budget, together with the scratch block and slot.
- Only pure-decode steps (every chunk one token with start > 0) are graphed. Steps with a
  prefill run eagerly: they are GPU-bound (E-11), and their shapes vary too much to bucket.
- `--cuda-graphs {auto,on,off}`; auto is on wherever the attention kernel runs.

## Consequences
- The decode step stops being host-bound: at one row, Qwen3.5 goes from ~69 ms to ~16 ms per
  step, with the GPU busy 94-98% (E-15). Per-row GPU cost becomes the next limit: at 8+ rows the
  W16A32 linear kernels and the PyTorch DeltaNet decode ops dominate.
- Results depend on the bucket, not the exact row count: a padded batch picks kernel variants
  (GEMM tile, attention partitions) for the bucket size. Differences are at fp32 rounding level;
  the golden engine tests run with graphs on and still pass with the frozen tolerances.
- Startup captures the graphs twice (once to measure the pool, once for real): ~1-2 s.
- The engine holds an extra KV block and an extra state slot (19.3 MiB for Qwen3.5).
- The graph pool is memory the KV cache no longer gets. In the E-15 serving runs (Qwen3.5),
  the pool measured 92 MiB, and with the scratch reserve the KV pool shrank from 1,728 to 1,157
  blocks (−33%). Long-prompt runs now fill the pool and occasionally preempt. This is the main
  thing to win back.
- Mixed steps stay eager, so every kernel must also behave well on shapes that change every
  step. E-15 found a worse chat TTFT p99 at 0.5 req/s. E-16 traced it to the attention kernel
  taking its partition count as a `tl.constexpr`: eager steps JIT-compiled a new variant
  (~1 s) for each new count. The count is now a runtime value (`tl.num_programs(2)`). Rule
  from this: a constexpr must only take values from a small fixed set (head dim, tile size,
  a bucket, a bool), never a value derived from per-step shapes. Pointer dtypes count too:
  E-17 found the eager path passing int32 tables where graphs passed int64, one more variant
  that warmup missed. Both paths now use `DECODE_INDEX_DTYPE`.

## Alternatives considered
- **`torch.compile` (mode="reduce-overhead").** It would capture graphs too, but it re-traces on
  shape changes, hides what is captured, and interacts badly with our Triton kernels and the
  per-step Python state. Explicit capture keeps the mechanism visible and testable.
- **Graphing mixed prefill+decode steps.** Possible with token-count buckets as well, but
  prefill steps are already GPU-bound; the gain would be small next to the complexity.
- **Padding to a single max bucket.** Simplest, but 1-row steps would pay for 32 rows of work.
