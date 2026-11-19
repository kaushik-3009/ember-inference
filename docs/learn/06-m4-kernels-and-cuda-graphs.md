# 06 — M4: Custom kernels and CUDA graphs (decode)

M4 makes the decode step fast. Before M4, a Qwen3.5 decode step took 69–96 ms whether it served
1 request or 13, and the GPU sat idle for much of it. After M4 it takes 14 ms for one request
and 26 ms for 13 (EVIDENCE E-15).

| Stage | What | Commit |
|---|---|---|
| **a** | A Triton kernel for decode attention that reads the paged KV cache directly | `fa835b4` |
| **b** | CUDA graphs: record the whole decode step once, replay it with one launch | `a38e86b` |
| **c** | A faster fp16-weight matmul (K-major weights), and a fused DeltaNet update | `d538812` |
| prefill | Triton tiles for prefill matmuls (E-19); fused chunked DeltaNet prefill (E-21). Flash prefill attention dropped (3–6% of prefill) | `c1e7182`, E-21 |

---

## The starting point: the GPU was waiting for Python

A decode step pushes one token per request through all 24 layers. Each layer is a handful of
small operations (matmuls, norms, rotary embedding, attention, DeltaNet updates...), and each
operation is a **kernel launch**: Python tells the GPU "run this function on these tensors".
One decode step was **~1,750 launches**.

Each launch costs the CPU roughly 30–40 µs (Python, PyTorch's dispatcher, the CUDA driver). So
1,750 launches is ~60 ms of CPU time, *even if the GPU work is tiny*. We measured it: at one
request, the GPU was busy only 32–60% of the step (E-11, E-15 "before"). The GPU finished each
kernel and waited for the next one to be launched. This is called being **host-bound** (the
"host" is the CPU) or **launch-bound**.

So M4's first job wasn't to make kernels faster. It was to stop launching them one at a time.

## Stage a: a paged decode-attention kernel

### Why attention had to change first
The fix for launch overhead is a **CUDA graph** (stage b). But a graph can only replay *exactly*
what it recorded: the same kernels, the same tensor shapes, the same memory addresses.

The M3 attention code broke all three. For each step it built a padded tensor holding every
request's context, sized to the *longest* context in that step. The shape changed every
step. And it built index tensors on the CPU and copied them over, a new allocation every step.

### What the kernel does
The kernel gets, for each request, its **block table** (which KV blocks hold its tokens) and
its **context length**, as small tensors on the GPU. Each GPU program handles one request and
one KV head:

1. Load the query for that request (the 2–4 query heads that share this KV head, which is GQA).
2. Walk the context 16–32 tokens at a time. For each token position, look up the block in the
   block table, then load K and V from the pool.
3. Keep a running **online softmax**: the max score so far `m`, the sum `l` of exp(score − m),
   and the weighted sum of V `acc`. When a new tile has a bigger score, rescale `l` and `acc`
   by exp(m_old − m_new). At the end, output = acc / l.

Online softmax is the trick behind FlashAttention. You never store the full row of scores, so
one pass over K and V is enough.

### Two lessons from tuning it
- **Too few programs.** One request with 2 KV heads is only 2 programs on a GPU with 16
  multiprocessors (SMs), each walking 400 tokens alone. The fix is **split context**
  ("flash-decoding"): cut the context into partitions, give each its own program, and merge the
  partial (m, l, acc) results with a second tiny kernel. The number of partitions depends only
  on the launch shape, so a CUDA graph can still record it.
- **`tl.dot` was the wrong tool.** Triton's matrix-multiply instruction wants at least 16 rows.
  Our 2–4 query heads had to be padded to 16, so 75–87% of the arithmetic was wasted, and this
  GPU has no tensor cores to make that cheap. Plain multiply-and-sum over the real heads was
  **1.5–15× faster**. On big GPUs `tl.dot` is usually right. Here, measuring showed otherwise.

Result (E-15a): attention per layer is **2.4–7.9× faster on the GPU** than the M3 gather, and
uses 3–4 launches instead of 15–17.

## Stage b: CUDA graphs

### The idea
A **CUDA graph** is a recording. You run the step once while CUDA *records* every kernel and
its arguments. Afterwards, `graph.replay()` asks the GPU to run the whole recorded sequence. That
is one launch instead of 1,700, and the GPU walks the list by itself with no Python in between.

### The catch: everything must be the same every time
- **Batch size changes every step**, because requests come and go. So we record one graph per
  **bucket**: 1, 2, 4, 8, 12, 16, 24, 32 requests. A step with 5 requests replays the 8-bucket;
  3 rows are **padding**.
- **Padding rows must be harmless.** They still run through every kernel and write their K/V
  and DeltaNet state somewhere. We reserve one **scratch KV block** and one **scratch state
  slot** that the allocators never hand out. All padding rows write there, and nobody reads it.
- **Inputs must live at fixed addresses.** All per-step inputs (token ids, positions, where to
  write K/V, block tables, context lengths, state slots) live in one fixed GPU buffer. Each
  step fills a pinned CPU copy and does **one** copy to the GPU. Then we replay.
- **Memory.** A graph's temporary tensors live in a private memory pool that stays reserved.
  We measure it at startup (by capturing once against scratch memory) and subtract it from the
  KV budget, the same way we handle activation memory. One shared output buffer for all buckets
  shrank Qwen3's pool from 164 to 64 MiB.

Only **pure decode steps** are graphed. A step that includes a new prompt (prefill) runs
normally: prefill is already GPU-bound, so graphs would gain little.

### Result
One-request Qwen3.5 decode step: **~69 ms → ~16 ms**, with the GPU busy 94–98% of the time.

That exposed the next problem. The GPU was now the bottleneck, and its time grew with the
number of requests: 32 ms at 4 rows, 55 ms at 8, 74 ms at 13. Profiling showed why: at 8 rows,
the fp16-weight matmul took 35 of those 55 ms.

## Stage c: making the GPU work efficient

### The matmul: same math, different memory layout
Reading the weights once from memory costs ~8.4 ms per decode step, whatever the batch size.
At 8 rows our kernel took ~37 ms for all the matmuls, about 4× too slow. Tuning tile sizes
gained only 1.1×, so the problem was the kernel's structure, not its settings.

The fix was to store each weight matrix **transposed** ("K-major"): one row of the stored
matrix is 1 input feature's weights for *all* outputs, contiguous in memory. Then:
- loading a row is one smooth, coalesced read;
- for 1–4 requests, a **rank-1** loop does pure multiply-adds: for each input feature k,
  add x[:, k] × W[k, :] to the outputs. There are no cross-thread sums at all;
- for 5–32 requests, `tl.dot` can read tiles directly, with no transpose;
- for narrow layers (1,024 outputs = too few programs), **split-K**: several programs each sum
  part of the inputs, and the parts are added in a fixed order afterwards. A fixed order keeps
  results deterministic. Atomic adds would not.

The rest of the code never notices: the transposed storage is handed around as an ordinary
`[N, K]` tensor (a transposed *view*).

Result: the matmuls of an 8-request step went from **37 → 18 ms**, and at 32 requests
**67 → 26 ms** (E-15c). At 1 request the old kernel was already at the memory limit, and the
new one matches it.

### The DeltaNet update: read the state once
Each DeltaNet layer keeps a 128×128 state matrix per head per request (1 MiB per layer per
request). The PyTorch version of a decode step's update was ~10 separate operations: decay it,
multiply by the key, subtract, add the outer product, multiply by the query. Each one read and
wrote the *whole* state, plus a gather out of the slot pool and a scatter back. That's ~10
passes over 18 MiB per request per step.

The fused kernel loads each state slice once, does all five steps in registers, and writes it
back **in place** in its slot. Result: an 8-request step **36 → 22 ms**, a 13-request step
**48 → 26 ms**.

## Results (E-15)

| Qwen3.5-0.8B decode step | before M4 | after M4 |
|---|---|---|
| 1 request | 69–89 ms | **14 ms** |
| 8 requests | 73–89 ms | **22 ms** |
| 13 requests | 88–91 ms | **26 ms** |

Each piece's share, at 8 requests (profile wall times, ms):
reference attention, no graphs ~88 → kernel attention ~79–84 → + graphs 56 → + K-major
matmul (old DeltaNet) 36 → + fused DeltaNet **22**.

### What it means for a real server (E-15e)
Faster steps only matter if users feel them. So we ran the same 32-request workloads against
the pre-M4 server and the M4 server, 3 times each, alternating, on Qwen3.5. All 24 runs had
every request succeed.

| Workload | before M4 | after M4 |
|---|---|---|
| chat, all requests at once: throughput | 131 tok/s | **373 tok/s** (2.8×) |
| chat, one request every 2 s: time per output token (p50) | 112 ms | **20 ms** |
| long prompts, all at once: throughput | 82 tok/s | **126 tok/s** (1.5×) |
| long prompts, one every 2 s: time per output token (p50) | 115 ms | **21 ms** |

Two results went the other way, and we report them:

- **Less room for the KV cache.** The graph memory pool (92 MiB) and the scratch block/slot
  come out of the same memory budget. The KV pool shrank from 27,648 tokens to 18,512 (−33%).
  With long prompts, M4 now fills the pool and preempted a request in 2 of 3 runs, where the
  old server never went above 67%. It is still 1.5× faster overall, but memory is now the limit
  for long prompts, not speed.
- **Worse slowest-case wait for the first token at light load.** For chat at one request every
  2 s, the typical (median) first-token wait improved (300 → 223 ms). But the slowest 1% got
  worse: 776–1,939 ms vs 668–726 ms. Looking at each request, it's a few requests in a burst
  waiting 1.3–1.5 s, mostly in one run. This one turned out to be a bug, which we found and
  fixed (next section).

A median can hide a tail. Always look at p99 and at individual requests before calling a
change a pure win.

### Stage a, revisited: a kernel that kept recompiling itself (E-16)

**Finding it.** We turned on the engine's per-step trace (`EMBER_STEP_TRACE`), which records
how long each step spends launching work on the CPU and how long it waits for the GPU. Most
steps looked normal. But some steps that mixed a new prompt with 1–3 decoding requests spent
**0.9–1.3 s launching**, while the GPU wait was ~0.1 ms. The CPU was busy with something that
wasn't GPU work, in the middle of a step.

**What it was: just-in-time compilation.** Triton compiles a kernel the first time you call
it, and a separate copy for every different value of each `tl.constexpr` argument. A
constexpr is baked into the machine code, which lets the compiler unroll and simplify, but each
new value means a new compile. Our attention kernel took the **number of context partitions**
as a constexpr. In a graphed step that number is fixed. In a non-graphed step it depends on the
block-table width and the number of rows, which change almost every step. So as contexts grew,
the server kept meeting new values and compiling a new kernel (~1 s) while a user waited for
their first token. Triton keeps compiled kernels in a disk cache, so the next server only pays
~10 ms to load each one. That's why the slowness was bursty, and why it nearly vanished once the
cache was warm.

**The fix.** Pass the partition count at run time instead: it's simply the grid's third
dimension, which the kernel can read with `tl.num_programs(2)`. Only a yes/no "is the context
split?" flag stays compiled in. Now the kernel has **4 compiled variants for any shapes**
instead of one per partition count (56 and growing). It's just as fast (0.93–1.01× GPU time),
and a test checks that new shapes compile nothing new.

**Proving it.** With a warm cache the old and new code measure the same, because the problem
is hidden. So the benchmark script got an option to start each server with an **empty** kernel
cache, like a fresh deployment. Light-load chat, 3 runs each:

| | before fix | after fix |
|---|---|---|
| first-token wait, median | 568 ms | **159 ms** |
| first-token wait, p99 | 1,435 ms | **775 ms** |

**Checking every kernel (E-17).** We then started a server with an empty cache, ran every
workload, and counted which kernels compiled *after* the server said it was ready. One still
did: the eager path stored block tables as int32 while the graphed path used int64, and Triton
compiles a separate copy for each pointer type. Using int64 everywhere left zero compiles
during serving. Data types are part of a kernel's "shape" too.

The lesson: a benchmark that only ever runs on a warm machine can hide a whole class of bugs
that your first real users would hit.

**Exactness.** All golden tests still pass with the same results: 50/50 exact in fp32, and the
same single fp16-KV tie on Qwen3 as before M4. New kernels change the *order* of additions,
which changes the last bits of fp32 results, but no greedy choice flipped on our 50 prompts.

## Prefill: measure before you write the kernel (E-19)

The plan said "next: a flash-style prefill attention kernel". Before writing it, we timed each
part of a prefill step. **Attention was only 3–6% of the time.** A perfect attention kernel
would have saved almost nothing. The time was in:

- **Matmuls, ~55%.** A quick roofline check: a 520-token prompt needs ~537 GFLOP of matmuls.
  At this GPU's ~2.6 TFLOPS fp32 peak that's at least ~207 ms, and they took ~285 ms. So
  they were already at ~73% of peak, and the only clear waste was converting every fp16 weight
  to fp32 on each call before handing it to cuBLAS. Our own Triton matmul (which converts
  inside the kernel, in registers) with larger tiles turned out faster at every prompt size.
  Switching to it made long-prompt first-token latency **~10% lower** and long-prompt
  throughput **~8% higher**, measured over 3 interleaved runs each.
- **The DeltaNet chunked update, ~25%.** Its real arithmetic is small (~10–15 ms at peak),
  but the PyTorch version runs ~133 tiny GPU operations per layer. So we wrote a fused Triton
  kernel. It was correct, and **4× slower**. The compiled kernel explained why: Triton's fp32
  matrix multiply on this GPU keeps whole tiles in registers, the tiles didn't fit, and the
  compiler "spilled" over a thousand registers to slow memory. We kept the code for a redesign
  and didn't ship it.

Two lessons: profile first (the obvious target was the wrong one), and when a kernel is slow,
look at what the compiler produced (registers, spills, shared memory) before guessing.

## The DeltaNet prefill kernel, second try (E-21)

The first kernel was slow because its pieces didn't fit in registers. Three things can shrink
a piece:

- **Smaller chunks.** The kernel cuts the prompt into chunks of C tokens and does C×C and C×128
  matrix work per chunk. Going from 64 to 16 tokens makes those tiles 4× (C×128) to 16× (C×C)
  smaller.
- **Narrower slices.** Each program only handles 32 of the 128 value columns, and walks the
  key dimension in 32-wide steps.
- **More warps.** A warp is 32 threads. With 8 warps instead of 4, the same tile is spread over
  twice as many threads, so each thread holds half as many numbers.

Instead of guessing, we tried every combination (chunk 16/32/64 × slice width × warps, 36
compiled kernels) and read the compiler's register and spill counts for each. The answer was
clear: **chunk 16 with 8 warps** had 0 spills in the prep kernel (was 1,730) and 50 in the scan
kernel (was 428). One layer at 520 tokens went from 17.2 ms (first design) to 1.7 ms. Chunk 64 spilled 400–4,500
registers in every setting.

Smaller chunks mean more sequential steps (a 520-token prompt is 33 chunks instead of 9), but
each step is now cheap, and the GPU is no longer waiting on slow memory.

**Result:** one DeltaNet layer is now **2.6–6.3× faster** than the PyTorch version (520 tokens:
4.9 → 1.7 ms), and the whole prefill forward pass **1.12–1.69× faster** (520 tokens: 366 → 320
ms; very short prompts gain most, because PyTorch's ~133 small launches per layer cost the
same whatever the length). In the server (3 interleaved runs against the previous version),
long-prompt time-to-first-token dropped **~12%** and long-prompt throughput rose **~10%**.

**Exactness, honestly stated.** The kernel adds numbers in a different order than the PyTorch
version (16-token chunks, a different way to invert the triangular matrix). In fp32 the final
logits now differ from Hugging Face by up to 0.00014 instead of exactly 0. No top-1 token
changed, and all 50 golden prompts still produce identical greedy output, alone and in the
serving engine (even with 23 preemptions). The golden test keeps checking the PyTorch path at
the old exact bound, and the kernel path gets its own, measured bound. Loosening the old bound
to make the test pass would have hidden the difference.

## What's left in M4
- **KV capacity**: the graph pool's memory could be won back. For example, capture fewer
  buckets, or share more buffers between them.

## Check yourself
1. Why did making a kernel faster (M3.5's W16A32) make decode steps *slower*, and why do CUDA
   graphs fix that?
2. Why couldn't the M3 attention code be captured in a CUDA graph?
3. What is online softmax, and why does it let attention read K and V only once?
4. With one request and 2 KV heads, why is the attention kernel slow without split context?
   Why must the number of partitions not depend on the actual context lengths?
5. Why was `tl.dot` slower than plain multiply-and-sum for 2–4 query heads on this GPU?
6. A step has 5 requests and replays the 8-bucket graph. What do the 3 padding rows write to,
   and why can't they use block 0 or slot 0?
7. Why does each step do exactly one host→device copy, and why is it safe to overwrite the
   pinned host buffer on the next step?
8. Why does storing weights transposed make the rank-1 kernel possible?
9. Split-K adds partial sums. Why add them in a fixed order instead of with atomic adds?
10. The fused DeltaNet kernel computes the same formula as PyTorch. Where does its speed come
    from?
11. M4 made long-prompt serving 1.5× faster, yet it preempts more. How can both be true?
12. The median time-to-first-token improved but p99 got worse. What would you measure next?
13. Why did a `tl.constexpr` partition count cause no trouble in graphed steps but ~1 s
    stalls in mixed steps? Why did the stalls mostly disappear on later runs?
14. Why did the before/after comparison need each server to start with an empty kernel cache?
15. Attention is the famous prefill kernel. Why was it the wrong one to write first here?
16. A kernel is correct but slower than PyTorch. What would you look at in the compiled kernel?
17. Why can smaller chunks make the DeltaNet kernel faster, even though they add sequential
    steps? Why did 8 warps help when 4 didn't?
18. The kernel changed fp32 logits by 1.4e-4. Why add a new test bound instead of raising the
    existing one?

## Where Ember stands after M4 (E-20)

We re-ran the exact M2 race (same prompts, same client, same llama.cpp build) with today's
Ember. In M2, llama.cpp was 2.5× faster on throughput. Now **Ember has 3.4× llama.cpp's
offline throughput** (chat 466 vs 135 tokens/s), generates each token about twice as fast at
light load, and keeps the latency target up to the highest load tested, where llama.cpp falls
behind. We also checked we weren't handicapping llama.cpp: giving it 16 parallel slots instead
of 8 made it slower, not faster.

llama.cpp still answers the *first* token 2–2.5× sooner at light load. That's prefill, which
for llama.cpp runs in fp16 and for Ember in fp32 (the trade-off from M0). Winning one metric
while losing another is normal; reporting both is the point.
