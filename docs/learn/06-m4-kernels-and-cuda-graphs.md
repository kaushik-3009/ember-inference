# 06 — M4: Custom kernels and CUDA graphs (decode)

M4 makes the decode step fast. Before M4, a Qwen3.5 decode step took 69–96 ms whether it served
1 request or 13, and the GPU sat idle for much of it. After M4 it takes 14 ms for one request
and 26 ms for 13 (EVIDENCE E-15).

| Stage | What | Commit |
|---|---|---|
| **a** | A Triton kernel for decode attention that reads the paged KV cache directly | `fa835b4` |
| **b** | CUDA graphs: record the whole decode step once, replay it with one launch | `a38e86b` |
| **c** | A faster fp16-weight matmul (K-major weights), and a fused DeltaNet update | `d538812` |
| later | Prefill kernels (flash-style attention prefill, chunked DeltaNet prefill) | planned |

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
  waiting 1.3–1.5 s, mostly in one run. We don't know why yet. Steps that mix a new prompt with
  decoding aren't graphed, which is a suspect, but nobody has measured it. It's listed as open
  in EVIDENCE.

A median can hide a tail. Always look at p99 and at individual requests before calling a
change a pure win.

**Exactness.** All golden tests still pass with the same results: 50/50 exact in fp32, and the
same single fp16-KV tie on Qwen3 as before M4. New kernels change the *order* of additions,
which changes the last bits of fp32 results, but no greedy choice flipped on our 50 prompts.

## What's left in M4
- **Prefill** is untouched: a 520-token prompt still takes ~410 ms on Qwen3.5. It's GPU-bound,
  so the next kernels are a flash-style prefill attention and a chunked DeltaNet prefill.
- **The light-load TTFT tail** (above) needs a profile of mixed prompt + decode steps.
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
