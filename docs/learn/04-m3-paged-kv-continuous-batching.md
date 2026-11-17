# 04 — M3: Paged KV cache and continuous batching

**Goal:** fix the two big weaknesses that chapter 03 measured in M2:

1. **Wasted memory.** M2 reserved KV-cache space for the *longest possible* answer of every
   request in the batch, up front, as one solid slab.
2. **Head-of-line blocking.** A new request waited until *every* request in the running batch
   had finished, so p99 time-to-first-token reached 25 seconds at a quarter of a request per
   second.

These are the two ideas that made vLLM famous (the "PagedAttention" paper). Here we build them
ourselves.

## What we built

| Piece | File | Plain-language summary |
|---|---|---|
| Block allocator | `ember/kv/allocator.py` | Hands out fixed-size "pages" of KV memory from a free list; counts references |
| Paged KV storage | `ember/kv/paged.py` (`PagedKVCache`) | One big pool of pages allocated once at startup |
| Step inputs | `ember/kv/paged.py` (`build_step_inputs`) | Turns "which tokens run this step" into index tensors the model uses |
| Paged forward | `ember/model/qwen3.py` (`forward_paged`) | Runs a mixed batch of prompts and single decode tokens with no padding in the big matrix multiplies |
| GQA attention | `ember/model/layers.py` (`gqa_attention`) | Attention that reads each shared K/V head once instead of copying it per query head |
| Scheduler | `ember/engine/scheduler.py` | Decides, every step, who runs, who joins and who gets kicked out |
| Engine | `ember/engine/continuous.py` | The loop: schedule → build inputs → forward → sample → repeat |
| Shared engine code | `ember/engine/base.py` | Output streaming, stop handling and cancellation, shared with the old M2 engine |
| Old engine | `ember/engine/static.py` | M2's static batching, kept for comparison (`--engine static`) |

The decisions and the options we rejected are in
[ADR-0009](../ADR/0009-paged-kv-and-continuous-batching.md).

## The concepts

### 1. Paging the KV cache

Recall from chapter 00: every token a sequence has seen leaves a key and a value vector in
every layer (its **KV cache**). For Qwen3-0.6B that is 112 KiB per token in fp16.

**M2 (a slab):** for each request, reserve `prompt + max_tokens` slots in one contiguous
block, before generating anything. If the user asks for 256 tokens but the answer stops after
20, the other 236 slots were reserved for nothing. And because a batch is a padded rectangle,
every row actually got the *longest* row's size.

**M3 (pages):** cut the pool into **blocks** of 16 token slots. A sequence owns a list of block
numbers, its **block table**, and gets one more block only when its last block is full.

```
pool:   [blk 0][blk 1][blk 2][blk 3][blk 4][blk 5][blk 6] ...
seq A:  table = [5, 0, 3]   → tokens 0-15 in block 5, 16-31 in block 0, 32-40 in block 3
seq B:  table = [2]         → tokens 0-9 in block 2
free list: [1, 4, 6, ...]
```

A token's physical location (its **slot**) is `block_id * 16 + offset`. The blocks of one
sequence don't need to be next to each other; that is the whole trick, borrowed from how an
operating system pages virtual memory.

The waste is now at most 15 slots per sequence (the unused end of the last block). That's
**internal fragmentation**. There is no external fragmentation, because every block is the same
size and any free block fits any request.

### 2. Reference counts

Each block has a count of how many sequences use it. M3 always has counts of 0 or 1. The count
exists because M5's **prefix caching** will let two requests with the same system prompt
*share* blocks. A block returns to the free list only when its count drops to 0.

The allocator has a property test: Hypothesis generates thousands of random
allocate/free/share sequences and checks after every operation that no block is lost or handed
out twice (invariant I1, "conservation").

### 3. Continuous (iteration-level) batching

Instead of "form a batch, run it to completion", the engine re-decides **every step** (each
step produces one token per running sequence):

1. Every running sequence gets one decode token.
2. Waiting requests join if there's room. They join **in arrival order (FCFS)**, and the
   scheduler never lets a later request jump ahead of the head of the queue.
3. Their whole prompts (the **prefill**) run *in the same step* as the decode tokens.

A request that finishes leaves immediately and frees its blocks; a new one can start the very
next step. Nobody waits for the slowest member of a batch.

### 4. One ragged batch: prefill and decode together

A step might contain a 500-token prompt and 20 single decode tokens. The big matrix multiplies
(Q/K/V projections, MLP, output projection) don't care which sequence a token belongs to, so we
**flatten** all 520 tokens into one `[520, hidden]` matrix with **no padding**.

Only attention needs to know the sequences apart. For attention we form **groups**:

- all decode rows together, sorted by context length so padding is small, and split so that
  `rows × context` stays under a cap that bounds memory;
- each prefill on its own, so a long prompt never pads twenty short decode rows to 500.

Each group gathers its rows' keys and values from the pool through the block tables. This
gather is the "PyTorch reference" paged attention; in M4 a Triton kernel will read the blocks
directly, without copying them out.

### 5. Preemption by recompute

What if the pool fills up while sequences are still growing? The scheduler **preempts** the
most recently admitted sequence (last in, first out, so the oldest requests keep their
progress):

- its blocks are freed;
- it goes back to the **front** of the waiting queue, keeping the tokens it already generated;
- when there's room again, it is re-admitted and its prompt *plus everything it generated* are
  prefilled again (**recompute**).

The client never notices, apart from a delay. Recomputing costs compute, which is why vLLM also
offers *swapping* blocks to CPU memory instead. Swap comes in M5/M6; ADR-0009 says why recompute
comes first.

### 6. Sizing the pool: measure, don't guess

The pool is allocated **once** at startup. Nothing on the GPU is allocated per request, so a
traffic spike can't cause an out-of-memory crash halfway through a response. How big can it be?

`free VRAM − safety headroom − activations`, where "activations" means the temporary tensors
of the worst possible step.

Our first version estimated the activations with a formula, and the formula said ~620 MiB.
That was *more than the whole budget* (~530 MiB left after 2.4 GB of fp32 weights on a 4 GB
GPU), so the server refused to start. The fix is what vLLM does: a **profiling run**. At
startup, run the worst-case steps once on a scratch pool and measure the real peak with
`torch.cuda.max_memory_allocated`: one longest prefill, plus a full batch of decode rows at
maximum context with non-greedy sampling. It measured **252 MiB**, which left room for
**143 blocks = 2,288 tokens** of fp16 KV.

### 7. fp16 KV storage

The weights and all the math stay fp32 (ADR-0007), but K and V are *stored* in fp16 and
converted back when read. That halves the KV memory per token, so the pool holds twice as many
tokens. It is not free: the stored values are rounded, so the output can change slightly.

How we judge "slightly" is the fp16 gate from ADR-0003. Greedy output must match the reference
exactly, except where the reference itself was nearly a coin flip (the top-2 logits within
0.05). Every such exemption is counted. The count is frozen in `tests/golden/tolerances.toml`
and can't creep up silently.

## How we know it's correct

| Test | What it proves |
|---|---|
| `tests/unit/test_allocator.py` | No block lost or double-allocated under random operations (I1) |
| `tests/unit/test_paged_forward.py` | The paged forward equals the plain single-sequence forward to 1e-5, with block tables deliberately **scrambled** so any indexing mistake shows up, including mixed prefill + decode steps |
| `tests/unit/test_scheduler.py` | A model-free simulation of random workloads (Hypothesis): every request finishes with exactly the right tokens, FCFS holds, budgets and caps are respected, preemption is LIFO, and no blocks leak |
| `tests/unit/test_continuous_engine.py` | Engine output equals running each request alone, with staggered arrivals, and again with a pool small enough to **force preemption** |
| `tests/integration/test_server.py` | The whole HTTP suite now runs against **both** engines |
| `tests/golden/test_paged_engine.py` | Real Qwen3 weights on the GPU, all 50 golden prompts at once: fp32 KV **50/50 exact** (also with 7 preemptions); fp16 KV 49/50 with 1 counted tie exemption |

## What went wrong (and what we learned)

1. **The activation estimate that didn't fit.** See concept 6. A formula has to be
   pessimistic to be safe, and on a 4 GB card that pessimism alone used up the budget. Measuring
   the real peak once is both safer and less wasteful.
2. **Padding can cost more than the work.** The first paged forward put *all* rows into one
   padded grid. One 1,000-token prompt plus 31 decode rows would have padded every decode row
   to 1,000 queries: 32× the attention memory for nothing. Splitting attention into groups
   fixed it, and so did not copying K/V once per query head (the GQA change).
3. **Preemption didn't break exactness.** We expected recompute might flip a near-tie token
   (a full prefill sums in a different order than step-by-step decode). On the 50 golden
   prompts with 7 preemptions it didn't: 50/50 exact. That's a measurement, not a guarantee.

## The numbers

All from [EVIDENCE](../EVIDENCE.md) E-9 and E-10. M2 is the static-batching engine from chapter
03; "rate" is how many requests per second arrive.

**Where M3 wins: the chat workload (short and medium prompts).**

| | M2 | M3 |
|---|---|---|
| Offline throughput (all 32 requests at once) | 47.0 tok/s | **89.8 tok/s** (1.9×) |
| p99 time-to-first-token @ 0.25 req/s | 25.1 s | **0.52 s** (48× lower) |
| p99 time-to-first-token @ 0.5 req/s | 62.1 s | **0.52 s** |
| Highest rate meeting the SLO (p99 TTFT ≤ 2 s, p99 TPOT ≤ 100 ms) | none | **0.5 req/s**, the same as llama.cpp |
| KV slots reserved per request (capacity accounting) | 477 | **242** on average (2.0× less), 2.7% fragmentation |
| Most sequences running at once | 8 (fixed cap) | **13** |

The headline is head-of-line blocking: at 0.25 req/s, a new chat request now starts within about
half a second instead of waiting up to 25 s for a whole batch to finish.

**Where M3 doesn't win: the long workload (~520-token prompts).**

A long request needs ~37 blocks, and the pool has 143, so only about **4 fit at once**. The
traces show exactly 4 running in every long run. When *memory* is the limit, smarter scheduling
can't create room: long TTFT and throughput are about the same as M2.

**What looked worse, and the profiling that corrected it.** The first benchmark (E-10) showed
higher time-per-token than M2 (chat 51 → 68 ms; long 57 → 135 ms). I guessed two causes:
more rows per step, and prompts prefilled in the same step as everyone's decode token.
Profiling (E-11) tested both guesses:

- **The GPU is mostly waiting.** Each decode step launches ~1,800–1,950 small GPU operations
  from Python. The GPU finishes each one faster than Python can launch the next: inside the
  server, the wait for the GPU at the end of a step is ~0.1 ms. So a decode step costs ~60 ms
  whether 1 or 7 sequences run. This is **host-bound** (or launch-bound) execution.
- **The paged step is not slower than M2's.** Measured in isolation they cost about the same,
  and paged is faster at 8 rows × 400 context.
- **Prefill-in-step is real but modest.** Steps that carry a long prompt take ~378 ms, and
  they're 17% of decoding time on the long workload (3% on chat).
- **The big E-10 long-prompt slowdown didn't reproduce.** Three reruns gave 80–97 ms per token,
  not 138. Because the engine is host-bound, its speed follows whatever the CPU is doing, and
  near full load, queueing magnifies small slowdowns into large waiting times. Lesson: one run
  is not a measurement. Future serving claims get ≥3 repeats.

The fix for a launch-bound loop is **CUDA graphs** (M4): record the ~1,900 launches once, then
replay them with a single call.

**fp32 vs fp16 KV.** With fp32 KV the pool holds half as many tokens (1,136), and everything got
worse (offline chat 29.9 tok/s, more preemptions). A microbenchmark showed one step costs the
same either way, so the difference is entirely *capacity*. That's why fp16 KV is the default.

**Still behind llama.cpp.** llama.cpp does 116 tok/s offline and ~0.1 s TTFT on long prompts
(E-8). It runs fp16 weights with hand-written CUDA kernels; we run fp32 weights through PyTorch
ops with Python in the loop. M3.5 (fp16-stored weights) and M4 (kernels, graphs) go after that
gap.

## Check yourself

1. Why does a slab-per-request KV cache waste memory even when every request finishes
   normally? What exactly is wasted?
2. What is internal fragmentation in a paged KV cache, and what is its upper bound per sequence
   with 16-token blocks?
3. Why do the projections and the MLP not need padding, while attention does?
4. A long prompt arrives while 30 sequences are decoding. Walk through one step of the
   scheduler. What runs, and in which attention groups?
5. Why preempt the *most recently admitted* sequence rather than the longest one?
6. Recompute vs swap: what does each cost, and when would you choose swap?
7. Why is the KV pool allocated once at startup instead of per request?
8. Why do fp32 KV results need to be *exact*, while fp16 KV results get a tie exemption?
9. The GPU waits ~0.1 ms per decode step, yet a step takes ~60 ms. Where does the time go, and
   why would making the GPU kernels faster barely help?
10. Why can one benchmark run be misleading near full load, even if the code didn't change?
