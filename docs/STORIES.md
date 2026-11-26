# Interview stories

Each story uses **STAR** (Situation, Task, Action, Result) and links to the evidence. Numbers
come only from [EVIDENCE.md](EVIDENCE.md). Each story ends with the follow-up questions an
interviewer is likely to ask, plus short answers.

---

## S1. "The spec sheet was wrong for my workload": fp16 was 6× slower than fp32

- **Situation.** The design said "compute in fp16" (ADR-0003), the standard choice for LLM
  inference, because fp16 halves memory traffic and is normally faster.
- **Task.** Before building the engine, establish the GPU's real peak numbers, to use as
  denominators for every later efficiency claim.
- **Action.**
  - Benchmarked cuBLAS GEMMs. fp16 ran at 0.42 TFLOPS against 2.72 for fp32 (E-2).
  - Checked the shapes decode really uses: at 8 tokens, fp16 moved data at 6.5 GB/s vs 163
    (E-3). A flag for fp16 accumulation didn't help.
  - Hypothesis: the GPU (TU117) has no tensor cores, and cuBLAS's fp16 paths are poor there.
  - Tested a fix instead of guessing: a Triton kernel that loads fp16 but computes in fp32,
    checked against an fp64 reference.
- **Result.**
  - 2.61 TFLOPS: 6.2× cuBLAS fp16, 96% of cuBLAS fp32, at half the bytes (E-4).
  - Changed the precision policy before writing the model (ADR-0007): compute in fp32, use
    fp16 as a storage format, and plan our own W16A32 GEMM.
  - The same finding later explained vLLM's slow per-token latency on this GPU (E-8).
- **Follow-ups.**
  - *Would this hold on an A100?* No. With tensor cores, fp16/bf16 math is the fast path. That's
    why dtype is a per-device config, not a constant.
  - *Why not bf16?* No native bf16 on this architecture. Emulated bf16 was faster than cuBLAS
    fp16 but still poor at small batch (E-3).

## S2. Proving a from-scratch model is correct: bit-exact, 50/50 greedy

- **Situation.** Every optimization must preserve correctness, so we need a test strong enough
  to catch subtle bugs (a wrong norm order, an off-by-one position).
- **Task.** Match Hugging Face transformers on fixed prompts: logits within tolerance, and
  identical greedy tokens on at least 50 prompts.
- **Action.**
  - Generated reference fixtures once, with HF in fp32.
  - Matched HF's operation order exactly (norm in fp32 then scale, QK-norm before RoPE, the
    same inverse-frequency computation on CPU).
  - Added CPU tests on a tiny random model, plus chunked-prefill tests in four chunkings.
- **Result.**
  - Max logit difference 0.0; 50/50 prompts identical.
  - That includes a prompt with a 0.0004 top-2 margin, which any real numerical bug would flip
    (E-5).
- **Follow-ups.**
  - *Is bit-exactness meaningful?* It proves the math and operation order match. It doesn't
    prove robustness to different kernels. That's why fp16 paths use a tolerance plus a counted
    tie rule (ADR-0003).
  - *What about batching?* Static batches of 8 and 25 reproduce all 50 sequences in fp32 (E-7).
    That's an observation on this GPU, not a guarantee.

## S3. The benchmark that found a crash the tests missed

- **Situation.** The first serving benchmark showed 3/8 requests "failing" with no error
  message.
- **Task.** Find out whether it was the client, the server, or the engine.
- **Action.**
  - The server log showed a shape mismatch, then a CUDA device-side assert.
  - Traced it: in static batching, finished rows were still fed through the batch and kept
    advancing their KV length. When the longest prompt had the smallest `max_tokens`, its
    length passed the reserved slab and the scatter write went out of bounds.
  - The device-side assert poisoned the CUDA context, so every later request failed too.
- **Result.**
  - Fix: finished rows append zero tokens.
  - Wrote a regression test first and confirmed it fails without the fix and passes with it.
  - Made the load generator report engine-side `error` finishes, so this can't hide again.
- **Follow-ups.**
  - *Why did unit tests miss it?* Every row in those tests had the same `max_tokens`, so lengths
    never exceeded the slab. Lesson: vary per-request parameters in tests.
  - *Why is a device-side assert so bad?* CUDA errors are sticky. The process must restart.
    `/health` correctly reported unhealthy.

## S4. Benchmark hygiene: throwing away results that looked fine

- **Situation.**
  - Decode speed varied from 13.6 to 21.6 tok/s for the same command (M1).
  - Later, a full serving benchmark had run while an install and a compile were using the CPU
    (M2).
- **Task.** Produce numbers that can be defended in front of a skeptic.
- **Action.**
  - Sampled GPU clocks during every measurement. The clock dropped as low as 945 MHz, with the
    throttle reason "GPU idle": the CPU couldn't feed the GPU.
  - Report median and min–max across repeats, never the best run.
  - Deleted the contaminated serving results and re-ran every engine on an idle machine.
  - Every result records commit SHA, dirty flag, versions and clocks.
- **Result.**
  - Every number in EVIDENCE.md has a command, a commit and limitations.
  - The clock data also turned into a finding: the decode step is host-bound (E-6), which
    motivates CUDA graphs.
- **Follow-ups.**
  - *Why not lock the clocks?* It needs admin rights and changes system settings. Recording
    clocks and reporting spread is the honest alternative.

## S5. Honest comparison: where we lose, and why

- **Situation.** The spec requires comparing against vLLM and llama.cpp on the same GPU.
- **Task.** Make the comparison fair, and explain the results.
- **Action.**
  - Built llama.cpp with CUDA for this GPU at a pinned commit. Got vLLM running on 4 GB
    (explicit KV memory, lower utilization), with both settings documented.
  - Sent identical prompts: the same chat-template flags on all engines, verified through each
    server's token counts. Used `ignore_eos` so output lengths match.
- **Result (E-8).**
  - llama.cpp wins clearly: 116 tok/s offline, 0.13 s TTFT.
  - Ember's static batching gives a 25 s p99 TTFT at 0.25 req/s.
  - vLLM's per-token latency (~200 ms) is consistent with the fp16 cuBLAS finding (S1).
  - Each loss has a named cause and a milestone that targets it.
- **Follow-ups.**
  - *Is it fair that Ember runs fp32 and the others fp16?* It's a system-level comparison on
    this GPU, labelled as such. A precision-matched vLLM run is listed as pending.

## S6. Debugging the test, not the server

- **Situation.** A test for "second request gets 429 while the first is in flight" kept getting
  200.
- **Action.**
  - Traced every `abort()` with timestamps: the first request was being cancelled by a client
    disconnect.
  - Root cause: `next(r.iter_lines())` creates a temporary generator. When Python
    garbage-collects it, httpx closes the response, so the client really did hang up.
- **Result.**
  - Kept a reference to the iterator, and the server behaved exactly as designed.
  - The lesson is worth saying: when a test fails, the bug can be in the test. Prove which side
    is wrong before changing production code.

## S7. The memory formula that didn't fit: measure the worst case instead

- **Situation.** M3 allocates the paged KV pool once at startup: free VRAM, minus headroom,
  minus the temporary memory of the worst possible step. On a 4 GB GPU with 2.4 GB of fp32
  weights, about 530 MiB is left.
- **Task.** Size the pool as large as possible without ever running out of memory mid-request.
- **Action.**
  - First version: an analytic worst-case formula (projections, MLP, a full-length prefill's
    attention scores, the K/V gather, sampling). It said ~620 MiB, more than the whole
    budget, so the server refused to start.
  - Replaced it with a **profiling run**, as vLLM does. At startup, run the two worst-case
    steps (the longest prefill, and a full decode batch at maximum context with non-greedy
    sampling) on a scratch pool, read `torch.cuda.max_memory_allocated`, and add 10%.
- **Result.**
  - Measured peak: 252 MiB. The pool got 143 blocks = 2,288 tokens of fp16 KV.
  - The server starts, and the reservation is *measured*, so it is both safer and smaller
    than the guess.
- **Follow-ups.**
  - *What if a real step exceeds the profile?* The profile runs the true worst cases that
    the limits allow: `max_num_batched_tokens` caps step size, and a row × context cap bounds
    decode groups. The 384 MiB headroom covers allocator fragmentation.
  - *Why not allocate KV per request?* Then a traffic spike could OOM halfway through a
    response. A fixed pool turns "out of memory" into "wait or preempt".

## S8. Proving a scheduler correct before it touches a GPU

- **Situation.** Continuous batching with preemption has many moving parts: block tables,
  slot indices, requests joining and leaving every step, sequences being evicted and recomputed.
  Bugs here usually show up as *slightly wrong text*, not crashes.
- **Task.** Make wrong indexing or wrong bookkeeping impossible to miss.
- **Action.**
  - **Scheduler with no model.** A pure-Python simulation drives random workloads (Hypothesis:
    arrival times, lengths, pool sizes, caps). After every step it checks that no block is
    owned twice or leaked, budgets hold, admission is FCFS, every chunk resumes exactly where
    the cache ends, and every request finishes with exactly the right tokens.
  - **Scrambled block tables.** The paged-forward test hands out blocks in shuffled order, so
    an off-by-one in `block * size + offset` changes the logits instead of hiding behind
    contiguous allocation.
  - **Forced preemption.** Engine and golden tests rerun with a pool too small for the load,
    and assert that preemption actually happened.
- **Result.**
  - On real weights, all 50 golden prompts at once: fp32 KV 50/50 exact, and still 50/50 with
    7 preemptions and recomputes. With fp16 KV storage, 49/50; the one divergence sits where
    the reference's top-2 logits differ by 0.0004, which is counted against a frozen budget.
- **Follow-ups.**
  - *Why can recompute change output at all?* A full prefill multiplies `[T, hidden]` matrices
    while step-by-step decode multiplies `[1, hidden]` ones. cuBLAS may choose different
    summation orders, and that can flip a near-tie. It didn't here, but the test reports the
    margin if it ever does.

## S9. Continuous batching: a big win, a non-win, and a regression, all reported

- **Situation.** M3 replaced static batching with paged KV and continuous batching, the
  vLLM-style design. The expectation was "everything gets faster".
- **Task.** Measure it against M2 on the exact E-8 workloads, and report what really changed.
- **Action.**
  - Re-ran all 20 workload × rate combinations, and sampled the server's own metrics every
    0.5 s (running sequences, KV usage, preemptions).
  - Ran a second pass with fp32 KV, to separate the effect of the scheduler from the effect of
    KV capacity.
  - Wrote a capacity calculator over the benchmark's real request lengths, for the "memory per
    request" claim.
  - Caught my own reporting bug before it reached the evidence: the server's preemption
    counter is cumulative, so the per-run numbers first printed were wrong. Fixed the script to
    report deltas.
- **Result (E-10).**
  - **Win:** chat p99 TTFT at 0.25 req/s went from 25.1 s to 0.52 s. Offline throughput rose
    1.9× (47 → 90 tok/s). Chat now meets the SLO at 0.5 req/s, like llama.cpp. Each request
    reserves 2.0× less KV.
  - **Non-win:** long prompts. Only ~4 fit in the 2,288-token pool, so the bottleneck is memory,
    not scheduling.
  - **Apparent regression:** TPOT rose (chat p50 51 → 68 ms). My first explanation was
    prefill-in-step stalls. Profiling later showed that's only part of it, and the long-prompt
    numbers were an outlier (S10).
  - **fp32 vs fp16 KV:** a microbenchmark showed equal step cost, so fp32 KV's poor serving
    numbers come purely from having half the capacity.
- **Follow-ups.**
  - *Why not tune until every number improves?* Each number tests a hypothesis. Hiding the
    regression would hide the reason chunked prefill exists.
  - *What would you profile first?* The decode step with prefill vs without, and the
    nvidia-smi idle-throttle samples. Both are listed as PENDING in EVIDENCE.md.

## S10. Profiling a "regression" until it mostly disappeared

- **Situation.** After M3, the benchmark showed time per output token up vs M2 (long prompts
  57 → 135 ms). I had a plausible story ready (prefills stall decodes) and was about to write
  it down as the cause.
- **Task.** Find out where a step's time really goes before claiming a cause.
- **Action.**
  - **A step profiler.** Times build/forward/sample, then measures GPU busy time from the
    profiler's raw per-kernel records (summing per-op totals double-counts nested ops, a bug
    that had already retired an earlier script). It runs M2's step at the same shapes for an
    apples-to-apples comparison.
  - **An in-server step trace** (`EMBER_STEP_TRACE`). Host timestamps only, so it doesn't
    change what it measures. It records per step: rows, prefill tokens, gap, launch, GPU wait
    and output handling. The first version lost its data when the benchmark killed the server
    (buffered writes), so it is now line-buffered.
  - Re-ran the suspicious workload three times, and once after a chat workload on the same
    server, to test the "server state degrades" hypothesis.
- **Result (E-11).**
  - The GPU wait per step is 0.1 ms: decode is **launch-bound**. About 1,900 kernel launches
    from Python set a ~60 ms floor regardless of batch size.
  - The paged step costs the same as M2's in isolation.
  - Prefill-in-step is real but only 17% of decode time on long prompts.
  - The 135 ms figure didn't reproduce (80–97 ms on reruns). I corrected E-10 in place with
    a dated note, rather than deleting it.
- **Follow-ups.**
  - *What's the fix?* CUDA graphs (record the launches once, replay with one call). They're
    M4, and now have a measured justification: GPU busy is only 34–77% of a decode step.
  - *What did you learn about benchmarking?* A host-bound engine's speed follows the CPU's
    moment-to-moment state, and near saturation queueing amplifies it. Single runs aren't
    evidence; claims now need ≥3 repeats.

## S11. A 1.9× faster kernel that made every step slower

- **Situation.** On a GPU without tensor cores, fp16 matmuls are 6× slower than fp32, so the
  engine computed in fp32. But fp32 weights filled half the 4 GB card and left room for only
  ~2,300 tokens of KV cache.
- **Task.** Halve the weight memory without losing fp32 math or accuracy.
- **Action.**
  - **Checked the precondition first.** Of 751 M bf16 weights, 0.016% change in fp16 (all
    below 7.6e-6) and none overflow. Made it a script so the number is reproducible.
  - **Wrote a Triton "W16A32" linear:** fp16 loads, fp32 FMA. Three modes picked by row count:
    a GEMV for decode, `tl.dot` tiles for small M, dequantize + cuBLAS for prefill.
  - **Caught a benchmarking artifact.** The first sweep was distorted by the GPU down-clocking
    between calls. Switched to CUDA-graph replay, and measured host launch cost separately.
  - **Gated it on the golden tests:** 0 top-1 changes, 50/50 greedy.
  - **Ran an interleaved A/B, 3 repeats**, rather than trusting one run (the lesson from S10).
- **Result (E-12).**
  - KV pool 2,288 → 13,376 tokens; serving throughput **1.6–1.9×**; tail TTFT **3–10×** lower.
  - **But** per-token latency at light load got **~22% worse**, even though the decode
    kernel alone is 1.9× faster. The step profiler showed why: decode is launch-bound, and
    Triton's Python launcher costs 58 µs per call vs 26 µs for cuBLAS. 197 calls ≈ +6 ms of
    host time per step, while the GPU's saving lands in time it was idle anyway.
  - Kept fp16 as the default (capacity wins under load) and documented the trade. The
    explicit fix is CUDA graphs in M4.
- **Follow-ups.**
  - *Why not just report the kernel speed-up?* Because the end-to-end number disagreed, and
    explaining the disagreement is the finding.
  - *What would you do with more time?* CUDA graphs first. Then fuse the dequant into the
    M ≥ 4 path, where our tiles are 0.6–1.0× of cuBLAS.

## S12. Porting a hybrid architecture bit-for-bit, and the test that lied

- **Situation.** Qwen3.5 replaces 3 of 4 attention layers with Gated DeltaNet (linear
  attention with a fixed-size recurrent state). None of our Qwen3 machinery covered it:
  - a chunked "UT-transform" prefill;
  - a causal conv with carried state;
  - gated attention with partial RoPE;
  - zero-centred norms;
  - a multimodal checkpoint layout.
- **Task.** Implement the text model from scratch and prove it correct before building
  serving on top of it.
- **Action.**
  - Read the reference implementation line by line. Two decisions came out of it:
    - Mirror its operation order *and* its phase split: chunked for prefill, recurrent for
      decode. Equivalent maths alone would not reproduce greedy output exactly.
    - Fold the norms' `+1` in at load time.
  - Tested in layers: DeltaNet ops vs an independent textbook recurrence, then a tiny random
    model vs HF, then real weights vs fixtures on the same GPU.
  - The tiny-model decode test failed by 0.025 on the very first token. Instead of loosening
    the tolerance, I bisected HF's own inputs. `generate` had silently masked one prompt
    token, because my random prompt contained the pad id.
- **Result (E-13).**
  - fp32 logits are **bit-identical** to HF at every position; greedy **50/50**.
  - With fp16-stored weights: max error 4e-5, still 50/50.
  - The same pad-mask trap would have corrupted the real fixtures: Qwen3.5's fallback pad is
    `<|im_end|>`, present in every chat prompt. Fixed in the fixture generator before it
    could bite.
- **Follow-ups.**
  - *Why insist on exact rather than "close"?* Exact equality makes any future regression
    visible at the first token. With a tolerance, a real bug in a rare path can hide.
  - *What's hard about serving it?* The state can't be rolled back or shared like KV blocks.
    That changes admission, preemption and prefix caching (ADR-0010, M3.5c).

## S13. Serving a hybrid model: a second memory resource, and a failure I couldn't explain

- **Situation.** Qwen3.5 needs two kinds of per-sequence memory: KV blocks for 6 attention
  layers, and a fixed 19.3 MiB DeltaNet state for 18 linear layers. The M3 engine knew only KV
  blocks.
- **Task.** Serve it through the same continuous-batching engine, prove it still produces
  exactly the reference tokens, and measure what the different memory shape buys.
- **Action.**
  - Added a state-slot pool next to the KV pool:
    - admission needs both a block budget and a free slot;
    - preemption and finish free both;
    - a new invariant (I4b) is checked after every step in tests.
  - Batched the DeltaNet decode rows with gather → one recurrent step → scatter. Prompts reuse
    the single-sequence chunked code, so serving and reference run the same operations.
  - Made the tests adversarial: scrambled block and slot assignment, pools pre-filled with
    garbage (catches a missing slot reset), and a pool tight enough to force 23 preemptions.
  - Benchmarked against Qwen3 with interleaved repeats, and added an arithmetic capacity tool
    using real request lengths.
- **Result (E-14).**
  - Engine output is **50/50 exact** vs HF, including under preemption.
  - At 1 GiB, Qwen3.5 fits **44 vs 29** chat sequences and **39 vs 15** long ones (break-even
    ≈ 200 tokens).
  - Long-prompt serving gets **+20% throughput** and 35% lower TTFT p99. Chat gets +9%.
  - One of six Qwen3.5 runs failed mid-way with what looks like a sticky CUDA error. I couldn't
    reproduce it in 6,000 stressed steps, and the server log had been lost to a WSL restart.
    I reported it as open, not as a fluke. I also fixed the harness so errors carry their
    exception text and failed runs keep the full server log.
- **Follow-ups.**
  - *Why not just rerun and report the clean numbers?* Because one of six runs failing is a
    property of the system until shown otherwise. Hiding it would make every other number in
    the log less trustworthy.
  - *Why does the hybrid lose on short requests?* Its fixed state costs as much as ~200 tokens
    of dense KV. Below that length, the dense model's per-token KV is cheaper.

## S14. Making decode 5× faster by launching less, then finding the GPU's real bottlenecks

- **Situation.** A Qwen3.5 decode step took 69–96 ms whether it served 1 request or 13. The
  GPU was idle for up to two-thirds of it. Each step was ~1,750 kernel launches at ~30–40 µs of
  CPU time each.
- **Task.** Make decode fast on a 4 GB GPU with no tensor cores, without losing a single
  golden-test token, and show the effect on real serving, good and bad.
- **Action.**
  - **Made the step graph-capturable first.** The old attention built padded tensors whose
    shape changed every step. I wrote a Triton paged decode-attention kernel that reads block
    tables directly, with online softmax and a split context so that 1–2 requests still fill
    the GPU. Measuring showed `tl.dot` padding 2–4 heads up to 16 rows was 1.5–15× *slower*
    than plain multiply-reduce on this GPU, so I dropped it.
  - **CUDA graphs per batch-size bucket.** Padding rows write to a reserved scratch KV block
    and state slot. All inputs go through one pinned host→device copy. The graph memory pool is
    measured at startup and taken out of the KV budget. One shared output buffer shrank the
    pool from 164 to 64 MiB.
  - **Profiled again.** Now the GPU was the bottleneck: the fp16-weight matmul was 35 of 55 ms
    at 8 rows. Tile tuning gave 1.1×, so I changed the structure instead. K-major weights give
    a rank-1 kernel for 1–4 rows, `tl.dot` on tiles for 5–32, and deterministic split-K for
    narrow layers.
  - **Fused the DeltaNet update** into one kernel that reads and writes each state once, in
    place.
  - Ran an interleaved A/B against the pre-M4 code from a git worktree, 3 repeats.
- **Result (E-15).**
  - Decode step: **14 ms at 1 request (from 69) and 26 ms at 13 (from 88–91)**. Golden tests
    stayed 50/50 exact.
  - Serving: **2.8× chat throughput, 1.5× long-prompt throughput, and 20 ms vs 112 ms per
    token at light load.**
  - Reported against it:
    - The graph pool and scratch reserve cost 33% of the KV pool, so long prompts now preempt.
    - Light-load chat TTFT p99 got worse (776–1,939 vs 668–726 ms) in bursts, cause still
      open.
- **Follow-ups.**
  - *Why not start by writing faster kernels?* The profile said the GPU was idle. A faster
    kernel in a launch-bound step changes nothing; M3.5 had already shown that (S11).
  - *Why is split-K summed in a fixed order?* Atomic adds make fp32 results depend on timing,
    which would make golden tests flaky.
  - *What would you do about the TTFT tail?* Profile mixed prompt + decode steps (they're not
    graphed and dequantize weights per step), then decide between graphing them and a prefill
    kernel.

## S15. A tail-latency regression that was the compiler, and a benchmark that hid it

- **Situation.** After M4, light-load chat had a better median time-to-first-token but a worse
  p99: 776–1,939 ms vs 668–726 ms before M4. It was bursty: four requests in one run waited
  1.3–1.5 s.
- **Task.** Find the cause instead of calling it noise, fix it, and prove the fix.
- **Action.**
  - Ran the server with the engine's per-step trace (host launch time vs GPU wait per step).
    Some non-graphed steps with 1–3 decode rows plus a small prompt took **0.9–1.3 s to
    launch** with ~0 GPU wait, while similar steps took 0.1–0.3 s. Host time with an idle GPU
    pointed at compilation.
  - Confirmed with a microbenchmark: the attention kernel took its partition count as a
    `tl.constexpr`. Each new value compiled a new variant: ~1 s cold, ~10 ms from Triton's disk
    cache. Graphed steps see few values, but eager steps see new ones as contexts grow.
  - Fixed it by making the count a runtime value (the grid's 3rd dimension). That gives 4
    variants for any shapes instead of 56 and growing, at the same speed. I added a test that
    fails on the old code.
  - My first A/B showed **no difference**: earlier runs had warmed the disk cache. So I added a
    harness option that starts each server with an empty kernel cache, and re-ran.
- **Result (E-16).** Cold-start light-load chat: TTFT p99 **1,435 → 775 ms** and median **568
  → 159 ms**. Long-prompt p99 1,737 → 1,346 ms. With a warm cache the two versions are
  identical, which is exactly why the bug was easy to miss.
- **Follow-ups.**
  - *Why not just use `torch.compile` / ignore first-run costs?* In a server, a "first run" is
    some user's request. A cold deployment, an autoscaled replica or a new context length all
    hit it.
  - *What's the general rule?* A compile-time constant must come from a small fixed set
    (head dim, tile size, bucket, bool), never from per-step shapes.
  - *What would you check next?* Count each Triton kernel's compiled variants after a long
    serving run, for every kernel, not just attention.

## S16. Profiling killed the planned kernel, and the kernel I did write lost to PyTorch

- **Situation.** The M4 plan said the next step was a flash-style prefill attention kernel. A
  520-token prompt took ~410 ms on Qwen3.5-0.8B.
- **Task.** Make prefill faster, and spend the effort where the time actually goes.
- **Action.**
  - Timed every component of a prefill step first. **Attention was 3–6%**, so I dropped the
    planned kernel. Matmuls were ~55% and the DeltaNet chunked update ~25%.
  - Matmuls: a roofline check showed them at ~73% of fp32 peak already. The one visible waste
    was converting fp16 weights to fp32 before every cuBLAS call. I swept 24 tile configs of
    our existing Triton matmul across prompt sizes, scored by the whole prefill step: 1.22–1.64×
    faster than dequant + cuBLAS. Then a 3-repeat interleaved serving A/B against main.
  - DeltaNet: wrote a fused two-kernel chunked version. It was exact against both reference
    forms (21 tests) and compiled nothing for new prompt lengths, but it was **4× slower**. The
    compiled kernels showed why: 400–1,730 register spills, because fp32 `tl.dot` on Turing
    keeps whole tiles in registers. A cleverer inverse made it slower still. I didn't ship it,
    recorded it as a negative result, and kept the code on a branch.
- **Result (E-19).** Long prompts: TTFT p50 −10% at both offline and 0.5 req/s, throughput +8%,
  ranges not overlapping. Chat improved less (short prompts), decode unchanged, still exact.
- **Follow-ups.**
  - *Why not just write the attention kernel anyway?* It would have been a great story and a
    3% gain. Measuring first redirected a day of work.
  - *Why report the slower kernel?* A negative result with a cause (spills) saves the next
    person the same day, and sets the ceiling: even a 2× kernel saves only ~10%.
  - *How would you fix it?* Keep the state in shared memory and multiply smaller slices, so the
    operands fit in registers; or wait for hardware with fp32-capable matrix units. (What
    actually fixed it is S17.)

## S17. Turning the 4×-slower kernel into a 2.6–6× faster one by reading the compiler's output

- **Situation.** My fused DeltaNet prefill kernel (S16) was exact but 4× slower than PyTorch,
  because fp32 matrix tiles didn't fit in registers on this GPU (400–1,730 spills).
- **Task.** Make it faster than PyTorch without giving up exactness, or prove it can't be.
- **Action.**
  - Instead of redesigning blind, I swept the three knobs that set per-thread register load:
    chunk size (16/32/64 tokens), value-slice width and warp count, 36 compiled kernels, and
    recorded registers, spills and GPU time for each from the compiled kernel.
  - The sweep found a configuration I wouldn't have guessed: 16-token chunks with 8 warps.
    Prep went from 1,730 spills to 0, scan from 428 to 50. More sequential chunks, but each is
    cheap.
  - Wired it into the model behind the existing kernel switch, then ran every golden test.
    The fp32 logits moved from exactly 0 to 1.4e-4 vs Hugging Face (different summation order).
    I kept the old exact bound on the PyTorch path and gave the kernel path its own measured
    bound, rather than loosening the old one.
- **Result (E-21).** One layer: 2.6–6.3× faster than PyTorch (520 tokens: 17.2 ms first design,
  4.9 ms PyTorch, 1.7 ms now). Whole prefill forward 1.12–1.69× faster. Serving A/B (3
  interleaved repeats vs main): long-prompt TTFT −12%, throughput +10%, ranges not overlapping.
  Greedy output still identical on all 50 golden prompts, including in the serving engine
  under preemption.
- **Follow-ups.**
  - *Why did more warps help?* The same tile spread over 2× the threads halves what each
    thread must hold; on this GPU that was the difference between spilling and not.
  - *Isn't non-bit-exact a regression?* It's a trade I made visible: the reference path is
    still tested bit-exact, the kernel path has a frozen, measured bound, and no greedy token
    changed. Serving uses the kernel.

## S18. Chunked prefill: shipping a trade-off instead of a win

- **Situation.** In the continuous-batching engine, a newly admitted prompt ran whole in one
  step. One 520-token prompt made a ~600 ms step, so every user streaming a reply froze for
  0.6 s (inter-token p99 604 ms).
- **Task.** Add chunked prefill (M5) without losing exactness, and decide whether to turn it on.
- **Action.**
  - Changed only the scheduler: decode rows first, then the next piece of in-progress prompts,
    then new requests; only the last piece is sampled; memory for the whole prompt is reserved
    at admission so chunking can never trigger a preemption.
  - Found two places where the old code assumed "one token = a decode row" (CUDA-graph
    eligibility) and "a whole prompt is the worst case" (startup memory profiling), and fixed
    both before they could bite.
  - Proved it with a property test (budgets 1–48), tiny models cut into one-token pieces, and
    the real-weight golden suite at an awkward budget of 37: 50/50 exact.
  - Benchmarked three budgets, three interleaved repeats each, measuring the stall (ITL p99)
    as well as TTFT and throughput.
- **Result (E-22).** Budget 256 cut the worst stall 3.4× (604 → 180 ms) but made light-load first
  tokens 18% slower and long-prompt throughput 4% lower. I kept the default unchanged, shipped the
  knob, and documented when to use it, plus two anomalies I couldn't explain yet.
- **Follow-ups.**
  - *Why not make 256 the default?* The headline numbers (E-20 vs llama.cpp) are throughput and
    TTFT; the right budget depends on whether users care more about first token or smooth
    streaming. That is a product decision, so it's a flag.
  - *Why is chunking slower for the first token?* Each piece is a full forward pass that rereads
    every weight. On a memory-bound GPU that's the dominant cost.

## S19. Prefix caching for a hybrid model: when the benchmark said "slower" and "no hits"

- **Situation.** Requests that share a long beginning (a RAG context, earlier chat turns) were
  recomputed from scratch every time. For the attention layers sharing paged KV blocks is a
  known technique, but 18 of Qwen3.5's 24 layers are DeltaNet layers, whose state can't be
  rebuilt from blocks: a hit needs a 19 MB copy of every such layer's state at that exact point.
- **Task.** Build prefix caching for both kinds of layers, keep generation exact, and decide
  whether it should be on by default.
- **Action.**
  - Chain-hashed full KV blocks with refcounts and an LRU of released-but-cached blocks; only
    full blocks are shared, so a shared block is never written (no copy-on-write needed).
  - For DeltaNet: snapshot slots at the end of the state pool, taken in the middle of a
    prefill (the layer splits its per-sequence pass at the snapshot point), at the branch point
    where a prompt stops matching the cache and at the end of the prompt. No extra step.
  - Proved it with a scheduler simulation whose fake "KV" stores token ids and fake "state" is
    the tuple of absorbed tokens, so any wrong reuse fails loudly; tiny dense and hybrid
    models; and a real-weights test where follow-up turns reuse cached blocks and restored
    snapshots and still match Hugging Face 50/50.
  - Benchmarked on/off with a new shared-context workload plus an unshared control.
- **Result (E-23).**
  - Run 1 (8 snapshots): big win on shared prompts, but the *unshared* chat workload lost 21%
    throughput. The snapshots had taken 71% of the KV pool, so long batches preempted.
  - Run 2 (2 snapshots): the shared workload stopped hitting. A 40-line script replaying the
    real prompts through the scheduler showed why: in a step admitting several prompts, each
    reserved its own end-of-prompt snapshot and the second one evicted the shared snapshot.
  - Fix: rank snapshots as proven (branch point or hit) or speculative (end of prompt); a
    speculative one can't evict a proven one, and nothing used this step can be evicted.
  - Run 3: shared-context throughput 2.8×, first-token p99 8.4 s → 1.1 s, light-load median
    first token 290 → 110 ms; chat unchanged. Shipped on by default with 2 snapshots.
- **Follow-ups.**
  - *Why not snapshot every few blocks?* At 19 MB each, a 4 GB GPU affords a handful; the
    branch point is the one place the cache itself proves is shared.
  - *What did you learn?* A cache policy that is fine one request at a time can thrash under
    batching. The cheapest way to find that was to replay the real inputs through the pure
    scheduler, not to stare at serving numbers.
  - *Why not a radix tree like SGLang?* It gives the same longest-prefix match; block hashing
    was less code for block-granular reuse. A tree makes branch points explicit, which is the
    reason to revisit it.
  - *Does it help multi-turn chat?* (E-24) At light load, follow-up first tokens got 63%
    faster. With 8 conversations live it barely hit: each needs its own 19 MB snapshot kept
    between turns, and 8 slots cost so much KV that the histories got evicted instead. Also,
    the chat template drops the empty think block from past replies, so a reply is never
    reused. The next step is a host-memory tier for snapshots.

## S20. Scheduling policies: who waits when the server is behind

- **Situation.** The scheduler admitted requests first come, first served. Under a backlog the
  queue order decides who waits, and a client sending short questions got stuck behind a
  client sending long documents.
- **Task.** Add shortest-prompt-first and tenant-fair admission without breaking the
  scheduler's guarantees (no starvation, exact output, preempted work resumes first), measure
  when each one helps, and pick a default.
- **Action.**
  - Made admission a one-method policy (`pick` the next waiting request) with two hooks
    (request arrived, tokens served). Shared rules stay in the scheduler: preempted requests
    first, no skipping a request that doesn't fit.
  - SPF with aging (500 tokens of priority per second waited), so a long prompt's extra wait is
    bounded; a test shows a stream of short prompts starving a long one without aging and not
    with it.
  - Tenant fairness with per-tenant token counters, after the virtual token counter from the
    OSDI'24 LLM fairness paper, simplified to admission. Idle tenants are raised to the active
    minimum so idleness isn't banked as credit.
  - The existing random-workload scheduler simulation runs under every policy; a property test
    proves `fair` with one tenant admits in exactly FCFS order.
  - A new two-tenant benchmark workload (the tenant is the OpenAI `user` field), per-tenant
    latency in the report.
- **Result (E-25).** With 48 requests queued, the short-question tenant's first-token p99 went
  13.7 s → 1.4 s under `fair` (1.3 s under SPF), the long-document tenant's moved by under 3%,
  and throughput didn't change with `fair` (−2% with SPF). At 1 req/s all policies were equal.
  `fair` became the server default.
- **Follow-ups.**
  - *Why not reorder running requests too?* Every running request already gets a token every
    step; the only lever is who starts.
  - *Why no skipping?* Letting small requests past a big one that doesn't fit keeps the GPU
    busier but can starve the big one forever. The price is a little idle capacity.
  - *Why count prompt and output tokens equally?* Simplest defensible cost; the paper weights
    them by their relative cost. On this GPU a prefill token is much cheaper per token than a
    decode token, so a weighted counter is the obvious next experiment.
  - *What did the 1 req/s result teach?* A policy can only reorder a queue; without one it
    can't help. The remaining light-load tail is a single long prefill, which chunked prefill
    (E-22) addresses.

## S21. Swap vs recompute preemption on a hybrid model

- **Situation.** When the KV pool filled up, Ember preempted a request by dropping its KV and
  DeltaNet state and recomputing everything later, prompt and generated tokens. vLLM's current
  engine does the same and relies on prefix caching to make recompute cheap.
- **Task.** Decide with data whether swapping to host memory is worth its complexity on a
  4 GB GPU with a hybrid model, and if so build it without losing exactness.
- **Action.**
  - Measured first why recompute is expensive here: a recomputed Qwen3.5 request can't reuse
    its own cached KV, because resuming at position p needs a DeltaNet snapshot at exactly p.
    In the benchmark, 0–2% of recomputed tokens hit.
  - Kept the scheduler pure: it decides and emits swap-out/swap-in ops in the step plan; a
    host pool does the copies at the start of the step, when the GPU is idle after the
    previous step's sync, so synchronous copies through pinned staging buffers cost no overlap.
    Falls back to recompute when the host pool is full.
  - Ordering argument: a step that preempts never admits, so swap-out and swap-in never meet
    in one step, and host blocks can be freed as soon as they're copied back.
  - Extended the fake-data-plane simulation (KV stores token ids, state is the tuple of
    absorbed tokens) with a fake host pool that erases blocks once read back; tiny dense and
    hybrid engines vs solo runs; 50 real-weight golden prompts with forced swapping.
- **Result (E-26).** One round trip is 12–17 ms vs 83–590 ms of recompute. With a KV pool small
  enough to preempt: +4–6% throughput and −5% first-token p99 on two workloads, 3 repeats each,
  identical at light load. Golden 50/50 exact with 21–23 swaps. Swap became the default.
- **Follow-ups.**
  - *Why not async copies on a side stream?* The GPU is idle at step start anyway; overlap would
    only matter if swaps were frequent enough to show up, and here they're ~10 per minute.
  - *Why was the gain so much smaller than 35×?* Preemptions were rare, and a recompute inside a
    batched step shares that step's weight reads. Swap's value grows with preemption pressure
    and sequence length.
  - *Why does vLLM drop swap and you add it?* For dense models with prefix caching, recompute
    mostly hits the cache. For a hybrid model it doesn't, and the fixed-size state makes the
    copy cheap relative to the sequence length.
