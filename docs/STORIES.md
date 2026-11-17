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
