# 07 — M5: Chunked prefill (and what's next: prefix caching, scheduling policies)

M5 is about *what runs in each step* rather than how fast one step runs. Its first stage is
chunked prefill (EVIDENCE E-22). Prefix caching and scheduling policies come next.

| Stage | What | Status |
|---|---|---|
| **a** | Chunked prefill: long prompts split across steps under a token budget | done (`6dfe9b1`, E-22) |
| b | Prefix caching (shared prompt beginnings computed once), with DeltaNet state snapshots | planned |
| c | Scheduling policies (shortest-prompt-first, tenant fairness), swap vs recompute preemption | planned |

---

## The problem: one long prompt freezes everyone

Since M3, every step runs one token for each request that is generating, plus the *whole*
prompt of each newly admitted request. That is great for throughput, but think about what a
user streaming a reply sees when someone else sends a 520-token prompt: that step does
520 tokens of prefill work, so it takes ~600 ms instead of ~20 ms. Every streaming request
stops for 0.6 s, then continues. Measured as the 99th percentile gap between two streamed
tokens ("ITL p99"), that stall was **604 ms** on the long-prompt workload.

## The idea: cut the prompt into pieces

Give each step a **token budget**, say 256. The scheduler fills it in this order:

1. one token for every request that is generating (these never wait),
2. the next piece of any prompt that is partway through,
3. new requests, in arrival order, with a first piece as big as the budget left over.

A 520-token prompt now takes three steps (for example 250 + 256 + 14 tokens), and each of those
steps is short, so the streaming requests keep moving.

Three details make it correct:

- **Only the last piece produces a token.** The earlier pieces just fill the KV cache (and, for
  Qwen3.5, the DeltaNet memory). Each piece is marked `need_logits=False` until the last one.
- **The next piece starts exactly where the cache ends**, at the right position (RoPE uses
  absolute positions, so a token's math doesn't depend on how the prompt was cut).
- **Memory is reserved up front.** The scheduler still reserves KV blocks for the whole prompt
  when it admits it, so a half-finished prompt never needs more memory later and chunking
  can never cause a preemption.

Most of the machinery already existed: since M3 a step could contain a sequence starting at any
position, and the M4 DeltaNet kernel can start from a saved state. The new code is mostly in the
scheduler (~60 lines), plus two guards: CUDA graphs must not replay a step that contains a
one-token *piece of a prompt* (it looks like a decode row but must not be sampled), and the
startup memory measurement must include the last piece of a long prompt (its queries attend to
everything before it, which is a bigger matrix than any whole short prompt).

## Is it still exact?

Yes. A random-workload simulation with budgets from 1 to 48 checks that every request ends with
exactly the right tokens and that no memory block is lost or shared. Tiny models with a budget
of 7 (so many prompts are cut into one-token pieces) produce the same tokens as running each
request alone. With the real Qwen3.5 weights and a budget of 37, all 50 golden prompts match
Hugging Face exactly.

## Results (E-22)

| Long prompts, offline | budget 1024 (no chunking) | 512 | 256 |
|---|---|---|---|
| Worst decode stall (ITL p99) | 604 ms | 320 ms | **180 ms** |
| First token, p99 | **9.9 s** | 10.5 s | 11.7 s |
| Throughput | 155 tok/s | 157 tok/s | 149 tok/s |

At light load (0.5 req/s) budget 256 cut the stall from 298 to 157 ms, and made the median
first token 18% slower (344 → 407 ms).

**Why the first token gets slower:** every step reads all the model's weights from memory once,
however many tokens it processes. Cutting a prompt into three pieces means three weight reads
instead of one. Chunked prefill trades a little first-token latency for much smoother streaming.

**Why budget 512 didn't help at light load:** a 520-token prompt became 512 + 8, and the 512-token
piece stalls just as long as the whole prompt did.

**Decision:** the default stays "no chunking" (budget = max model length), because the headline
comparisons measure throughput and first-token latency. Use `--max-num-batched-tokens 256` when
smooth streaming matters more.

**Two things we couldn't explain yet** are recorded in E-22 (budget 512 behaved oddly on the chat
workload; budget 256 had a higher stall on light chat traffic). The next measurement is a
per-step trace, not a guess.

## Check yourself
1. Why does one long prompt make *other* users' streams stutter?
2. Why must only the last piece of a prompt be sampled? What would go wrong if every piece were?
3. Why does the scheduler reserve memory for the whole prompt at admission, instead of piece by
   piece?
4. A one-token piece of a prompt looks exactly like a decode row. Where did that matter?
5. Chunking made the worst stall 3.4× shorter but first tokens slower. Explain both in terms of
   weight reads per step.
6. Why did a budget of 512 fix nothing for 520-token prompts at light load?
7. Why is the default still "no chunking"? When would you change it?
