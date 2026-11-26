# 07 — M5: Chunked prefill, prefix caching and scheduling policies

M5 is about *what runs in each step* rather than how fast one step runs. Its first stage is
chunked prefill (EVIDENCE E-22), its second prefix caching (E-23, ADR-0012), its third
admission policies (E-25, ADR-0013), its last swap preemption (E-26).

| Stage | What | Status |
|---|---|---|
| **a** | Chunked prefill: long prompts split across steps under a token budget | done (`6dfe9b1`, E-22) |
| **b** | Prefix caching (shared prompt beginnings computed once), with DeltaNet state snapshots | done (`3e525cd`, E-23) |
| **c** | Admission policies (shortest-prompt-first, tenant fairness) | done (E-25) |
| **d** | Swap vs recompute preemption | done (E-26) |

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

---

# Part b: prefix caching (E-23, ADR-0012)

## The problem: computing the same beginning again and again

A RAG service sends every request the same 400-word context with a different question at the
end. A chat service sends, on turn 5, the whole conversation of turns 1–4 again. Without a
cache, every request recomputes all of that. On our shared-context workload ~400 of ~450 prompt
tokens are the same in every request, and recomputing them is most of the work.

## The idea for attention layers: share KV blocks

The KV cache is already stored in 16-token blocks. Two requests whose first 400 tokens are
identical produce identical K/V for those positions, so they can point at the *same* blocks.

- **Naming a block.** A block is named by a hash of its 16 tokens *and the name of the block
  before it* (a "chain hash"). So two blocks with the same name hold the same tokens after the
  same whole prefix, which is what K/V depends on.
- **Publishing.** Once a full block has been computed, the scheduler puts it in a dictionary
  name → block.
- **Keeping.** When a request finishes, its named blocks are not freed. They become *cached*:
  free to be reused by a new allocation if memory runs short (least recently used first), but
  until then any new request starting with the same tokens can take them back.
- **Admission.** A new request looks up its blocks one by one from the start, takes the
  longest run that is cached, and starts computing after it. It always computes at least the
  last token, because that's where its first output comes from.
- **Never writing into a shared block.** Only full blocks are shared, and a request only writes
  at positions after everything it reused, so a shared block is never modified.

## The hard part: DeltaNet layers have no blocks

18 of Qwen3.5's 24 layers are DeltaNet layers. Instead of a growing list of K/V, each keeps one
matrix per request that sums up *everything read so far*. You can't rebuild "the state after
400 tokens" from blocks; you need a copy of the state taken right at token 400. That copy is
a **snapshot**, and it's big: 19.3 MB (vs 15 KB for one KV block).

- **When to take one.** Not at every block (a 4 GB GPU can hold only a few), but at two
  places per new prompt:
  - the **branch point**, where the prompt stops matching the cache: some earlier request
    had exactly these tokens, so the next one probably will too;
  - the **end of the prompt**, for the next turn of the same conversation.
- **How, for free.** The DeltaNet layers already process each prompt on its own. At a
  snapshot point the layer splits that pass in two and copies its state out in between. No
  extra step and no extra weight reads.
- **Using one.** On a hit the scheduler starts the request at the snapshot's position and the
  model copies the snapshot into the request's own state slot before the first layer.

## A bug the benchmark found (and a simulation explained)

The first benchmark run used 8 snapshot slots and won big on the shared workload. But the
unshared chat workload got 21% *slower*: 8 × 19 MB came out of the KV pool (1,157 → 335 blocks),
so long chat batches ran out of memory and preempted.

So, use 2 snapshots? The second run did that, and the shared workload stopped hitting. A
small script replayed the real prompts through the scheduler: one at a time they hit fine, but
when one step admitted several prompts, each one hit the shared snapshot *and* reserved an
end-of-prompt snapshot for itself, and with only 2 slots the second reservation evicted the
shared snapshot.

The fix is to rank snapshots. One at a branch point, or one that has been hit, is *proven*. One
at the end of a prompt is *speculative*: it pays off only if that conversation comes back. A
speculative reservation may evict only speculative snapshots, and nothing used in the current
step can be evicted. After that, 1, 2 and 8 slots hit equally often, and 2 is the default.

## Results (E-23, final run)

| Shared 450-token prompts | off | on |
|---|---|---|
| Throughput, offline | 182 tok/s | **506 tok/s** |
| First token p99, offline | 8.4 s | **1.1 s** |
| First token median, 0.5 req/s | 290 ms | **110 ms** |

The chat workload (nothing shared) is unchanged, so prefix caching is now **on by default**.

## Multi-turn chat (E-24): where it helps and where it can't yet

Each turn of a conversation resends the whole history, so it should mostly hit the cache.

- **At light load it does:** the follow-up turns' median first token went 254 → 95 ms.
- **The model's replies are never reused.** The chat template writes an empty
  `<think></think>` block before the model generates its reply, but drops it when that reply
  shows up in the history. So the next turn's tokens differ from the cached ones right
  where the reply begins. Only the history *before* the latest reply is reused (~50% here).
- **With 8 conversations at once there was almost no reuse.** Each live conversation needs its
  own 19 MB snapshot kept between turns. 2 slots can't hold 8. 8 slots can, but they shrink
  the KV pool so much that the cached histories get evicted instead. Either way the memory
  runs out somewhere. The fix is cheaper snapshots, e.g. kept in CPU memory and copied back
  on a hit.

8. Why can't a follow-up turn reuse the KV of the model's previous reply, even though those
   are exactly the same words?
9. With 8 live conversations, why didn't 8 snapshot slots fix the hit rate?

## Check yourself (part b)
1. Why does the block's name include the previous block's name? What would go wrong if it
   were only a hash of its own 16 tokens?
2. Why are only full blocks shared? What would a shared half-full block need?
3. Why must a request always compute at least its last prompt token, even on a 100% hit?
4. Why can't a DeltaNet layer reuse blocks the way attention does?
5. Why snapshot at the branch point rather than every N blocks?
6. Run 1 made the *unshared* workload slower. Explain the chain from "8 snapshots" to
   "preemptions".
7. With plain LRU and 2 slots, why did *batches* of prompts evict the useful snapshot when one
   prompt at a time didn't?

---

# Part c: who goes first (E-25, ADR-0013)

## The problem: the queue decides who waits

Until now the scheduler admitted waiting requests in arrival order (first come, first served,
"FCFS"). That only matters when the server is behind, but then it matters a lot. Picture two
clients sharing the server: a batch job that sends 39 long documents to summarize, and a chat
app whose 9 short questions arrive mixed in between them. Each step can prefill about two
documents, so getting through the backlog takes ~14 s. Under FCFS a short question that
arrived after 30 documents waits behind all 30, although answering it would cost the server
almost nothing. Measured: the chat app's 99th-percentile first token was **13.7 s**, exactly
as bad as the batch job's.

## The idea: a policy picks the next request

Only one decision changes: *which waiting request is admitted next*. Everything else stays:

- Running requests still get one token every step (reordering those would only cause stalls).
- A request that was preempted goes first: it was already running, and no policy may starve it.
- **No skipping.** If the chosen request doesn't fit in memory, admission stops for this step,
  instead of letting smaller requests slip past. Otherwise a big request could wait forever.

Three policies:

- **`fcfs`**: arrival order, as before.
- **`spf`, shortest prompt first.** Prompt length is known on arrival and predicts how
  expensive the prefill is. The catch is *starvation*: with a steady stream of short prompts, a
  long one would never be picked. So its score is `prompt tokens − 500 × seconds waited`: every
  second of waiting is worth 500 tokens, so a prompt 500 tokens longer than everyone else waits
  at most about one second extra. This is called **aging**.
- **`fair`, per tenant.** Each tenant (the `user` field of the request) has a counter of the
  tokens the server has processed for it. The next request comes from the tenant with the
  smallest counter; within a tenant, arrival order. One rule matters: a tenant that was idle is
  raised to the smallest active counter when it comes back. Otherwise a tenant idle for an
  hour would have a huge credit and take over the server.

With only one tenant, `fair` gives exactly the FCFS order (a property test checks this), so it
costs nothing when nobody sets `user`.

## Results (E-25)

| 48 requests at once | fcfs | spf | fair |
|---|---|---|---|
| Short questions, first token p99 | 13.7 s | **1.3 s** | **1.4 s** |
| Long documents, first token p99 | 14.1 s | 14.6 s | 14.2 s |
| Throughput | 174 tok/s | 171 tok/s | 174 tok/s |

- **Why fair gives ~1.35 s:** in the first step both counters are 0, so it goes by arrival.
  After that step the batch job's counter is ~1,000 tokens ahead, so all 9 questions are
  admitted in the second step. Two prefill steps ≈ 1.35 s.
- **Why the batch job barely notices:** the questions are 2% of the prompt tokens. Serving
  them first moves the batch job's finish by a fraction of a second.
- **At 1 request per second all three are the same.** Requests start when they arrive, so there
  is no queue to order. A policy only helps when requests are waiting.
- **Decision:** the server's default is now `fair`. `spf` helped just as much here but cost 2%
  throughput, and it can't help a tenant whose prompts happen to be long.


## Check yourself (part c)
1. Why does FCFS give a short request the same p99 first token as the long ones in a backlog?
2. Why must a policy never skip a request that doesn't fit, even though skipping would keep
   the GPU busier?
3. Without aging, construct a workload where SPF never serves some request.
4. Why is an idle tenant's counter raised when it returns, instead of left where it was?
5. Why did all three policies measure the same at 1 request per second?
6. Why can `fair` be the default without changing anything for a single client?

---

# Part d: swap instead of recompute (E-26, ADR-0013 §5)

## The problem: preemption throws work away

When the KV pool is full and a running request needs one more block, the scheduler preempts
the most recently admitted request (since M3). It frees that request's blocks and DeltaNet
state, puts it back at the front of the queue, and when there is room again it **recomputes**
everything: the prompt *and* every token it had generated so far. On our chat workload with a
small KV pool that meant prefilling 25% more tokens than the prompts contained.

Prefix caching doesn't save it on Qwen3.5: to resume at token 300 the DeltaNet layers need the
state after exactly 300 tokens, and a snapshot there almost never exists (part b).

## The idea: park it in CPU memory

Instead of throwing the request's data away, copy it to RAM ("swap out"), and copy it back into
fresh blocks when it's readmitted ("swap in"):

- **What moves:** the KV blocks it has computed (192 KB each) and its DeltaNet state slot
  (19.3 MB). Together 20–31 MB.
- **When:** at the very start of a step, before the forward pass. The previous step ended by
  reading its sampled tokens back, so the GPU is idle and a plain synchronous copy costs only
  the copy itself. The copy must come *before* the forward pass, because the freed blocks may be
  handed to another request in the same step.
- **Never both directions in one step:** the scheduler doesn't admit anything in a step that
  preempted, and swap-in only happens at admission.
- **If RAM runs out** (the host pool is 1 GiB by default), the victim is recomputed as before.

## How fast is a copy?

| Sequence | swap out + in | recompute |
|---|---|---|
| 128 tokens | 12 ms | 83 ms |
| 1,024 tokens | 17 ms | 590 ms |

About 3 GB/s each way. The state is the same 19.3 MB at any length, so the longer the
sequence, the bigger swap's advantage.

## Results (E-26)

With the KV pool cut to 400 blocks so that requests get preempted:

| | recompute | swap |
|---|---|---|
| Long prompts: throughput | 128 tok/s | **135 tok/s** |
| Long prompts: first token p99 | 22.7 s | **21.4 s** |
| Chat: throughput | 349 tok/s | **364 tok/s** |

At light load nothing is preempted and the two are identical. **Swap is now the default.**

Why only 4–6%: there were just 5–13 preemptions per 48 requests, and a recompute that shares a
step with other work costs less than recomputing alone (the weights are read once per step
either way).

## Is it still exact?

The scheduler simulation (fake KV that stores token ids) now swaps too, and checks that a
swapped-in request sees exactly its own tokens and state. Tiny dense and hybrid models give the
same output with swap as alone, also when the host pool is too small and some victims fall back
to recompute. On the real weights, 50/50 golden prompts match with 21–23 swap round trips.

## Check yourself (part d)
1. Why does recompute redo the *generated* tokens too, not just the prompt?
2. Why can't a recomputed Qwen3.5 request reuse its own cached KV blocks?
3. Why must the swap-out copy happen before this step's forward pass?
4. Why does the state's size make swap relatively better for long sequences?
5. A swap round trip is 35× cheaper than recompute at 1,024 tokens. Why was the end-to-end
   gain only 4–6%?

---

## Check yourself (part a)
1. Why does one long prompt make *other* users' streams stutter?
2. Why must only the last piece of a prompt be sampled? What would go wrong if every piece were?
3. Why does the scheduler reserve memory for the whole prompt at admission, instead of piece by
   piece?
4. A one-token piece of a prompt looks exactly like a decode row. Where did that matter?
5. Chunking made the worst stall 3.4× shorter but first tokens slower. Explain both in terms of
   weight reads per step.
6. Why did a budget of 512 fix nothing for 520-token prompts at light load?
7. Why is the default still "no chunking"? When would you change it?
