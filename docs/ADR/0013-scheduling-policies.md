# ADR-0013: Admission policies (FCFS, shortest-prompt-first with aging, tenant fairness) and swap preemption

- Status: Accepted (2026-11-26), M5
- Evidence: E-25 (policy A/B on a two-tenant workload), E-26 (swap vs recompute)

## Context
Since M3 the scheduler admits waiting requests in arrival order (FCFS). That is simple and
starvation-free, but when the server is behind, the order of the queue decides who waits:
- **Head-of-line blocking.** A short question queued behind long documents waits for all of
  their prefills, although it would cost the server almost nothing to serve it first.
- **One tenant can take the server.** A client that sends 50 requests at once puts all of them
  ahead of a client that sends one request a second later.

Only *admission* order is a policy here. A running sequence always gets its decode token in
every step (M5a), so reordering decodes would only add stalls.

## Decisions

### 1. A policy is one function: which waiting sequence to admit next
`ember/engine/policy.py`: `pick(waiting, now)`, plus two hooks, `on_add` (a request arrived)
and `on_served` (the engine processed n tokens for it). Rules shared by every policy:
- **Preempted sequences go first** (most recently preempted first, as since M3). They already
  hold progress and were admitted once; a policy must not be able to starve them.
- **No skipping.** If the picked sequence doesn't fit (KV blocks, state slots, running cap),
  admission stops for this step. Letting smaller requests slip past would starve a big one;
  the cost is some idle capacity while it waits for memory.

### 2. `spf`: shortest prompt first, with aging
score = prompt tokens - 500 x seconds waited; lowest score first, ties by arrival.
- Prompt length is known on arrival and predicts prefill cost; output length isn't known.
- **Aging bounds starvation (F12):** a prompt that is d tokens longer than the newcomers is
  admitted after at most d / 500 seconds of waiting (a 500-token gap: ~1 s, about one long
  prefill on this GPU). Without aging, a steady stream of short prompts starves a long one
  forever; the unit test shows both.

### 3. `fair`: per-tenant virtual token counters
In the spirit of the virtual token counter of Sheng et al., "Fairness in Serving Large
Language Models" (OSDI'24), simplified to admission:
- Each tenant (the OpenAI `user` field, else "default") has a counter that grows by every
  token the engine processes for it, prompt and generated alike (weight 1 each).
- Admission picks the waiting request whose tenant has the smallest counter; FCFS within a
  tenant.
- **No banked credit.** A tenant that becomes active after being idle is lifted to the smallest
  counter among active tenants. Otherwise a tenant idle for an hour would then own the server
  for as long as it took everyone else to catch up.

### 4. The server default is `fair`
Selected with `--scheduling-policy {fair,fcfs,spf}`; the engine's own default stays `fcfs`.
- With one tenant (no `user` field) `fair` admits in exactly FCFS order (property test), so it
  changes nothing for single-client use.
- With two tenants and a backlog (E-25), the light tenant's first-token p99 went 13.7 s → 1.4 s
  and throughput didn't move (174.5 vs 174.2 tok/s).
- `spf` helped the short requests just as much but cost 2% throughput and 3% on the long
  requests' p99, and it doesn't protect a tenant that sends long prompts. Opt-in.
- With no backlog (1 req/s) all three policies measured the same: a policy only matters when
  requests wait.

### 5. Preemption swaps to host memory by default (M5d, E-26)
Until M5d a preempted sequence lost its KV and DeltaNet state and was recomputed (prompt and
generated tokens) when readmitted. Now, when the KV pool is full:
- **Swap out.** The victim's computed KV blocks and its DeltaNet state slot are copied to a
  host pool (`ember/kv/swap.py`; `--swap-space`, default 1 GiB, allocated lazily), and its GPU
  blocks and slot are freed. It waits at the front of the queue as before, keeping
  `num_computed`.
- **Swap in.** On readmission it gets fresh blocks and a slot, the copies come back, and it
  continues where it stopped. Nothing is recomputed and it skips the prefix-cache lookup.
- **When copies run.** At the start of the step, before the forward pass that may write into
  the freed blocks. The GPU is idle then (the previous step ended in a sync), so synchronous
  copies through a pinned staging buffer cost only their own time. A step never has both
  directions: admission (swap-in) is skipped in a step that preempted (swap-out).
- **Fallback.** If the host pool can't take the victim, it is recomputed as before.

Why swap, here more than in vLLM (whose V1 engine recomputes only):
- **A hybrid model's recompute can't use the prefix cache.** A recomputed sequence needs a
  DeltaNet snapshot at its exact position to reuse its own cached KV, and there almost never
  is one (E-26: 0–2% of recomputed tokens hit). So recompute redoes the whole sequence.
- **The state is big but the copy is cheap.** One round trip of a Qwen3.5-0.8B sequence (19.3
  MiB state + 192 KiB per KV block) takes 12–17 ms vs 83–590 ms to prefill 128–1,024 tokens
  alone (E-26).
- Measured: +4–6% throughput and −5% TTFT p99 on workloads that preempt; identical when nothing
  is preempted.
- Cost: host RAM while sequences are swapped (WSL2 caps it at 7 GiB here), and more code paths
  to keep exact (simulation, tiny-model and real-weights tests).

## Consequences
- The scheduler's admission loop no longer pops the head of the queue; it asks the policy and
  removes that sequence (O(waiting) per admission, fine at our queue lengths).
- Simulation tests run every policy through random workloads and check the scheduler's
  invariants and exact tokens; separate tests pin the SPF order, the aging bound, the fairness
  order and the no-banked-credit rule (`tests/unit/test_policy.py`).
- Swap adds a third place a sequence's data can live. The scheduler's `check()` now also
  verifies the host pool (every used host block and slot owned by exactly one swapped-out
  waiting sequence, whose computed tokens they cover). The fake-data-plane simulation, the tiny
  dense and hybrid engines, and the 50 real-weight golden prompts all run with swap.
