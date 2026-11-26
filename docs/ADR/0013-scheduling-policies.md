# ADR-0013: Admission policies (FCFS, shortest-prompt-first with aging, tenant fairness)

- Status: Accepted (2026-11-26), M5
- Evidence: E-25 (policy A/B on a two-tenant workload)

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

## Not decided here: swap vs recompute preemption
Preemption still frees the victim's KV and recomputes its prompt later (M3). Swapping KV and
DeltaNet state to host memory is the alternative; it is recorded as pending work with the
host-memory snapshot tier (E-24), since both need the same pinned host buffer and copy path.

## Consequences
- The scheduler's admission loop no longer pops the head of the queue; it asks the policy and
  removes that sequence (O(waiting) per admission, fine at our queue lengths).
- Simulation tests run every policy through random workloads and check the scheduler's
  invariants and exact tokens; separate tests pin the SPF order, the aging bound, the fairness
  order and the no-banked-credit rule (`tests/unit/test_policy.py`).
