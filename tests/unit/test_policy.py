"""Admission policies (M5c, ADR-0013) without a model: every policy keeps the scheduler's
invariants and generates the right tokens; SPF orders by prompt length and its aging bounds a
long prompt's wait (F12); tenant-fair admits by least service and does not bank idle credit;
preempted sequences always resume first."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ember.engine.policy import POLICIES, ShortestPromptFirst, TenantFair, make_policy
from ember.engine.scheduler import SchedSeq, Scheduler, blocks_for
from ember.kv.allocator import BlockAllocator

BS = 4
MAX_LEN = 48
DT = 0.01  # fake seconds per step


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _sched(policy: str, num_blocks: int = 200, max_num_seqs: int = 4, budget: int = 64):
    clock = _Clock()
    sch = Scheduler(
        BlockAllocator(num_blocks), BS, max_num_seqs, budget, MAX_LEN, policy=policy, clock=clock
    )
    return sch, clock


def _run(
    sch: Scheduler,
    clock: _Clock,
    reqs: list[tuple[int, str, int, int]],  # (arrival step, tenant, prompt len, max new tokens)
) -> tuple[dict[str, list[int]], list[str], dict[str, int]]:
    """Drive to completion. Returns tokens per request, first-admission order, and the step at
    which each request was first admitted."""
    seqs: dict[str, SchedSeq] = {}
    target: dict[str, int] = {}
    admitted: list[str] = []
    admit_step: dict[str, int] = {}
    pending = sorted(enumerate(reqs), key=lambda x: x[1][0])
    step = 0
    while pending or sch.has_work:
        while pending and pending[0][1][0] <= step:
            i, (_, tenant, plen, mx) = pending.pop(0)
            sid = f"r{i}"
            seqs[sid] = SchedSeq(sid, [1000 * i + j for j in range(plen)], tenant=tenant)
            target[sid] = min(plen + mx, MAX_LEN)
            sch.add(seqs[sid])
        plan = sch.schedule()
        sch.check()
        for ss, ch in zip(plan.seqs, plan.chunks, strict=True):
            if ch.start == 0 and ss.seq_id not in admit_step:
                admit_step[ss.seq_id] = step
                admitted.append(ss.seq_id)
        sch.on_step_done(plan)
        for ss, ch in zip(plan.seqs, plan.chunks, strict=True):
            if ch.need_logits:
                ss.tokens.append(len(ss.tokens))
                if len(ss.tokens) >= target[ss.seq_id]:
                    sch.finish(ss)
        sch.check()
        step += 1
        clock.t += DT
        assert step < 5_000, "no progress (livelock)"
    assert sch.alloc.num_free == sch.alloc.num_blocks
    return {k: v.tokens for k, v in seqs.items()}, admitted, admit_step


@settings(max_examples=100, deadline=None)
@given(
    reqs=st.lists(
        st.tuples(
            st.integers(0, 30), st.sampled_from(["a", "b", "c"]), st.integers(1, 40),
            st.integers(1, 30),
        ),
        min_size=1,
        max_size=12,
    ),
    policy=st.sampled_from(POLICIES),
    num_blocks=st.integers(blocks_for(MAX_LEN, BS) + 1, 40),
    max_num_seqs=st.integers(1, 6),
    budget=st.one_of(st.just(64), st.integers(1, 48)),
)  # fmt: skip
def test_every_policy_finishes_with_correct_tokens(
    reqs: list[tuple[int, str, int, int]],
    policy: str,
    num_blocks: int,
    max_num_seqs: int,
    budget: int,
) -> None:
    sch, clock = _sched(policy, num_blocks, max_num_seqs, budget)
    out, admitted, _ = _run(sch, clock, reqs)
    assert sorted(admitted) == sorted(f"r{i}" for i in range(len(reqs)))
    for i, (_, _, plen, mx) in enumerate(reqs):
        want = [1000 * i + j for j in range(plen)]
        while len(want) < min(plen + mx, MAX_LEN):
            want.append(len(want))
        assert out[f"r{i}"] == want


def test_spf_admits_shortest_first() -> None:
    sch, clock = _sched("spf", max_num_seqs=1)
    reqs = [(0, "x", 30, 2), (0, "x", 3, 2), (0, "x", 12, 2)]
    _, admitted, _ = _run(sch, clock, reqs)
    assert admitted == ["r1", "r2", "r0"]


def test_fcfs_admits_in_arrival_order() -> None:
    sch, clock = _sched("fcfs", max_num_seqs=1)
    _, admitted, _ = _run(sch, clock, [(0, "x", 30, 2), (0, "x", 3, 2), (0, "x", 12, 2)])
    assert admitted == ["r0", "r1", "r2"]


def test_spf_aging_bounds_the_wait_of_a_long_prompt() -> None:
    # A 40-token prompt arrives with a never-ending stream of 4-token prompts (one per step,
    # running cap 1). Without aging it would wait for the whole stream.
    reqs = [(0, "x", 40, 1)] + [(s, "x", 4, 1) for s in range(0, 60)]
    sch, clock = _sched("spf", max_num_seqs=1)
    _, admitted, at = _run(sch, clock, reqs)
    # priority gap 36 tokens at 500 tokens/s = 0.072 s = ~8 steps of waiting
    assert at["r0"] <= 20, at["r0"]
    assert admitted.index("r0") < 20

    sch, clock = _sched("spf", max_num_seqs=1)
    sch.policy = ShortestPromptFirst(aging_tokens_per_s=0.0)
    _, admitted, _ = _run(sch, clock, reqs)
    assert admitted.index("r0") > 50  # no aging: starved behind the stream


def test_fair_admits_the_least_served_tenant() -> None:
    # Tenant a floods 8 requests at step 0; tenant b sends 2 at step 3. Cap 1, so each request
    # runs alone. Under FCFS b waits for all of a; under fair b goes next.
    reqs = [(0, "a", 8, 4)] * 8 + [(3, "b", 8, 4)] * 2
    sch, clock = _sched("fcfs", max_num_seqs=1)
    _, fcfs, _ = _run(sch, clock, reqs)
    sch, clock = _sched("fair", max_num_seqs=1)
    _, fair, _ = _run(sch, clock, reqs)
    assert fcfs.index("r8") == 8
    assert fair.index("r8") <= 2
    assert fair.index("r9") <= 4


def test_fair_does_not_bank_idle_credit() -> None:
    pol = TenantFair()
    a = [SchedSeq(f"a{i}", [0] * 8, tenant="a") for i in range(3)]
    pol.on_add(a[0], [])
    pol.on_served(a[0], 1000)  # a has used a lot
    b = SchedSeq("b0", [0] * 8, tenant="b")
    pol.on_add(b, a[:1])  # b was idle: lifted to a's counter, not left at 0
    assert pol.service["b"] == pol.service["a"] == 1000
    pol.on_add(SchedSeq("b1", [0] * 8, tenant="b"), [a[0], b])
    assert pol.service["b"] == 1000  # already active: unchanged


def test_preempted_sequences_resume_first_under_any_policy() -> None:
    for policy in POLICIES:
        sch, _ = _sched(policy, num_blocks=blocks_for(MAX_LEN, BS) + 1)
        a, b = SchedSeq("a", list(range(4))), SchedSeq("b", list(range(4)))
        sch.add(a)
        sch.add(b)
        plan = sch.schedule()
        sch.on_step_done(plan)
        while not plan.preempted:
            for s in plan.seqs:
                s.tokens.append(0)
            plan = sch.schedule()
            sch.on_step_done(plan)
        short = SchedSeq("c", [7])  # shorter than b and from a fresh tenant
        sch.add(short)
        assert sch._next_waiting() is b, policy


def test_unknown_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="policy must be one of"):
        make_policy("lifo")


@settings(max_examples=50, deadline=None)
@given(
    reqs=st.lists(
        st.tuples(st.integers(0, 20), st.just("one"), st.integers(1, 40), st.integers(1, 20)),
        min_size=1,
        max_size=10,
    ),
    max_num_seqs=st.integers(1, 4),
)
def test_fair_with_one_tenant_is_fcfs(
    reqs: list[tuple[int, str, int, int]], max_num_seqs: int
) -> None:
    """Why `fair` can be the server default: with a single tenant it changes nothing."""
    orders = []
    for policy in ("fcfs", "fair"):
        sch, clock = _sched(policy, num_blocks=30, max_num_seqs=max_num_seqs)
        orders.append(_run(sch, clock, reqs)[1:])
    assert orders[0] == orders[1]
