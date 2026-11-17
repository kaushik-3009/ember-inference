"""Scheduler simulation without a model: invariants I1 (conservation), I4 (ownership), budget
limits, FCFS admission, preemption by recompute, and liveness on random workloads."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ember.engine.scheduler import SchedSeq, Scheduler, blocks_for
from ember.kv.allocator import BlockAllocator

BS = 4
MAX_LEN = 48


def _simulate(
    reqs: list[tuple[int, int, int]],  # (arrival step, prompt len, max new tokens)
    num_blocks: int,
    max_num_seqs: int = 4,
    budget: int = 64,
) -> tuple[Scheduler, dict[str, list[int]], list[str]]:
    sch = Scheduler(BlockAllocator(num_blocks), BS, max_num_seqs, budget, MAX_LEN)
    target: dict[str, int] = {}  # total length at which a sequence finishes
    seqs: dict[str, SchedSeq] = {}
    first_admission: list[str] = []
    pending = sorted(enumerate(reqs), key=lambda x: x[1][0])
    step = 0
    while pending or sch.has_work:
        while pending and pending[0][1][0] <= step:
            i, (_, plen, mx) = pending.pop(0)
            sid = f"r{i}"
            seqs[sid] = SchedSeq(sid, [1000 * i + j for j in range(plen)])
            target[sid] = min(plen + mx, MAX_LEN)
            sch.add(seqs[sid])
        plan = sch.schedule()
        sch.check()
        assert len(sch.running) <= max_num_seqs
        assert plan.num_prefill_tokens + plan.num_decode_tokens <= budget
        assert len(plan.seqs) == len({id(s) for s in plan.seqs})
        for ss, ch in zip(plan.seqs, plan.chunks, strict=True):
            assert ss in sch.running
            assert ch.start == ss.num_computed  # resume exactly where the cache ends (I5)
            assert ch.start + len(ch.token_ids) == len(ss.tokens)  # ...and compute everything
            assert len(ss.block_table) >= blocks_for(len(ss.tokens), BS)
            if ch.start == 0 and ss.seq_id not in first_admission:
                first_admission.append(ss.seq_id)
        sch.on_step_done(plan)
        for ss in plan.seqs:
            ss.tokens.append(len(ss.tokens))  # deterministic "sampled" token
            if len(ss.tokens) >= target[ss.seq_id]:
                sch.finish(ss)
        sch.check()
        step += 1
        assert step < 5_000, "no progress (livelock)"
    assert sch.alloc.num_free == num_blocks
    return sch, {k: v.tokens for k, v in seqs.items()}, first_admission


def _expected(i: int, plen: int, mx: int) -> list[int]:
    toks = [1000 * i + j for j in range(plen)]
    while len(toks) < min(plen + mx, MAX_LEN):
        toks.append(len(toks))
    return toks


@settings(max_examples=150, deadline=None)
@given(
    reqs=st.lists(
        st.tuples(st.integers(0, 30), st.integers(1, 40), st.integers(1, 30)),
        min_size=1,
        max_size=12,
    ),
    num_blocks=st.integers(blocks_for(MAX_LEN, BS) + 1, 40),
    max_num_seqs=st.integers(1, 6),
)
def test_random_workloads_finish_with_correct_tokens(
    reqs: list[tuple[int, int, int]], num_blocks: int, max_num_seqs: int
) -> None:
    _, out, first = _simulate(reqs, num_blocks, max_num_seqs)
    for i, (_, plen, mx) in enumerate(reqs):
        assert out[f"r{i}"] == _expected(i, plen, mx)
    # FCFS: first admissions happen in arrival order (ties broken by submission order).
    arrival = sorted(range(len(reqs)), key=lambda i: (reqs[i][0], i))
    assert first == [f"r{i}" for i in arrival]


def test_tight_pool_preempts_and_still_finishes() -> None:
    # 4 sequences that each grow to 40 tokens (10 blocks) in a 14-block pool: must preempt.
    reqs = [(0, 8, 32)] * 4
    sch, out, _ = _simulate(reqs, num_blocks=14, max_num_seqs=4)
    assert sch.num_preemptions > 0
    for i in range(4):
        assert out[f"r{i}"] == _expected(i, 8, 32)


def test_preemption_is_lifo() -> None:
    sch = Scheduler(BlockAllocator(blocks_for(MAX_LEN, BS) + 1), BS, 4, 64, MAX_LEN)
    a, b = SchedSeq("a", list(range(4))), SchedSeq("b", list(range(4)))
    sch.add(a)
    sch.add(b)
    plan = sch.schedule()
    assert [s.seq_id for s in plan.seqs] == ["a", "b"]
    sch.on_step_done(plan)
    while not plan.preempted:
        for s in plan.seqs:
            s.tokens.append(0)
        plan = sch.schedule()
        sch.on_step_done(plan)
    assert plan.preempted == [b]  # the most recently admitted one goes
    assert sch.waiting[0] is b
    assert b.num_computed == 0
    assert not b.block_table
    assert a in sch.running


def test_pool_too_small_for_one_sequence_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot hold"):
        Scheduler(BlockAllocator(blocks_for(MAX_LEN, BS)), BS, 4, 64, MAX_LEN)
