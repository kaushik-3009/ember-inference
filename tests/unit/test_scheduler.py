"""Scheduler simulation without a model: invariants I1 (conservation), I4 (ownership), I4b
(state-slot ownership, hybrid models), budget
limits, FCFS admission, preemption by recompute, chunked prefill (M5) and liveness on random
workloads."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ember.engine.scheduler import SchedSeq, Scheduler, blocks_for
from ember.kv.allocator import BlockAllocator
from ember.kv.state import SlotAllocator

BS = 4
MAX_LEN = 48


def _simulate(
    reqs: list[tuple[int, int, int]],  # (arrival step, prompt len, max new tokens)
    num_blocks: int,
    max_num_seqs: int = 4,
    budget: int = 64,
    num_slots: int | None = None,
) -> tuple[Scheduler, dict[str, list[int]], list[str]]:
    slots = SlotAllocator(num_slots) if num_slots else None
    sch = Scheduler(BlockAllocator(num_blocks), BS, max_num_seqs, budget, MAX_LEN, slots=slots)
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
        assert len(sch.running) <= min(max_num_seqs, num_slots or max_num_seqs)
        # decode rows always run; prefill chunks only fill what the budget leaves
        assert plan.num_prefill_tokens <= max(0, budget - plan.num_decode_tokens)
        assert plan.num_prefill_tokens == sum(len(c.token_ids) for c in plan.chunks) - (
            plan.num_decode_tokens
        )
        assert len(plan.seqs) == len({id(s) for s in plan.seqs})
        for ss, ch in zip(plan.seqs, plan.chunks, strict=True):
            assert ss in sch.running
            assert ch.state_slot == ss.state_slot
            assert (ss.state_slot >= 0) == (slots is not None)
            assert ch.start == ss.num_computed  # resume exactly where the cache ends (I5)
            end = ch.start + len(ch.token_ids)
            assert end <= len(ss.tokens)
            assert ch.need_logits == (end == len(ss.tokens))  # sample only after the last chunk
            assert len(ss.block_table) >= blocks_for(len(ss.tokens), BS)
            if ch.start == 0 and ss.seq_id not in first_admission:
                first_admission.append(ss.seq_id)
        sch.on_step_done(plan)
        for ss, ch in zip(plan.seqs, plan.chunks, strict=True):
            if not ch.need_logits:
                continue  # mid-prompt chunk: nothing sampled
            ss.tokens.append(len(ss.tokens))  # deterministic "sampled" token
            if len(ss.tokens) >= target[ss.seq_id]:
                sch.finish(ss)
        sch.check()
        step += 1
        assert step < 5_000, "no progress (livelock)"
    assert sch.alloc.num_free == num_blocks
    if slots is not None:
        assert slots.num_free == num_slots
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
    num_slots=st.one_of(st.none(), st.integers(1, 6)),
    budget=st.one_of(st.just(64), st.integers(1, 48)),  # small budgets force chunked prefill
)
def test_random_workloads_finish_with_correct_tokens(
    reqs: list[tuple[int, int, int]],
    num_blocks: int,
    max_num_seqs: int,
    num_slots: int | None,
    budget: int,
) -> None:
    _, out, first = _simulate(reqs, num_blocks, max_num_seqs, budget, num_slots)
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


def test_long_prompt_is_chunked_and_decodes_keep_running() -> None:
    # budget 8: a 20-token prompt takes 3 steps of 7 + 7 + 6 (the decode row of "a" goes first).
    sch = Scheduler(BlockAllocator(40), BS, 4, 8, MAX_LEN)
    a = SchedSeq("a", [1, 2, 3])
    sch.add(a)
    plan = sch.schedule()
    sch.on_step_done(plan)
    a.tokens.append(0)
    b = SchedSeq("b", list(range(20)))
    sch.add(b)
    sizes = []
    while b.num_computed < len(b.tokens):
        plan = sch.schedule()
        assert plan.seqs[0] is a  # decode never waits
        assert len(plan.chunks[0].token_ids) == 1
        ch = plan.chunks[1]
        assert ch.start == b.num_computed
        sizes.append(len(ch.token_ids))
        assert len(b.block_table) == blocks_for(20, BS)  # all blocks at admission
        sch.on_step_done(plan)
        a.tokens.append(0)
        sch.check()
    assert sizes == [7, 7, 6]
    assert [c.need_logits for c in plan.chunks] == [True, True]


def test_budget_below_model_len_is_allowed() -> None:
    Scheduler(BlockAllocator(40), BS, 4, 1, MAX_LEN)
    with pytest.raises(ValueError, match=">= 1"):
        Scheduler(BlockAllocator(40), BS, 4, 0, MAX_LEN)


def test_pool_too_small_for_one_sequence_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot hold"):
        Scheduler(BlockAllocator(blocks_for(MAX_LEN, BS)), BS, 4, 64, MAX_LEN)


# ---- hybrid models: DeltaNet state slots (ADR-0010) -------------------------------------------


def test_slots_cap_running_and_admission_waits_for_a_slot() -> None:
    slots = SlotAllocator(2)
    sch = Scheduler(BlockAllocator(40), BS, 8, 64, MAX_LEN, slots=slots)
    assert sch.max_num_seqs == 2
    seqs = [SchedSeq(f"s{i}", [1, 2, 3]) for i in range(3)]
    for s in seqs:
        sch.add(s)
    plan = sch.schedule()
    assert plan.seqs == seqs[:2]  # plenty of blocks, but only two slots
    assert sorted(s.state_slot for s in seqs[:2]) == [0, 1]
    assert seqs[2].state_slot == -1
    sch.on_step_done(plan)
    sch.check()
    for s in plan.seqs:
        s.tokens.append(0)
    held = seqs[0].state_slot
    sch.finish(seqs[0])  # its slot comes back and the waiting sequence gets it
    plan = sch.schedule()
    assert seqs[2] in plan.seqs
    assert seqs[2].state_slot == held
    sch.check()


def test_preemption_frees_the_state_slot() -> None:
    slots = SlotAllocator(4)
    sch = Scheduler(BlockAllocator(14), BS, 4, 64, MAX_LEN, slots=slots)
    for i in range(4):
        sch.add(SchedSeq(f"s{i}", list(range(8))))
    plan = sch.schedule()
    sch.on_step_done(plan)
    while not plan.preempted:
        for s in plan.seqs:
            s.tokens.append(0)
        plan = sch.schedule()
        sch.on_step_done(plan)
        sch.check()  # I4b holds through the preemption
    for v in plan.preempted:
        assert v.state_slot == -1
    assert slots.num_used == len(sch.running)


def test_slot_allocator_rejects_double_free() -> None:
    a = SlotAllocator(2)
    s = a.allocate()
    a.free(s)
    with pytest.raises(ValueError, match="double free"):
        a.free(s)
    a.check()
