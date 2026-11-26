"""Prefix caching (M5, ADR-0012) without a model: the allocator's cached state, chain hashes,
the snapshot cache, and scheduler simulations with a fake data plane that checks every reuse is
exact (a reused block holds this sequence's tokens, a restored DeltaNet state is exactly the
state after this sequence's prefix, no write ever lands in a shared block)."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ember.engine.scheduler import SchedSeq, Scheduler, blocks_for
from ember.kv.allocator import BlockAllocator
from ember.kv.prefix import SnapshotCache, extend_chain_hashes
from ember.kv.state import SlotAllocator

BS = 4
MAX_LEN = 48

# ---- building blocks ---------------------------------------------------------------------------


def test_chain_hash_covers_the_whole_prefix() -> None:
    a = extend_chain_hashes([], [1, 2, 3, 4, 5, 6, 7, 8, 9], BS)
    b = extend_chain_hashes([], [0, 2, 3, 4, 5, 6, 7, 8], BS)
    assert len(a) == 2  # only full blocks
    assert len(b) == 2
    assert a[1] != b[1]  # same second block, different first block -> different hash
    assert extend_chain_hashes(a[:1], [1, 2, 3, 4, 5, 6, 7, 8], BS) == a  # incremental


def test_allocator_cached_blocks_are_free_until_evicted() -> None:
    a = BlockAllocator(2)
    x = a.allocate()
    assert a.register(x, b"h")
    assert not a.register(x, b"h2")  # already hashed
    a.free(x)
    assert a.num_free == 2  # cached but allocatable
    assert a.num_cached == 1
    assert a.lookup(b"h") == x
    a.acquire(x)  # a hit takes it back
    assert a.ref_count(x) == 1
    assert not a.is_evictable(x)
    a.free(x)
    y = a.allocate()  # the plain free block goes first
    assert y != x
    z = a.allocate()  # then the cached one is evicted
    assert z == x
    assert a.lookup(b"h") is None
    assert a.num_evictions == 1
    a.check()


def test_allocator_duplicate_hash_stays_private() -> None:
    a = BlockAllocator(3)
    x, y = a.allocate(), a.allocate()
    assert a.register(x, b"h")
    assert not a.register(y, b"h")  # first copy wins
    a.free(y)
    assert a.num_cached == 1
    assert a.lookup(b"h") == x
    a.check()


def test_allocator_rejects_misuse() -> None:
    a = BlockAllocator(2)
    with pytest.raises(ValueError, match="unhashed"):
        a.acquire(0)
    with pytest.raises(ValueError, match="free block"):
        a.register(0, b"h")


def test_snapshot_cache_reserve_commit_evict() -> None:
    c = SnapshotCache([7, 8])
    s1 = c.reserve(b"a", proven=False)
    s2 = c.reserve(b"b", proven=False)
    assert {s1, s2} == {7, 8}
    assert c.reserve(b"c", proven=True) is None  # both being written
    assert c.peek(b"a") is None  # not visible until committed
    assert c.has(b"a")
    assert s1 is not None
    assert s2 is not None
    c.commit(s1)
    c.cancel(s2)
    assert c.peek(b"a") == s1
    assert c.reserve(b"d", proven=False) == s2  # the unused slot first
    c.commit(s2)
    c.new_step()
    assert c.reserve(b"e", proven=False) == s1  # LRU speculative: a
    assert c.peek(b"a") is None
    assert c.num_evictions == 1
    c.check()


def test_speculative_snapshots_never_evict_proven_or_pinned_ones() -> None:
    c = SnapshotCache([1, 2])
    b = c.reserve(b"branch", proven=True)
    e = c.reserve(b"end1", proven=False)
    assert b is not None
    assert e is not None
    c.commit(b)
    c.commit(e)
    c.new_step()
    # one step admits two prompts that both hit the branch snapshot and want end snapshots
    assert c.use(b"branch") == b
    assert c.reserve(b"end2", proven=False) == e  # evicts end1, not branch
    assert c.use(b"branch") == b
    assert c.reserve(b"end3", proven=False) is None  # only branch (pinned) left to evict
    c.commit(e)
    c.new_step()
    assert c.reserve(b"branch2", proven=True) == e  # speculative end2 goes first
    c.commit(e)
    c.new_step()
    assert c.reserve(b"branch3", proven=True) == b  # then the LRU proven one
    c.check()


# ---- scheduler simulation with a fake data plane ---------------------------------------------


def _simulate(
    prompts: list[tuple[int, list[int], int]],  # (arrival step, prompt, max new tokens)
    num_blocks: int,
    max_num_seqs: int = 4,
    budget: int = 64,
    num_slots: int | None = None,
    num_snaps: int = 0,
    num_host_blocks: int = 0,
    num_host_slots: int = 2,
) -> tuple[Scheduler, dict[str, list[int]]]:
    """The "KV pool" stores each token id at its slot; the "DeltaNet state" of a slot is the
    tuple of tokens it has absorbed. With `num_host_blocks`, preemption swaps to a fake host
    pool (M5d) and a host block is erased once copied back. Every chunk checks that all positions before it hold this
    sequence's tokens and that its state is exactly its computed prefix."""
    slots = SlotAllocator(num_slots) if num_slots else None
    nseq = num_slots or 0
    snaps = SnapshotCache(list(range(nseq, nseq + num_snaps))) if slots is not None else None
    sch = Scheduler(
        BlockAllocator(num_blocks), BS, max_num_seqs, budget, MAX_LEN, slots=slots,
        prefix_caching=True, snapshots=snaps,
        host_blocks=BlockAllocator(num_host_blocks) if num_host_blocks else None,
        host_slots=SlotAllocator(num_host_slots) if num_host_blocks and slots else None,
    )  # fmt: skip
    host_kv: dict[int, int] = {}
    host_state: dict[int, tuple[int, ...]] = {}
    kv: dict[int, int] = {}
    state: dict[int, tuple[int, ...]] = {}
    target: dict[str, int] = {}
    seqs: dict[str, SchedSeq] = {}
    pending = sorted(enumerate(prompts), key=lambda x: x[1][0])
    step = 0
    while pending or sch.has_work:
        while pending and pending[0][1][0] <= step:
            i, (_, prompt, mx) = pending.pop(0)
            sid = f"r{i}"
            seqs[sid] = SchedSeq(sid, list(prompt))
            target[sid] = min(len(prompt) + mx, MAX_LEN)
            sch.add(seqs[sid])
        plan = sch.schedule()
        sch.check()
        assert not (plan.swap_out and plan.swap_in)
        for op in plan.swap_out:  # like the engine: copies first
            for g, h in zip(op.gpu_blocks, op.host_blocks, strict=True):
                for o in range(BS):
                    if g * BS + o in kv:
                        host_kv[h * BS + o] = kv[g * BS + o]
            if op.host_slot >= 0:
                host_state[op.host_slot] = state[op.gpu_slot]
        for op in plan.swap_in:
            for g, h in zip(op.gpu_blocks, op.host_blocks, strict=True):
                for o in range(BS):
                    if h * BS + o in host_kv:
                        kv[g * BS + o] = host_kv.pop(h * BS + o)
            if op.host_slot >= 0:
                state[op.gpu_slot] = host_state.pop(op.host_slot)
        for ch in plan.chunks:  # like the model: resets and restores before the first layer
            if ch.start == 0 and slots is not None:
                state[ch.state_slot] = ()
            if ch.restore_from >= 0:
                state[ch.state_slot] = state[ch.restore_from]
        for ss, ch in zip(plan.seqs, plan.chunks, strict=True):
            assert ch.start == ss.num_computed
            tab = ch.block_table
            for p in range(ch.start):  # the cached / computed prefix is this sequence's
                assert kv[tab[p // BS] * BS + p % BS] == ss.tokens[p], f"{ss.seq_id} pos {p}"
            if slots is not None:
                assert state[ch.state_slot] == tuple(ss.tokens[: ch.start])
            for j, t in enumerate(ch.token_ids):
                p = ch.start + j
                assert sch.alloc.ref_count(tab[p // BS]) == 1, "write into a shared block (I2)"
                kv[tab[p // BS] * BS + p % BS] = t
                if slots is not None:
                    state[ch.state_slot] += (t,)
                    for sp, snap in ch.snapshots:
                        if sp == p + 1:
                            state[snap] = state[ch.state_slot]
        sch.on_step_done(plan)
        for ss, ch in zip(plan.seqs, plan.chunks, strict=True):
            if not ch.need_logits:
                continue
            ss.tokens.append(len(ss.tokens))  # deterministic "sampled" token
            if len(ss.tokens) >= target[ss.seq_id]:
                sch.finish(ss)
        sch.check()
        step += 1
        assert step < 5_000, "no progress (livelock)"
    assert sch.alloc.num_free == num_blocks  # cached blocks count as allocatable
    return sch, {k: v.tokens for k, v in seqs.items()}


_PREFIXES = [[500 + 50 * k + j for j in range(n)] for k, n in enumerate((0, 6, 13, 24))]


@settings(max_examples=200, deadline=None)
@given(
    reqs=st.lists(
        st.tuples(
            st.integers(0, 30),
            st.integers(0, len(_PREFIXES) - 1),
            st.integers(1, 16),
            st.integers(1, 20),
        ),
        min_size=1,
        max_size=12,
    ),
    num_blocks=st.integers(blocks_for(MAX_LEN, BS) + 1, 40),
    max_num_seqs=st.integers(1, 6),
    hybrid=st.booleans(),
    num_snaps=st.integers(1, 4),
    budget=st.one_of(st.just(64), st.integers(1, 48)),
    repeat=st.booleans(),
    host_blocks=st.sampled_from([0, 0, 3, 40]),
)
def test_random_shared_prefix_workloads_are_exact(
    reqs: list[tuple[int, int, int, int]],
    num_blocks: int,
    max_num_seqs: int,
    hybrid: bool,
    num_snaps: int,
    budget: int,
    repeat: bool,
    host_blocks: int,
) -> None:
    prompts = [
        (t, _PREFIXES[k] + [9000 + 100 * (0 if repeat else i) + j for j in range(n)], mx)
        for i, (t, k, n, mx) in enumerate(reqs)
    ]
    _, out = _simulate(
        prompts,
        num_blocks,
        max_num_seqs,
        budget,
        max_num_seqs if hybrid else None,
        num_snaps,
        host_blocks,
    )
    for i, (_, prompt, mx) in enumerate(prompts):
        want = list(prompt)
        while len(want) < min(len(prompt) + mx, MAX_LEN):
            want.append(len(want))
        assert out[f"r{i}"] == want


def test_tight_pool_with_prefix_cache_preempts_and_is_exact() -> None:
    prompts = [(0, [*range(100, 110), i], 30) for i in range(4)]
    sch, out = _simulate(prompts, num_blocks=14)
    assert sch.num_preemptions > 0
    assert sch.num_hit_tokens > 0  # recomputes after preemption hit their own cached blocks
    for i in range(4):
        assert out[f"r{i}"][:11] == [*range(100, 110), i]


@pytest.mark.parametrize("hybrid", [False, True])
def test_tight_pool_swaps_instead_of_recomputing(hybrid: bool) -> None:
    prompts = [(0, [*range(100 * i, 100 * i + 11)], 30) for i in range(4)]
    sch, out = _simulate(prompts, 14, num_slots=4 if hybrid else None, num_snaps=1,
                         num_host_blocks=40, num_host_slots=4)  # fmt: skip
    assert sch.num_preemptions > 0
    assert sch.num_swap_outs == sch.num_preemptions == sch.num_swap_ins
    assert sch.host_blocks is not None
    assert sch.host_blocks.num_free == 40
    for i in range(4):
        assert out[f"r{i}"][:11] == [*range(100 * i, 100 * i + 11)]


def test_full_host_pool_falls_back_to_recompute() -> None:
    prompts = [(0, [*range(100 * i, 100 * i + 11)], 30) for i in range(4)]
    sch, _ = _simulate(prompts, 14, num_host_blocks=2)  # 8 tokens: less than any victim
    assert sch.num_preemptions > 0
    assert sch.num_swap_outs == 0


@pytest.mark.parametrize("budget", [64, 5])
def test_hybrid_shared_prefix_workload_hits_and_is_exact(budget: int) -> None:
    sys_prompt = list(range(300, 318))  # 4 full blocks + 2
    prompts = [(2 * i, [*sys_prompt, 1000 + i, 1001 + i], 6) for i in range(8)]
    sch, out = _simulate(prompts, 40, 4, budget, num_slots=4, num_snaps=2)
    assert sch.num_hit_tokens >= 6 * 16  # all but the first two reuse 4 blocks
    for i, (_, p, _) in enumerate(prompts):
        assert out[f"r{i}"][: len(p)] == p


# ---- scheduler behaviour -------------------------------------------------------------------


def _run_alone(sch: Scheduler, sid: str, prompt: list[int]) -> SchedSeq:
    s = SchedSeq(sid, prompt)
    sch.add(s)
    plan = sch.schedule()
    sch.on_step_done(plan)
    sch.check()
    sch.finish(s)
    sch.check()
    return s


def test_shared_prefix_reuses_blocks_after_release() -> None:
    sys_prompt = list(range(100, 112))  # 3 full blocks
    sch = Scheduler(BlockAllocator(40), BS, 4, 64, MAX_LEN, prefix_caching=True)
    a = _run_alone(sch, "a", [*sys_prompt, 1, 2])
    assert sch.alloc.num_cached == 3
    assert sch.alloc.num_free == 40  # released, still cached
    b = SchedSeq("b", [*sys_prompt, 7, 8, 9])
    sch.add(b)
    plan = sch.schedule()
    assert b.block_table[:3] == [sch.alloc.lookup(h) for h in a.block_hashes[:3]]
    assert plan.chunks[0].start == 12  # only the 3 new tokens run
    assert b.num_cached_tokens == 12
    assert sch.num_hit_tokens == 12
    sch.on_step_done(plan)
    sch.check()


def test_full_prompt_hit_still_computes_the_last_token() -> None:
    sch = Scheduler(BlockAllocator(40), BS, 4, 64, MAX_LEN, prefix_caching=True)
    _run_alone(sch, "a", list(range(8)))  # exactly 2 blocks
    b = SchedSeq("b", list(range(8)))
    sch.add(b)
    plan = sch.schedule()
    # block 1 holds the last token, which must run to produce logits
    assert plan.chunks[0].start == 4
    assert list(plan.chunks[0].token_ids) == [4, 5, 6, 7]
    assert plan.chunks[0].need_logits


def test_cached_blocks_are_evicted_when_the_pool_is_needed() -> None:
    n = blocks_for(MAX_LEN, BS) + 1
    sch = Scheduler(BlockAllocator(n), BS, 4, 64, MAX_LEN, prefix_caching=True)
    old = _run_alone(sch, "old", list(range(200, 208)))
    assert sch.alloc.num_cached == 2
    big = SchedSeq("big", list(range(MAX_LEN - 1)))  # 12 blocks: 11 free + 1 evicted
    sch.add(big)
    plan = sch.schedule()
    assert plan.seqs == [big]
    assert sch.alloc.num_evictions == 1
    assert sch.alloc.lookup(old.block_hashes[0]) is None  # released first = least recent
    assert sch.alloc.lookup(old.block_hashes[1]) is not None
    sch.on_step_done(plan)
    sch.check()


def test_hybrid_hit_needs_a_snapshot_and_branch_points_get_one() -> None:
    sys_prompt = list(range(100, 112))  # 3 full blocks
    snaps = SnapshotCache([4, 5, 6])
    sch = Scheduler(
        BlockAllocator(40), BS, 4, 64, MAX_LEN, slots=SlotAllocator(4), prefix_caching=True,
        snapshots=snaps,
    )  # fmt: skip
    a = _run_alone(sch, "a", [*sys_prompt, 1, 2, 3])
    assert len(snaps) == 1  # its last block boundary, 12
    assert snaps.peek(a.block_hashes[2]) is not None
    b = _run_alone(sch, "b", [*sys_prompt, 4, 5, 6, 7, 8])
    assert b.num_cached_tokens == 12  # restored from a's snapshot at 12
    c = _run_alone(sch, "c", [*sys_prompt[:8], 50, 51, 52, 53, 54])
    # KV matches 2 blocks but there is no snapshot at 8: no hit; 8 becomes a branch-point
    # snapshot, so the next prompt sharing those 8 tokens hits.
    assert c.num_cached_tokens == 0
    assert snaps.peek(c.block_hashes[1]) is not None
    d = _run_alone(sch, "d", [*sys_prompt[:8], 60, 61])
    assert d.num_cached_tokens == 8


def test_restore_and_snapshots_are_on_the_chunks() -> None:
    snaps = SnapshotCache([4, 5])
    sch = Scheduler(
        BlockAllocator(40), BS, 4, 6, MAX_LEN, slots=SlotAllocator(4), prefix_caching=True,
        snapshots=snaps,
    )  # fmt: skip
    s = SchedSeq("a", list(range(14)))  # last boundary 12; budget 6: chunks 0-6, 6-12, 12-14
    sch.add(s)
    seen = []
    while s.num_computed < len(s.tokens):
        plan = sch.schedule()
        ch = plan.chunks[0]
        seen.append((ch.start, ch.snapshots))
        sch.on_step_done(plan)
    assert [x for _, x in seen] == [(), ((12, seen[1][1][0][1]),), ()]
    assert seen[1][0] == 6


def test_preempted_sequence_releases_its_snapshot_reservations() -> None:
    snaps = SnapshotCache([4])
    sch = Scheduler(
        BlockAllocator(40), BS, 4, 4, MAX_LEN, slots=SlotAllocator(4), prefix_caching=True,
        snapshots=snaps,
    )  # fmt: skip
    s = SchedSeq("a", list(range(14)))
    sch.add(s)
    sch.on_step_done(sch.schedule())  # first chunk; the snapshot at 12 is still pending
    assert s.snap_points
    sch.finish(s)
    sch.check()
    assert snaps.reserve(b"x", proven=False) == 4  # the slot came back


def test_prefix_caching_on_hybrid_without_snapshots_is_off() -> None:
    sch = Scheduler(
        BlockAllocator(40), BS, 4, 64, MAX_LEN, slots=SlotAllocator(2), prefix_caching=True
    )
    assert not sch.prefix_caching
