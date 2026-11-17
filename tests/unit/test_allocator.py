"""Property tests for the block allocator (invariant I1: block conservation)."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ember.kv.allocator import BlockAllocator, OutOfBlocks


def test_allocate_until_empty_then_raise() -> None:
    a = BlockAllocator(3)
    got = {a.allocate() for _ in range(3)}
    assert got == {0, 1, 2}
    assert a.num_free == 0
    with pytest.raises(OutOfBlocks):
        a.allocate()
    a.check()


def test_allocate_many_is_all_or_nothing() -> None:
    a = BlockAllocator(4)
    a.allocate()
    with pytest.raises(OutOfBlocks):
        a.allocate_many(4)
    assert a.num_free == 3
    a.check()


def test_double_free_rejected() -> None:
    a = BlockAllocator(2)
    b = a.allocate()
    a.free(b)
    with pytest.raises(ValueError, match="double free"):
        a.free(b)


def test_refcount_keeps_shared_block_alive() -> None:
    a = BlockAllocator(2)
    b = a.allocate()
    a.incref(b)
    a.free(b)
    assert a.ref_count(b) == 1
    assert a.num_free == 1
    a.free(b)
    assert a.num_free == 2
    a.check()


@settings(max_examples=200, deadline=None)
@given(
    st.lists(
        st.tuples(st.sampled_from(["alloc", "free", "incref"]), st.integers(0, 10**6)), max_size=200
    )
)
def test_random_operations_preserve_conservation(ops: list[tuple[str, int]]) -> None:
    a = BlockAllocator(8)
    held: list[int] = []  # one entry per reference we own
    for op, r in ops:
        if op == "alloc":
            try:
                held.append(a.allocate())
            except OutOfBlocks:
                assert a.num_free == 0
        elif op == "free" and held:
            a.free(held.pop(r % len(held)))
        elif op == "incref" and held:
            b = held[r % len(held)]
            a.incref(b)
            held.append(b)
        a.check()
        assert a.num_used == len(set(held))
        for b in set(held):
            assert a.ref_count(b) == held.count(b)
    for b in held:
        a.free(b)
    assert a.num_free == 8
    a.check()
