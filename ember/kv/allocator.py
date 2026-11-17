"""Block allocator for the paged KV cache: a free list plus per-block reference counts.

Every physical block is either free (ref 0, in the free list) or in use (ref >= 1); M5's prefix
cache adds a third state (cached, ref 0 but hashed). Invariant I1 (conservation) is checked by
`check()`.
"""

from __future__ import annotations

from collections import deque


class OutOfBlocks(Exception):
    """Raised when an allocation cannot be satisfied (the scheduler preempts and retries)."""


class BlockAllocator:
    def __init__(self, num_blocks: int) -> None:
        if num_blocks < 1:
            raise ValueError("need at least one block")
        self.num_blocks = num_blocks
        self._free: deque[int] = deque(range(num_blocks))
        self._ref = [0] * num_blocks

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocks
        b = self._free.popleft()
        assert self._ref[b] == 0, f"block {b} on the free list with ref {self._ref[b]}"
        self._ref[b] = 1
        return b

    def allocate_many(self, n: int) -> list[int]:
        """All-or-nothing: either n blocks or OutOfBlocks with no change."""
        if n > len(self._free):
            raise OutOfBlocks
        return [self.allocate() for _ in range(n)]

    def incref(self, b: int) -> None:
        if self._ref[b] < 1:
            raise ValueError(f"incref on free block {b}")
        self._ref[b] += 1

    def free(self, b: int) -> None:
        """Drop one reference; the block returns to the free list when none remain."""
        if self._ref[b] < 1:
            raise ValueError(f"double free of block {b}")
        self._ref[b] -= 1
        if self._ref[b] == 0:
            self._free.append(b)

    def ref_count(self, b: int) -> int:
        return self._ref[b]

    def check(self) -> None:
        """I1: free list holds exactly the ref-0 blocks, each once."""
        free = set(self._free)
        assert len(free) == len(self._free), "duplicate block in free list"
        for b in range(self.num_blocks):
            assert (self._ref[b] == 0) == (b in free), (
                f"block {b}: ref {self._ref[b]}, free={b in free}"
            )
