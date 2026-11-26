"""Block allocator for the paged KV cache: a free list, per-block reference counts and (M5) a
prefix cache of full blocks keyed by chain hash (ADR-0012).

Every physical block is in exactly one of three states (invariant I1, checked by `check()`):

* **free**: ref 0, no hash, on the free list;
* **in use**: ref >= 1 (more than 1 only for a full, hashed block shared by prefix-cache hits);
* **cached**: ref 0 but hashed, in an LRU of evictable blocks. Its K/V is still valid, so a new
  sequence whose prompt starts with the same tokens can take it back (`acquire`) instead of
  recomputing it. When the free list is empty, `allocate` evicts the least recently used
  cached block (its hash is forgotten).

`num_free` counts free + cached blocks: everything an allocation could hand out. With prefix
caching off nothing is ever hashed, so the cached state is never used and this is the M3
allocator.
"""

from __future__ import annotations

from collections import OrderedDict, deque


class OutOfBlocks(Exception):
    """Raised when an allocation cannot be satisfied (the scheduler preempts and retries)."""


class BlockAllocator:
    def __init__(self, num_blocks: int) -> None:
        if num_blocks < 1:
            raise ValueError("need at least one block")
        self.num_blocks = num_blocks
        self._free: deque[int] = deque(range(num_blocks))
        self._ref = [0] * num_blocks
        self._hash: list[bytes | None] = [None] * num_blocks
        self._by_hash: dict[bytes, int] = {}
        self._evictable: OrderedDict[int, None] = OrderedDict()  # LRU first
        self.num_evictions = 0

    @property
    def num_free(self) -> int:
        """Blocks an allocation can hand out: free ones plus evictable cached ones."""
        return len(self._free) + len(self._evictable)

    @property
    def num_used(self) -> int:
        return self.num_blocks - self.num_free

    @property
    def num_cached(self) -> int:
        """Hashed blocks (in use or evictable): the prefix cache's size."""
        return len(self._by_hash)

    def allocate(self) -> int:
        if self._free:
            b = self._free.popleft()
        elif self._evictable:
            b, _ = self._evictable.popitem(last=False)  # least recently used
            h = self._hash[b]
            assert h is not None
            assert self._by_hash[h] == b
            del self._by_hash[h]
            self._hash[b] = None
            self.num_evictions += 1
        else:
            raise OutOfBlocks
        assert self._ref[b] == 0, f"block {b} handed out with ref {self._ref[b]}"
        self._ref[b] = 1
        return b

    def allocate_many(self, n: int) -> list[int]:
        """All-or-nothing: either n blocks or OutOfBlocks with no change."""
        if n > self.num_free:
            raise OutOfBlocks
        return [self.allocate() for _ in range(n)]

    def incref(self, b: int) -> None:
        if self._ref[b] < 1:
            raise ValueError(f"incref on free block {b}")
        self._ref[b] += 1

    def free(self, b: int) -> None:
        """Drop one reference. At zero a hashed block becomes cached (most recently used),
        an unhashed one goes back to the free list."""
        if self._ref[b] < 1:
            raise ValueError(f"double free of block {b}")
        self._ref[b] -= 1
        if self._ref[b] == 0:
            if self._hash[b] is not None:
                self._evictable[b] = None
            else:
                self._free.append(b)

    def ref_count(self, b: int) -> int:
        return self._ref[b]

    # ---- prefix cache ---------------------------------------------------------------------

    def lookup(self, h: bytes) -> int | None:
        """The block holding the full block with chain hash `h`, if cached (in use or not)."""
        return self._by_hash.get(h)

    def is_evictable(self, b: int) -> bool:
        return b in self._evictable

    def acquire(self, b: int) -> None:
        """Take a reference to a cached block found by `lookup` (a prefix-cache hit)."""
        if self._hash[b] is None:
            raise ValueError(f"acquire on unhashed block {b}")
        if self._ref[b] == 0:
            del self._evictable[b]
        self._ref[b] += 1

    def register(self, b: int, h: bytes) -> bool:
        """Publish an in-use, now full block under its chain hash. Returns False (and changes
        nothing) if another block already holds that hash or `b` is already hashed: the first
        copy wins and the duplicate stays private, returning to the free list when released."""
        if self._ref[b] < 1:
            raise ValueError(f"register on free block {b}")
        if self._hash[b] is not None or h in self._by_hash:
            return False
        self._hash[b] = h
        self._by_hash[h] = b
        return True

    def block_hash(self, b: int) -> bytes | None:
        return self._hash[b]

    def check(self) -> None:
        """I1: each block is free (on the free list, unhashed), in use (ref > 0) or cached
        (ref 0, hashed, evictable), exactly once; the hash index matches the blocks."""
        free = set(self._free)
        assert len(free) == len(self._free), "duplicate block in free list"
        assert not (free & self._evictable.keys()), "block both free and cached"
        for b in range(self.num_blocks):
            r, h = self._ref[b], self._hash[b]
            if r > 0:
                assert b not in free, f"in-use block {b} on the free list"
                assert b not in self._evictable, f"in-use block {b} is evictable"
            elif h is None:
                assert b in free, f"block {b}: ref 0, unhashed, not on the free list"
            else:
                assert b in self._evictable, f"block {b}: ref 0, hashed, not evictable"
            if h is not None:
                assert self._by_hash.get(h) == b, f"block {b}: hash index mismatch"
        assert len(self._by_hash) == sum(h is not None for h in self._hash)
