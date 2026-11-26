"""Prefix-cache bookkeeping (M5, ADR-0012): chain hashes of full blocks, and the DeltaNet state
snapshot cache for hybrid models. Pure Python; the scheduler uses it, the model never sees it.

Chain hash: block i of a sequence is identified by H(hash of block i-1, its block_size token
ids), so equal hashes mean equal *whole prefixes*, not just equal blocks (invariant I3). H is
BLAKE2b with a 128-bit digest: a collision needs ~2^64 distinct blocks (failure mode F14).

Snapshots: attention layers can reuse a cached prefix block by block, but a DeltaNet layer's
state after N tokens is one matrix that summarizes all N of them; it cannot be rebuilt from KV
blocks. So for hybrid models a prefix hit also needs a copy of every DeltaNet layer's state
taken after exactly that prefix. `SnapshotCache` maps a chain hash (the prefix ending at that
block boundary) to a snapshot slot in the state pool, with LRU eviction. A slot is *reserved*
when a sequence is admitted (the model writes it during that sequence's prefill) and becomes
visible to lookups only once that step has run (`commit`).
"""

from __future__ import annotations

import hashlib
from array import array
from collections import OrderedDict


def extend_chain_hashes(hashes: list[bytes], tokens: list[int], block_size: int) -> list[bytes]:
    """Extend `hashes` in place to cover every full block of `tokens`; returns it."""
    for i in range(len(hashes), len(tokens) // block_size):
        parent = hashes[i - 1] if i else b""
        block = array("i", tokens[i * block_size : (i + 1) * block_size]).tobytes()
        hashes.append(hashlib.blake2b(parent + block, digest_size=16).digest())
    return hashes


class SnapshotCache:
    """chain hash -> snapshot slot id (ids are indices into the state pool), LRU-evicted, with
    two classes (E-23): a *proven* snapshot sits at a branch point several prompts share, or has
    been hit; a *speculative* one sits at the end of a prompt and pays off only if the same
    conversation comes back. A speculative reservation may evict only speculative snapshots, so
    a burst of unique prompts can never push out the shared system prompt's snapshot. Snapshots
    used since the last `new_step` are pinned (a sequence restores from them this step)."""

    def __init__(self, slot_ids: list[int]) -> None:
        self.capacity = len(slot_ids)
        self._unused: list[int] = list(reversed(slot_ids))
        self._by_hash: OrderedDict[bytes, int] = OrderedDict()  # committed, LRU first
        self._pending: dict[int, tuple[bytes, bool]] = {}  # reserved slot -> (hash, proven)
        self._proven: set[bytes] = set()
        self._pinned: set[bytes] = set()
        self.num_evictions = 0

    def __len__(self) -> int:
        return len(self._by_hash)

    def has(self, h: bytes) -> bool:
        return h in self._by_hash or any(x == h for x, _ in self._pending.values())

    def peek(self, h: bytes) -> int | None:
        return self._by_hash.get(h)

    def new_step(self) -> None:
        self._pinned.clear()

    def use(self, h: bytes) -> int:
        """A hit: the snapshot is proven, most recently used and pinned for this step."""
        self._by_hash.move_to_end(h)
        self._proven.add(h)
        self._pinned.add(h)
        return self._by_hash[h]

    def reserve(self, h: bytes, proven: bool) -> int | None:
        """A slot to write the snapshot for `h` into, or None. Evicts the least recently used
        unpinned speculative snapshot, else (only for a proven reservation) the least recently
        used unpinned proven one."""
        if self._unused:
            s = self._unused.pop()
        else:
            victim = self._victim(False) or (self._victim(True) if proven else None)
            if victim is None:
                return None
            s = self._by_hash.pop(victim)
            self._proven.discard(victim)
            self.num_evictions += 1
        self._pending[s] = (h, proven)
        return s

    def _victim(self, proven: bool) -> bytes | None:
        for h in self._by_hash:  # LRU first
            if (h in self._proven) == proven and h not in self._pinned:
                return h
        return None

    def commit(self, s: int) -> None:
        h, proven = self._pending.pop(s)
        self._by_hash[h] = s
        if proven:
            self._proven.add(h)

    def cancel(self, s: int) -> None:
        """The sequence left before writing the snapshot (preempted, finished, failed)."""
        del self._pending[s]
        self._unused.append(s)

    def check(self) -> None:
        held = list(self._by_hash.values()) + list(self._pending) + self._unused
        assert len(held) == len(set(held)) == self.capacity, "snapshot slot lost or shared"
        assert self._proven <= self._by_hash.keys(), "proven flag on an evicted snapshot"
