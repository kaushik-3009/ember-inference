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
    """chain hash -> snapshot slot id (ids are indices into the state pool), LRU-evicted."""

    def __init__(self, slot_ids: list[int]) -> None:
        self.capacity = len(slot_ids)
        self._unused: list[int] = list(reversed(slot_ids))
        self._by_hash: OrderedDict[bytes, int] = OrderedDict()  # committed, LRU first
        self._pending: dict[int, bytes] = {}  # reserved slot -> hash, being written
        self.num_evictions = 0

    def __len__(self) -> int:
        return len(self._by_hash)

    def has(self, h: bytes) -> bool:
        return h in self._by_hash or h in self._pending.values()

    def peek(self, h: bytes) -> int | None:
        return self._by_hash.get(h)

    def use(self, h: bytes) -> int:
        """A hit: mark most recently used and return the slot."""
        self._by_hash.move_to_end(h)
        return self._by_hash[h]

    def reserve(self, h: bytes) -> int | None:
        """A slot to write the snapshot for `h` into (evicting the LRU committed one if
        needed), or None if every slot is pending."""
        if self._unused:
            s = self._unused.pop()
        elif self._by_hash:
            _, s = self._by_hash.popitem(last=False)
            self.num_evictions += 1
        else:
            return None
        self._pending[s] = h
        return s

    def commit(self, s: int) -> None:
        h = self._pending.pop(s)
        self._by_hash[h] = s

    def cancel(self, s: int) -> None:
        """The sequence left before writing the snapshot (preempted, finished, failed)."""
        del self._pending[s]
        self._unused.append(s)

    def check(self) -> None:
        held = list(self._by_hash.values()) + list(self._pending) + self._unused
        assert len(held) == len(set(held)) == self.capacity, "snapshot slot lost or shared"
