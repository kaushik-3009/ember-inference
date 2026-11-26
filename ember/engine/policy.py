"""Admission policies (M5c, ADR-0013): which waiting sequence the scheduler admits next.

A policy only orders admission. Everything else is shared by all policies:
* Sequences preempted by recompute go first, most recent first (they already made progress).
* No skipping: if the chosen sequence does not fit (blocks, slots, running cap), admission stops
  for this step, so a big request is never starved by smaller ones slipping past it.
* Decoding sequences are never reordered: every running sequence gets one token per step.

Policies:
* `fcfs`: arrival order (the M3 scheduler).
* `spf`: shortest prompt first, with aging: score = prompt tokens - `aging` x seconds waited, so
  a long prompt gains `aging` tokens of priority per second and cannot wait forever (F12).
* `fair`: tenant fairness by virtual token counters (in the spirit of Sheng et al., "Fairness in
  Serving Large Language Models", OSDI'24): each tenant's counter grows by the tokens the
  engine processes for it (prompt and generated, weight 1 each); admission picks the waiting
  tenant with the smallest counter, FCFS within a tenant. A tenant that becomes active after
  being idle is lifted to the smallest counter among active tenants, so idleness is not banked
  as credit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ember.engine.scheduler import SchedSeq

POLICIES = ("fcfs", "spf", "fair")


class Policy(Protocol):
    name: str

    def pick(self, waiting: Sequence[SchedSeq], now: float) -> SchedSeq: ...

    def on_add(self, seq: SchedSeq, active: Iterable[SchedSeq]) -> None: ...

    def on_served(self, seq: SchedSeq, num_tokens: int) -> None: ...


class FCFS:
    name = "fcfs"

    def pick(self, waiting: Sequence[SchedSeq], now: float) -> SchedSeq:
        return waiting[0]

    def on_add(self, seq: SchedSeq, active: Iterable[SchedSeq]) -> None:
        pass

    def on_served(self, seq: SchedSeq, num_tokens: int) -> None:
        pass


class ShortestPromptFirst:
    name = "spf"

    def __init__(self, aging_tokens_per_s: float = 500.0) -> None:
        self.aging = aging_tokens_per_s

    def score(self, seq: SchedSeq, now: float) -> float:
        return len(seq.tokens) - self.aging * (now - seq.arrival)

    def pick(self, waiting: Sequence[SchedSeq], now: float) -> SchedSeq:
        return min(waiting, key=lambda s: (self.score(s, now), s.arrival))

    def on_add(self, seq: SchedSeq, active: Iterable[SchedSeq]) -> None:
        pass

    def on_served(self, seq: SchedSeq, num_tokens: int) -> None:
        pass


class TenantFair:
    name = "fair"

    def __init__(self) -> None:
        self.service: dict[str, float] = {}

    def pick(self, waiting: Sequence[SchedSeq], now: float) -> SchedSeq:
        return min(waiting, key=lambda s: (self.service.get(s.tenant, 0.0), s.arrival))

    def on_add(self, seq: SchedSeq, active: Iterable[SchedSeq]) -> None:
        others = {s.tenant for s in active}
        if seq.tenant in others:
            return  # already active: keeps its counter
        floor = min((self.service.get(t, 0.0) for t in others), default=None)
        if floor is not None:
            self.service[seq.tenant] = max(self.service.get(seq.tenant, 0.0), floor)
        else:
            self.service.setdefault(seq.tenant, 0.0)

    def on_served(self, seq: SchedSeq, num_tokens: int) -> None:
        self.service[seq.tenant] = self.service.get(seq.tenant, 0.0) + num_tokens


def make_policy(name: str) -> Policy:
    factories: dict[str, Callable[[], Policy]] = {
        "fcfs": FCFS, "spf": ShortestPromptFirst, "fair": TenantFair,
    }  # fmt: skip
    if name not in factories:
        raise ValueError(f"policy must be one of {POLICIES}, not {name!r}")
    return factories[name]()
