"""Continuous batching must not change what a request generates (I10): every request's greedy
output equals running it alone, with staggered arrivals and with forced preemption."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

from ember.engine.continuous import ContinuousBatchEngine  # noqa: E402
from ember.engine.types import Request, RequestOutput  # noqa: E402
from ember.generate import greedy_generate  # noqa: E402
from ember.model.qwen3 import Qwen3Model  # noqa: E402
from ember.sampling import SamplingParams  # noqa: E402
from tests.unit.test_qwen3_tiny import VOCAB, tiny_dir  # noqa: E402

__all__ = ["tiny_dir"]


class _Tok:
    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(65 + i % 26) for i in ids)


@pytest.fixture(scope="module")
def ours(tiny_dir: Path) -> Qwen3Model:
    return Qwen3Model.from_pretrained(tiny_dir, device="cpu", dtype=torch.float32)


def _workload(n: int) -> list[tuple[int, list[int], int]]:
    """(arrival step, prompt, max_tokens)"""
    g = torch.Generator().manual_seed(11)
    out = []
    for i in range(n):
        plen = int(torch.randint(1, 30, (1,), generator=g))
        mx = int(torch.randint(1, 25, (1,), generator=g))
        out.append((2 * i, torch.randint(0, VOCAB - 1, (plen,), generator=g).tolist(), mx))
    return out


def _drive(
    engine: ContinuousBatchEngine, work: list[tuple[int, list[int], int]]
) -> dict[str, list[int]]:
    """Run the engine loop synchronously (no thread), submitting requests at given steps."""
    engine.debug_checks = True
    outs: dict[str, list[RequestOutput]] = {}
    step = 0
    pending = list(enumerate(work))
    while pending or engine.scheduler.has_work:
        while pending and pending[0][1][0] <= step:
            i, (_, prompt, mx) = pending.pop(0)
            params = SamplingParams(temperature=0, max_tokens=mx, ignore_eos=True)
            engine.add_request(
                Request(f"r{i}", prompt, params),
                lambda o, k=f"r{i}": outs.setdefault(k, []).append(o),
            )
        engine._drain_inbox(block=False)
        plan = engine.scheduler.schedule()
        if plan.chunks:
            engine.step(plan)
        step += 1
        assert step < 2000
    assert engine.allocator.num_free == engine.num_blocks
    result = {}
    for k, os_ in outs.items():
        assert os_[-1].finished
        assert os_[-1].finish_reason == "length"
        result[k] = [t for o in os_ for t in o.token_ids]
    return result


@pytest.mark.parametrize("num_blocks", [200, 24])  # roomy pool, and one that forces preemption
def test_continuous_batching_matches_single_sequence(ours: Qwen3Model, num_blocks: int) -> None:
    work = _workload(10)
    engine = ContinuousBatchEngine(
        ours, _Tok(), max_model_len=64, max_num_seqs=6, max_num_batched_tokens=128,  # type: ignore[arg-type]
        block_size=4, num_blocks=num_blocks,
    )  # fmt: skip
    got = _drive(engine, work)
    if num_blocks == 24:
        assert engine.scheduler.num_preemptions > 0, "workload did not exercise preemption"
    for i, (_, prompt, mx) in enumerate(work):
        want = greedy_generate(ours, prompt, max_new_tokens=mx, stop_token_ids=[]).tokens
        assert got[f"r{i}"] == want, f"r{i}"


def test_cancel_frees_blocks(ours: Qwen3Model) -> None:
    engine = ContinuousBatchEngine(
        ours, _Tok(), max_model_len=64, max_num_seqs=4, block_size=4, num_blocks=40,  # type: ignore[arg-type]
    )  # fmt: skip
    outs: list[RequestOutput] = []
    req = Request("c", [1, 2, 3], SamplingParams(temperature=0, max_tokens=50, ignore_eos=True))
    engine.add_request(req, outs.append)
    engine._drain_inbox(block=False)
    for _ in range(3):
        engine.step(engine.scheduler.schedule())
    assert engine.allocator.num_used > 0
    engine.abort(req)
    engine._reap_cancelled()
    assert engine.allocator.num_used == 0
    assert outs[-1].finish_reason == "cancelled"
