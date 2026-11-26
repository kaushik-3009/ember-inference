"""Prefix caching (M5, ADR-0012) must not change what a request generates (I10): with shared
system prompts, repeated prompts, chunked prefill and preemption, every request's greedy output
equals running it alone. Tiny random models, CPU, fp32: dense Qwen3 (KV blocks only) and hybrid
Qwen3.5 (KV blocks + DeltaNet state snapshots taken mid-prefill and restored on a hit)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForCausalLM"):
    pytest.skip("transformers without Qwen3.5", allow_module_level=True)

from ember.engine.continuous import ContinuousBatchEngine  # noqa: E402
from ember.generate import greedy_generate  # noqa: E402
from ember.model.qwen3 import Qwen3Model  # noqa: E402
from ember.model.qwen3_5 import Qwen35Model  # noqa: E402
from tests.unit.test_continuous_engine import _drive, _Tok  # noqa: E402
from tests.unit.test_qwen3_5_tiny import tiny_dir as tiny35_dir  # noqa: E402
from tests.unit.test_qwen3_tiny import VOCAB, tiny_dir  # noqa: E402

__all__ = ["tiny35_dir", "tiny_dir"]
BS = 4


@pytest.fixture(scope="module")
def dense(tiny_dir: Path) -> Qwen3Model:
    return Qwen3Model.from_pretrained(tiny_dir, device="cpu", dtype=torch.float32)


@pytest.fixture(scope="module")
def hybrid(tiny35_dir: Path) -> Qwen35Model:
    return Qwen35Model.from_pretrained(tiny35_dir, device="cpu", dtype=torch.float32)


def _shared_workload(n: int) -> list[tuple[int, list[int], int]]:
    """(arrival step, prompt, max_tokens): two "system prompts" (13 and 22 tokens) with short
    random questions, some prompts repeated exactly, one with no shared prefix."""
    g = torch.Generator().manual_seed(5)

    def rand(k: int) -> list[int]:
        return torch.randint(0, VOCAB - 1, (k,), generator=g).tolist()

    systems = [rand(13), rand(22)]
    out: list[tuple[int, list[int], int]] = []
    for i in range(n):
        if i % 5 == 4:
            prompt = list(out[i - 2][1])  # an exact repeat
        elif i % 7 == 6:
            prompt = rand(9)
        else:
            prompt = systems[i % 2] + rand(1 + i % 6)
        out.append((3 * i, prompt, 4 + i % 5))
    return out


CASES = pytest.mark.parametrize(
    ("num_blocks", "budget"),
    [(200, 128), (200, 7), (24, 128)],
    ids=["roomy", "chunked", "tight-kv-preempts"],
)


def _check(model: Qwen3Model | Qwen35Model, engine: ContinuousBatchEngine) -> None:
    work = _shared_workload(14)
    got = _drive(engine, work)
    sch = engine.scheduler
    assert sch.prefix_caching
    assert sch.num_hit_tokens > 0, "nothing was reused"
    engine._update_gauges()  # the engine thread does this every step; _drive does not
    assert engine.metrics.prefix_cache_hit_tokens_total == sch.num_hit_tokens
    for i, (_, prompt, mx) in enumerate(work):
        want = greedy_generate(model, prompt, max_new_tokens=mx, stop_token_ids=[]).tokens
        assert got[f"r{i}"] == want, f"r{i}"


@CASES
def test_dense_prefix_cache_matches_single_sequence(
    dense: Qwen3Model, num_blocks: int, budget: int
) -> None:
    engine = ContinuousBatchEngine(
        dense, _Tok(), max_model_len=64, max_num_seqs=6, max_num_batched_tokens=budget,  # type: ignore[arg-type]
        block_size=BS, num_blocks=num_blocks, prefix_caching=True,
    )  # fmt: skip
    _check(dense, engine)


@CASES
def test_hybrid_prefix_cache_matches_single_sequence(
    hybrid: Qwen35Model, num_blocks: int, budget: int
) -> None:
    engine = ContinuousBatchEngine(
        hybrid, _Tok(), max_model_len=64, max_num_seqs=6, max_num_batched_tokens=budget,  # type: ignore[arg-type]
        block_size=BS, num_blocks=num_blocks, prefix_caching=True, num_prefix_snapshots=3,
    )  # fmt: skip
    assert engine.states is not None
    engine.states.recurrent[engine.num_state_slots :].normal_()  # snapshots start as garbage
    _check(hybrid, engine)
    snaps = engine.scheduler.snapshots
    assert snaps is not None
    assert len(snaps) > 0
    snaps.check()


def test_prefix_caching_off_by_default(hybrid: Qwen35Model) -> None:
    engine = ContinuousBatchEngine(
        hybrid, _Tok(), max_model_len=64, max_num_seqs=4, block_size=BS, num_blocks=40,  # type: ignore[arg-type]
    )  # fmt: skip
    assert not engine.prefix_caching
    assert engine.num_prefix_snapshots == 0
