"""Padded static batching must give the same results as running each sequence alone (I10)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

from ember.generate import greedy_generate, greedy_generate_static_batch  # noqa: E402
from ember.model.qwen3 import Qwen3Model  # noqa: E402
from tests.unit.test_qwen3_tiny import VOCAB, tiny_dir  # noqa: E402

__all__ = ["tiny_dir"]


@pytest.fixture(scope="module")
def ours(tiny_dir: Path) -> Qwen3Model:
    return Qwen3Model.from_pretrained(tiny_dir, device="cpu", dtype=torch.float32)


def _prompts(n: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(7)
    lens = [1, 5, 17, 3, 30, 9, 2, 12][:n]
    return [torch.randint(0, VOCAB - 1, (k,), generator=g).tolist() for k in lens]


def test_batched_prefill_logits_match_single(ours: Qwen3Model) -> None:
    prompts = _prompts(8)
    kv = ours.new_batched_kv_cache(len(prompts), 64)
    ids = torch.zeros(len(prompts), max(map(len, prompts)), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, : len(p)] = torch.tensor(p)
    got = ours.forward_batch(ids, torch.tensor([len(p) for p in prompts]), kv)
    for i, p in enumerate(prompts):
        want = ours.forward(torch.tensor(p), ours.new_kv_cache(64))[0]
        torch.testing.assert_close(got[i], want, rtol=0, atol=1e-5)


def test_static_batch_greedy_matches_single(ours: Qwen3Model) -> None:
    prompts = _prompts(8)
    batched = greedy_generate_static_batch(
        ours, prompts, max_new_tokens=15, stop_token_ids=[VOCAB - 1]
    )
    for p, r in zip(prompts, batched, strict=True):
        single = greedy_generate(ours, p, max_new_tokens=15, stop_token_ids=[VOCAB - 1])
        assert r.tokens == single.tokens
        assert r.finish_reason == single.finish_reason


def test_engine_mixed_max_tokens_stays_within_slab(ours: Qwen3Model) -> None:
    """Regression: the longest prompt with the smallest max_tokens finishes first; it must stop
    advancing, or its KV length outgrows the slab (sized max(prompt + max_tokens))."""
    from ember.engine.static import StaticBatchEngine
    from ember.engine.types import Request, RequestOutput
    from ember.sampling import SamplingParams

    class _Tok:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(65 + i % 26) for i in ids)

    engine = StaticBatchEngine(ours, _Tok(), max_batch_size=4, memory_budget_bytes=1 << 28)  # type: ignore[arg-type]
    outs: dict[str, list[RequestOutput]] = {}
    batch = []
    for rid, plen, mt in (("long-short", 30, 2), ("short-long", 3, 25), ("mid", 10, 9)):
        req = Request(
            rid,
            list(range(1, plen + 1)),
            SamplingParams(temperature=0, max_tokens=mt, ignore_eos=True),
        )
        batch.append((req, lambda o, rid=rid: outs.setdefault(rid, []).append(o)))
    engine._run_batch(batch)  # synchronous; raises on an out-of-slab write
    for rid, _, mt in (("long-short", 30, 2), ("short-long", 3, 25), ("mid", 10, 9)):
        assert outs[rid][-1].finish_reason == "length"
        assert outs[rid][-1].completion_tokens == mt


def test_rows_that_stop_early_do_not_disturb_others(ours: Qwen3Model) -> None:
    """Choose a stop token that one row emits early; the other rows must be unaffected."""
    prompts = _prompts(4)
    free = greedy_generate_static_batch(ours, prompts, max_new_tokens=12, stop_token_ids=[])
    stopper = free[0].tokens[2]
    stopped = greedy_generate_static_batch(
        ours, prompts, max_new_tokens=12, stop_token_ids=[stopper]
    )
    for f, s in zip(free, stopped, strict=True):
        if stopper in f.tokens:
            cut = f.tokens.index(stopper) + 1
            assert s.tokens == f.tokens[:cut]
            assert s.finish_reason == "stop"
        else:
            assert s.tokens == f.tokens
