"""I10 on real weights for the M3 engine: continuous batching over the paged KV cache must
reproduce the single-sequence golden tokens.

- fp32 KV: exact, 50/50 prompts (ADR-0003 fp32 gate).
- fp16 KV: the fp16 gate. A divergence is exempt only where the fp32 reference's top-1/top-2
  margin is below 0.05; exemptions are counted against a frozen budget (tolerances.toml).

All 50 requests are submitted at once, so the engine runs them with continuous batching,
mixed prefill + decode steps and (if the pool fills) preemption.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest
import torch

from ember.engine.continuous import ContinuousBatchEngine
from ember.engine.types import Request, RequestOutput
from ember.sampling import SamplingParams
from tests.golden.test_qwen3_golden import CASES, META, MODEL_DIR, model

pytestmark = [pytest.mark.gpu, pytest.mark.weights]

__all__ = ["model"]
# Exactness tests use a fixed KV pool, not one sized from free VRAM: on a 4 GB card shared with
# the desktop, what is free depends on other apps and on earlier tests, and an auto-sized pool
# came out at 0 blocks (EVIDENCE E-18). 64 blocks hold the 16 longest cases at once (60), so
# nothing is preempted. Auto-sizing keeps its own test ("pool-from-vram").
GOLDEN_POOL_BLOCKS = 64
TOL = tomllib.loads((Path(__file__).parent / "tolerances.toml").read_text())["qwen3-0_6b"]


class _Tok:
    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return ""


def _run_all(
    model: Any, kv_dtype: torch.dtype, num_blocks: int | None = None, **engine_kw: Any
) -> tuple[dict[int, list[int]], int]:
    engine = ContinuousBatchEngine(
        model, _Tok(), max_model_len=512, max_num_seqs=16, max_num_batched_tokens=1024,  # type: ignore[arg-type]
        kv_dtype=kv_dtype, num_blocks=num_blocks, **engine_kw,
    )  # fmt: skip
    engine.debug_checks = True
    outs: dict[int, list[RequestOutput]] = {}
    n = int(META["max_new_tokens"])
    for c in CASES:
        # ignore_eos + max_tokens = fixture length: compare exactly the tokens HF produced.
        params = SamplingParams(temperature=0, max_tokens=len(c["greedy"]) or n, ignore_eos=True)
        engine.add_request(
            Request(str(c["index"]), list(c["prompt_ids"]), params),
            lambda o, i=c["index"]: outs.setdefault(i, []).append(o),
        )
    engine._drain_inbox(block=False)
    while engine.scheduler.has_work:
        engine.step(engine.scheduler.schedule())
    preemptions = engine.scheduler.num_preemptions
    del engine
    torch.cuda.empty_cache()
    return {i: [t for o in os_ for t in o.token_ids] for i, os_ in outs.items()}, preemptions


def _first_diff(a: list[int], b: list[int]) -> int | None:
    for j, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return j
    return None if len(a) == len(b) else min(len(a), len(b))


@pytest.mark.parametrize("spec", [None, "ngram"], ids=["plain", "speculative"])
@pytest.mark.parametrize("num_blocks", [None, 40], ids=["pool-from-vram", "tight-pool"])
def test_paged_engine_fp32_kv_reproduces_golden_exactly(
    model: object, num_blocks: int | None, spec: str | None
) -> None:
    """The tight pool (40 blocks = 640 tokens for 16 running sequences) forces preemption, so
    some sequences are recomputed from scratch mid-generation. "speculative": prompt-lookup
    drafts verified as decode-kernel rows (M6, ADR-0014)."""
    assert MODEL_DIR.exists()
    got, preemptions = _run_all(model, torch.float32, num_blocks, speculative=spec)
    if num_blocks is not None:
        assert preemptions > 0, "tight pool did not preempt"
    failures = []
    for c in CASES:
        # A golden case that ended on EOS has fewer tokens; ignore_eos makes us continue past it,
        # so compare the fixture's prefix only.
        j = _first_diff(got[c["index"]][: len(c["greedy"])], c["greedy"])
        if j is not None:
            m = c["top2_margin"][j] if j < len(c["top2_margin"]) else None
            failures.append(f"prompt {c['index']}: diff at step {j}, HF top-2 margin {m}")
    print(f"fp32 KV: {len(CASES) - len(failures)}/{len(CASES)} exact, {preemptions} preemptions")
    assert not failures, "\n".join(failures)


def test_paged_engine_fp16_kv_within_tie_budget(model: object) -> None:
    got, _ = _run_all(model, torch.float16, GOLDEN_POOL_BLOCKS)
    exempt, failures = [], []
    for c in CASES:
        j = _first_diff(got[c["index"]][: len(c["greedy"])], c["greedy"])
        if j is None:
            continue
        m = c["top2_margin"][j]
        (exempt if m < TOL["tie_margin"] else failures).append(
            f"prompt {c['index']}: diff at step {j}, HF top-2 margin {m:.4f}"
        )
    print(f"fp16 KV: {len(CASES) - len(exempt) - len(failures)}/{len(CASES)} exact; exempt:")
    print("\n".join(exempt) or "  none")
    assert not failures, "divergence at a non-tie position:\n" + "\n".join(failures)
    assert len(exempt) <= TOL["fp16_kv"]["max_tie_exemptions"], "\n".join(exempt)
