"""I10 on real weights for Qwen3.5 serving (M3.5c): the continuous-batching engine (paged KV for
the 6 attention layers + DeltaNet state slots for the 18 linear layers) must reproduce the HF
golden tokens for all 50 prompts, submitted at once.

- fp32 weights + fp32 KV, roomy pool: batched decode runs up to 16 sequences per step.
- fp32, tight pool (8 KV blocks = 128 tokens shared by 4 state slots; the longest case is 75
  tokens): forces preemption by recompute
  and slot reuse.
- Serving precision (fp16-stored weights + fp16 KV): ADR-0003 tie rule with a frozen budget.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch

from ember.engine.continuous import ContinuousBatchEngine
from ember.engine.types import Request, RequestOutput
from ember.sampling import SamplingParams
from tests.golden.test_qwen3_5_golden import CASES, META, TOLS, _loaded, _model

pytestmark = [pytest.mark.gpu, pytest.mark.weights]


@pytest.fixture(scope="module", autouse=True)
def _free_gpu_after_module() -> Iterator[None]:
    yield
    _loaded.clear()
    torch.cuda.empty_cache()


class _Tok:
    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return ""


def _run_all(
    weight_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    num_blocks: int,
    num_slots: int,
    max_model_len: int = 512,
    budget: int = 1024,
    **engine_kw: Any,
) -> tuple[dict[int, list[int]], ContinuousBatchEngine]:
    engine = ContinuousBatchEngine(
        _model(weight_dtype), _Tok(), max_model_len=max_model_len, max_num_seqs=16,  # type: ignore[arg-type]
        max_num_batched_tokens=budget, kv_dtype=kv_dtype, num_blocks=num_blocks,
        num_state_slots=num_slots, **engine_kw,
    )  # fmt: skip
    engine.debug_checks = True  # I1, I4 and I4b after every step
    outs: dict[int, list[RequestOutput]] = {}
    for c in CASES:
        params = SamplingParams(
            temperature=0, max_tokens=len(c["greedy"]) or int(META["max_new_tokens"]),
            ignore_eos=True,
        )  # fmt: skip
        engine.add_request(
            Request(str(c["index"]), list(c["prompt_ids"]), params),
            lambda o, i=c["index"]: outs.setdefault(i, []).append(o),
        )
    engine._drain_inbox(block=False)
    while engine.scheduler.has_work:
        engine.step(engine.scheduler.schedule())
    assert engine.slots is not None
    assert engine.slots.num_free == num_slots
    assert engine.allocator.num_free == num_blocks
    return {i: [t for o in os_ for t in o.token_ids] for i, os_ in outs.items()}, engine


TURN = 16  # golden tokens appended to make the follow-up prompt


def _run_turns(budget: int, group: int = 6) -> tuple[dict[int, list[int]], ContinuousBatchEngine]:
    """Prefix caching on real weights, like a conversation: per group of prompts, (1) the
    prompt, then (2) and (3) a follow-up prompt = prompt + the first TURN golden tokens, whose
    correct continuation is the rest of the golden output. (2) reuses (1)'s cached blocks
    (including generated ones) and snapshots its branch point; (3) restores DeltaNet state from
    a snapshot. Returns (3)'s tokens, prefixed with the TURN golden ones so they compare to HF."""
    engine = ContinuousBatchEngine(
        _model(torch.float32), _Tok(), max_model_len=512, max_num_seqs=16,  # type: ignore[arg-type]
        max_num_batched_tokens=budget, kv_dtype=torch.float32, num_blocks=200,
        num_state_slots=16, prefix_caching=True, num_prefix_snapshots=2 * group,
    )  # fmt: skip
    engine.debug_checks = True
    got: dict[int, list[int]] = {}
    for g in range(0, len(CASES), group):
        cases = CASES[g : g + group]
        for turn in range(3):
            outs: dict[int, list[RequestOutput]] = {}
            for c in cases:
                n = len(c["greedy"]) or int(META["max_new_tokens"])
                pre = list(c["greedy"][: min(TURN, n - 1)]) if turn else []
                params = SamplingParams(temperature=0, max_tokens=n - len(pre), ignore_eos=True)
                engine.add_request(
                    Request(f"{turn}-{c['index']}", list(c["prompt_ids"]) + pre, params),
                    lambda o, i=c["index"], d=outs: d.setdefault(i, []).append(o),
                )
            engine._drain_inbox(block=False)
            while engine.scheduler.has_work:
                engine.step(engine.scheduler.schedule())
        for c in cases:
            n = len(c["greedy"]) or int(META["max_new_tokens"])
            got[c["index"]] = list(c["greedy"][: min(TURN, n - 1)]) + [
                t for o in outs[c["index"]] for t in o.token_ids
            ]
    assert engine.allocator.num_free == 200
    return got, engine


def _divergences(got: dict[int, list[int]]) -> list[tuple[int, int, float | None]]:
    """(prompt, first differing step, HF top-1/top-2 margin there) for each mismatch."""
    out = []
    for c in CASES:
        a, b = got[c["index"]][: len(c["greedy"])], c["greedy"]
        j = next((k for k, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
        if j is None and len(a) != len(b):
            j = min(len(a), len(b))
        if j is not None:
            m = c["top2_margin"][j] if j < len(c["top2_margin"]) else None
            out.append((c["index"], j, m))
    return out


def _check(name: str, got: dict[int, list[int]], tol: dict[str, Any], engine: Any) -> None:
    div = _divergences(got)
    exempt = [d for d in div if d[2] is not None and d[2] < TOLS["tie_margin"]]
    hard = [d for d in div if d not in exempt]
    print(f"\n{name}: {len(CASES) - len(div)}/{len(CASES)} exact, {len(exempt)} tie exemptions"
          f" {exempt}, {len(hard)} failures {hard}; preemptions"
          f" {engine.scheduler.num_preemptions}")  # fmt: skip
    assert not hard, f"divergence at a non-tie position: {hard}"
    assert len(exempt) <= tol["max_tie_exemptions"], exempt


@pytest.mark.parametrize(
    ("num_blocks", "num_slots", "max_len", "budget"),
    [(200, 16, 512, 1024), (8, 4, 96, 1024), (200, 16, 512, 37)],
    ids=["roomy", "tight-pool", "chunked-prefill"],
)  # budget 37: prompts split into odd-sized chunks next to decode rows (M5)
def test_engine_fp32_reproduces_golden(
    num_blocks: int, num_slots: int, max_len: int, budget: int
) -> None:
    got, engine = _run_all(torch.float32, torch.float32, num_blocks, num_slots, max_len, budget)
    if num_blocks == 8:
        assert engine.scheduler.num_preemptions > 0, "tight pool did not preempt"
    if budget < max_len:
        assert engine.metrics.chunked_prefill_steps_total > 0, "no prompt was chunked"
    _check(f"fp32 {num_blocks} blocks/{num_slots} slots/budget {budget}", got,
           TOLS["paged_fp32"], engine)  # fmt: skip


@pytest.mark.parametrize("budget", [1024, 37], ids=["whole-prompts", "chunked-prefill"])
def test_engine_fp32_swap_preemption_reproduces_golden(budget: int) -> None:
    """M5d on real weights: the tight pool preempts, victims' KV and DeltaNet state go to host
    memory and come back, and every prompt still matches HF."""
    got, engine = _run_all(torch.float32, torch.float32, 8, 4, 96, budget,
                           preemption_mode="swap", swap_space_bytes=256 * 2**20)  # fmt: skip
    sch = engine.scheduler
    assert sch.num_swap_outs > 0, "tight pool did not swap"
    assert sch.num_swap_ins == sch.num_swap_outs
    print(f"\nswap: {sch.num_swap_outs} swap-outs of {sch.num_preemptions} preemptions")
    _check(f"fp32 swap preemption, budget {budget}", got, TOLS["paged_fp32"], engine)


@pytest.mark.parametrize("budget", [1024, 37], ids=["whole-prompts", "chunked-prefill"])
def test_engine_fp32_prefix_cache_reproduces_golden(budget: int) -> None:
    """Follow-up turns reuse cached KV blocks and restore DeltaNet state snapshots (taken
    mid-prefill) on real weights, and must still match HF."""
    got, engine = _run_turns(budget)
    sch = engine.scheduler
    assert sch.num_hit_tokens > 0, "no follow-up turn hit the prefix cache"
    assert sch.snapshots is not None
    print(f"\nprefix cache: {sch.num_hit_tokens}/{sch.num_query_tokens} tokens hit")
    _check(f"fp32 prefix cache, turn 3, budget {budget}", got, TOLS["paged_fp32"], engine)


@pytest.mark.parametrize(
    ("num_blocks", "num_slots", "max_len"), [(200, 16, 512), (8, 4, 96)],
    ids=["roomy", "tight-pool"],
)  # fmt: skip
def test_engine_fp32_speculative_reproduces_golden(
    num_blocks: int, num_slots: int, max_len: int
) -> None:
    """M6 on real weights: prompt-lookup drafts verified with logits at every draft position,
    DeltaNet rolled back to the accepted prefix, and every prompt still matches HF."""
    got, engine = _run_all(torch.float32, torch.float32, num_blocks, num_slots, max_len,
                           speculative="ngram", num_speculative_tokens=4)  # fmt: skip
    m = engine.metrics
    assert m.spec_verify_chunks_total > 0, "no drafts were verified"
    print(f"\nspec: {m.spec_accepted_tokens_total}/{m.spec_draft_tokens_total} drafts accepted"
          f" over {m.spec_verify_chunks_total} verify chunks")  # fmt: skip
    _check(f"fp32 speculative {num_blocks} blocks", got, TOLS["paged_fp32"], engine)


def test_engine_serving_precision_within_tie_budget() -> None:
    got, engine = _run_all(torch.float16, torch.float16, 200, 16)
    _check("W16A32 + fp16 KV", got, TOLS["paged_w16a32_fp16kv"], engine)
