"""M6 speculative decoding (ADR-0014): prompt-lookup drafts verified in one step must not change
what a greedy request generates (I10), on a dense and on a hybrid model, with preemption,
chunked prefill and swap in the mix."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

from ember.engine.continuous import ContinuousBatchEngine  # noqa: E402
from ember.generate import greedy_generate  # noqa: E402
from ember.model.qwen3 import Qwen3Model  # noqa: E402
from ember.model.qwen3_5 import Qwen35Model  # noqa: E402
from ember.spec.ngram import propose  # noqa: E402
from tests.unit import test_qwen3_5_tiny, test_qwen3_tiny  # noqa: E402
from tests.unit.test_continuous_engine import _drive, _Tok  # noqa: E402
from tests.unit.test_qwen3_tiny import tiny_dir  # noqa: E402

__all__ = ["tiny_dir"]


@pytest.fixture(scope="module")
def dense(tiny_dir: Path) -> Qwen3Model:
    return Qwen3Model.from_pretrained(tiny_dir, device="cpu", dtype=torch.float32)


@pytest.fixture(scope="module")
def hybrid(tmp_path_factory: pytest.TempPathFactory) -> Qwen35Model:
    d = test_qwen3_5_tiny.make_tiny_dir(tmp_path_factory.mktemp("tiny_qwen3_5"))
    return Qwen35Model.from_pretrained(d, device="cpu", dtype=torch.float32)


# ---- the drafter -------------------------------------------------------------------------------


def test_propose_continues_the_latest_earlier_match() -> None:
    # suffix [7, 8] last occurred at index 4 (and earlier at 0): the latest match wins
    assert propose([7, 8, 1, 2, 7, 8, 3, 4, 7, 8], k=3) == [3, 4, 7]


def test_propose_prefers_longer_ngrams() -> None:
    # 1-gram [5] matches at index 3 (-> 9), but the 2-gram [4, 5] matches at index 0 (-> 6)
    assert propose([4, 5, 6, 5, 9, 4, 5], k=2) == [6, 5]


def test_propose_edge_cases() -> None:
    assert propose([], k=4) == []
    assert propose([1], k=4) == []
    assert propose([1, 2, 3], k=4) == []  # no repeat
    assert propose([1, 2, 1], k=0) == []
    assert propose([1, 2, 1], k=4) == [2, 1]  # truncated at the end of the context
    assert propose([3, 3, 3, 3], k=2) == [3]  # the 3-gram match at 0 continues with one token


# ---- engine exactness --------------------------------------------------------------------------


def _rep_workload(n: int, vocab: int) -> list[tuple[int, list[int], int]]:
    """(arrival step, prompt, max_tokens): prompts built from a repeated motif so prompt lookup
    proposes drafts; a random tiny model's greedy output also tends to loop."""
    g = torch.Generator().manual_seed(5)
    out = []
    for i in range(n):
        motif = torch.randint(
            0, vocab - 1, (int(torch.randint(2, 6, (1,), generator=g)),), generator=g
        )
        reps = int(torch.randint(2, 4, (1,), generator=g))
        prompt = motif.repeat(reps).tolist()[:24]
        out.append((2 * i, prompt, int(torch.randint(8, 30, (1,), generator=g))))
    return out


CASES = pytest.mark.parametrize(
    ("num_blocks", "budget", "k"),
    [(200, 128, 4), (200, 128, 1), (17, 128, 4), (200, 7, 4), (17, 7, 3)],
    ids=["roomy", "k1", "tight-kv-preempts", "chunked", "chunked-preempts"],
)


def _check(engine: ContinuousBatchEngine, model: Qwen3Model | Qwen35Model, work: list) -> None:  # type: ignore[type-arg]
    got = _drive(engine, work)
    m = engine.metrics
    assert m.spec_verify_chunks_total > 0, "no drafts were verified"
    assert 0 < m.spec_accepted_tokens_total <= m.spec_draft_tokens_total
    for i, (_, prompt, mx) in enumerate(work):
        want = greedy_generate(model, prompt, max_new_tokens=mx, stop_token_ids=[]).tokens
        assert got[f"r{i}"] == want, f"r{i}"


@CASES
def test_spec_dense_matches_single_sequence(
    dense: Qwen3Model, num_blocks: int, budget: int, k: int
) -> None:
    model = dense
    engine = ContinuousBatchEngine(
        model, _Tok(), max_model_len=64, max_num_seqs=6, max_num_batched_tokens=budget,  # type: ignore[arg-type]
        block_size=4, num_blocks=num_blocks, speculative="ngram", num_speculative_tokens=k,
    )  # fmt: skip
    _check(engine, model, _rep_workload(10, test_qwen3_tiny.VOCAB))


@CASES
def test_spec_hybrid_matches_single_sequence(
    hybrid: Qwen35Model, num_blocks: int, budget: int, k: int
) -> None:
    """The verify chunk runs DeltaNet on a copy of the state; only the accepted prefix is
    replayed into the slot (ADR-0014 section 3), so a rejected draft leaves no trace."""
    model = hybrid
    engine = ContinuousBatchEngine(
        model, _Tok(), max_model_len=64, max_num_seqs=6, max_num_batched_tokens=budget,  # type: ignore[arg-type]
        block_size=4, num_blocks=num_blocks, speculative="ngram", num_speculative_tokens=k,
    )  # fmt: skip
    _check(engine, model, _rep_workload(10, test_qwen3_5_tiny.VOCAB))
    if num_blocks == 17:
        assert engine.scheduler.num_preemptions > 0


def test_spec_hybrid_with_swap_and_prefix_caching(hybrid: Qwen35Model) -> None:
    model = hybrid
    per_seq = model.state_slot_bytes + 16 * model.paged_kv_block_bytes(4, torch.float32)
    engine = ContinuousBatchEngine(
        model, _Tok(), max_model_len=64, max_num_seqs=6, max_num_batched_tokens=128,  # type: ignore[arg-type]
        block_size=4, num_blocks=24, preemption_mode="swap", swap_space_bytes=4 * per_seq,
        prefix_caching=True, speculative="ngram",
    )  # fmt: skip
    _check(engine, model, _rep_workload(10, test_qwen3_5_tiny.VOCAB))
