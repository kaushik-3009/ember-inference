from __future__ import annotations

import pytest
import torch

from ember.sampling import SamplerState, SamplingParams, apply_repetition_penalty, sample

CPU = torch.device("cpu")


def _states(*params: SamplingParams) -> list[SamplerState]:
    return [SamplerState.create(p, CPU) for p in params]


def _draw(logits: torch.Tensor, params: SamplingParams, n: int) -> torch.Tensor:
    """n independent draws for one row, batched as n identical rows."""
    torch.manual_seed(1234)
    return sample(logits.expand(n, -1).clone(), _states(*([params] * n)))


def test_greedy_is_argmax() -> None:
    logits = torch.randn(4, 50, generator=torch.Generator().manual_seed(0))
    out = sample(logits, _states(*([SamplingParams(temperature=0)] * 4)))
    assert torch.equal(out, logits.argmax(-1))


def test_top_k_1_is_argmax_even_when_hot() -> None:
    logits = torch.randn(1, 50, generator=torch.Generator().manual_seed(0))
    out = _draw(logits[0], SamplingParams(temperature=5.0, top_k=1), 200)
    assert bool((out == logits.argmax()).all())


def test_top_k_restricts_support() -> None:
    logits = torch.linspace(0, 1, 30)
    out = _draw(logits, SamplingParams(temperature=3.0, top_k=4), 2000)
    assert set(out.tolist()) <= {29, 28, 27, 26}
    assert len(set(out.tolist())) == 4


def test_top_p_keeps_minimal_nucleus() -> None:
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    out = _draw(probs.log(), SamplingParams(temperature=1.0, top_p=0.8), 3000)
    # Mass before token 2 is 0.8 >= top_p, so the nucleus is {0, 1}.
    assert set(out.tolist()) == {0, 1}


def test_sampling_matches_softmax_distribution_chi_square() -> None:
    probs = torch.tensor([0.30, 0.20, 0.15, 0.12, 0.10, 0.07, 0.04, 0.02])
    n = 40_000
    out = _draw(probs.log(), SamplingParams(temperature=1.0), n)
    observed = torch.bincount(out, minlength=8).double()
    expected = probs.double() * n
    chi2 = float(((observed - expected) ** 2 / expected).sum())
    # Critical value of chi-square with 7 degrees of freedom at p = 0.001.
    assert chi2 < 24.32, chi2


def test_temperature_sharpens() -> None:
    logits = torch.tensor([1.0, 0.0, -1.0])
    hot = torch.bincount(_draw(logits, SamplingParams(temperature=2.0), 5000), minlength=3)
    cold = torch.bincount(_draw(logits, SamplingParams(temperature=0.3), 5000), minlength=3)
    assert cold[0] > hot[0]


def test_seeded_rows_independent_of_batch_composition() -> None:
    logits = torch.randn(3, 100, generator=torch.Generator().manual_seed(5))
    p = SamplingParams(temperature=1.0, seed=42)
    alone = [int(sample(logits[1:2], _states(p))[0]) for _ in range(1)]
    s = _states(SamplingParams(temperature=1.0), p, SamplingParams(temperature=0.7, top_k=5))
    batched = int(sample(logits, s)[1])
    assert batched == alone[0]


def test_repetition_penalty_matches_hf() -> None:
    hf = pytest.importorskip("transformers")
    logits = torch.randn(2, 40, generator=torch.Generator().manual_seed(3))
    seen = [[1, 5, 5, 7], [0, 39]]
    proc = hf.RepetitionPenaltyLogitsProcessor(penalty=1.3)
    want = torch.stack(
        [proc(torch.tensor([s]), logits[i : i + 1].clone())[0] for i, s in enumerate(seen)]
    )
    got = apply_repetition_penalty(logits, seen, torch.tensor([1.3, 1.3]))
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize(
    "kwargs",
    [{"temperature": -1}, {"top_k": -1}, {"top_p": 0}, {"top_p": 1.5}, {"max_tokens": 0}],
)
def test_invalid_params_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        SamplingParams(**kwargs)  # type: ignore[arg-type]
