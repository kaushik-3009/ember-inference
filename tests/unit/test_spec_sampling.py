"""M6b: speculative rejection sampling must leave the output distribution unchanged.

Chi-squared goodness-of-fit against the exact target distribution, with fixed seeds (so the
tests are deterministic) and a negative control showing the test has the power to catch a
verifier that is wrong."""

from __future__ import annotations

import torch

from ember.sampling import SamplingParams, target_probs
from ember.spec.verify import leading_accepts, rejection_sample


def chi2_pvalue(observed: list[int], expected: list[float]) -> float:
    """Pearson chi-squared goodness of fit; categories with expected count < 5 are pooled."""
    obs, exp, po, pe = [], [], 0, 0.0
    for o, e in zip(observed, expected, strict=True):
        if e >= 5:
            obs.append(o)
            exp.append(e)
        else:
            po, pe = po + o, pe + e
    if pe > 0:
        obs.append(po)
        exp.append(pe)
    stat = sum((o - e) ** 2 / e for o, e in zip(obs, exp, strict=True))
    df = len(obs) - 1
    # survival function of chi2(df) = regularized upper incomplete gamma Q(df/2, stat/2)
    return float(torch.special.gammaincc(torch.tensor(df / 2), torch.tensor(stat / 2)))


def _emit(
    probs: torch.Tensor, drafts: list[int], n: int, always_accept: bool = False
) -> list[list[int]]:
    """Run n independent verifications of `drafts` against per-position target `probs`
    ([k + 1, V]), batched; returns the emitted tokens of each."""
    k = len(drafts)
    big = probs.repeat(n, 1)
    draft = torch.tensor([*drafts, -1] * n)
    out = rejection_sample(big, draft).tolist()
    flags, toks = out[: n * (k + 1)], out[n * (k + 1) :]
    res = []
    for i in range(n):
        f = flags[i * (k + 1) : (i + 1) * (k + 1)]
        a = k if always_accept else leading_accepts(f[:k])
        res.append([*drafts[:a], toks[i * (k + 1) + a]])
    return res


P = torch.tensor(
    [
        [0.40, 0.25, 0.15, 0.10, 0.06, 0.04],  # position 0; the draft (2) is a minority token
        [0.05, 0.50, 0.20, 0.10, 0.10, 0.05],  # position 1; the draft (1) is the mode
        [0.30, 0.10, 0.10, 0.20, 0.20, 0.10],  # bonus position
    ]
)
DRAFTS = [2, 1]
N = 40_000


def test_first_token_is_distributed_as_the_target() -> None:
    torch.manual_seed(0)
    out = _emit(P, DRAFTS, N)
    counts = [sum(1 for o in out if o[0] == t) for t in range(6)]
    assert chi2_pvalue(counts, [N * float(p) for p in P[0]]) > 1e-3


def test_later_tokens_follow_the_target_given_the_accepted_prefix() -> None:
    """Given the first emitted token is the draft, the second must follow P[1]; given both
    drafts were emitted, the bonus token must follow P[2]."""
    torch.manual_seed(1)
    out = _emit(P, DRAFTS, N)
    second = [o[1] for o in out if len(o) >= 2]
    c2 = [second.count(t) for t in range(6)]
    assert chi2_pvalue(c2, [len(second) * float(p) for p in P[1]]) > 1e-3
    third = [o[2] for o in out if len(o) == 3]
    c3 = [third.count(t) for t in range(6)]
    assert chi2_pvalue(c3, [len(third) * float(p) for p in P[2]]) > 1e-3
    # acceptance rates match p(draft): P[0][2] = 0.15, then P[1][1] = 0.5
    assert abs(len(second) / N - 0.15) < 0.01
    assert abs(len(third) / len(second) - 0.5) < 0.03


def test_chi2_catches_a_wrong_verifier() -> None:
    """Negative control: always accepting the draft makes token 0 the draft every time."""
    torch.manual_seed(2)
    out = _emit(P, DRAFTS, 4000, always_accept=True)
    counts = [sum(1 for o in out if o[0] == t) for t in range(6)]
    assert chi2_pvalue(counts, [4000 * float(p) for p in P[0]]) < 1e-6


def test_certain_draft_is_always_accepted() -> None:
    p = torch.tensor([[0.0, 1.0, 0.0], [0.2, 0.3, 0.5]])
    torch.manual_seed(3)
    assert all(o[0] == 1 and len(o) == 2 for o in _emit(p, [1], 500))


def test_target_probs_matches_the_sampler() -> None:
    """target_probs is the distribution sample() draws from: same top-k/top-p support, and
    sampling frequencies agree with it."""
    from ember.sampling import SamplerState, sample

    torch.manual_seed(4)
    logits = torch.randn(1, 12) * 2
    params = SamplingParams(temperature=0.7, top_k=6, top_p=0.9)
    p = target_probs(logits, [params])[0]
    assert abs(float(p.sum()) - 1) < 1e-5
    assert int((p > 0).sum()) <= 6
    st = [SamplerState.create(params, torch.device("cpu"))] * 20_000
    got = sample(logits.repeat(20_000, 1), st).tolist()
    counts = [got.count(t) for t in range(12)]
    assert all(counts[t] == 0 for t in range(12) if p[t] == 0)
    assert chi2_pvalue(counts, [20_000 * float(x) for x in p]) > 1e-3
    greedy = target_probs(logits, [SamplingParams(temperature=0)])[0]
    assert float(greedy[int(logits.argmax())]) == 1.0


# ---- through the engine ----------------------------------------------------------------------

import pytest  # noqa: E402

transformers = pytest.importorskip("transformers")

from ember.engine.continuous import ContinuousBatchEngine  # noqa: E402
from ember.engine.types import Request, RequestOutput  # noqa: E402
from ember.model.qwen3 import Qwen3Model  # noqa: E402
from ember.model.qwen3_5 import Qwen35Model  # noqa: E402
from tests.unit import test_qwen3_5_tiny  # noqa: E402
from tests.unit.test_continuous_engine import _Tok  # noqa: E402
from tests.unit.test_qwen3_tiny import tiny_dir  # noqa: E402

__all__ = ["tiny_dir"]


@pytest.fixture(scope="module")
def dense(tiny_dir: object) -> Qwen3Model:
    return Qwen3Model.from_pretrained(tiny_dir, device="cpu", dtype=torch.float32)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def hybrid(tmp_path_factory: pytest.TempPathFactory) -> Qwen35Model:
    d = test_qwen3_5_tiny.make_tiny_dir(tmp_path_factory.mktemp("tiny_qwen3_5"))
    return Qwen35Model.from_pretrained(d, device="cpu", dtype=torch.float32)


def _probs_at(
    model: Qwen3Model | Qwen35Model, ids: list[int], params: SamplingParams
) -> torch.Tensor:
    """Target distributions for the next token after each of the last 3 positions of ids."""
    kv = model.new_kv_cache(len(ids))
    logits = model.forward(torch.tensor(ids), kv, logits_for="all")
    return target_probs(logits[-3:].float(), [params] * 3)


@pytest.mark.parametrize("which", ["dense", "hybrid"])
def test_engine_speculative_sampling_preserves_the_distribution(
    which: str, request: pytest.FixtureRequest
) -> None:
    """3000 sampled requests (temperature 1, top-k 3, 3 tokens each) through the engine with a
    draft proposed at the second token; the empirical distribution of the 3-token outputs must
    fit the exact target probabilities, computed per output from a full forward pass."""
    model = request.getfixturevalue(which)
    torch.manual_seed(7)
    prompt = [11, 42, 7, 11, 42, 7, 11]
    params = SamplingParams(temperature=1.0, top_k=3, max_tokens=3, ignore_eos=True)
    # Draft the target's 2nd choice after the most likely first token: often accepted, often not.
    kv = model.new_kv_cache(len(prompt) + 2)
    p0 = target_probs(model.forward(torch.tensor(prompt), kv)[-1:].float(), [params])[0]
    t1 = int(p0.argmax())
    p1 = target_probs(model.forward(torch.tensor([t1]), kv)[-1:].float(), [params])[0]
    draft = int(p1.topk(2).indices[1])
    engine = ContinuousBatchEngine(
        model, _Tok(), max_model_len=32, max_num_seqs=128, max_num_batched_tokens=1024,  # type: ignore[arg-type]
        block_size=4, num_blocks=128 * 3 + 1, speculative="ngram",
    )  # fmt: skip
    engine.scheduler.drafter = lambda ss: [draft] if ss.payload.n_generated == 1 else []
    n = 3000
    outs: dict[int, list[int]] = {}

    def sink(o: RequestOutput, i: int) -> None:
        outs.setdefault(i, []).extend(o.token_ids)

    for i in range(n):
        engine.add_request(Request(f"s{i}", prompt, params), lambda o, i=i: sink(o, i))
    engine._drain_inbox(block=False)
    while engine.scheduler.has_work:
        engine.step(engine.scheduler.schedule())
    m = engine.metrics
    assert 0 < m.spec_accepted_tokens_total < m.spec_draft_tokens_total, "need accepts and rejects"
    seen: dict[tuple[int, ...], int] = {}
    for toks in outs.values():
        assert len(toks) == 3
        seen[tuple(toks)] = seen.get(tuple(toks), 0) + 1
    observed, expected = [], []
    for tri, c in seen.items():
        p = _probs_at(model, prompt + list(tri[:2]), params)
        observed.append(c)
        expected.append(n * float(p[0, tri[0]] * p[1, tri[1]] * p[2, tri[2]]))
    rest = n - sum(expected)  # mass of outputs never observed
    observed.append(0)
    expected.append(max(rest, 0.0))
    pv = chi2_pvalue(observed, expected)
    print(f"\n{which}: {len(seen)} distinct outputs, accepted {m.spec_accepted_tokens_total}"
          f"/{m.spec_draft_tokens_total} drafts, chi2 p = {pv:.3f}")  # fmt: skip
    assert pv > 1e-3
