"""Weight-only quantization (M6, ADR-0015): round trip error bounds and the CPU paths."""

from __future__ import annotations

import pytest
import torch

from ember.quant import qembedding, qlinear, quantize


def test_int8_round_trip_error_is_half_a_step() -> None:
    w = torch.randn(64, 256) * 0.05
    qw = quantize(w, 8)
    assert qw.q.dtype == torch.int8
    assert qw.shape == (64, 256)
    err = (qw.dequantize() - w).abs()
    assert bool((err <= qw.scale[:, None] / 2 + 1e-7).all())
    assert qw.nbytes() == 64 * 256 + 64 * 4


def test_int4_round_trip_error_is_half_a_step() -> None:
    w = torch.randn(32, 256) * 0.05
    qw = quantize(w, 4, group=64)
    assert qw.q.dtype == torch.uint8
    assert qw.q.shape == (32, 128)
    assert qw.shape == (32, 256)
    assert qw.scale.shape == (32, 4)
    deq = qw.dequantize()
    step = qw.scale.repeat_interleave(64, dim=1)
    assert bool(((deq - w).abs() <= step / 2 + 1e-7).all())
    with pytest.raises(ValueError, match="multiple"):
        quantize(torch.randn(4, 100), 4, group=64)


def test_extremes_are_exact() -> None:
    """The largest-magnitude value in each row (int8) or group (int4) is exactly representable."""
    w = torch.tensor([[0.5, -1.0, 0.25, 0.0], [3.0, 1.0, -2.0, 0.5]])
    assert torch.equal(quantize(w, 8).dequantize()[:, :2].abs().amax(1), w.abs().amax(1))
    d4 = quantize(w, 4, group=2).dequantize()
    assert torch.allclose(d4[0, 1], torch.tensor(-1.0))
    assert torch.allclose(d4[1, 0], torch.tensor(3.0))


def test_cpu_linear_and_embedding_use_the_dequantized_weight() -> None:
    w = torch.randn(10, 16)
    qw = quantize(w, 8)
    x = torch.randn(3, 16)
    torch.testing.assert_close(qlinear(x, qw), x @ qw.dequantize().T)
    ids = torch.tensor([3, 0, 9])
    torch.testing.assert_close(qembedding(ids, qw), qw.dequantize()[ids])


# ---- a whole model -----------------------------------------------------------------------------

transformers = pytest.importorskip("transformers")

from ember.engine.continuous import ContinuousBatchEngine  # noqa: E402
from ember.generate import greedy_generate  # noqa: E402
from ember.model.qwen3 import Qwen3Model  # noqa: E402
from ember.model.qwen3_5 import Qwen35Model  # noqa: E402
from ember.quant import QWeight, quantize_model  # noqa: E402
from tests.unit import test_qwen3_5_tiny  # noqa: E402
from tests.unit.test_continuous_engine import _drive, _Tok, _workload  # noqa: E402
from tests.unit.test_qwen3_tiny import tiny_dir  # noqa: E402

__all__ = ["tiny_dir"]


@pytest.fixture(scope="module")
def hybrid_dir(tmp_path_factory: pytest.TempPathFactory) -> object:
    return test_qwen3_5_tiny.make_tiny_dir(tmp_path_factory.mktemp("tiny_qwen3_5"))


@pytest.mark.parametrize("which", ["dense", "hybrid"])
@pytest.mark.parametrize("bits", [8, 4])
def test_quantized_model_is_close_and_serves_exactly(
    which: str, bits: int, tiny_dir: object, hybrid_dir: object
) -> None:
    """Every projection and the (tied) embedding become QWeights; logits stay close to the
    unquantized model; and continuous batching on the quantized model still reproduces
    single-sequence greedy decoding of that same model exactly (I10)."""
    cls, d = (Qwen3Model, tiny_dir) if which == "dense" else (Qwen35Model, hybrid_dir)
    ref = cls.from_pretrained(d, device="cpu", dtype=torch.float32)  # type: ignore[attr-defined]
    model = cls.from_pretrained(d, device="cpu", dtype=torch.float32)  # type: ignore[attr-defined]
    sizes = quantize_model(model, bits=bits, group=32)
    assert sizes["bytes_after"] < sizes["bytes_before"] / (3 if bits == 8 else 5)
    assert isinstance(model.w.embed, QWeight)
    assert model.w.lm_head is model.w.embed
    assert all(isinstance(lw.down_proj, QWeight) for lw in model.w.layers)
    ids = torch.tensor(test_qwen3_5_tiny._ids(20, 3))
    a = ref.forward(ids, ref.new_kv_cache(20), logits_for="all").log_softmax(-1)
    b = model.forward(ids, model.new_kv_cache(20), logits_for="all").log_softmax(-1)
    assert float((a - b).abs().max()) < (0.05 if bits == 8 else 0.5)
    work = _workload(6)
    engine = ContinuousBatchEngine(
        model, _Tok(), max_model_len=64, max_num_seqs=4, max_num_batched_tokens=16,
        block_size=4, num_blocks=40,
    )  # fmt: skip
    got = _drive(engine, work)
    for i, (_, prompt, mx) in enumerate(work):
        want = greedy_generate(model, prompt, max_new_tokens=mx, stop_token_ids=[]).tokens
        assert got[f"r{i}"] == want, f"r{i}"
