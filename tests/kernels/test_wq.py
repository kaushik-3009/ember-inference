"""Quantized linear kernels (M6, ADR-0015) vs an fp64 reference on the dequantized weights."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from ember.kernels.layout import to_kmajor  # noqa: E402
from ember.kernels.w16a32 import TileConfig  # noqa: E402
from ember.kernels.wq import wq_linear  # noqa: E402
from ember.quant import QWeight, quantize  # noqa: E402

SHAPES = [  # (M, N, K): decode, verify and prefill shapes of Qwen3.5-0.8B, plus ragged edges
    (1, 2048, 1024), (5, 1024, 1024), (16, 3584, 1024), (13, 1024, 3584),
    (130, 1024, 2048), (520, 3584, 1024), (3, 1000, 1024), (1, 248320, 1024), (40, 248320, 1024),
]  # fmt: skip


def _q(w: torch.Tensor, bits: int) -> QWeight:
    qw = quantize(w, bits)
    if bits == 8:
        qw.q = to_kmajor(qw.q)
    return qw


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize(("m", "n", "k"), SHAPES)
@pytest.mark.parametrize("bias", [False, True])
def test_matches_fp64(bits: int, m: int, n: int, k: int, bias: bool) -> None:
    g = torch.Generator(device="cuda").manual_seed(m * 7 + n + k)
    x = torch.randn(m, k, device="cuda", generator=g)
    w = _q(torch.randn(n, k, device="cuda", generator=g) * 0.05, bits)
    b = torch.randn(n, device="cuda", generator=g) if bias else None
    ref = x.double() @ w.dequantize().double().T + (b.double() if b is not None else 0)
    got = wq_linear(x, w, b)
    assert got.dtype == torch.float32
    assert got.shape == (m, n)
    torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    "cfg",
    [TileConfig(1, 128, 8, 4, mode="r1"), TileConfig(16, 128, 16, 2, mode="kdot"),
     TileConfig(64, 128, 32, 4, mode="kdot", split_k=1), TileConfig(0, 0, 0, mode="dequant")],
)  # fmt: skip
def test_every_int8_tile_config_is_correct(cfg: TileConfig) -> None:
    m = max(cfg.bm, 1)
    x = torch.randn(m, 1024, device="cuda")
    w = _q(torch.randn(3584, 1024, device="cuda") * 0.05, 8)
    ref = x.double() @ w.dequantize().double().T
    torch.testing.assert_close(wq_linear(x, w, None, cfg).double(), ref, rtol=1e-5, atol=1e-4)
