"""W16A32 linear vs an fp64 reference on the same (fp16-rounded) weights."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from ember.kernels.w16a32 import TileConfig, w16a32_linear  # noqa: E402

SHAPES = [  # (M, N, K): decode and prefill shapes of Qwen3-0.6B, plus ragged edges
    (1, 2048, 1024), (7, 1024, 1024), (16, 3072, 1024), (13, 1024, 3072),
    (130, 1024, 2048), (520, 3072, 1024), (3, 1000, 1000), (1, 151936, 1024),
]  # fmt: skip


@pytest.mark.parametrize(("m", "n", "k"), SHAPES)
@pytest.mark.parametrize("bias", [False, True])
def test_matches_fp64(m: int, n: int, k: int, bias: bool) -> None:
    g = torch.Generator(device="cuda").manual_seed(m * 7 + n + k)
    x = torch.randn(m, k, device="cuda", generator=g)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.05).half()
    b = torch.randn(n, device="cuda", generator=g) if bias else None
    ref = x.double() @ w.double().T + (b.double() if b is not None else 0)
    got = w16a32_linear(x, w, b)
    assert got.dtype == torch.float32
    # fp32 accumulation over K terms: error ~ sqrt(K) * eps32 * |terms|; bound it generously.
    torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    "cfg",
    [TileConfig(16, 32, 128), TileConfig(32, 64, 64), TileConfig(64, 64, 32),
     TileConfig(0, 0, 0, mode="dequant")],
)  # fmt: skip
def test_every_tile_config_is_correct(cfg: TileConfig) -> None:
    x = torch.randn(37, 513, device="cuda")
    w = torch.randn(259, 513, device="cuda").half()
    torch.testing.assert_close(
        w16a32_linear(x, w, config=cfg).double(), x.double() @ w.double().T, rtol=1e-5, atol=1e-4
    )


@pytest.mark.parametrize("m", [1, 2, 3, 5, 8])
def test_gemv_mode_every_row_count(m: int) -> None:
    x = torch.randn(m, 700, device="cuda")
    w = torch.randn(300, 700, device="cuda").half()
    cfg = TileConfig(1 << (m - 1).bit_length(), 16, 256, num_warps=2, mode="gemv")
    torch.testing.assert_close(
        w16a32_linear(x, w, config=cfg).double(), x.double() @ w.double().T, rtol=1e-5, atol=1e-4
    )


def test_dequant_slices_large_weight(monkeypatch: pytest.MonkeyPatch) -> None:
    import ember.kernels.w16a32 as mod

    monkeypatch.setattr(mod, "DEQUANT_SLICE_BYTES", 4 * 64 * 100)  # force 100-row slices
    x = torch.randn(40, 64, device="cuda")
    w = torch.randn(1050, 64, device="cuda").half()
    b = torch.randn(1050, device="cuda")
    got = w16a32_linear(x, w, b, config=TileConfig(0, 0, 0, mode="dequant"))
    torch.testing.assert_close(got, x @ w.float().T + b, rtol=1e-5, atol=1e-4)


def test_leading_dims_and_noncontiguous_input() -> None:
    x = torch.randn(4, 6, 256, device="cuda")[:, ::2]  # strided rows
    w = torch.randn(64, 256, device="cuda").half()
    got = w16a32_linear(x, w)
    assert got.shape == (4, 3, 64)
    torch.testing.assert_close(got, x @ w.float().T, rtol=1e-5, atol=1e-4)


def test_rejects_wrong_dtypes() -> None:
    with pytest.raises(TypeError):
        w16a32_linear(
            torch.randn(2, 8, device="cuda").half(), torch.randn(4, 8, device="cuda").half()
        )


# ---- K-major weights (M4): same values stored [K, N], viewed as [N, K] ------------------------

from ember.kernels.layout import is_kmajor, to_kmajor  # noqa: E402

KMAJOR_SHAPES = [  # decode batch sizes at Qwen3.5 shapes, a ragged edge, prefill tile brackets
    (1, 6144, 1024), (3, 1024, 3584), (8, 2048, 1024), (12, 1000, 1000), (24, 512, 1024),
    (32, 1024, 2048), (45, 16, 1024), (64, 2048, 1024), (130, 3584, 1024), (521, 1000, 1000),
    (900, 1024, 3584),
]  # fmt: skip


@pytest.mark.parametrize(("m", "n", "k"), KMAJOR_SHAPES)
@pytest.mark.parametrize("bias", [False, True])
def test_kmajor_matches_fp64(m: int, n: int, k: int, bias: bool) -> None:
    g = torch.Generator(device="cuda").manual_seed(m * 5 + n + k)
    x = torch.randn(m, k, device="cuda", generator=g)
    w = to_kmajor((torch.randn(n, k, device="cuda", generator=g) * 0.05).half())
    assert is_kmajor(w)
    b = torch.randn(n, device="cuda", generator=g) if bias else None
    ref = x.double() @ w.double().T + (b.double() if b is not None else 0)
    torch.testing.assert_close(w16a32_linear(x, w, b).double(), ref, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    "cfg",
    [TileConfig(8, 64, 8, 1, mode="r1"), TileConfig(8, 256, 16, 2, mode="r1", split_k=4),
     TileConfig(16, 128, 32, 4, mode="kdot"), TileConfig(32, 64, 16, 4, mode="kdot", split_k=3),
     TileConfig(16, 64, 64, 2, mode="kdot", split_k=1)],
)  # fmt: skip
def test_every_kmajor_config_is_correct(cfg: TileConfig) -> None:
    m = min(cfg.bm, 7)
    x = torch.randn(m, 1000, device="cuda")
    w = to_kmajor((torch.randn(777, 1000, device="cuda") * 0.05).half())
    b = torch.randn(777, device="cuda")
    ref = x.double() @ w.double().T + b.double()
    torch.testing.assert_close(w16a32_linear(x, w, b, cfg).double(), ref, rtol=1e-5, atol=1e-4)
