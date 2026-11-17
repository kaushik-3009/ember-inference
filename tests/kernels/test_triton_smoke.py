"""Correctness of the M0 Triton smoke matmul against an fp64 reference (backs EVIDENCE E-4)."""

import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

import triton  # noqa: E402

from bench.triton_smoke import _matmul_kernel  # noqa: E402


@pytest.mark.parametrize("upcast", [False, True])
@pytest.mark.parametrize(("m", "n", "k"), [(2048, 2048, 2048), (37, 6144, 1024), (1, 1024, 3072)])
def test_matmul_within_fp16_rounding_of_fp64(upcast: bool, m: int, n: int, k: int) -> None:
    torch.manual_seed(0)
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)
    c = torch.empty(m, n, device="cuda", dtype=torch.float16)
    bm, bn, bk = 64, 64, 16
    _matmul_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        a, b, c, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BM=bm, BN=bn, BK=bk, UPCAST=upcast,
    )  # fmt: skip
    ref = a.double() @ b.double()
    # Error budget: fp16 output rounding (half an ulp of the output) plus fp32 accumulation
    # error (~k * 2^-24 * sum|a||b|), both bounded elementwise.
    out_ulp = torch.finfo(torch.float16).eps * ref.abs().clamp_min(2**-14)
    acc_err = k * 2.0**-24 * (a.double().abs() @ b.double().abs())
    err = (c.double() - ref).abs()
    assert bool((err <= 0.5 * out_ulp + acc_err).all()), float(
        (err - 0.5 * out_ulp - acc_err).max()
    )
