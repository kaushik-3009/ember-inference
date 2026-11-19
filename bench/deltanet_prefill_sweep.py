"""Registers, spills and GPU time of the DeltaNet prefill kernels by launch configuration.

    python -m bench.deltanet_prefill_sweep

T = 520, Qwen3.5-0.8B head shapes (16 heads, Dk = Dv = 128). For each chunk size C, the prep
kernel at 2/4/8 warps and the scan kernel at value-slice width BV x warps. `regs` and `spills`
come from the compiled kernel; time is `triton.testing.do_bench`. EVIDENCE E-21(a).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import torch
import triton
from triton.testing import do_bench

from ember.kernels import deltanet_prefill as dp

T, H, D = 520, 16, 128
CONV = 3 * H * D


def _report(name: str, launch: Callable[[], Any]) -> None:
    try:
        k = launch()
        ms = do_bench(launch)
        print(f"{name} regs={k.n_regs:3d} spills={k.n_spills:5d} {ms:7.3f} ms", flush=True)
    except Exception as e:  # out of shared memory etc.: report and keep sweeping
        print(f"{name} FAIL {str(e)[:60]}", flush=True)


def main() -> None:
    mixed = torch.randn(T, CONV, device="cuda")
    g = -torch.rand(T, H, device="cuda") * 0.5
    b = torch.rand(T, H, device="cuda")
    s = torch.randn(H, D, D, device="cuda") * 0.1
    for c in (16, 32, 64):
        n = triton.cdiv(T, c)
        rows = H * n * c
        w, qs, ks, u = (torch.empty(rows * D, device="cuda") for _ in range(4))
        intra = torch.empty(rows * c, device="cuda")
        dec = torch.empty(H * n, device="cuda")
        out = torch.empty(T, H, D, device="cuda")
        for nw in (2, 4, 8):
            _report(
                f"PREP C={c:2d} warps={nw}",
                lambda c=c, n=n, nw=nw, w=w, u=u, qs=qs, ks=ks, intra=intra, dec=dec: (
                    dp._gdn_prep_kernel[(n, H)](
                        mixed, g, b, w, u, qs, ks, intra, dec,
                        T, n, CONV, H, 0, H * D, 2 * H * D, D**-0.5, 1e-6,
                        HV_PER_K=1, DK=D, DV=D, C=c, BK=32, LOG2_C=c.bit_length() - 1,
                        num_warps=nw, num_stages=1,
                    )
                ),
            )  # fmt: skip
        for bv, nw in itertools.product((16, 32, 64), (2, 4, 8)):
            _report(
                f"SCAN C={c:2d} bv={bv:2d} warps={nw}",
                lambda c=c, n=n, bv=bv, nw=nw, w=w, u=u, qs=qs, ks=ks, intra=intra, dec=dec, out=out: (
                    dp._gdn_scan_kernel[(H, D // bv)](
                        w, u, qs, ks, intra, dec, s, out, T, n, H * D,
                        DK=D, DV=D, BV=bv, C=c, num_warps=nw, num_stages=1,
                    )
                ),
            )  # fmt: skip


if __name__ == "__main__":
    main()
