"""M0 risk spike: does Triton compile and run correctly on this GPU (sm_75, no tensor cores)?

Checks a vector add (memory-bound) and a tiled fp16 matmul using `tl.dot` (the instruction
we'd rely on for flash-attention prefill), each against PyTorch, and times them.

    python -m bench.triton_smoke
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from bench.envinfo import write_result


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(
        out_ptr + offs,
        tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask),
        mask=mask,
    )


@triton.jit
def _matmul_kernel(  # type: ignore[no-untyped-def]
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    sam,
    sak,
    sbk,
    sbn,
    scm,
    scn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    UPCAST: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        a = tl.load(
            a_ptr + rm[:, None] * sam + (k0 + rk)[None, :] * sak,
            mask=(rm[:, None] < M) & ((k0 + rk)[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + (k0 + rk)[:, None] * sbk + rn[None, :] * sbn,
            mask=((k0 + rk)[:, None] < K) & (rn[None, :] < N),
            other=0.0,
        )
        if UPCAST:
            # fp16 storage, fp32 FMA math: avoids the slow fp16 MMA path on TU117.
            acc += tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")
        else:
            acc += tl.dot(a, b)
    tl.store(
        c_ptr + rm[:, None] * scm + rn[None, :] * scn,
        acc.to(tl.float16),
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


def _bench(fn) -> float:  # type: ignore[no-untyped-def]
    return float(triton.testing.do_bench(fn, warmup=25, rep=200))


def _vector_add() -> dict[str, object]:
    n = 64 * 1024 * 1024
    x = torch.randn(n, device="cuda", dtype=torch.float16)
    y = torch.randn_like(x)
    z = torch.empty_like(x)
    grid = (triton.cdiv(n, 1024),)
    _add_kernel[grid](x, y, z, n, BLOCK=1024)
    add_ok = bool(torch.equal(z, x + y))
    t_tri = _bench(lambda: _add_kernel[grid](x, y, z, n, BLOCK=1024))
    t_torch = _bench(lambda: torch.add(x, y, out=z))
    gbps = 3 * n * 2 / (t_tri * 1e-3) / 1e9
    print(
        f"vector add  exact={add_ok}  triton {t_tri:.3f} ms ({gbps:.1f} GB/s)  torch {t_torch:.3f} ms"
    )
    return {
        "n": n,
        "exact_match": add_ok,
        "triton_ms": t_tri,
        "torch_ms": t_torch,
        "triton_GBps": gbps,
    }


def main() -> None:
    torch.manual_seed(0)
    out: dict[str, object] = {"vector_add": _vector_add()}
    torch.cuda.empty_cache()

    m = k = nn = 2048
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, nn, device="cuda", dtype=torch.float16)
    c = torch.empty(m, nn, device="cuda", dtype=torch.float16)
    ref = (a.float() @ b.float()).half()
    results = []
    tiles = ((64, 64, 32), (128, 64, 32), (64, 128, 32), (64, 64, 16), (32, 64, 16), (32, 32, 32))
    for upcast in (False, True):
        for bm, bn, bk in tiles:
            g = (triton.cdiv(m, bm), triton.cdiv(nn, bn))

            def run(g=g, bm=bm, bn=bn, bk=bk, upcast=upcast) -> None:  # type: ignore[no-untyped-def]
                _matmul_kernel[g](
                    a,
                    b,
                    c,
                    m,
                    nn,
                    k,
                    a.stride(0),
                    a.stride(1),
                    b.stride(0),
                    b.stride(1),
                    c.stride(0),
                    c.stride(1),
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    UPCAST=upcast,
                )

            run()
            err = (c.float() - ref.float()).abs().max().item()
            t = _bench(run)
            tf = 2 * m * nn * k / (t * 1e-3) / 1e12
            mode = "fp16-load/fp32-fma" if upcast else "fp16 tl.dot"
            results.append(
                {
                    "mode": mode,
                    "tile": [bm, bn, bk],
                    "max_abs_err_vs_fp32_ref": err,
                    "ms": t,
                    "TFLOPS": tf,
                }
            )
            print(f"{mode:20} tile={bm}x{bn}x{bk}  max|err|={err:.4f}  {t:.3f} ms  {tf:.2f} TFLOPS")
    t_cublas = _bench(lambda: torch.matmul(a, b, out=c))
    cublas_tf = 2 * m * nn * k / (t_cublas * 1e-3) / 1e12
    print(f"cuBLAS fp16 matmul {t_cublas:.3f} ms  {cublas_tf:.2f} TFLOPS")
    out["matmul_2048_fp16"] = {"triton": results, "cublas_ms": t_cublas, "cublas_TFLOPS": cublas_tf}

    print(f"raw: {write_result('triton_smoke', out)}")


if __name__ == "__main__":
    main()
