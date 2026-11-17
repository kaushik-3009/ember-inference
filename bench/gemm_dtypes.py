"""M0 follow-up: why is fp16 cuBLAS GEMM slow on this GPU, and what dtype should the engine use?

Compares, for serving-relevant shapes (activations [M, K] x weight [K, N] with M = tokens in the
batch):
  - fp32 x fp32
  - fp16 x fp16, default (fp32 accumulation)
  - fp16 x fp16 with `allow_fp16_accumulation` (fp16 accumulation, if this torch supports it)
  - bf16 x bf16 (emulated on sm_75)

    python -m bench.gemm_dtypes
"""

from __future__ import annotations

from typing import Any

import torch
import triton

from bench.envinfo import write_result

# Qwen3-0.6B projection shapes (K, N): qkv, o, gate/up (fused), down, lm_head
SHAPES = {
    "qkv": (1024, 4096),
    "o_proj": (2048, 1024),
    "gate_up": (1024, 6144),
    "down": (3072, 1024),
    "lm_head": (1024, 151936),
}
TOKENS = (1, 8, 32, 128, 512, 2048)


def bench_case(m: int, k: int, n: int, dtype: torch.dtype) -> float:
    a = torch.randn(m, k, device="cuda", dtype=dtype)
    w = torch.randn(k, n, device="cuda", dtype=dtype)
    return float(triton.testing.do_bench(lambda: a @ w, warmup=10, rep=100))


def main() -> None:
    rows: list[dict[str, Any]] = []
    has_fp16_acc = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
    modes: list[tuple[str, torch.dtype, bool]] = [
        ("fp32", torch.float32, False),
        ("fp16", torch.float16, False),
        ("bf16", torch.bfloat16, False),
    ]
    if has_fp16_acc:
        modes.insert(2, ("fp16_acc16", torch.float16, True))

    for name, (k, n) in SHAPES.items():
        for m in TOKENS:
            if name == "lm_head" and m > 128:
                continue  # serving computes lm_head only for sampled positions
            line = f"{name:8} M={m:<5}"
            for mode, dtype, acc16 in modes:
                if has_fp16_acc:
                    torch.backends.cuda.matmul.allow_fp16_accumulation = acc16
                ms = bench_case(m, k, n, dtype)
                flops = 2 * m * k * n
                nbytes = (m * k + k * n + m * n) * torch.finfo(dtype).bits // 8
                rows.append(
                    {
                        "layer": name,
                        "M": m,
                        "K": k,
                        "N": n,
                        "mode": mode,
                        "ms": ms,
                        "TFLOPS": flops / ms / 1e9,
                        "GBps": nbytes / ms / 1e6,
                    }
                )
                line += (
                    f"  {mode} {ms:7.3f}ms {flops / ms / 1e9:5.2f}TF {nbytes / ms / 1e6:6.1f}GB/s"
                )
            print(line)
    if has_fp16_acc:
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    print(
        f"raw: {write_result('gemm_dtypes', {'has_fp16_accumulation_flag': has_fp16_acc, 'rows': rows})}"
    )


if __name__ == "__main__":
    main()
