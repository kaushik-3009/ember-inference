"""How much does storing a bf16 checkpoint in fp16 change it? (W16A32, ADR-0007)

    python -m bench.fp16_exactness --model-dir ~/models/qwen3-0.6b

For every tensor Ember stores in fp16, counts the elements whose fp16 value differs from the
bf16 original, the largest magnitude among them (fp16 loses precision only below ~6e-5, its
subnormal range) and the elements above fp16's max (65,504; they would become inf).
Tensors are read one at a time, so host RAM stays small.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors import safe_open

from bench.envinfo import write_result

FP16_MAX = 65504.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    a = ap.parse_args()
    model_dir = a.model_dir.expanduser()
    total = inexact = overflow = 0
    worst = 0.0
    dtypes: set[str] = set()
    skipped: list[str] = []
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            for name in f.keys():  # noqa: SIM118 (safe_open is not a dict)
                if name.startswith(("visual.", "model.visual.", "mtp.")):
                    skipped.append(name)
                    continue
                t = f.get_tensor(name)
                dtypes.add(str(t.dtype))
                x = t.float()
                y = x.half().float()
                bad = x != y
                total += x.numel()
                inexact += int(bad.sum())
                overflow += int((x.abs() > FP16_MAX).sum())
                if bad.any():
                    finite_bad = x[bad & (x.abs() <= FP16_MAX)]
                    if finite_bad.numel():
                        worst = max(worst, float(finite_bad.abs().max()))
    res = {
        "model_dir": str(model_dir),
        "checkpoint_dtypes": sorted(dtypes),
        "elements": total,
        "inexact_in_fp16": inexact,
        "inexact_frac": inexact / total,
        "over_fp16_max": overflow,
        "max_abs_among_inexact": worst,
        "skipped_tensors": len(skipped),
    }
    print(res)
    print(f"raw: {write_result('fp16_exactness', res)}")


if __name__ == "__main__":
    main()
