"""How much does storing a bf16 checkpoint in fp16 change it? (W16A32, ADR-0007)

    python -m bench.fp16_exactness --model-dir ~/models/qwen3-0.6b

Two groups:
  * "stored_fp16": the tensors Ember actually stores in fp16 under `--weight-dtype float16`
    (projection matrices and the embedding; same rule as the loaders);
  * "all": every text tensor (norms, conv, A_log, ... are kept in fp32 by Ember).
For each: elements whose fp16 value differs from the original, the largest magnitude among them
(fp16 loses precision only below ~6e-5, its subnormal range), and elements above fp16's max
(65,504; they would become inf). Vision/MTP tensors are skipped. Tensors are read one at a time.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from safetensors import safe_open

from bench.envinfo import write_result

FP16_MAX = 65504.0


def is_stored_fp16(name: str) -> bool:
    return name.endswith(".weight") and (
        "_proj" in name or "embed_tokens" in name or name == "lm_head.weight"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    a = ap.parse_args()
    model_dir = a.model_dir.expanduser()
    groups: dict[str, dict[str, Any]] = {
        g: {"elements": 0, "inexact_in_fp16": 0, "over_fp16_max": 0, "max_abs_among_inexact": 0.0}
        for g in ("stored_fp16", "all")
    }
    dtypes: set[str] = set()
    skipped = 0
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            for name in f.keys():  # noqa: SIM118 (safe_open is not a dict)
                if name.startswith(("visual.", "model.visual.", "mtp.")):
                    skipped += 1
                    continue
                t = f.get_tensor(name)
                dtypes.add(str(t.dtype))
                x = t.float()
                bad = x != x.half().float()
                finite_bad = x[bad & (x.abs() <= FP16_MAX)]
                worst = float(finite_bad.abs().max()) if finite_bad.numel() else 0.0
                for g in ("all", "stored_fp16") if is_stored_fp16(name) else ("all",):
                    r = groups[g]
                    r["elements"] += x.numel()
                    r["inexact_in_fp16"] += int(bad.sum())
                    r["over_fp16_max"] += int((x.abs() > FP16_MAX).sum())
                    r["max_abs_among_inexact"] = max(r["max_abs_among_inexact"], worst)
    for r in groups.values():
        r["inexact_frac"] = r["inexact_in_fp16"] / max(r["elements"], 1)
    res = {"model_dir": str(model_dir), "checkpoint_dtypes": sorted(dtypes),
           "skipped_tensors": skipped, **groups}  # fmt: skip
    print(res)
    print(f"raw: {write_result('fp16_exactness', res)}")


if __name__ == "__main__":
    main()
