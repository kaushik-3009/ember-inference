"""ADR-0003 fp16 gate for W16A32: fp16-*stored* weights, fp32 compute, vs the fp32 HF reference.

The bf16 checkpoint converts to fp16 almost exactly (EVIDENCE E-12), and fp32 math only changes
summation order, so this should sit very close to the fp32 gate. Tolerances are frozen in
tolerances.toml after measurement; a greedy divergence is exempt only at a reference near-tie.
"""

from __future__ import annotations

import tomllib
from typing import Any

import numpy as np
import pytest
import torch

from ember.generate import greedy_generate
from ember.model.qwen3 import Qwen3Model
from tests.golden.test_paged_engine import GOLDEN_POOL_BLOCKS, _first_diff, _run_all
from tests.golden.test_qwen3_golden import CASES, FIX, HERE, META, MODEL_DIR

pytestmark = [pytest.mark.gpu, pytest.mark.weights]

ALL = tomllib.loads((HERE / "tolerances.toml").read_text())["qwen3-0_6b"]
TOL = ALL["w16a32"]


@pytest.fixture(scope="module")
def model16() -> Qwen3Model:
    m = Qwen3Model.from_pretrained(MODEL_DIR, "cuda", torch.float32, weight_dtype=torch.float16)
    assert m.w.layers[0].q_proj.dtype == torch.float16
    assert m.w.final_norm.dtype == torch.float32
    return m


def test_weights_take_half_the_memory(model16: Qwen3Model) -> None:
    gib = model16.w.num_bytes() / 2**30
    print(f"\nW16A32 weights: {gib:.3f} GiB")
    assert gib < 1.2


def test_logits_close_to_hf(model16: Qwen3Model) -> None:
    data = np.load(FIX / "logits.npz")
    offsets = data["offsets"]
    worst_last = worst_topk = 0.0
    top1_diff = 0
    for i in range(int(META["n_logit_prompts"])):
        ids = torch.tensor(CASES[i]["prompt_ids"], device="cuda")
        logits = model16.forward(ids, model16.new_kv_cache(len(ids)), logits_for="all").cpu()
        worst_last = max(
            worst_last, float((logits[-1] - torch.from_numpy(data["last_logits"][i])).abs().max())
        )
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        ref_ids = torch.from_numpy(data["topk_ids"][lo:hi]).long()
        ref_vals = torch.from_numpy(data["topk_vals"][lo:hi])
        worst_topk = max(worst_topk, float((logits.gather(1, ref_ids) - ref_vals).abs().max()))
        top1_diff += int((logits.argmax(-1) != ref_ids[:, 0]).sum())
    print(f"\nW16A32 max|Δ| last full vocab {worst_last:.3e}; top-k all positions "
          f"{worst_topk:.3e}; top-1 differences {top1_diff}")  # fmt: skip
    assert worst_last <= TOL["logits_max_abs"]
    assert worst_topk <= TOL["logits_max_abs"]


def _check_greedy(got: dict[int, list[int]], label: str) -> None:
    exempt, failures = [], []
    for c in CASES:
        j = _first_diff(got[c["index"]][: len(c["greedy"])], c["greedy"])
        if j is None:
            continue
        m = c["top2_margin"][j]
        (exempt if m < ALL["tie_margin"] else failures).append(
            f"prompt {c['index']}: diff at step {j}, HF top-2 margin {m:.4f}"
        )
    print(f"\n{label}: {len(CASES) - len(exempt) - len(failures)}/{len(CASES)} exact; exempt:")
    print("\n".join(exempt) or "  none")
    assert not failures, "divergence at a non-tie position:\n" + "\n".join(failures)
    assert len(exempt) <= TOL["max_tie_exemptions"], "\n".join(exempt)


def test_greedy_single_sequence(model16: Qwen3Model) -> None:
    n = int(META["max_new_tokens"])
    got: dict[int, list[int]] = {}
    for c in CASES:
        r = greedy_generate(model16, c["prompt_ids"], n)
        got[c["index"]] = r.tokens
    # greedy_generate stops at EOS like the fixture; compare the common prefix rule as above.
    _check_greedy(got, "W16A32 single-sequence")


def test_greedy_serving_config(model16: Any) -> None:
    """The default serving configuration: fp16 weights + fp16 KV, paged continuous batching."""
    got, _ = _run_all(model16, torch.float16, GOLDEN_POOL_BLOCKS)
    _check_greedy(got, "W16A32 + fp16 KV, paged engine")
