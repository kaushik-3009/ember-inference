"""Golden tests: Ember's Qwen3.5-0.8B hybrid forward vs HF transformers (real weights, GPU, fp32).

Fixtures: scripts/make_golden.py --model-dir ~/models/qwen3.5-0.8b (HF Qwen3_5ForCausalLM, text
only, fp32 eager, same GPU; see fixtures/qwen3.5-0.8b/meta.json). Tolerances are frozen in
tolerances.toml (ADR-0003). A second tier runs the W16A32 serving precision (fp16-stored weights).
"""

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ember.generate import greedy_generate
from ember.model.qwen3_5 import Qwen35Model
from ember.tokenizer import Tokenizer

pytestmark = [pytest.mark.gpu, pytest.mark.weights]

HERE = Path(__file__).parent
FIX = HERE / "fixtures" / "qwen3.5-0.8b"
MODEL_DIR = Path(os.environ.get("EMBER_MODELS", Path.home() / "models")) / "qwen3.5-0.8b"
TOLS = tomllib.loads((HERE / "tolerances.toml").read_text())["qwen3_5-0_8b"]

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
if not (MODEL_DIR / "REVISION").exists():
    pytest.skip(
        f"weights not found at {MODEL_DIR} (scripts/download.sh qwen3.5-0.8b)",
        allow_module_level=True,
    )

CASES: list[dict[str, Any]] = json.loads((FIX / "cases.json").read_text())
PROMPTS: list[dict[str, Any]] = json.loads((HERE / "prompts.json").read_text())["prompts"]
META: dict[str, Any] = json.loads((FIX / "meta.json").read_text())

# One model on the GPU at a time: fp32 text weights are 2.8 GiB of the 4 GiB card.
_loaded: dict[str, Qwen35Model] = {}


def _model(weight_dtype: torch.dtype) -> Qwen35Model:
    key = str(weight_dtype)
    if key not in _loaded:
        _loaded.clear()
        torch.cuda.empty_cache()
        _loaded[key] = Qwen35Model.from_pretrained(MODEL_DIR, "cuda", torch.float32, weight_dtype)
    return _loaded[key]


@pytest.fixture(scope="module", autouse=True)
def _free_gpu_after_module() -> Iterator[None]:
    """Other golden modules load their own model next; don't leave 2.8 GiB behind."""
    yield
    _loaded.clear()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer(MODEL_DIR)


def test_fixture_matches_downloaded_revision() -> None:
    assert (MODEL_DIR / "REVISION").read_text().strip() == META["model_revision"]
    assert len(CASES) == len(PROMPTS) >= 50


def test_stop_tokens_match_reference() -> None:
    assert list(_model(torch.float32).config.eos_token_ids) == META["eos_token_ids"]


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"p{c['index']:02d}")
def test_tokenizer_and_chat_template_match_hf(tok: Tokenizer, case: dict[str, Any]) -> None:
    p = PROMPTS[case["index"]]
    if p["kind"] == "chat":
        rendered = tok.render_chat(p["messages"], add_generation_prompt=True, enable_thinking=False)
        assert rendered == case["rendered"]
    else:
        rendered = p["text"]
    assert tok.encode(rendered) == case["prompt_ids"]


def _logit_errors(model: Qwen35Model) -> tuple[float, float, int]:
    data = np.load(FIX / "logits.npz")
    offsets = data["offsets"]
    worst_last = worst_topk = 0.0
    top1_changes = 0
    for i in range(int(META["n_logit_prompts"])):
        ids = torch.tensor(CASES[i]["prompt_ids"], device="cuda")
        logits = model.forward(ids, model.new_state(len(ids)), logits_for="all").cpu()
        worst_last = max(
            worst_last, float((logits[-1] - torch.from_numpy(data["last_logits"][i])).abs().max())
        )
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        ref_ids = torch.from_numpy(data["topk_ids"][lo:hi]).long()
        ref_vals = torch.from_numpy(data["topk_vals"][lo:hi])
        worst_topk = max(worst_topk, float((logits.gather(1, ref_ids) - ref_vals).abs().max()))
        top1_changes += int((logits.argmax(-1) != ref_ids[:, 0]).sum())
    print(f"\nmax|Δ| last-position full vocab {worst_last:.3e}; top-k all positions "
          f"{worst_topk:.3e}; top-1 changes {top1_changes}")  # fmt: skip
    return worst_last, worst_topk, top1_changes


def _greedy_failures(model: Qwen35Model, tie_margin: float) -> tuple[list[str], list[str]]:
    """(hard failures, tie exemptions). A divergence is exempt only at a step where HF's own
    top-1/top-2 margin is below `tie_margin` (ADR-0003); tie_margin=0 means exact."""
    failures, ties = [], []
    for case in CASES:
        got = greedy_generate(model, case["prompt_ids"], int(META["max_new_tokens"])).tokens
        want = case["greedy"]
        if got == want:
            continue
        pos = next((j for j, (a, b) in enumerate(zip(got, want, strict=False)) if a != b),
                   min(len(got), len(want)))  # fmt: skip
        margin = case["top2_margin"][pos] if pos < len(case["top2_margin"]) else None
        msg = f"prompt {case['index']}: first diff at step {pos}, HF top-2 margin {margin}"
        (ties if margin is not None and margin < tie_margin else failures).append(msg)
    return failures, ties


@pytest.mark.parametrize("precision", ["fp32", "fp32_kernel", "w16a32"])
def test_logits_match_hf(precision: str) -> None:
    """fp32 runs the PyTorch DeltaNet reference (bit-exact vs HF, E-13); fp32_kernel runs the
    fused Triton prefill kernel, which sums in a different order (E-21). Serving uses the kernel."""
    tol = TOLS[precision]
    model = _model(torch.float16 if precision == "w16a32" else torch.float32)
    use_kernel = model.deltanet_kernel
    model.deltanet_kernel = precision != "fp32"
    try:
        worst_last, worst_topk, top1_changes = _logit_errors(model)
    finally:
        model.deltanet_kernel = use_kernel
    assert worst_last <= tol["logits_max_abs"]
    assert worst_topk <= tol["logits_max_abs"]
    assert top1_changes <= tol.get("max_top1_changes", 0)


@pytest.mark.parametrize("precision", ["fp32", "w16a32"])
def test_greedy_50_prompts(precision: str) -> None:
    tol = TOLS[precision]
    model = _model(torch.float32 if precision == "fp32" else torch.float16)
    failures, ties = _greedy_failures(model, TOLS["tie_margin"] if tol["max_tie_exemptions"] else 0)
    print(f"\n{precision}: {len(failures)} failures, {len(ties)} tie exemptions: {ties}")
    assert not failures, "\n".join(failures)
    assert len(ties) <= tol["max_tie_exemptions"], "\n".join(ties)
