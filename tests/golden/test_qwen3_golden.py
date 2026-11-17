"""Golden tests: Ember vs HF transformers fixtures for Qwen3-0.6B (real weights, GPU, fp32).

Fixtures come from scripts/make_golden.py; see tests/golden/fixtures/qwen3-0.6b/meta.json for
the reference versions. Tolerances are frozen in tests/golden/tolerances.toml (ADR-0003).
"""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ember.generate import greedy_generate
from ember.model.qwen3 import Qwen3Model
from ember.tokenizer import Tokenizer

pytestmark = [pytest.mark.gpu, pytest.mark.weights]

HERE = Path(__file__).parent
FIX = HERE / "fixtures" / "qwen3-0.6b"
MODEL_DIR = Path(os.environ.get("EMBER_MODELS", Path.home() / "models")) / "qwen3-0.6b"
TOL = tomllib.loads((HERE / "tolerances.toml").read_text())["qwen3-0_6b"]["fp32"]

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
if not (MODEL_DIR / "model.safetensors").exists():
    pytest.skip(
        f"weights not found at {MODEL_DIR} (run scripts/download.sh)", allow_module_level=True
    )

CASES: list[dict[str, Any]] = json.loads((FIX / "cases.json").read_text())
PROMPTS: list[dict[str, Any]] = json.loads((HERE / "prompts.json").read_text())["prompts"]
META: dict[str, Any] = json.loads((FIX / "meta.json").read_text())


@pytest.fixture(scope="module")
def model() -> Qwen3Model:
    return Qwen3Model.from_pretrained(MODEL_DIR, "cuda", torch.float32)


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer(MODEL_DIR)


def test_fixture_matches_downloaded_revision() -> None:
    assert (MODEL_DIR / "REVISION").read_text().strip() == META["model_revision"]
    assert len(CASES) == len(PROMPTS) >= 50


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"p{c['index']:02d}")
def test_tokenizer_and_chat_template_match_hf(tok: Tokenizer, case: dict[str, Any]) -> None:
    p = PROMPTS[case["index"]]
    if p["kind"] == "chat":
        rendered = tok.render_chat(p["messages"], add_generation_prompt=True, enable_thinking=False)
        assert rendered == case["rendered"]
    else:
        rendered = p["text"]
    assert tok.encode(rendered) == case["prompt_ids"]


def test_logits_match_hf(model: Qwen3Model) -> None:
    data = np.load(FIX / "logits.npz")
    offsets = data["offsets"]
    worst_last = worst_topk = 0.0
    for i in range(int(META["n_logit_prompts"])):
        ids = torch.tensor(CASES[i]["prompt_ids"], device="cuda")
        logits = model.forward(ids, model.new_kv_cache(len(ids)), logits_for="all").cpu()

        ref_last = torch.from_numpy(data["last_logits"][i])
        worst_last = max(worst_last, float((logits[-1] - ref_last).abs().max()))

        lo, hi = int(offsets[i]), int(offsets[i + 1])
        ref_ids = torch.from_numpy(data["topk_ids"][lo:hi]).long()
        ref_vals = torch.from_numpy(data["topk_vals"][lo:hi])
        ours_at_ref = logits.gather(1, ref_ids)  # our logits for HF's top-K tokens, every position
        worst_topk = max(worst_topk, float((ours_at_ref - ref_vals).abs().max()))
        assert torch.equal(logits.argmax(-1), ref_ids[:, 0]), f"prompt {i}: top-1 differs"

    print(
        f"\nmax|Δ| last-position full vocab: {worst_last:.3e}; top-{META['topk']} all positions: {worst_topk:.3e}"
    )
    assert worst_last <= TOL["logits_max_abs"]
    assert worst_topk <= TOL["logits_max_abs"]


def test_greedy_50_prompts_exact(model: Qwen3Model) -> None:
    assert TOL["greedy_exact"]
    failures = []
    for case in CASES:
        got = greedy_generate(model, case["prompt_ids"], int(META["max_new_tokens"])).tokens
        want = case["greedy"]
        if got != want:
            pos = next(
                (j for j, (a, b) in enumerate(zip(got, want, strict=False)) if a != b),
                min(len(got), len(want)),
            )
            margin = case["top2_margin"][pos] if pos < len(case["top2_margin"]) else None
            failures.append(
                f"prompt {case['index']}: first diff at step {pos}, HF top-2 margin {margin}"
            )
    assert not failures, "\n".join(failures)
