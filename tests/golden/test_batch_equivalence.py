"""I10 on real weights: static batches must reproduce the single-sequence golden tokens.

In fp32, a batch of B rows sends GEMMs with M = B*T instead of M = T to cuBLAS, which may pick a
different kernel and summation order. If that ever flips a greedy token, this test reports the
reference top-2 margin at the flip, so we can tell a near-tie (an expected batch-invariance
effect) from a bug.
"""

from __future__ import annotations

import pytest
import torch

from ember.generate import greedy_generate_static_batch
from tests.golden.test_qwen3_golden import CASES, META, MODEL_DIR, model

pytestmark = [pytest.mark.gpu, pytest.mark.weights]

__all__ = ["model"]


@pytest.mark.parametrize("batch_size", [8, 25])
def test_static_batches_reproduce_golden_tokens(model: object, batch_size: int) -> None:
    assert MODEL_DIR.exists()
    failures = []
    for lo in range(0, len(CASES), batch_size):
        chunk = CASES[lo : lo + batch_size]
        results = greedy_generate_static_batch(
            model,  # type: ignore[arg-type]
            [c["prompt_ids"] for c in chunk],
            int(META["max_new_tokens"]),
        )
        for c, r in zip(chunk, results, strict=True):
            if r.tokens != c["greedy"]:
                pos = next(
                    (
                        j
                        for j, (a, b) in enumerate(zip(r.tokens, c["greedy"], strict=False))
                        if a != b
                    ),
                    min(len(r.tokens), len(c["greedy"])),
                )
                margin = c["top2_margin"][pos] if pos < len(c["top2_margin"]) else None
                failures.append(
                    f"prompt {c['index']}: diff at step {pos}, HF top-2 margin {margin}"
                )
    torch.cuda.empty_cache()
    assert not failures, "\n".join(failures)
