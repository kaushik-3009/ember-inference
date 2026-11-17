"""The paged forward pass must equal the contiguous single-sequence path (I4, I5, I10).

Blocks are assigned in a scrambled order so that any indexing mistake (slot = block * size +
offset, block-table lookups, gather) changes the output.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")

from ember.kv.paged import SeqChunk, build_step_inputs  # noqa: E402
from ember.model.qwen3 import Qwen3Model  # noqa: E402
from tests.unit.test_qwen3_tiny import VOCAB, tiny_dir  # noqa: E402

__all__ = ["tiny_dir"]
BS = 4  # small block size so short sequences span several blocks


@pytest.fixture(scope="module")
def ours(tiny_dir: Path) -> Qwen3Model:
    return Qwen3Model.from_pretrained(tiny_dir, device="cpu", dtype=torch.float32)


def _scrambled_tables(lengths: list[int], num_blocks: int, seed: int) -> list[list[int]]:
    pool = list(range(num_blocks))
    random.Random(seed).shuffle(pool)
    tables = []
    for n in lengths:
        k = -(-n // BS)
        tables.append(pool[:k])
        pool = pool[k:]
    return tables


def _reference(ours: Qwen3Model, ids: list[int]) -> torch.Tensor:
    return ours.forward(torch.tensor(ids), ours.new_kv_cache(64), logits_for="all")


def test_mixed_prefill_and_decode_step_matches_contiguous(ours: Qwen3Model) -> None:
    g = torch.Generator().manual_seed(3)
    seqs = [torch.randint(0, VOCAB - 1, (n,), generator=g).tolist() for n in (9, 1, 14, 5)]
    total = [len(s) + 3 for s in seqs]  # each will decode 3 more tokens
    kv = ours.new_paged_kv_cache(num_blocks=40, block_size=BS)
    tables = _scrambled_tables(total, 40, seed=1)

    # Step 1: prefill all prompts in one ragged batch.
    chunks = [SeqChunk(s, 0, tb) for s, tb in zip(seqs, tables, strict=True)]
    logits = ours.forward_paged(build_step_inputs(chunks, BS, "cpu"), kv)
    for i, s in enumerate(seqs):
        torch.testing.assert_close(logits[i], _reference(ours, s)[-1], rtol=0, atol=1e-5)

    # Steps 2-4: decode one token each; sequence 1 joins only from step 3 (rows come and go).
    hist = [list(s) for s in seqs]
    for step in range(3):
        rows = [i for i in range(4) if not (i == 1 and step == 0)]
        chunks = []
        for i in rows:
            tok = (7 * i + step) % (VOCAB - 1)
            chunks.append(SeqChunk([tok], len(hist[i]), tables[i]))
            hist[i].append(tok)
        logits = ours.forward_paged(build_step_inputs(chunks, BS, "cpu"), kv)
        for r, i in enumerate(rows):
            torch.testing.assert_close(logits[r], _reference(ours, hist[i])[-1], rtol=0, atol=1e-5)


def test_fp16_kv_storage_stays_close(ours: Qwen3Model) -> None:
    ids = torch.randint(0, VOCAB - 1, (20,), generator=torch.Generator().manual_seed(4)).tolist()
    kv = ours.new_paged_kv_cache(num_blocks=8, block_size=BS, dtype=torch.float16)
    table = _scrambled_tables([20], 8, seed=2)[0]
    got = ours.forward_paged(build_step_inputs([SeqChunk(ids, 0, table)], BS, "cpu"), kv)[0]
    want = _reference(ours, ids)[-1]
    assert float((got - want).abs().max()) < 5e-2  # fp16 rounding of K/V only


def test_block_table_too_short_is_rejected() -> None:
    with pytest.raises(ValueError, match="block table"):
        build_step_inputs([SeqChunk([1, 2, 3, 4, 5], 0, [0])], BS, "cpu")
