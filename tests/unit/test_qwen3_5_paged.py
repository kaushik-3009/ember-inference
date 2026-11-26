"""Qwen3.5 serving path (M3.5c): paged KV for the attention layers + DeltaNet state slots must
equal the single-sequence reference path (I4, I4b, I5, I10). Tiny random model, CPU, fp32.

Blocks and state slots are handed out in scrambled order and the pools start full of garbage,
so a wrong block-table lookup, a wrong slot gather/scatter, or a slot that is not reset when a
sequence starts would change the output.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5ForCausalLM"):
    pytest.skip("transformers without Qwen3.5", allow_module_level=True)

from ember.engine.continuous import ContinuousBatchEngine  # noqa: E402
from ember.engine.types import Request, RequestOutput  # noqa: E402
from ember.generate import greedy_generate  # noqa: E402
from ember.kv.paged import SeqChunk, build_step_inputs  # noqa: E402
from ember.model.qwen3_5 import Qwen35Model  # noqa: E402
from ember.sampling import SamplingParams  # noqa: E402
from tests.unit.test_continuous_engine import _drive, _Tok, _workload  # noqa: E402
from tests.unit.test_qwen3_5_tiny import _ids, tiny_dir  # noqa: E402

__all__ = ["tiny_dir"]
BS = 4


@pytest.fixture(scope="module")
def ours(tiny_dir: Path) -> Qwen35Model:
    return Qwen35Model.from_pretrained(tiny_dir, device="cpu", dtype=torch.float32)


def _reference(ours: Qwen35Model, ids: list[int]) -> torch.Tensor:
    """Logits at every position, one sequence, prompt prefilled then decoded token by token."""
    return ours.forward(torch.tensor(ids), ours.new_state(128), logits_for="all")


def _reference_split(ours: Qwen35Model, prompt: list[int], rest: list[int]) -> torch.Tensor:
    """Same as serving does it: one prefill call, then one call per decode token."""
    st = ours.new_state(128)
    out = [ours.forward(torch.tensor(prompt), st, logits_for="last")]
    out += [ours.forward(torch.tensor([t]), st, logits_for="last") for t in rest]
    return torch.cat(out)


def test_mixed_prefill_and_decode_steps_match_single_sequence(ours: Qwen35Model) -> None:
    lens = [9, 1, 70, 5]  # 70 > one 64-token DeltaNet chunk; 1 = a single-token prompt
    prompts = [_ids(n, seed=20 + i) for i, n in enumerate(lens)]
    extra = [_ids(4, seed=40 + i) for i in range(len(lens))]  # teacher-forced decode tokens
    kv = ours.new_paged_kv_cache(num_blocks=60, block_size=BS)
    states = ours.new_state_pool(8)
    kv.k.normal_()
    kv.v.normal_()
    states.recurrent.normal_()  # garbage from "previous owners": must be reset, never read
    states.conv.normal_()
    pool = list(range(60))
    random.Random(1).shuffle(pool)
    tables = []
    for p, e in zip(prompts, extra, strict=True):
        k = -(-(len(p) + len(e)) // BS)
        tables.append(pool[:k])
        pool = pool[k:]
    slots = [5, 2, 7, 0]

    # Step 0: two prompts; step 1: their first decode + the other two prompts; then decode.
    got: list[list[torch.Tensor]] = [[] for _ in lens]
    done = [0] * len(lens)  # tokens already in the cache per sequence
    schedule = [[0, 1], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], [2, 3]]
    for active in schedule:
        chunks = []
        for s in active:
            toks = prompts[s] + extra[s]
            n = len(prompts[s]) if done[s] == 0 else 1
            chunks.append(SeqChunk(toks[done[s] : done[s] + n], done[s], tables[s],
                                   state_slot=slots[s]))  # fmt: skip
        logits = ours.forward_paged(build_step_inputs(chunks, BS, "cpu"), kv, states)
        for row, s in enumerate(active):
            got[s].append(logits[row])
            done[s] += len(chunks[row].token_ids)

    for s in range(len(lens)):
        want = _reference_split(ours, prompts[s], extra[s])
        torch.testing.assert_close(torch.stack(got[s]), want, rtol=0, atol=1e-5)


def test_slot_reused_after_finish_starts_clean(ours: Qwen35Model) -> None:
    kv = ours.new_paged_kv_cache(num_blocks=20, block_size=BS)
    states = ours.new_state_pool(1)
    a, b = _ids(12, seed=1), _ids(7, seed=2)
    for ids in (a, b):  # b reuses a's slot (and blocks) after a is done
        inp = build_step_inputs([SeqChunk(ids, 0, list(range(4)), state_slot=0)], BS, "cpu")
        got = ours.forward_paged(inp, kv, states)
        torch.testing.assert_close(got[0], _reference(ours, ids)[-1], rtol=0, atol=1e-5)


def test_step_rejects_shared_or_missing_slots() -> None:
    with pytest.raises(ValueError, match="share a state slot"):
        build_step_inputs([SeqChunk([1], 3, [0], state_slot=1),
                           SeqChunk([1], 3, [1], state_slot=1)], BS, "cpu")  # fmt: skip
    with pytest.raises(ValueError, match="every chunk"):
        build_step_inputs([SeqChunk([1], 3, [0], state_slot=1),
                           SeqChunk([1], 3, [1])], BS, "cpu")  # fmt: skip


@pytest.mark.parametrize(
    ("num_blocks", "num_slots", "budget"),
    [(200, None, 128), (24, None, 128), (200, 2, 128), (200, None, 7), (24, None, 7)],
    ids=["roomy", "tight-kv-preempts", "two-slots", "chunked", "chunked-preempts"],
)  # budget 7: chunked prefill carries conv + DeltaNet state across chunks (M5)
def test_continuous_engine_matches_single_sequence(
    ours: Qwen35Model, num_blocks: int, num_slots: int | None, budget: int
) -> None:
    work = _workload(10)
    engine = ContinuousBatchEngine(
        ours, _Tok(), max_model_len=64, max_num_seqs=6, max_num_batched_tokens=budget,  # type: ignore[arg-type]
        block_size=BS, num_blocks=num_blocks, num_state_slots=num_slots,
    )  # fmt: skip
    got = _drive(engine, work)
    assert engine.slots is not None
    assert engine.slots.num_free == engine.slots.num_slots  # every slot came back
    if num_blocks == 24:
        assert engine.scheduler.num_preemptions > 0, "workload did not exercise preemption"
    if budget < 64:
        assert engine.metrics.chunked_prefill_steps_total > 0, "no prompt was chunked"
    if num_slots == 2:
        assert engine.scheduler.max_num_seqs == 2
    for i, (_, prompt, mx) in enumerate(work):
        want = greedy_generate(ours, prompt, max_new_tokens=mx, stop_token_ids=[]).tokens
        assert got[f"r{i}"] == want, f"r{i}"


def test_cancel_frees_slot_and_blocks(ours: Qwen35Model) -> None:
    engine = ContinuousBatchEngine(
        ours, _Tok(), max_model_len=64, max_num_seqs=4, block_size=BS, num_blocks=40,  # type: ignore[arg-type]
    )  # fmt: skip
    outs: list[RequestOutput] = []
    req = Request("c", [1, 2, 3], SamplingParams(temperature=0, max_tokens=50, ignore_eos=True))
    engine.add_request(req, outs.append)
    engine._drain_inbox(block=False)
    for _ in range(3):
        engine.step(engine.scheduler.schedule())
    assert engine.slots is not None
    assert engine.slots.num_used == 1
    engine.abort(req)
    engine._reap_cancelled()
    assert engine.allocator.num_used == 0
    assert engine.slots.num_used == 0
    assert outs[-1].finish_reason == "cancelled"


@pytest.mark.parametrize("host_seqs", [4, 1], ids=["swap", "one-host-slot"])
@pytest.mark.parametrize("budget", [128, 7], ids=["whole", "chunked"])
def test_swap_preemption_matches_single_sequence(
    ours: Qwen35Model, host_seqs: int, budget: int
) -> None:
    """M5d on a hybrid model: the swapped DeltaNet state (recurrent + conv) comes back exactly;
    with one host state slot a victim recomputes when the slot is taken."""
    work = _workload(10)
    per_seq = ours.state_slot_bytes + 16 * ours.paged_kv_block_bytes(BS, torch.float32)
    engine = ContinuousBatchEngine(
        ours, _Tok(), max_model_len=64, max_num_seqs=6, max_num_batched_tokens=budget,  # type: ignore[arg-type]
        block_size=BS, num_blocks=24, preemption_mode="swap", swap_space_bytes=host_seqs * per_seq,
    )  # fmt: skip
    got = _drive(engine, work)
    sch = engine.scheduler
    assert sch.num_swap_outs > 0, "nothing was swapped"
    assert sch.num_swap_ins == sch.num_swap_outs
    assert engine.swap is not None
    assert engine.swap.num_slots == host_seqs
    for i, (_, prompt, mx) in enumerate(work):
        want = greedy_generate(ours, prompt, max_new_tokens=mx, stop_token_ids=[]).tokens
        assert got[f"r{i}"] == want, f"r{i}"
