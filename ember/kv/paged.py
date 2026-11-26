"""Paged KV cache storage + per-step index tensors (ADR-0009).

Storage: per layer, K and V are `[num_blocks * block_size, kv_heads, head_dim]`. A token's slot
is `block_id * block_size + offset`. A sequence owns a *block table*: the list of block ids
holding its tokens in order.

`StepInputs` is everything one forward pass needs, built once per step and shared by all layers:
the flattened (ragged) token batch, where each token's K/V goes, and how to gather each row's
context back out of the paged pool.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from ember.model.layers import gqa_attention


class PagedKVCache:
    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        shape = (num_layers, num_blocks * block_size, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.dtype = dtype

    @staticmethod
    def bytes_per_block(
        num_layers: int, block_size: int, num_kv_heads: int, head_dim: int, dtype: torch.dtype
    ) -> int:
        return 2 * num_layers * block_size * num_kv_heads * head_dim * dtype.itemsize

    def num_bytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


# Block tables and context lengths for the decode attention kernel on every path (eager and
# CUDA graph): one dtype means one set of compiled kernel variants.
DECODE_INDEX_DTYPE = torch.int64


@dataclass(frozen=True)
class SeqChunk:
    """One sequence's part of a step: `token_ids` are appended starting at position `start`."""

    token_ids: Sequence[int]
    start: int
    block_table: Sequence[int]  # must already cover positions [0, start + len(token_ids))
    need_logits: bool = True  # sample after this chunk (False only for mid-prompt chunks, M5)
    state_slot: int = -1  # hybrid models: the sequence's DeltaNet state slot (ADR-0010)
    # prefix caching on hybrid models (M5, ADR-0012): load the state from this snapshot slot
    # before the step, and copy it into these snapshot slots after these positions.
    restore_from: int = -1
    snapshots: tuple[tuple[int, int], ...] = ()  # (position, snapshot slot), start < pos <= end
    # speculative decoding (M6, ADR-0014): logits for the last `num_logits` tokens (the last
    # real token + the drafts); a verify chunk leaves the DeltaNet state where it was and the
    # model caches what it needs to commit the accepted tokens afterwards.
    num_logits: int = 1
    verify: bool = False


@dataclass
class AttnGroup:
    """Rows that share one padded attention call. Decode rows (1 query each) are grouped together;
    each multi-token prefill gets its own group so it never pads the decode rows to its length."""

    token_index: torch.Tensor  # [n] flat token indices (into the step's N tokens) of this group
    row: torch.Tensor  # [n] row of each token within the group's padded grid
    col: torch.Tensor  # [n] column of each token within its row
    gather_slots: torch.Tensor  # [B, S] slots holding each row's context (pad = slot 0, masked)
    masked: torch.Tensor  # [B, T, S] True where a query must not see a key
    num_rows: int
    max_q: int


@dataclass
class DecodeAttn:
    """Decode rows for the paged decode-attention kernel (M4): no gather, no padded grid. The
    kernel reads each row's K/V through its block table on the device."""

    token_index: torch.Tensor  # [D] flat token index of each decode row
    block_tables: (
        torch.Tensor
    )  # [D, W] DECODE_INDEX_DTYPE block ids (columns past a row's length unused)
    # [D] DECODE_INDEX_DTYPE tokens visible to the row, new one included
    context_lens: torch.Tensor


@dataclass
class StepInputs:
    input_ids: torch.Tensor  # [N] all new tokens of the step, chunk after chunk
    positions: torch.Tensor  # [N] absolute positions (I5)
    slot_mapping: torch.Tensor  # [N] where each token's K/V is written
    logits_index: torch.Tensor  # [M] flat token indices whose logits are needed (chunk order)
    groups: list[AttnGroup]
    num_tokens: int
    state: StateInputs | None = None  # hybrid models only (chunks carry a state_slot)
    decode: DecodeAttn | None = None  # decode rows, when the attention kernel handles them
    block_size: int = 16


@dataclass
class StateInputs:
    """How the step's tokens map onto DeltaNet state slots (ADR-0010).

    Decode rows (one token continuing a sequence) are batched: one gather of their slots per
    layer. Every other chunk (a prompt, or a recompute after preemption) runs on its own through
    the chunked prefill path, reading and writing its slot in place.

    Prefix caching (M5): `restore_*` load a cached state snapshot into a sequence's slot before
    the first layer; each prefill may list snapshot points, where every DeltaNet layer splits
    its sequential pass and copies the state into a snapshot slot (all before the step ends).
    """

    decode_index: torch.Tensor  # [D] flat token index of each decode row
    decode_slots: torch.Tensor  # [D] its state slot
    # (flat offset, num tokens, slot, start position, ((position, snapshot slot), ...))
    prefills: list[tuple[int, int, int, int, tuple[tuple[int, int], ...]]]
    reset_slots: torch.Tensor  # [R] slots of sequences starting this step (zeroed before use)
    restore_src: torch.Tensor | None = None  # [P] snapshot slots to load ...
    restore_dst: torch.Tensor | None = None  # [P] ... into these sequence slots
    # speculative verify chunks (M6): (flat offset, num tokens, slot); the state is not updated
    # here (ADR-0014 section 3). Batched form for the fused verify kernel: per verify token its
    # flat index, chunk number and position in the chunk; per chunk its slot, first verify-token
    # number and token count.
    verifies: list[tuple[int, int, int]] = field(default_factory=list)
    verify_index: torch.Tensor | None = None  # [Nv]
    verify_chunk: torch.Tensor | None = None  # [Nv]
    verify_pos: torch.Tensor | None = None  # [Nv]
    verify_slots: torch.Tensor | None = None  # [V]
    verify_start: torch.Tensor | None = None  # [V]
    verify_len: torch.Tensor | None = None  # [V]
    verify_max_len: int = 0


def _group(
    chunks: Sequence[tuple[int, SeqChunk]],
    offsets: list[int],
    block_size: int,
) -> AttnGroup:
    t_max = max(len(c.token_ids) for _, c in chunks)
    s_max = max(c.start + len(c.token_ids) for _, c in chunks)
    b = len(chunks)
    gather = torch.zeros(b, s_max, dtype=torch.long)
    q_pos = torch.zeros(b, t_max, dtype=torch.long)
    kv_len = torch.zeros(b, dtype=torch.long)
    tok_idx, rows, cols = [], [], []
    for r, (ci, c) in enumerate(chunks):
        n, end = len(c.token_ids), c.start + len(c.token_ids)
        p = torch.arange(end)
        table = torch.tensor(list(c.block_table), dtype=torch.long)
        gather[r, :end] = table[p // block_size] * block_size + p % block_size
        q_pos[r, :n] = torch.arange(c.start, end)
        kv_len[r] = end
        tok_idx.append(torch.arange(offsets[ci], offsets[ci] + n))
        rows.append(torch.full((n,), r))
        cols.append(torch.arange(n))
    k_pos = torch.arange(s_max)
    # Query (r, t) sees key j iff j <= its position and j is a real token of row r. Padded
    # queries have position 0, so they always see key 0 (no all-masked row, no NaN).
    masked = (k_pos[None, None, :] > q_pos[:, :, None]) | (
        k_pos[None, None, :] >= kv_len[:, None, None]
    )
    return AttnGroup(torch.cat(tok_idx), torch.cat(rows), torch.cat(cols), gather, masked, b, t_max)


def build_step_inputs(
    chunks: Sequence[SeqChunk],
    block_size: int,
    device: torch.device | str,
    max_group_row_tokens: int = 1 << 30,
    decode_kernel: bool = False,
) -> StepInputs:
    """`max_group_row_tokens` caps rows * padded context per decode group, which bounds the
    transient memory of the reference gather path (rows are sorted by context length first so
    each group pads little). `decode_kernel=True` sends the decode rows to the paged
    decode-attention kernel instead (CUDA only); prefills always use the gather path."""
    if not chunks:
        raise ValueError("empty step")
    ids: list[int] = []
    pos: list[torch.Tensor] = []
    slots: list[torch.Tensor] = []
    offsets: list[int] = []
    logits_index: list[int] = []
    for c in chunks:
        end = c.start + len(c.token_ids)
        needed = -(-end // block_size)
        if len(c.block_table) < needed:
            raise ValueError(f"block table covers {len(c.block_table)} blocks, need {needed}")
        offsets.append(len(ids))
        ids.extend(int(x) for x in c.token_ids)
        p = torch.arange(c.start, end)
        table = torch.tensor(list(c.block_table[:needed]), dtype=torch.long)
        pos.append(p)
        slots.append(table[p // block_size] * block_size + p % block_size)
        if c.need_logits:
            logits_index.extend(range(len(ids) - c.num_logits, len(ids)))

    decode = sorted(
        ((i, c) for i, c in enumerate(chunks) if len(c.token_ids) == 1), key=lambda x: x[1].start
    )
    groups: list[AttnGroup] = []
    cur: list[tuple[int, SeqChunk]] = []
    # With the decode kernel, every token of a speculative verify chunk (M6) is a decode row
    # too: its K/V is in the pool before attention runs, so a row whose context ends at its
    # own position is exactly causal attention within the chunk. No per-chunk gather group.
    verify = [(i, c) for i, c in enumerate(chunks) if c.verify and len(c.token_ids) > 1]
    rows = [(offsets[i], c.block_table, c.start + 1) for i, c in decode]
    if decode_kernel:
        rows += [(offsets[i] + j, c.block_table, c.start + j + 1)
                 for i, c in verify for j in range(len(c.token_ids))]  # fmt: skip
    decode_attn = _decode_attn(rows, device) if decode_kernel and rows else None
    for item in (
        [] if decode_attn is not None else decode
    ):  # ascending context length: the last row of a group is its longest
        if cur and (len(cur) + 1) * (item[1].start + 1) > max_group_row_tokens:
            groups.append(_group(cur, offsets, block_size))
            cur = []
        cur.append(item)
    if cur:
        groups.append(_group(cur, offsets, block_size))
    groups += [
        _group([(i, c)], offsets, block_size)
        for i, c in enumerate(chunks)
        if len(c.token_ids) > 1 and not (decode_kernel and c.verify)
    ]

    def dev(x: torch.Tensor) -> torch.Tensor:
        return x.to(device, non_blocking=True)

    for g in groups:
        g.token_index, g.row, g.col = dev(g.token_index), dev(g.row), dev(g.col)
        g.gather_slots, g.masked = dev(g.gather_slots), dev(g.masked)
    state = _state_inputs(chunks, offsets, device) if chunks[0].state_slot >= 0 else None
    return StepInputs(
        input_ids=torch.tensor(ids, dtype=torch.long, device=device),
        positions=dev(torch.cat(pos)),
        slot_mapping=dev(torch.cat(slots)),
        logits_index=torch.tensor(logits_index, dtype=torch.long, device=device),
        groups=groups,
        num_tokens=len(ids),
        state=state,
        decode=decode_attn,
        block_size=block_size,
    )


def _decode_attn(
    rows: Sequence[tuple[int, Sequence[int], int]], device: torch.device | str
) -> DecodeAttn:
    """rows: (flat token index, block table, context length including the token itself)."""
    # Same dtype as the CUDA-graph input buffer: Triton compiles one kernel variant per pointer
    # dtype, so int32 here meant an extra variant that warmup missed and the first real batch
    # compiled (~1 s, EVIDENCE E-17).
    dt = DECODE_INDEX_DTYPE
    width = max(len(t) for _, t, _ in rows)
    tables = torch.zeros(len(rows), width, dtype=dt)
    for r, (_, t, _) in enumerate(rows):
        tables[r, : len(t)] = torch.tensor(list(t), dtype=dt)
    idx = torch.tensor([i for i, _, _ in rows], dtype=torch.long)
    lens = torch.tensor([n for _, _, n in rows], dtype=dt)
    return DecodeAttn(
        idx.to(device, non_blocking=True),
        tables.to(device, non_blocking=True),
        lens.to(device, non_blocking=True),
    )


def _state_inputs(
    chunks: Sequence[SeqChunk], offsets: list[int], device: torch.device | str
) -> StateInputs:
    if any(c.state_slot < 0 for c in chunks):
        raise ValueError("either every chunk has a state slot or none does")
    slots = [c.state_slot for c in chunks]
    if len(set(slots)) != len(slots):
        raise ValueError("two chunks in one step share a state slot")
    dec_idx, dec_slots, prefills, verifies = [], [], [], []
    for off, c in zip(offsets, chunks, strict=True):
        if c.verify:
            if c.start == 0 or c.restore_from >= 0 or c.snapshots:
                raise ValueError("a verify chunk continues a sequence and touches no snapshot")
            verifies.append((off, len(c.token_ids), c.state_slot))
        elif len(c.token_ids) == 1 and c.start > 0 and not c.snapshots:
            dec_idx.append(off)
            dec_slots.append(c.state_slot)
        else:
            prefills.append((off, len(c.token_ids), c.state_slot, c.start, tuple(c.snapshots)))
    reset = [c.state_slot for c in chunks if c.start == 0]
    restores = [(c.restore_from, c.state_slot) for c in chunks if c.restore_from >= 0]

    def t(x: list[int]) -> torch.Tensor:
        return torch.tensor(x, dtype=torch.long).to(device, non_blocking=True)

    si = StateInputs(t(dec_idx), t(dec_slots), prefills, t(reset), verifies=verifies)
    if verifies:
        vi: list[int] = []
        vc: list[int] = []
        vp: list[int] = []
        vstart: list[int] = []
        for n, (off, k, _) in enumerate(verifies):
            vstart.append(len(vi))
            vi += range(off, off + k)
            vc += [n] * k
            vp += range(k)
        si.verify_index, si.verify_chunk, si.verify_pos = t(vi), t(vc), t(vp)
        si.verify_slots = t([s for _, _, s in verifies])
        si.verify_start, si.verify_len = t(vstart), t([k for _, k, _ in verifies])
        si.verify_max_len = max(k for _, k, _ in verifies)
    if restores:
        si.restore_src, si.restore_dst = t([s for s, _ in restores]), t([d for _, d in restores])
    return si


def paged_attention(
    q: torch.Tensor, kv: PagedKVCache, layer: int, inp: StepInputs, scaling: float
) -> torch.Tensor:
    """Reference attention over the paged pool for every token of the step (M3 path).

    Per group (all decode rows together, each prefill alone): queries are scattered into a
    padded grid and each row's context is gathered from the pool through its block table
    (decode rows go to the M4 kernel when `inp.decode` is set). q: [N, H, D], with this step's K/V already written
    to layer `layer` of the pool -> [N, H, D]."""
    out = torch.empty_like(q)
    h, d = q.shape[1], q.shape[2]
    if inp.decode is not None:
        from ember.kernels.paged_attention import paged_decode_attention

        da = inp.decode
        out[da.token_index] = paged_decode_attention(
            q[da.token_index], kv.k[layer], kv.v[layer], da.block_tables, da.context_lens,
            inp.block_size, scaling,
        )  # fmt: skip
    for g in inp.groups:
        qpad = q.new_zeros(g.num_rows, g.max_q, h, d)
        qpad[g.row, g.col] = q[g.token_index]
        k_ctx = kv.k[layer][g.gather_slots].to(q.dtype)  # [B, S, KV, D]
        v_ctx = kv.v[layer][g.gather_slots].to(q.dtype)
        o = gqa_attention(qpad, k_ctx, v_ctx, g.masked, scaling)
        out[g.token_index] = o[g.row, g.col]
    return out
