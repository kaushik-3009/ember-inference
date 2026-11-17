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
from dataclasses import dataclass

import torch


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


@dataclass(frozen=True)
class SeqChunk:
    """One sequence's part of a step: `token_ids` are appended starting at position `start`."""

    token_ids: Sequence[int]
    start: int
    block_table: Sequence[int]  # must already cover positions [0, start + len(token_ids))
    need_logits: bool = True  # sample after this chunk (False only for mid-prompt chunks, M5)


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
class StepInputs:
    input_ids: torch.Tensor  # [N] all new tokens of the step, chunk after chunk
    positions: torch.Tensor  # [N] absolute positions (I5)
    slot_mapping: torch.Tensor  # [N] where each token's K/V is written
    logits_index: torch.Tensor  # [M] flat token indices whose logits are needed (chunk order)
    groups: list[AttnGroup]
    num_tokens: int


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
) -> StepInputs:
    """`max_group_row_tokens` caps rows * padded context per decode group, which bounds the
    transient memory of the reference gather path (rows are sorted by context length first so
    each group pads little)."""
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
            logits_index.append(len(ids) - 1)

    decode = sorted(
        ((i, c) for i, c in enumerate(chunks) if len(c.token_ids) == 1), key=lambda x: x[1].start
    )
    groups: list[AttnGroup] = []
    cur: list[tuple[int, SeqChunk]] = []
    for item in decode:  # ascending context length: the last row of a group is its longest
        if cur and (len(cur) + 1) * (item[1].start + 1) > max_group_row_tokens:
            groups.append(_group(cur, offsets, block_size))
            cur = []
        cur.append(item)
    if cur:
        groups.append(_group(cur, offsets, block_size))
    groups += [
        _group([(i, c)], offsets, block_size) for i, c in enumerate(chunks) if len(c.token_ids) > 1
    ]

    def dev(x: torch.Tensor) -> torch.Tensor:
        return x.to(device, non_blocking=True)

    for g in groups:
        g.token_index, g.row, g.col = dev(g.token_index), dev(g.row), dev(g.col)
        g.gather_slots, g.masked = dev(g.gather_slots), dev(g.masked)
    return StepInputs(
        input_ids=torch.tensor(ids, dtype=torch.long, device=device),
        positions=dev(torch.cat(pos)),
        slot_mapping=dev(torch.cat(slots)),
        logits_index=torch.tensor(logits_index, dtype=torch.long, device=device),
        groups=groups,
        num_tokens=len(ids),
    )
