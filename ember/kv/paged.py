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
class StepInputs:
    input_ids: torch.Tensor  # [N] all new tokens of the step, sequence after sequence
    positions: torch.Tensor  # [N] absolute positions (I5)
    slot_mapping: torch.Tensor  # [N] where each token's K/V is written
    row_of_token: torch.Tensor  # [N] which padded row (= sequence) a token belongs to
    col_of_token: torch.Tensor  # [N] its column within that row
    q_positions: torch.Tensor  # [B, T] positions of the padded query grid (pad = 0)
    gather_slots: torch.Tensor  # [B, S] slots holding each row's context (pad = 0)
    kv_lens: torch.Tensor  # [B] context length after this step's tokens
    logits_index: torch.Tensor  # [M] flat token indices whose logits are needed
    num_tokens: int
    num_rows: int


def build_step_inputs(
    chunks: Sequence[SeqChunk], block_size: int, device: torch.device | str
) -> StepInputs:
    if not chunks:
        raise ValueError("empty step")
    ids: list[int] = []
    pos: list[int] = []
    slots: list[int] = []
    rows: list[int] = []
    cols: list[int] = []
    logits_index: list[int] = []
    t_max = max(len(c.token_ids) for c in chunks)
    s_max = max(c.start + len(c.token_ids) for c in chunks)
    q_pos = [[0] * t_max for _ in chunks]
    gather = [[0] * s_max for _ in chunks]
    kv_lens: list[int] = []
    for r, c in enumerate(chunks):
        n = len(c.token_ids)
        end = c.start + n
        needed_blocks = -(-end // block_size)
        if len(c.block_table) < needed_blocks:
            raise ValueError(
                f"block table covers {len(c.block_table)} blocks, need {needed_blocks}"
            )
        for j in range(n):
            p = c.start + j
            ids.append(int(c.token_ids[j]))
            pos.append(p)
            slots.append(c.block_table[p // block_size] * block_size + p % block_size)
            rows.append(r)
            cols.append(j)
            q_pos[r][j] = p
        for p in range(end):
            gather[r][p] = c.block_table[p // block_size] * block_size + p % block_size
        kv_lens.append(end)
        if c.need_logits:
            logits_index.append(len(ids) - 1)

    def t(x: list[int] | list[list[int]]) -> torch.Tensor:
        return torch.tensor(x, dtype=torch.long, device=device)

    return StepInputs(
        input_ids=t(ids), positions=t(pos), slot_mapping=t(slots), row_of_token=t(rows),
        col_of_token=t(cols), q_positions=t(q_pos), gather_slots=t(gather), kv_lens=t(kv_lens),
        logits_index=t(logits_index), num_tokens=len(ids), num_rows=len(chunks),
    )  # fmt: skip
