"""What the serving engines need from a model, so one engine serves Qwen3 and Qwen3.5."""

from __future__ import annotations

from typing import Protocol

import torch

from ember.kv.paged import PagedKVCache, StepInputs
from ember.kv.state import StateSlotPool


class _Config(Protocol):
    @property
    def eos_token_ids(self) -> tuple[int, ...]: ...
    @property
    def vocab_size(self) -> int: ...


class ServingModel(Protocol):
    @property
    def config(self) -> _Config: ...
    @property
    def device(self) -> torch.device: ...


class PagedModel(ServingModel, Protocol):
    """Continuous batching (ADR-0009). `state_slot_bytes` is 0 for dense models; hybrid models
    (ADR-0010) also get a pool of fixed-size state slots."""

    @property
    def dtype(self) -> torch.dtype: ...
    @property
    def state_slot_bytes(self) -> int: ...
    def paged_kv_block_bytes(self, block_size: int, dtype: torch.dtype) -> int: ...
    def new_paged_kv_cache(
        self, num_blocks: int, block_size: int = 16, dtype: torch.dtype | None = None
    ) -> PagedKVCache: ...
    def new_state_pool(self, num_slots: int) -> StateSlotPool | None: ...
    def forward_paged(
        self, inp: StepInputs, kv: PagedKVCache, states: StateSlotPool | None = None
    ) -> torch.Tensor: ...
