"""The engines' default memory budget must count PyTorch's cached-but-unused GPU memory as free."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from ember.engine.continuous import ContinuousBatchEngine  # noqa: E402
from ember.engine.static import StaticBatchEngine  # noqa: E402


@pytest.mark.parametrize("engine", [ContinuousBatchEngine, StaticBatchEngine])
def test_default_budget_includes_pytorch_cached_memory(engine: type) -> None:
    """A freed tensor stays reserved in PyTorch's caching allocator, and mem_get_info reports it
    as used. Without returning it first, leftovers from earlier work shrank the budget (the
    golden suite got a negative KV-block count: EVIDENCE E-18)."""
    torch.cuda.empty_cache()
    free_clean, _ = torch.cuda.mem_get_info()
    x = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    del x  # 256 MiB now cached by PyTorch, invisible to mem_get_info
    assert torch.cuda.memory_reserved() - torch.cuda.memory_allocated() >= 256 << 20
    fake = SimpleNamespace(model=SimpleNamespace(device=torch.device("cuda")))
    budget = engine._default_budget(fake)
    assert budget >= free_clean - (384 << 20) - (32 << 20)  # 32 MiB slack for other processes
