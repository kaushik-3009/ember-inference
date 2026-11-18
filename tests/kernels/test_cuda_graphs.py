"""CUDA-graph decode steps (M4) must not change what a request generates: the engine with graphs
equals the engine without them, and equals each request run alone. Tiny random models on the
GPU, fp32, with staggered arrivals (so steps mix bucket sizes and padding rows) and a pool small
enough to force preemption."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

transformers = pytest.importorskip("transformers")

from ember.engine.continuous import ContinuousBatchEngine  # noqa: E402
from ember.generate import greedy_generate  # noqa: E402
from ember.model.qwen3 import Qwen3Model  # noqa: E402
from ember.model.qwen3_5 import Qwen35Model  # noqa: E402
from tests.unit.test_continuous_engine import _drive, _Tok, _workload  # noqa: E402
from tests.unit.test_qwen3_tiny import tiny_dir  # noqa: E402

__all__ = ["tiny_dir"]


@pytest.fixture(scope="module")
def dense(tiny_dir: Path) -> Qwen3Model:
    return Qwen3Model.from_pretrained(tiny_dir, device="cuda", dtype=torch.float32)


@pytest.fixture(scope="module")
def hybrid(tmp_path_factory: pytest.TempPathFactory) -> Qwen35Model:
    if not hasattr(transformers, "Qwen3_5ForCausalLM"):
        pytest.skip("transformers without Qwen3.5")
    from tests.unit.test_qwen3_5_tiny import make_tiny_dir

    d = make_tiny_dir(tmp_path_factory.mktemp("tiny_qwen3_5_gpu"))
    return Qwen35Model.from_pretrained(d, device="cuda", dtype=torch.float32)


def _engine(
    model: Qwen3Model | Qwen35Model, graphs: bool, num_blocks: int
) -> ContinuousBatchEngine:
    return ContinuousBatchEngine(
        model, _Tok(), max_model_len=64, max_num_seqs=6, block_size=16, num_blocks=num_blocks,
        num_state_slots=6, attention="kernel", cuda_graphs=graphs,
    )  # type: ignore[arg-type]  # fmt: skip


@pytest.mark.parametrize("which", ["dense", "hybrid"])
@pytest.mark.parametrize("num_blocks", [40, 6])  # roomy, and tight enough to preempt
def test_graphs_match_eager_and_single_sequence(
    which: str, num_blocks: int, request: pytest.FixtureRequest
) -> None:
    model = request.getfixturevalue(which)
    work = _workload(10)
    with_graphs = _engine(model, True, num_blocks)
    got = _drive(with_graphs, work)
    assert with_graphs.metrics.graph_steps_total > 0
    if num_blocks == 6:
        assert with_graphs.scheduler.num_preemptions > 0
    eager = _drive(_engine(model, False, num_blocks), work)
    assert got == eager
    for i, (_, prompt, mx) in enumerate(work):
        ref = greedy_generate(model, prompt, max_new_tokens=mx, stop_token_ids=[]).tokens
        assert got[f"r{i}"] == ref, f"request {i}"
