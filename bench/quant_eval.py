"""M6 (ADR-0015): weight-only quantization quality, memory and speed, side by side.

    python -m bench.quant_eval --model-dir ~/models/qwen3.5-0.8b [--windows 24] [--label m6d]

For each weight format (fp16 = W16A32, the baseline; int8; int4 with groups of 128):
  - perplexity over `--windows` non-overlapping 512-token windows of this repository's own docs
    (docs/learn/*.md, DESIGN.md, README.md: fixed text, no download; not wikitext, so compare
    formats with each other, not with published numbers);
  - top-1 agreement: how often the format's argmax next token equals fp16's on the same text;
  - weight bytes of the quantized matrices (before -> after) and CUDA memory after loading;
  - single-sequence decode: median step time over 128 greedy tokens after a 128-token prompt.
"""

from __future__ import annotations

import argparse
import gc
import math
import statistics
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from bench.envinfo import ClockSampler, write_result
from ember.generate import greedy_generate
from ember.model.registry import load_model
from ember.quant import quantize_model
from ember.tokenizer import Tokenizer

WINDOW = 512
ROOT = Path(__file__).resolve().parents[1]


def corpus_ids(tok: Tokenizer, n_windows: int) -> list[list[int]]:
    files = [*sorted((ROOT / "docs" / "learn").glob("*.md")), ROOT / "docs" / "DESIGN.md",
             ROOT / "README.md"]  # fmt: skip
    text = "\n\n".join(f.read_text(encoding="utf-8") for f in files)
    ids = tok.encode(text)
    wins = [ids[i : i + WINDOW] for i in range(0, len(ids) - WINDOW + 1, WINDOW)]
    if len(wins) < n_windows:
        raise SystemExit(f"corpus has {len(wins)} windows of {WINDOW}, asked for {n_windows}")
    return wins[:n_windows]


@torch.inference_mode()
def eval_windows(model: Any, windows: list[list[int]]) -> tuple[float, list[torch.Tensor]]:
    """-> (perplexity, per-window argmax predictions)"""
    nll, count, preds = 0.0, 0, []
    for w in windows:
        ids = torch.tensor(w, device=model.device)
        logits = model.forward(ids, model.new_kv_cache(len(w)), logits_for="all").float()
        nll += float(F.cross_entropy(logits[:-1], ids[1:], reduction="sum"))
        count += len(w) - 1
        preds.append(logits.argmax(-1).cpu())
    return math.exp(nll / count), preds


def decode_speed(model: Any, prompt: list[int], new_tokens: int = 128, repeats: int = 3) -> float:
    greedy_generate(model, prompt, 8, stop_token_ids=[])  # warm up (Triton JIT)
    meds = []
    for _ in range(repeats):
        r = greedy_generate(model, prompt, new_tokens, stop_token_ids=[])
        meds.append(statistics.median(r.decode_step_s) * 1e3)
    return statistics.median(meds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--windows", type=int, default=24)
    ap.add_argument("--formats", nargs="+", default=["fp16", "int8", "int4"])
    ap.add_argument("--label", default="quant_eval")
    args = ap.parse_args()
    tok = Tokenizer(args.model_dir.expanduser())
    windows = corpus_ids(tok, args.windows)
    sampler = ClockSampler()
    sampler.__enter__()
    rows: dict[str, dict[str, Any]] = {}
    base_preds: list[torch.Tensor] | None = None
    for fmt in args.formats:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = load_model(args.model_dir.expanduser(), "cuda", torch.float32,
                           weight_dtype=torch.float16)  # fmt: skip
        sizes = {"bytes_before": 0, "bytes_after": 0}
        if fmt != "fp16":
            sizes = quantize_model(model, bits=8 if fmt == "int8" else 4)
        gc.collect()
        torch.cuda.empty_cache()
        mem = torch.cuda.memory_allocated()
        ppl, preds = eval_windows(model, windows)
        agree = None
        if base_preds is None:
            base_preds = preds
        else:
            same = sum(int((a == b).sum()) for a, b in zip(preds, base_preds, strict=True))
            agree = same / sum(p.numel() for p in preds)
        step_ms = decode_speed(model, windows[0][:128])
        rows[fmt] = {
            "perplexity": ppl, "top1_agreement_vs_fp16": agree, "cuda_mib_after_load": mem / 2**20,
            "quantized_matrix_mib_before": sizes["bytes_before"] / 2**20,
            "quantized_matrix_mib_after": sizes["bytes_after"] / 2**20,
            "decode_step_ms_median": step_ms, "decode_tok_s": 1e3 / step_ms,
        }  # fmt: skip
        r = rows[fmt]
        print(f"{fmt}: ppl {ppl:.3f}, top-1 agreement {agree if agree is None else f'{agree:.4f}'}"
              f", CUDA {r['cuda_mib_after_load']:.0f} MiB, decode {step_ms:.2f} ms/token"
              f" ({r['decode_tok_s']:.1f} tok/s)", flush=True)  # fmt: skip
        del model
    sampler.__exit__()
    write_result(args.label, {"args": {k: str(v) for k, v in vars(args).items()},
                              "tokens_per_window": WINDOW, "results": rows,
                              "clocks": sampler.summary()})  # fmt: skip


if __name__ == "__main__":
    main()
