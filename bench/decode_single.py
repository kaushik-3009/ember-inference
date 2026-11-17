"""M1 baseline: single-sequence latency and decode throughput, Ember vs HF transformers.

    python -m bench.decode_single [--prompt-lens 128 1024] [--new-tokens 256] [--repeats 5]

For each prompt length, a synthetic prompt (fixed seed, uniform random token ids) is run with
EOS ignored, so every run generates exactly --new-tokens tokens.

Ember: `greedy_generate`, timed per step (each step ends with argmax(...).item(), a device sync).
HF:    `generate(do_sample=False, min_new_tokens=N)` with fp32 weights, eager or sdpa attention;
       decode time = total - prefill, where prefill is timed as a separate forward of the prompt.

The GPU's clocks are sampled during every measurement (laptop GPU, clocks not locked); results
report the min/median/max over repeats, not just the best run.

Bandwidth model for Ember decode: bytes per step = weights + KV read at the mid-run context,
as a fraction of the measured 181 GB/s (EVIDENCE E-1).
"""

from __future__ import annotations

import argparse
import gc
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from bench.envinfo import ClockSampler, write_result
from ember.generate import greedy_generate
from ember.model.qwen3 import Qwen3Model

MEASURED_READ_GBPS = 181.0  # EVIDENCE E-1


def synthetic_prompt(n: int, vocab: int, seed: int = 0) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, min(vocab, 150000), (n,), generator=g).tolist()


def _spread(runs: list[dict[str, float]], sampler: ClockSampler) -> dict[str, Any]:
    tps = [r["decode_tok_s"] for r in runs]
    return {
        "runs": runs,
        "median_of_runs": {k: statistics.median(r[k] for r in runs) for k in runs[0]},
        "decode_tok_s_min": min(tps),
        "decode_tok_s_max": max(tps),
        "clocks": sampler.summary(),
    }


def _ember_run(model: Qwen3Model, prompt: list[int], new_tokens: int) -> dict[str, float]:
    r = greedy_generate(model, prompt, new_tokens, stop_token_ids=[])
    assert len(r.tokens) == new_tokens
    steps = sorted(r.decode_step_s)
    return {
        "prefill_ms": r.prefill_s * 1e3,
        "decode_median_ms": statistics.median(steps) * 1e3,
        "decode_p90_ms": steps[int(0.9 * (len(steps) - 1))] * 1e3,
        "decode_tok_s": len(steps) / sum(steps),
    }


def bench_ember(
    model_dir: Path, prompt_lens: list[int], new_tokens: int, repeats: int
) -> list[dict[str, Any]]:
    model = Qwen3Model.from_pretrained(model_dir, "cuda", torch.float32)
    weight_bytes = model.w.num_bytes()
    c = model.config
    kv_bytes_per_tok = c.num_layers * 2 * c.num_kv_heads * c.head_dim * 4  # fp32 KV in M1
    # Warm up long enough for the GPU to leave its idle clock state.
    greedy_generate(model, synthetic_prompt(64, c.vocab_size), 128, stop_token_ids=[])
    rows = []
    for n in prompt_lens:
        prompt = synthetic_prompt(n, c.vocab_size)
        sampler = ClockSampler()
        with sampler:
            runs = [_ember_run(model, prompt, new_tokens) for _ in range(repeats)]
        row = {
            "engine": "ember",
            "prompt_len": n,
            "new_tokens": new_tokens,
            **_spread(runs, sampler),
        }
        bytes_per_step = weight_bytes + (n + new_tokens // 2) * kv_bytes_per_tok
        achieved = bytes_per_step / (row["median_of_runs"]["decode_median_ms"] * 1e-3) / 1e9
        row.update(
            bytes_per_step_at_mid_context=bytes_per_step,
            achieved_GBps_median=achieved,
            pct_of_measured_peak=100 * achieved / MEASURED_READ_GBPS,
        )
        rows.append(row)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def bench_hf(
    model_dir: Path, prompt_lens: list[int], new_tokens: int, repeats: int, attn: str
) -> list[dict[str, Any]]:
    from transformers import AutoModelForCausalLM

    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation=attn
        )
        .cuda()
        .eval()
    )
    vocab = model.config.vocab_size
    rows = []

    def gen(m: Any, ids: torch.Tensor, n_new: int) -> None:
        m.generate(ids, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False, pad_token_id=0)

    with torch.inference_mode():
        gen(model, torch.tensor([synthetic_prompt(64, vocab)], device="cuda"), 128)  # warmup
        for n in prompt_lens:
            ids = torch.tensor([synthetic_prompt(n, vocab)], device="cuda")
            runs = []
            sampler = ClockSampler()
            with sampler:
                for _ in range(repeats):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    model(ids)
                    torch.cuda.synchronize()
                    prefill = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    gen(model, ids, new_tokens)
                    torch.cuda.synchronize()
                    total = time.perf_counter() - t0
                    decode = total - prefill
                    runs.append(
                        {
                            "prefill_ms": prefill * 1e3,
                            "total_ms": total * 1e3,
                            "decode_mean_ms": decode / (new_tokens - 1) * 1e3,
                            "decode_tok_s": (new_tokens - 1) / decode,
                        }
                    )
            rows.append(
                {
                    "engine": f"hf-{attn}",
                    "prompt_len": n,
                    "new_tokens": new_tokens,
                    **_spread(runs, sampler),
                }
            )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("EMBER_MODELS", Path.home() / "models")) / "qwen3-0.6b",
    )
    ap.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 1024])
    ap.add_argument("--new-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--no-hf", action="store_true")
    args = ap.parse_args()

    rows = bench_ember(args.model_dir, args.prompt_lens, args.new_tokens, args.repeats)
    if not args.no_hf:
        for attn in ("eager", "sdpa"):
            rows += bench_hf(args.model_dir, args.prompt_lens, args.new_tokens, args.repeats, attn)

    for r in rows:
        m, ck = r["median_of_runs"], r["clocks"]
        extra = f"  {r['pct_of_measured_peak']:.0f}% BW" if "pct_of_measured_peak" in r else ""
        print(
            f"{r['engine']:9} prompt={r['prompt_len']:<5} prefill {m['prefill_ms']:7.1f} ms  "
            f"decode {m['decode_tok_s']:5.1f} tok/s [{r['decode_tok_s_min']:.1f}-{r['decode_tok_s_max']:.1f}]{extra}  "
            f"SM {ck.get('sm_mhz_min', 0):.0f}-{ck.get('sm_mhz_max', 0):.0f} MHz (med {ck.get('sm_mhz_median', 0):.0f}), "
            f"idle-throttled {100 * ck.get('frac_samples_idle_throttle', 0):.0f}%"
        )
    path = write_result(
        "decode_single",
        {
            "model": "Qwen3-0.6B",
            "dtype": "float32",
            "args": {k: str(v) for k, v in vars(args).items()},
            "rows": rows,
        },
    )
    print(f"raw: {path}")


if __name__ == "__main__":
    main()
