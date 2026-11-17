"""Generate golden fixtures from HF transformers (reference only; never imported by ember/).

    python scripts/make_golden.py --model-dir ~/models/qwen3-0.6b \
        --out tests/golden/fixtures/qwen3-0.6b

Writes:
  meta.json   versions, device, dtype, model revision, settings
  cases.json  per prompt: prompt ids (HF tokenizer + chat template), rendered chat text,
              HF greedy continuation, per-step top-1/top-2 logit margin
  logits.npz  for the first N_LOGIT prompts: last-position full-vocab fp32 logits and top-K
              (values, ids) at every prompt position

Reference settings (ADR-0003): fp32 weights and activations, eager attention, greedy decoding
via `generate(do_sample=False)`; raw logits come from `output_logits=True`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
N_LOGIT = 8
TOPK = 32
MAX_NEW = 32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    model_dir = args.model_dir.expanduser()

    prompts = json.loads((REPO / "tests/golden/prompts.json").read_text())["prompts"]
    tok = AutoTokenizer.from_pretrained(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    gen_path = model_dir / "generation_config.json"
    gen_cfg = json.loads(gen_path.read_text()) if gen_path.exists() else {}
    if "eos_token_id" in gen_cfg:
        eos = gen_cfg["eos_token_id"]
    else:  # Qwen3.5 ships no generation_config: config eos + the tokenizer's (<|im_end|>)
        eos = cfg.get("text_config", cfg)["eos_token_id"]
        eos = [tok.eos_token_id] + [e for e in (eos if isinstance(eos, list) else [eos])
                                    if e != tok.eos_token_id]  # fmt: skip
    eos = eos if isinstance(eos, list) else [eos]

    torch.manual_seed(0)
    if cfg["model_type"] == "qwen3_5":  # multimodal checkpoint: load the text model only
        model_cls: Any = transformers.Qwen3_5ForCausalLM
    else:
        model_cls = AutoModelForCausalLM
    # Loaded on CPU, then moved (no `accelerate`); fp32 Qwen3.5 text weights are 2.8 GiB.
    model = model_cls.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    ).to(args.device)
    model.eval()

    cases = []
    last_logits, topk_vals, topk_ids, offsets = [], [], [], [0]
    for i, p in enumerate(prompts):
        if p["kind"] == "chat":
            text = tok.apply_chat_template(
                p["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        else:
            text = p["text"]
        ids = tok(text, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], device=args.device)
        with torch.inference_mode():
            out = model.generate(
                x,
                # Explicit mask: without it generate infers padding from pad_token_id, and
                # Qwen3.5's fallback pad (<|im_end|>) occurs in every chat prompt.
                attention_mask=torch.ones_like(x),
                max_new_tokens=MAX_NEW,
                do_sample=False,
                eos_token_id=eos,
                pad_token_id=gen_cfg.get("pad_token_id", eos[0]),
                output_logits=True,
                return_dict_in_generate=True,
            )
            new = out.sequences[0, len(ids) :].tolist()
            margins = []
            for step_logits in out.logits:
                top2 = torch.topk(step_logits[0].float(), 2).values
                margins.append(float(top2[0] - top2[1]))
            if i < N_LOGIT:
                logits = model(x).logits[0].float()
                last_logits.append(logits[-1].cpu().numpy())
                v, k = torch.topk(logits, TOPK, dim=-1)
                topk_vals.append(v.cpu().numpy())
                topk_ids.append(k.cpu().numpy().astype(np.int32))
                offsets.append(offsets[-1] + len(ids))
        cases.append(
            {
                "index": i,
                "kind": p["kind"],
                "rendered": text,
                "prompt_ids": ids,
                "greedy": new,
                "greedy_text": tok.decode(new),
                "top2_margin": margins,
            }
        )
        print(
            f"{i:2d} {len(ids):4d} tok -> {len(new):2d} new  min margin {min(margins):.4f}  "
            f"{tok.decode(new)[:60]!r}"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "logits.npz",
        last_logits=np.stack(last_logits),
        topk_vals=np.concatenate(topk_vals),
        topk_ids=np.concatenate(topk_ids),
        offsets=np.array(offsets, dtype=np.int64),
    )
    (args.out / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n")
    rev = (
        (model_dir / "REVISION").read_text().strip() if (model_dir / "REVISION").exists() else None
    )
    meta = {
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "model_revision": rev,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
        "dtype": "float32",
        "attn_implementation": "eager",
        "max_new_tokens": MAX_NEW,
        "eos_token_ids": eos,
        "n_prompts": len(prompts),
        "n_logit_prompts": N_LOGIT,
        "topk": TOPK,
        "chat_template_kwargs": {"enable_thinking": False, "add_generation_prompt": True},
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
