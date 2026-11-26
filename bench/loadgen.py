"""Client-side load generator for any OpenAI-compatible /v1/chat/completions server.

    python -m bench.loadgen --url http://127.0.0.1:8000 --workload chat --num-requests 64 \
        --rate 2 --label ember-m2

Measures, per request, client-side (DESIGN.md section 7): TTFT, chunk ITL, TPOT, E2E. Aggregates
p50/p99, output throughput over the measurement window, and failures (incl. HTTP 429).

Workloads are synthetic and seeded so every engine sees the same requests:
  chat:    prompt ~ lognormal (median 128, clipped 16..512 words), output ~ lognormal
           (median 128, clipped 16..256 tokens). A stand-in for ShareGPT-style chat until M7
           replays the real dataset.
  copy:    "repeat the following text exactly" over 80..160 words, output 128 tokens: the output
           quotes the prompt, as in editing or RAG (prompt-lookup speculative decoding, M6).
  long:    long-prompt summarization: prompt 450..550 words (~600-750 tokens; sized so fp32 KV fits
           max_model_len 1024 on a 4 GB GPU), output 64 tokens.
  shared:  one fixed 400-word context + an 8..40-word question, output 64 tokens (prefix caching).
  multiturn: conversations of 4 turns: a 120..180-word opening message, then 10..40-word
           follow-ups; each turn resends the whole history including the server's actual
           replies (64 tokens each), sent as soon as the previous reply ends. Conversations
           start at rate/4 per second, so --rate is still requests per second.
Outputs use ignore_eos + max_tokens so output lengths are identical across engines.
Arrivals are Poisson at --rate req/s, or all at t=0 with --rate inf (offline throughput).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from bench.envinfo import ClockSampler, write_result

WORDS = [
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "was",
    "for",
    "on",
    "that",
    "with",
    "as",
    "by",
    "at",
    "from",
    "his",
    "her",
    "this",
    "which",
    "or",
    "had",
    "not",
    "are",
    "but",
    "were",
    "an",
    "they",
    "one",
    "their",
    "all",
    "she",
    "been",
    "has",
    "more",
    "when",
    "will",
    "would",
    "there",
    "what",
    "about",
    "if",
    "out",
    "up",
    "into",
    "so",
    "can",
    "time",
    "only",
    "other",
    "new",
    "some",
    "could",
    "these",
    "two",
    "may",
    "first",
    "then",
    "do",
    "any",
    "like",
    "my",
    "now",
    "over",
    "such",
    "our",
    "man",
    "me",
    "even",
    "most",
    "made",
    "after",
    "also",
    "did",
    "many",
    "before",
    "must",
    "through",
    "back",
    "years",
    "where",
    "much",
    "your",
    "way",
    "well",
    "down",
    "should",
    "because",
    "each",
    "just",
    "those",
    "people",
    "how",
    "too",
    "little",
    "state",
    "good",
    "very",
    "make",
    "world",
    "still",
    "own",
    "see",
    "men",
    "work",
    "long",
    "get",
    "here",
    "between",
    "both",
    "life",
    "being",
    "under",
    "never",
    "day",
    "same",
    "another",
    "know",
    "while",
    "last",
    "might",
    "us",
    "great",
    "old",
    "year",
    "off",
    "come",
    "since",
    "against",
    "go",
    "came",
    "right",
    "used",
    "take",
    "three",
]


@dataclass
class Spec:
    prompt: str
    max_tokens: int
    tenant: str | None = None  # sent as the OpenAI `user` field (Ember: the tenant id)


@dataclass
class Result:
    ok: bool
    status: int
    ttft: float | None = None
    e2e: float | None = None
    chunk_gaps: list[float] = field(default_factory=list)
    output_tokens: int = 0
    prompt_tokens: int = 0
    finish_reason: str | None = None
    usage_reported: bool = False
    error: str | None = None
    text: str = ""  # the reply (multiturn sends it back in the next turn); not written out
    turn: int = 0  # multiturn: 0-based turn within its conversation
    tenant: str | None = None  # mixed: which tenant sent it


TURNS = 4  # multiturn: turns per conversation


def make_conversations(n: int, seed: int) -> list[list[Spec]]:
    """`n` requests as ceil(n / TURNS) conversations of TURNS user messages each."""
    rng = random.Random(seed)

    def text(k: int) -> str:
        return " ".join(rng.choice(WORDS) for _ in range(k))

    convs = []
    for _ in range(-(-n // TURNS)):
        first = Spec(f"Let's talk about this text: {text(rng.randint(120, 180))}", 64)
        convs.append([first] + [Spec(f"Now: {text(rng.randint(10, 40))}", 64)
                                for _ in range(TURNS - 1)])  # fmt: skip
    return convs


def make_workload(name: str, n: int, seed: int) -> list[Spec]:
    rng = random.Random(seed)

    def text(k: int) -> str:
        return " ".join(rng.choice(WORDS) for _ in range(k))

    specs = []
    # "shared": one fixed ~400-word context (like a RAG system prompt) + a short question, so
    # every prompt starts with the same ~500 tokens (prefix caching, M5).
    context = " ".join(random.Random(4242).choice(WORDS) for _ in range(400))
    for _ in range(n):
        if name == "shared":
            specs.append(
                Spec(
                    f"Answer using the context.\n\n{context}\n\nQuestion: {text(rng.randint(8, 40))}",
                    64,
                )
            )
            continue
        if name == "mixed":
            # Two tenants sharing one server: "heavy" (3 of 4 requests) sends long documents,
            # "light" sends short questions. Scheduling policies (M5c) decide who waits.
            if rng.random() < 0.25:
                specs.append(Spec(f"Answer briefly: {text(rng.randint(20, 60))}", 32, "light"))
            else:
                doc = text(rng.randint(400, 500))
                specs.append(Spec(f"Summarize the following document.\n\n{doc}", 64, "heavy"))
            continue
        if name == "chat":
            p = int(min(max(rng.lognormvariate(math.log(128), 0.6), 16), 512))
            o = int(min(max(rng.lognormvariate(math.log(128), 0.6), 16), 256))
            specs.append(Spec(f"Continue this text: {text(p)}", o))
        elif name == "copy":
            # Output that quotes the prompt (editing, RAG answers, code changes): the regime
            # prompt-lookup speculative decoding (M6) is built for.
            doc = text(rng.randint(80, 160))
            specs.append(Spec(f"Repeat the following text exactly.\n\n{doc}", 128))
        elif name == "long":
            specs.append(
                Spec(f"Summarize the following document.\n\n{text(rng.randint(450, 550))}", 64)
            )
        else:
            raise ValueError(name)
    return specs


async def one(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    spec: Spec,
    history: list[dict[str, str]] | None = None,
) -> Result:
    body = {
        "model": model,
        "messages": [*(history or []), {"role": "user", "content": spec.prompt}],
        "max_tokens": spec.max_tokens,
        "temperature": 0,
        "stream": True,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
        # Identical prompts on every engine: Qwen3's template with thinking disabled.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if spec.tenant is not None:
        body["user"] = spec.tenant
    t0 = time.perf_counter()
    res = Result(ok=False, status=0, tenant=spec.tenant)
    last = None
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
            res.status = r.status_code
            if r.status_code != 200:
                res.error = (await r.aread()).decode()[:200]
                return res
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:])
                if d.get("usage"):
                    res.usage_reported = True
                    res.output_tokens = d["usage"].get("completion_tokens", 0)
                    res.prompt_tokens = d["usage"].get("prompt_tokens", 0)
                if d.get("error"):
                    res.error = str(d["error"].get("message"))[:200]
                ch = d.get("choices") or []
                if ch and ch[0].get("finish_reason"):
                    res.finish_reason = ch[0]["finish_reason"]
                if ch and ch[0].get("delta", {}).get("content"):
                    res.text += ch[0]["delta"]["content"]
                    now = time.perf_counter()
                    if res.ttft is None:
                        res.ttft = now - t0
                    elif last is not None:
                        res.chunk_gaps.append(now - last)
                    last = now
        res.e2e = time.perf_counter() - t0
        if not res.usage_reported:
            # No usage block in the stream: count content chunks (one token per chunk on
            # servers without speculative decoding). Recorded so the report can say so.
            res.output_tokens = len(res.chunk_gaps) + (1 if res.ttft is not None else 0)
        res.ok = res.ttft is not None and res.finish_reason in ("length", "stop")
        if not res.ok and res.error is None:
            res.error = f"finish_reason={res.finish_reason} ttft={res.ttft}"
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        res.error = repr(exc)[:200]
    return res


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(q / 100 * len(s)) - 1))]


async def run(
    url: str, model: str, specs: list[Spec], rate: float, seed: int, concurrency: int
) -> tuple[list[Result], float]:
    rng = random.Random(seed + 1)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0), limits=limits) as client:
        tasks = []
        t0 = time.perf_counter()
        for spec in specs:
            tasks.append(asyncio.create_task(one(client, url, model, spec)))
            if math.isfinite(rate):
                await asyncio.sleep(rng.expovariate(rate))
        results = await asyncio.gather(*tasks)
        return list(results), time.perf_counter() - t0


async def conversation(
    client: httpx.AsyncClient, url: str, model: str, turns: list[Spec]
) -> list[Result]:
    """One conversation: each turn waits for the previous reply and sends the whole history."""
    history: list[dict[str, str]] = []
    out = []
    for i, spec in enumerate(turns):
        res = await one(client, url, model, spec, history)
        res.turn = i
        out.append(res)
        if not res.ok:
            break  # the rest of the conversation can't be sent
        history += [{"role": "user", "content": spec.prompt},
                    {"role": "assistant", "content": res.text}]  # fmt: skip
    return out


async def run_conversations(
    url: str, model: str, convs: list[list[Spec]], rate: float, seed: int, concurrency: int
) -> tuple[list[Result], float]:
    rng = random.Random(seed + 1)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0), limits=limits) as client:
        tasks = []
        t0 = time.perf_counter()
        for turns in convs:
            tasks.append(asyncio.create_task(conversation(client, url, model, turns)))
            if math.isfinite(rate):
                await asyncio.sleep(rng.expovariate(rate / TURNS))
        results = await asyncio.gather(*tasks)
        return [r for conv in results for r in conv], time.perf_counter() - t0


def summarize(results: list[Result], wall: float) -> dict[str, Any]:
    ok = [r for r in results if r.ok]
    ttft = [r.ttft for r in ok if r.ttft is not None]
    gaps = [g for r in ok for g in r.chunk_gaps]
    tpot = [(r.e2e - r.ttft) / (r.output_tokens - 1) for r in ok
            if r.e2e is not None and r.ttft is not None and r.output_tokens > 1]  # fmt: skip
    out_tokens = sum(r.output_tokens for r in ok)

    def ms(x: float | None) -> float | None:
        return None if x is None else x * 1e3

    return {
        "requests": len(results),
        "succeeded": len(ok),
        "failed": len(results) - len(ok),
        "http_429": sum(1 for r in results if r.status == 429),
        "wall_s": wall,
        "output_tokens": out_tokens,
        "output_tok_s": out_tokens / wall if wall else None,
        "token_counts_from": "usage" if all(r.usage_reported for r in ok) else "chunk_count",
        "ttft_ms_p50": ms(pct(ttft, 50)),
        "ttft_ms_p99": ms(pct(ttft, 99)),
        "itl_ms_p50": ms(pct(gaps, 50)),
        "itl_ms_p99": ms(pct(gaps, 99)),
        "tpot_ms_p50": ms(pct(tpot, 50)),
        "tpot_ms_p99": ms(pct(tpot, 99)),
        "e2e_ms_p50": ms(pct([r.e2e for r in ok if r.e2e], 50)),
        "mean_tokens_per_chunk": (out_tokens / max(1, sum(len(r.chunk_gaps) + 1 for r in ok))),
        "first_errors": [r.error for r in results if r.error][:3],
        # multiturn: first turns (nothing to reuse) vs follow-ups (history cached)
        **(
            {
                "ttft_ms_p50_turn1": ms(pct([r.ttft for r in ok if r.turn == 0 and r.ttft], 50)),
                "ttft_ms_p50_later": ms(pct([r.ttft for r in ok if r.turn > 0 and r.ttft], 50)),
                "ttft_ms_p99_later": ms(pct([r.ttft for r in ok if r.turn > 0 and r.ttft], 99)),
                "prompt_tokens_mean_later": statistics.mean(
                    [r.prompt_tokens for r in ok if r.turn > 0] or [0]
                ),
            }
            if any(r.turn for r in results)
            else {}
        ),
        # mixed: first-token latency per tenant
        **{
            f"ttft_ms_p{q}_tenant_{t}": ms(pct([r.ttft for r in ok if r.tenant == t and r.ttft], q))
            for t in sorted({r.tenant for r in results if r.tenant})
            for q in (50, 99)
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument(
        "--workload",
        default="chat",
        choices=["chat", "long", "shared", "multiturn", "mixed", "copy"],
    )
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument(
        "--rate", type=float, default=float("inf"), help="req/s (Poisson); inf = all at t=0"
    )
    ap.add_argument("--concurrency", type=int, default=256, help="client connection cap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    sampler = ClockSampler()
    if args.workload == "multiturn":
        warm_c = make_conversations(args.warmup, seed=999)
        asyncio.run(
            run_conversations(args.url, args.model, warm_c, float("inf"), 0, args.concurrency)
        )
        convs = make_conversations(args.num_requests, args.seed)
        with sampler:
            results, wall = asyncio.run(
                run_conversations(
                    args.url, args.model, convs, args.rate, args.seed, args.concurrency
                )
            )
    else:
        warm = make_workload(args.workload, args.warmup, seed=999)
        asyncio.run(run(args.url, args.model, warm, float("inf"), 0, args.concurrency))
        specs = make_workload(args.workload, args.num_requests, args.seed)
        with sampler:
            results, wall = asyncio.run(
                run(args.url, args.model, specs, args.rate, args.seed, args.concurrency)
            )
    summary = summarize(results, wall)
    summary["clocks"] = sampler.summary()
    path = write_result(
        f"loadgen_{args.label}",
        {"args": {k: str(v) for k, v in vars(args).items()}, "summary": summary,
         "per_request": [asdict(r) | {"chunk_gaps": None, "text": None} for r in results]},
    )  # fmt: skip
    keys = ("succeeded", "failed", "http_429", "output_tok_s", "ttft_ms_p50", "ttft_ms_p99",
            "itl_ms_p50", "itl_ms_p99", "tpot_ms_p50", "tpot_ms_p99")  # fmt: skip
    keys += tuple(k for k in summary if "_tenant_" in k)
    keys += tuple(k for k in ("ttft_ms_p50_turn1", "ttft_ms_p50_later", "ttft_ms_p99_later",
                              "prompt_tokens_mean_later") if summary.get(k) is not None)  # fmt: skip
    print(args.label, args.workload, f"rate={args.rate}",
          " ".join(f"{k}={summary[k]:.1f}" if isinstance(summary[k], float) else f"{k}={summary[k]}" for k in keys))  # fmt: skip
    print(f"raw: {path}")
    if summary["failed"]:
        print("errors:", summary["first_errors"])


if __name__ == "__main__":
    main()
