# 03 — M2: Serving (batching, sampling, an HTTP API, and the first race)

**Goal:** turn the model into a server that many clients can use at once, through the same
API as OpenAI. Then measure it against the real engines, vLLM and llama.cpp, on the same GPU.

## What we built

| Piece | File | Plain-language summary |
|---|---|---|
| Static batching | `ember/model/qwen3.py` (`forward_batch`) | Pad several prompts to the same length and run them as one batch |
| Sampler | `ember/sampling.py` | Picks the next token: temperature, top-k, top-p, repetition penalty, seeds |
| Engine | `ember/engine/engine.py` | A background thread that owns the GPU, forms batches and generates |
| Stop strings | `ember/engine/stop.py` | Stops on text like `"END"` even when it's split across several tokens |
| Metrics | `ember/engine/metrics.py` | Prometheus-format counters and histograms at `/metrics` |
| HTTP server | `ember/server/app.py` | `/v1/chat/completions` with streaming, 429 when overloaded, cancel on disconnect |
| Load generator | `bench/loadgen.py` | Fires requests at any OpenAI-compatible server and measures TTFT/TPOT |
| Baselines | `scripts/bench_serving.sh`, `setup_llamacpp.sh` | Run vLLM and llama.cpp on the same prompts |

## The concepts

**Static batching.** Gather up to 8 requests, run them together until *all* finish. The
weakness: a request arriving one millisecond after a batch starts waits for the whole batch.
That's *head-of-line blocking*.

**Sampling.** With temperature 0 we always take the top token (greedy). With temperature > 0 we
draw randomly from the probabilities:

- *top-k* keeps only the k best candidates.
- *top-p* keeps the smallest set of candidates whose probabilities add up to p.

Each request can carry a **seed** so its random draws are reproducible, even when it shares a
batch with others.

**Streaming (SSE).** Instead of waiting for the full answer, the server sends each new piece of
text as a `data: {...}` line. That's why TTFT matters: it's when the user first sees text.

**Backpressure.** If too many requests are in flight, answer **HTTP 429 "try again"**
immediately rather than queueing forever and running out of memory.

**Cancellation.** If the client hangs up, stop generating for it and free its resources.

**Threading** ([ADR-0008](../ADR/0008-serving-process-model.md)). The HTTP server runs on Python's
asyncio event loop, and the engine runs in its own thread. A forward pass takes tens of
milliseconds, so running it on the event loop would freeze all network handling.

## The stories

1. **The bug the load test found.** In a static batch, finished requests kept "growing" their KV
   cache. When the longest prompt also asked for the fewest tokens, it overflowed its reserved
   space and crashed the GPU (a "device-side assert"). Such a crash poisons the GPU for the
   whole process, so every later request failed too. The unit tests missed it because all
   their rows asked for the same number of tokens. Fix: finished rows append nothing. A
   regression test now fails before the fix and passes after.
2. **The test that "hung up" by itself.** A test for the 429 limit kept failing: the server said
   the first request had been *cancelled*. The cause was in the test. Writing
   `next(response.iter_lines())` creates a temporary iterator; when Python garbage-collects
   it, httpx closes the connection, so the client really had hung up. The server was right.
3. **The contaminated benchmark.** The first full benchmark ran while a CUDA toolkit install and
   a C++ compile were using the CPU. Ember is CPU-bound (chapter 02), so those numbers were
   unfair. We deleted them and re-ran everything on an idle machine.
4. **Making vLLM start on 4 GB.** vLLM's defaults failed twice. First it asked for 85% of GPU
   memory, but Windows' desktop uses some, leaving only 3.18 GiB free. Then, after capturing
   CUDA graphs, only 8 KV blocks fit. Its own log suggested the fix: an explicit
   `--kv-cache-memory`. Both settings are documented in the script.

## The race (E-8)

Same GPU, same 32 prompts per test, verified via each server's own token counts:

| | Throughput, all requests at once | TTFT at 0.25 req/s (typical / worst 1%) | Time per token (typical) |
|---|---|---|---|
| Ember M2 (fp32, static batching) | 47 tok/s | 4.8 s / 25 s | 51 ms |
| vLLM (fp16) | 73 tok/s | 0.58 s / 1.5 s | 202 ms |
| llama.cpp (fp16) | **116 tok/s** | **0.13 s / 0.33 s** | **41 ms** |

**How to read this:**

- **Ember loses on TTFT** because of static batching: requests wait for whole batches. M3's
  continuous batching attacks exactly this.
- **Ember beats vLLM on time-per-token here.** vLLM's fp16 math hits the slow cuBLAS path from
  chapter 01 on this tensor-core-less GPU. That's a fact about *this GPU*, not about vLLM in
  general.
- **llama.cpp wins overall.** It does continuous batching *and* ships hand-written fp16 kernels
  that avoid cuBLAS's slow path.

We report losses honestly. A project that says where it loses, and *why*, is far more credible
in an interview than one claiming to beat everything.

## Check yourself

1. What is head-of-line blocking, and why does static batching suffer from it?
2. What's the difference between top-k and top-p?
3. Why does the engine run in its own thread instead of the asyncio loop?
4. Why did the overflow bug escape the unit tests?
5. Why is "Ember beats vLLM on TPOT here" not a general claim?
