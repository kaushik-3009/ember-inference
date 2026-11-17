# ADR-0008: One process — asyncio HTTP front end + a dedicated engine thread that owns the GPU

- Status: Accepted (2026-11-17), for M2. Revisit after M3 with measurements.

## Context
The HTTP layer (`/v1/chat/completions`, SSE streaming, cancellation, admission control) must not
stall the engine loop, and the engine loop must not stall the HTTP layer. Python has a GIL.
PyTorch releases the GIL inside kernel launches and synchronizations, but scheduling, sampling
bookkeeping and detokenization are pure Python.

## Options
1. **Engine in the asyncio event loop.** Every `forward()` blocks the event loop for the whole
   step (tens of ms), so SSE writes, new connections and disconnect detection all stall.
   Rejected.
2. **One process: asyncio front end + one engine thread.** The two sides communicate through a
   thread-safe submit queue (front → engine) and `loop.call_soon_threadsafe` into per-request
   `asyncio.Queue`s (engine → front). Simple, nothing to serialize, shared tokenizer.
   GIL contention between HTTP work and the engine's Python work is the risk.
3. **Two processes** (front end process + engine process, ZMQ/pipes; vLLM's design since its V1
   engine). No GIL contention and fault isolation, but outputs must be serialized, there are two
   tokenizers, and it is more code. It pays off when the front end's Python work is a significant
   share of the step time.

## Decision
Option 2. The engine thread owns the model and the GPU, runs `step()` in a loop, and is the
only writer of scheduling state. The front end:
- validates and tokenizes (the chat template is applied in the handler, not the engine thread),
- enforces admission (`max_num_seqs` running + `max_queue` waiting; beyond that → **429** with
  `Retry-After`),
- turns a client disconnect into `engine.abort(request_id)`,
- formats SSE.

Detokenization runs in the engine thread for now, because stop strings must be detected there
to finish a sequence. That is a known cost that can move later.

## Consequences
- An interview answer for "why not two processes?": "I measured first. If the host-side share of
  a step stays significant after CUDA graphs (M4), the front end moves out of process. That is
  vLLM's reason for doing it."
- Measurement hook: the engine records per-step time split into schedule / forward / sample /
  postprocess, so GIL contention shows up as postprocess growth under HTTP load.
- Engine exceptions fail all in-flight requests with an `error` finish and mark `/health`
  unhealthy (F7). The thread does not die silently.
