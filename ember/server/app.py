"""OpenAI-compatible HTTP front end (ADR-0008).

Endpoints: POST /v1/chat/completions (stream or not), GET /health, GET /metrics, GET /v1/models.

Admission control: at most `max_concurrency` requests in flight (running + waiting in the
engine). Beyond that the server answers 429 with Retry-After instead of queueing unboundedly.
A client disconnect cancels the request in the engine (failure mode F5).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from ember.engine.base import EngineBase
from ember.engine.types import Request as EngineRequest
from ember.engine.types import RequestOutput
from ember.sampling import SamplingParams

SLOW_CONSUMER_LIMIT = 4096  # buffered outputs before a stalled stream is cancelled (F6)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    stream: bool = False
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=1.0, ge=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = Field(default=0, ge=0)  # extension
    repetition_penalty: float = Field(default=1.0, gt=0)  # extension
    stop: str | list[str] | None = None
    seed: int | None = None
    n: int = 1
    user: str | None = None  # used as the tenant id
    ignore_eos: bool = False  # extension, for benchmarks
    enable_thinking: bool = False  # Qwen3 chat-template switch
    chat_template_kwargs: dict[str, Any] | None = None  # vLLM/llama.cpp-compatible form


def _error(
    status: int, message: str, kind: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": kind}}, status_code=status, headers=headers
    )


def create_app(
    engine: EngineBase, model_name: str, max_concurrency: int = 64, default_max_tokens: int = 256
) -> FastAPI:
    app = FastAPI(title="Ember")
    state: dict[str, int] = {"in_flight": 0}

    @app.get("/health")
    async def health() -> Response:
        ok = engine.metrics.healthy
        return JSONResponse({"status": "ok" if ok else "unhealthy"}, status_code=200 if ok else 503)

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(
            engine.metrics.render()
            + f"# TYPE ember_http_in_flight gauge\nember_http_in_flight {state['in_flight']}\n"
        )

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "ember"}],
        }

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(body: ChatCompletionRequest, http: Request) -> Response:
        if body.n != 1:
            return _error(400, "only n=1 is supported", "invalid_request_error")
        if state["in_flight"] >= max_concurrency:
            return _error(
                429, "server at max concurrency", "rate_limit_error", {"Retry-After": "1"}
            )

        try:
            template_kwargs = {
                "enable_thinking": body.enable_thinking,
                **(body.chat_template_kwargs or {}),
            }
            prompt_ids = engine.tok.encode_chat(
                [m.model_dump() for m in body.messages], add_generation_prompt=True, **template_kwargs
            )  # fmt: skip
            stop = (body.stop,) if isinstance(body.stop, str) else tuple(body.stop or ())
            params = SamplingParams(
                temperature=body.temperature, top_k=body.top_k, top_p=body.top_p,
                repetition_penalty=body.repetition_penalty,
                max_tokens=body.max_completion_tokens or body.max_tokens or default_max_tokens,
                stop=stop, seed=body.seed, ignore_eos=body.ignore_eos,
            )  # fmt: skip
        except ValueError as exc:
            return _error(400, str(exc), "invalid_request_error")
        total = len(prompt_ids) + params.max_tokens
        if total > engine.max_model_len or not engine.fits_alone(
            len(prompt_ids), params.max_tokens
        ):
            return _error(
                400,
                f"prompt ({len(prompt_ids)} tokens) + max_tokens ({params.max_tokens}) exceeds "
                f"max_model_len {engine.max_model_len} or the memory budget",
                "invalid_request_error",
            )

        rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        req = EngineRequest(rid, prompt_ids, params, tenant=body.user or "default")
        loop = asyncio.get_running_loop()
        outq: asyncio.Queue[RequestOutput] = asyncio.Queue()

        def sink(out: RequestOutput) -> None:  # called from the engine thread
            loop.call_soon_threadsafe(outq.put_nowait, out)

        state["in_flight"] += 1
        engine.add_request(req, sink)
        created = int(time.time())
        name = body.model or model_name

        async def outputs() -> AsyncIterator[RequestOutput]:
            try:
                while True:
                    if outq.qsize() > SLOW_CONSUMER_LIMIT:
                        engine.abort(req)
                    out = await outq.get()
                    yield out
                    if out.finished:
                        return
            finally:
                if not req.cancelled.is_set():
                    engine.abort(req)  # no-op if already finished; cancels if the client left
                state["in_flight"] -= 1

        if not body.stream:
            text, last = [], None
            async for out in outputs():
                if await http.is_disconnected():
                    engine.abort(req)
                text.append(out.text)
                last = out
            assert last is not None
            if last.finish_reason == "error":
                return _error(500, last.error or "engine error", "server_error")
            return JSONResponse({
                "id": rid, "object": "chat.completion", "created": created, "model": name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text)},
                             "finish_reason": last.finish_reason}],
                "usage": {"prompt_tokens": last.prompt_tokens, "completion_tokens": last.completion_tokens,
                          "total_tokens": last.prompt_tokens + last.completion_tokens},
            })  # fmt: skip

        async def sse() -> AsyncIterator[bytes]:
            def chunk(
                delta: dict[str, Any],
                finish: str | None,
                usage: dict[str, int] | None = None,
                error: str | None = None,
            ) -> bytes:
                obj: dict[str, Any] = {
                    "id": rid, "object": "chat.completion.chunk", "created": created, "model": name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }  # fmt: skip
                if usage is not None:
                    obj["usage"] = usage
                if error is not None:  # engine failure: say why, not just finish_reason=error
                    obj["error"] = {"message": error, "type": "server_error"}
                return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()

            yield chunk({"role": "assistant", "content": ""}, None)
            async for out in outputs():
                if out.text:
                    yield chunk({"content": out.text}, None)
                if out.finished:
                    usage = {"prompt_tokens": out.prompt_tokens, "completion_tokens": out.completion_tokens,
                             "total_tokens": out.prompt_tokens + out.completion_tokens}  # fmt: skip
                    yield chunk({}, out.finish_reason, usage, out.error)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(
            sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    return app
