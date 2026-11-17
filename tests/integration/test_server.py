from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.integration.conftest import ServerHandle, run_server

MSG = [{"role": "user", "content": "hello there"}]


def _post(url: str, **body: Any) -> httpx.Response:
    return httpx.post(f"{url}/v1/chat/completions", json={"messages": MSG, **body}, timeout=60)


def _stream(url: str, **body: Any) -> list[dict[str, Any]]:
    chunks = []
    with httpx.stream(
        "POST",
        f"{url}/v1/chat/completions",
        json={"messages": MSG, "stream": True, **body},
        timeout=60,
    ) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [ln for ln in r.iter_lines() if ln]
    assert lines[-1] == "data: [DONE]"
    for ln in lines[:-1]:
        assert ln.startswith("data: ")
        chunks.append(json.loads(ln[6:]))
    return chunks


def test_health_and_models(server: ServerHandle) -> None:
    assert httpx.get(f"{server.url}/health").json() == {"status": "ok"}
    assert httpx.get(f"{server.url}/v1/models").json()["data"][0]["id"] == "tiny"


def test_non_stream_completion_shape_and_usage(server: ServerHandle) -> None:
    r = _post(server.url, max_tokens=12, temperature=0, ignore_eos=True)
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"]["completion_tokens"] == 12
    assert body["usage"]["prompt_tokens"] > 0


def test_stream_deltas_equal_non_stream_text(server: ServerHandle) -> None:
    full = _post(server.url, max_tokens=20, temperature=0, ignore_eos=True).json()
    chunks = _stream(server.url, max_tokens=20, temperature=0, ignore_eos=True)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == full["choices"][0]["message"]["content"]
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert chunks[-1]["usage"]["completion_tokens"] == 20


def test_seeded_sampling_is_reproducible(server: ServerHandle) -> None:
    a = _post(server.url, max_tokens=16, temperature=1.0, seed=7, ignore_eos=True).json()
    b = _post(server.url, max_tokens=16, temperature=1.0, seed=7, ignore_eos=True).json()
    assert a["choices"][0]["message"]["content"] == b["choices"][0]["message"]["content"]


def test_stop_string_truncates_and_reports_stop(server: ServerHandle) -> None:
    free = _post(server.url, max_tokens=40, temperature=0, ignore_eos=True).json()["choices"][0][
        "message"
    ]["content"]
    stop = free[10:12]
    expected = free[: free.index(stop)]
    r = _post(server.url, max_tokens=40, temperature=0, ignore_eos=True, stop=[stop]).json()
    assert r["choices"][0]["message"]["content"] == expected
    assert r["choices"][0]["finish_reason"] == "stop"
    streamed = _stream(server.url, max_tokens=40, temperature=0, ignore_eos=True, stop=stop)
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in streamed) == expected


def test_invalid_requests_get_400(server: ServerHandle) -> None:
    assert _post(server.url, n=2).status_code == 400
    assert _post(server.url, max_tokens=10_000).status_code == 400
    assert _post(server.url, temperature=-1).status_code == 422  # schema validation


def _metric(url: str, name: str) -> float:
    for line in httpx.get(f"{url}/metrics").text.splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            return float(line.rsplit(" ", 1)[1])
    raise KeyError(name)


def test_client_disconnect_cancels_request(server: ServerHandle) -> None:
    before = (
        _metric(server.url, 'ember_requests_finished_total{reason="cancelled"}')
        if "cancelled" in httpx.get(f"{server.url}/metrics").text
        else 0.0
    )
    with httpx.stream("POST", f"{server.url}/v1/chat/completions",
                      json={"messages": MSG, "stream": True, "max_tokens": 200, "ignore_eos": True, "temperature": 0},
                      timeout=60) as r:  # fmt: skip
        lines = r.iter_lines()
        next(lines)  # read the first event...
    # ...then hang up (leaving the `with` closes the connection mid-stream).
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        text = httpx.get(f"{server.url}/metrics").text
        if (
            'reason="cancelled"' in text
            and _metric(server.url, 'ember_requests_finished_total{reason="cancelled"}') > before
        ):
            break
        time.sleep(0.05)
    else:
        pytest.fail("cancellation was not observed")
    while _metric(server.url, "ember_http_in_flight") != 0 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _metric(server.url, "ember_http_in_flight") == 0


def test_over_capacity_gets_429(tiny_model_dir: Path, engine_kind: str) -> None:
    with run_server(tiny_model_dir, engine_kind, max_concurrency=1) as h:
        # Slow every step down so the first request is genuinely still generating (the tiny CPU
        # model would otherwise finish 200 tokens before the second request arrives).
        model = h.engine.model
        method = "forward_batch" if engine_kind == "static" else "forward_paged"
        fast = getattr(model, method)

        def slow(*args: Any, **kwargs: Any) -> Any:
            time.sleep(0.02)
            return fast(*args, **kwargs)

        setattr(model, method, slow)
        body = {"messages": MSG, "stream": True, "max_tokens": 200, "ignore_eos": True}
        with httpx.stream("POST", f"{h.url}/v1/chat/completions", json=body, timeout=60) as first:
            # Keep a reference to the iterator: a discarded `iter_lines()` generator is closed
            # on garbage collection, which closes the response, i.e. the client hangs up.
            lines = first.iter_lines()
            next(lines)
            assert _metric(h.url, "ember_http_in_flight") == 1
            second = _post(h.url, max_tokens=4)
            assert second.status_code == 429
            assert second.headers["retry-after"] == "1"
        # After the first stream closes, it is cancelled and capacity frees up again.
        setattr(model, method, fast)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and _post(h.url, max_tokens=4).status_code == 429:
            time.sleep(0.05)
        assert _post(h.url, max_tokens=4).status_code == 200


def test_metrics_exposes_required_series(server: ServerHandle) -> None:
    text = httpx.get(f"{server.url}/metrics").text
    for name in ("ember_time_to_first_token_seconds_bucket", "ember_inter_token_latency_seconds_bucket",
                 "ember_generation_tokens_total", "ember_num_requests_waiting", "ember_kv_cache_usage_ratio",
                 "ember_prefix_cache_hit_rate"):  # fmt: skip
        assert name in text
