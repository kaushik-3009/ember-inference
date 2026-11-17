from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ember.sampling import SamplingParams


@dataclass
class Request:
    request_id: str
    prompt_ids: list[int]
    params: SamplingParams
    tenant: str = "default"
    arrival_time: float = field(default_factory=time.monotonic)
    cancelled: threading.Event = field(default_factory=threading.Event, repr=False)


@dataclass
class RequestOutput:
    request_id: str
    text: str  # new text since the previous output (a delta)
    token_ids: list[int]  # new token ids since the previous output
    finished: bool = False
    finish_reason: str | None = None  # stop | length | cancelled | error
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


OutputSink = Callable[[RequestOutput], None]
