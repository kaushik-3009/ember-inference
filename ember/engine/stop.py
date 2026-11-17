"""Stop-string handling on streamed text (failure mode F10).

A stop string can span several tokens, so text that might be the start of a stop string is held
back until it is either confirmed (the stop matched: finish, emit nothing of it) or ruled out
(emit it). The matched stop string itself is never emitted, matching OpenAI's behaviour.
"""

from __future__ import annotations


class StopStringMatcher:
    def __init__(self, stops: tuple[str, ...]) -> None:
        self.stops = tuple(s for s in stops if s)
        self.held = ""

    def push(self, delta: str) -> tuple[str, bool]:
        """Feed new text. Returns (text safe to emit now, stopped?)."""
        if not self.stops:
            return delta, False
        buf = self.held + delta
        hit = min((i for s in self.stops if (i := buf.find(s)) >= 0), default=-1)
        if hit >= 0:
            self.held = ""
            return buf[:hit], True
        # Hold back the longest suffix of buf that is a proper prefix of some stop string.
        keep = 0
        for s in self.stops:
            for n in range(min(len(s) - 1, len(buf)), 0, -1):
                if buf.endswith(s[:n]):
                    keep = max(keep, n)
                    break
        self.held = buf[len(buf) - keep :] if keep else ""
        return buf[: len(buf) - keep], False

    def flush(self) -> str:
        """End of generation without a stop: release whatever is held."""
        out, self.held = self.held, ""
        return out
