"""Prompt-lookup (n-gram) drafting (M6a, ADR-0014).

The draft for a sequence is what followed the most recent earlier occurrence of its last n
tokens (n from `n_max` down to `n_min`), up to k tokens. No model, no GPU: it costs a scan of
the sequence on the host. It works when the output repeats its input or itself (summaries,
code edits, quoting, extraction) and proposes nothing otherwise.
"""

from __future__ import annotations

from collections.abc import Sequence


def propose(tokens: Sequence[int], k: int, n_max: int = 3, n_min: int = 1) -> list[int]:
    """Up to `k` draft tokens continuing `tokens`, or [] if no n-gram of the suffix recurs."""
    t = len(tokens)
    if k <= 0:
        return []
    for n in range(min(n_max, t - 1), n_min - 1, -1):
        suffix = list(tokens[t - n :])
        first = suffix[0]
        # most recent earlier match: scan start positions right to left, excluding the suffix
        for i in range(t - n - 1, -1, -1):
            if tokens[i] == first and list(tokens[i : i + n]) == suffix:
                return list(tokens[i + n : i + n + k])
    return []
