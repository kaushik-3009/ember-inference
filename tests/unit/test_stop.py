from __future__ import annotations

import pytest

from ember.engine.stop import StopStringMatcher


def _feed(stops: tuple[str, ...], pieces: list[str]) -> tuple[str, bool]:
    m = StopStringMatcher(stops)
    out = []
    for p in pieces:
        text, stopped = m.push(p)
        out.append(text)
        if stopped:
            return "".join(out), True
    return "".join(out) + m.flush(), False


@pytest.mark.parametrize(
    ("pieces", "expected"),
    [
        (["Hello", " wor", "ld", " END", " more"], ("Hello world", True)),
        (["Hello E", "N", "D tail"], ("Hello ", True)),  # stop spans three pieces
        (["no stop ", "E", "N here"], ("no stop EN here", False)),  # partial match released
        (["xEND"], ("x", True)),
    ],
)
def test_stop_matching(pieces: list[str], expected: tuple[str, bool]) -> None:
    # A literal " END" is matched by "END"; the space before it is emitted.
    got = _feed(("END",), pieces)
    if expected[0] == "Hello world":
        assert got == ("Hello world ", True)
    else:
        assert got == expected


def test_earliest_of_several_stops_wins() -> None:
    assert _feed(("bb", "a"), ["xxbba"]) == ("xx", True)
    assert _feed(("bb", "a"), ["xxabb"]) == ("xx", True)


def test_no_stops_passes_through() -> None:
    assert _feed((), ["a", "b"]) == ("ab", False)
