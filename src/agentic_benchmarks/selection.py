"""Choose benchmarks by code name pattern.

A pattern is a code name with * for any part: CMS_STAT_* is every CMS statistics
benchmark, *STAT_* is statistics for every experiment and for none, "all" is everything.
"""

from __future__ import annotations

from collections.abc import Iterable
from fnmatch import fnmatchcase

from agentic_benchmarks.catalogue import Benchmark

EVERYTHING = "all"


class SelectionError(Exception):
    """A pattern other than "all" matches no benchmark."""


def select(benchmarks: Iterable[Benchmark], patterns: Iterable[str], place: str | None = None) -> list[Benchmark]:
    """Benchmarks that match any pattern, each once, sorted by code name.

    With `place`, only those that can run there.
    """
    available = list(benchmarks)
    chosen: dict[str, Benchmark] = {}
    for pattern in patterns:
        glob = "*" if pattern == EVERYTHING else pattern
        matches = [b for b in available if fnmatchcase(b.code, glob)]
        if not matches and pattern != EVERYTHING:
            raise SelectionError(f"no benchmark matches '{pattern}'")
        chosen.update({b.code: b for b in matches})
    return [chosen[code] for code in sorted(chosen) if place is None or place in chosen[code].runs_on]
