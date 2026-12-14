"""Find tool calls that touched a reference folder.

Agents are told that opening a reference counts as a failure. This scan does not rely on
the agent reporting it: it looks for paths with a folder called "reference" in the
arguments of every tool call.

It finds paths that contain a slash, such as reference/fit.json or ./reference/.
It does not find a bare "reference" with no slash (as in `ls reference`), because that
cannot be told apart from the word in a sentence.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import PurePosixPath

from agentic_benchmarks.record import ToolCall

REFERENCE_FOLDER = "reference"
PATH_LIKE = re.compile(r"[\w./~-]+")


def reference_paths_touched(tool_calls: Iterable[ToolCall]) -> tuple[str, ...]:
    """Paths inside a reference folder that appear in the arguments, each once, in order."""
    touched: list[str] = []
    for call in tool_calls:
        for candidate in PATH_LIKE.findall(call.arguments):
            is_path = "/" in candidate
            if is_path and REFERENCE_FOLDER in PurePosixPath(candidate).parts and candidate not in touched:
                touched.append(candidate)
    return tuple(touched)
