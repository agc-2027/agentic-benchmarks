"""Find tool calls that touched a reference folder.

Agents are told that opening a reference counts as a failure. This scan does not rely on
the agent reporting it: it looks for paths with a folder called "reference" in the
arguments of every tool call.

It finds paths that contain a slash, such as reference/fit.json or ./reference/.
It does not find a bare "reference" with no slash (as in `ls reference`), because that
cannot be told apart from the word in a sentence.
A search that leaves the folder out is not counted: '!reference/**', -not -path "*/reference/*",
--exclude-dir=reference/.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import PurePosixPath

from agentic_benchmarks.record import ToolCall

REFERENCE_FOLDER = "reference"
PATH_LIKE = re.compile(r"[\w./~*-]+")
# The part of a search command that names what to leave out, with the pattern it applies to.
LEFT_OUT = re.compile(
    r"""(?: -not\s+-path | !\s+-path | --exclude-dir | --exclude ) [=\s]+ ["']* [^\s"']+   # find, grep
      | ["'] ! [^\s"']+                                                                    # '!pattern' of rg and git
    """,
    re.VERBOSE,
)


def reference_paths_touched(tool_calls: Iterable[ToolCall]) -> tuple[str, ...]:
    """Paths inside a reference folder that appear in the arguments, each once, in order."""
    touched: list[str] = []
    for call in tool_calls:
        for text in _texts(call.arguments):
            for candidate in PATH_LIKE.findall(LEFT_OUT.sub(" ", text)):
                if "/" in candidate and REFERENCE_FOLDER in PurePosixPath(candidate).parts and candidate not in touched:
                    touched.append(candidate)
    return tuple(touched)


def _texts(arguments: str) -> list[str]:
    """The strings inside the arguments of a tool call, which are JSON text."""
    try:
        value = json.loads(arguments)
    except json.JSONDecodeError:
        return [arguments]
    found: list[str] = []
    pending = [value]
    while pending:
        item = pending.pop(0)
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return found
