"""The places a benchmark can run: a laptop, or an analysis facility.

A place is one file, places/<name>.yaml:

    text: |
      How the agent works here, in words for the agent.
    mcp_servers:
      <server name>: <address>
    values:
      <name>: <what a question's {name} placeholder is replaced with>

One question runs at several places. What differs between them is here, not in the question.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PLACES_FOLDER = "places"


@dataclass(frozen=True)
class Place:
    name: str
    text: str
    mcp_servers: dict[str, str]  # server name to address
    values: dict[str, str]  # fills the {name} placeholders of the questions


def load_place(root: Path, name: str) -> Place:
    described = yaml.safe_load((root / PLACES_FOLDER / f"{name}.yaml").read_text())
    return Place(
        name=name,
        text=described["text"],
        mcp_servers=described.get("mcp_servers", {}),
        values=described.get("values", {}),
    )
