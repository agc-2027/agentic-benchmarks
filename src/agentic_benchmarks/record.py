"""The record of one run of one benchmark by one agent.

Every agent program is translated into this record, so the rest of the suite
(check, cost, comparison of runs) does not depend on which program ran.
One record is one JSON file, named after the run ID.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path


# A number that could not be measured or was not reported.
NOT_AVAILABLE = -1.0
# A name that could not be found.
NAME_NOT_AVAILABLE = "not available"
# Where the cost of a run comes from.
COST_FROM_PROGRAM = "program"
COST_FROM_PRICES = "price table"


class Outcome(StrEnum):
    PASSED = "passed"
    FAILED_CHECK = "failed_check"
    LOOKED_AT_REFERENCE = "looked_at_reference"
    TIMED_OUT = "timed_out"
    HARNESS_ERROR = "harness_error"


@dataclass(frozen=True)
class ToolCall:
    server: str | None  # MCP server the tool belongs to, None for a tool of the agent program itself
    tool: str
    arguments: str  # as JSON text
    started_seconds: float  # when the call began, in seconds since the agent program started; NOT_AVAILABLE if unknown
    duration_seconds: float  # how long the call took; NOT_AVAILABLE if unknown or if the call never finished
    error: str | None  # None when the call succeeded


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    turns: int


@dataclass(frozen=True)
class RequestUsage:
    """The tokens of one request to the model. A run is many requests."""

    input_tokens: int  # not read from the cache and not written to it
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int  # written to the cache and kept for a short time
    long_cache_write_tokens: int  # written to the cache and kept for a long time


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    benchmark: str  # code name
    benchmark_version: int
    suite_version: int  # the version of what every benchmark shares: rules, places, the prompt, the comparison
    prompt: str  # which wording of the question, e.g. "prompt1"
    repeat: int
    program: str  # the agent program, e.g. "opencode"
    program_version: str
    model: str  # the model that was asked for
    model_reported: str  # the model the agent program says it used, NAME_NOT_AVAILABLE when it cannot be found
    effort: str  # the effort the agent program says it used, in its own words; NAME_NOT_AVAILABLE when it does not say
    effort_requested: str | None  # the effort the run asked for, None when it asked for none
    where: str  # "local" or the name of a facility
    skills: bool  # whether the agent could use skills
    started: str  # ISO 8601, UTC
    duration_seconds: float
    usage: Usage
    tool_calls: tuple[ToolCall, ...]
    mcp_servers: dict[str, str]  # connection status of each MCP server at the start, as the program reported it
    outcome: Outcome
    check: dict | None  # the JSON object of the CHECK line, None when the check did not run
    requests: tuple[RequestUsage, ...]  # the tokens of each request, empty when the program's record of them cannot be found
    cost_usd: float  # the cost to use: the program's own figure when it gives one, else the one from the price table
    cost_source: str  # where cost_usd comes from: COST_FROM_PROGRAM, COST_FROM_PRICES or NAME_NOT_AVAILABLE
    priced_cost_usd: float  # each request priced from the price table; NOT_AVAILABLE without requests or without rates
    prices_as_of: str  # the day the rates of that price table last changed, so a run can be priced again after they change
    reported_cost_usd: float  # the agent program's own figure, NOT_AVAILABLE when it reports none
    reference_touched: tuple[str, ...]  # reference paths found in the tool calls
    agent_report: str  # the agent's final message

    def write(self, folder: Path) -> Path:
        path = folder / f"{self.run_id}.json"
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")
        return path

    @classmethod
    def read(cls, path: Path) -> RunRecord:
        stored = json.loads(path.read_text())
        stored["usage"] = Usage(**stored["usage"])
        stored["tool_calls"] = tuple(ToolCall(**call) for call in stored["tool_calls"])
        stored["requests"] = tuple(RequestUsage(**request) for request in stored["requests"])
        stored["outcome"] = Outcome(stored["outcome"])
        stored["reference_touched"] = tuple(stored["reference_touched"])
        return cls(**stored)


def run_id(started: datetime, token: str) -> str:
    """Unique name of a run: when it started (UTC) and a random token.

    The run works only in a folder with this name, so runs do not see each other's files.
    """
    return f"{started:%Y%m%dT%H%M%SZ}-{token}"
