"""Check that an agent program still gives the suite what it needs.

The translators read things the programs do not promise to keep: the shape of their
output, and their own records of a session. After a program is updated, this runs one
small prompt through it and reports what came back: readable output, tool calls and
their timing, tokens, and the effort used. Cost and model are reported too, but not
every program gives them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agentic_benchmarks.programs.base import AgentProgram, RunRequest, UnreadableOutput
from agentic_benchmarks.record import NAME_NOT_AVAILABLE, NOT_AVAILABLE
from agentic_benchmarks.runner import start_program

PROMPT = "Run the shell command `echo ready`, then reply with the single word ready."
SHOWN_OF_MESSAGE = 20


@dataclass(frozen=True)
class Finding:
    what: str
    found: bool
    needed: bool  # whether the suite cannot do without it
    detail: str  # what was found, empty when there is nothing to add


def self_check(program: AgentProgram, model: str, effort: str | None, folder: Path, timeout_seconds: int) -> list[Finding]:
    """Run one small prompt through `program` in `folder` and say what the suite could read back."""
    request = RunRequest(prompt=PROMPT, model=model, skills=False, effort=effort, mcp_servers={})
    lines, _ = start_program(program.command(request), folder, timeout_seconds, program.environment(request))
    try:
        output = program.read_output(lines)
    except UnreadableOutput as error:
        return [Finding("output can be read", False, True, str(error))]

    calls = output.tool_calls
    timed = [call for call in calls if NOT_AVAILABLE not in (call.started_seconds, call.duration_seconds)]
    usage = output.usage
    tokens = usage.input_tokens + usage.output_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    effort_used = program.effort_used(lines)
    model = program.model_used(lines)
    requests = program.requests_used(lines)
    message = output.final_message.strip().splitlines()[0] if output.final_message.strip() else ""
    shown = message if len(message) <= SHOWN_OF_MESSAGE else f"{message[:SHOWN_OF_MESSAGE]} ..."
    return [
        Finding("output can be read", True, True, ""),
        Finding("final message", bool(message), True, shown),
        Finding("tool calls", bool(calls), True, str(len(calls)) if calls else ""),
        Finding(
            "timing of tool calls",
            bool(calls) and len(timed) == len(calls),
            True,
            f"{len(timed)} of {len(calls)} have a start and a duration" if calls else "",
        ),
        Finding(
            "tokens",
            tokens > 0,
            True,
            f"{usage.input_tokens} input, {usage.output_tokens} output, {usage.cache_read_tokens} read from cache" if tokens else "",
        ),
        Finding("effort used", effort_used != NAME_NOT_AVAILABLE, True, effort_used if effort_used != NAME_NOT_AVAILABLE else ""),
        Finding("tokens of each request", bool(requests), False, f"{len(requests)} requests" if requests else ""),
        Finding(
            "cost reported by the program",
            output.reported_cost_usd != NOT_AVAILABLE,
            False,
            f"{output.reported_cost_usd} US dollars" if output.reported_cost_usd != NOT_AVAILABLE else "",
        ),
        Finding("model reported by the program", model != NAME_NOT_AVAILABLE, False, model if model != NAME_NOT_AVAILABLE else ""),
    ]
