"""Translator for OpenCode, run as `opencode run --format json`.

The output is one JSON event per line, each with a `part`:
    step_start    a model step begins
    tool_use      a finished tool call: tool name, input, output, start and end time
    text          a piece of the assistant's text; one part can arrive in several pieces
    step_finish   why the step ended ("tool-calls", "stop", ...), its cost and its tokens
    error         the run failed
OpenCode does not name the model in its output; its export of the session does.

OpenCode calls the effort a variant of the model. Its export of a session names the variant
that was used; a run that asked for none has the variant "default", which leaves the effort
to the provider of the model.

A shell command that exits with a non-zero code is reported with status "completed";
the exit code is in the metadata. It is recorded here as a failed call, as for the other programs.

Covered by a captured run: shell tool calls. Not covered by one: MCP tool calls and the error event.
"""

from __future__ import annotations

import json
import subprocess

from collections.abc import Sequence

from agentic_benchmarks.programs.base import (
    AgentProgram,
    PrintedLine,
    ProgramOutput,
    RunRequest,
    UnreadableOutput,
    beginning,
    json_events,
)
from agentic_benchmarks.record import NAME_NOT_AVAILABLE, NOT_AVAILABLE, RequestUsage, ToolCall, Usage

MORE_STEPS_FOLLOW = "tool-calls"
MILLISECONDS = 1000


class OpenCode(AgentProgram):
    name = "opencode"
    executable = "opencode"

    def __init__(self, export: tuple[str, ...] = ("opencode", "session", "export")):
        self.export = export  # the command that prints OpenCode's record of a session, given its id

    def environment(self, request: RunRequest) -> dict[str, str]:
        """OpenCode reads the instructions file and the skills of Claude Code when it has none of its own.

        Those belong to the person running the suite, so they are switched off.
        """
        return {"OPENCODE_DISABLE_CLAUDE_CODE": "1"}

    def model_used(self, lines: Sequence[PrintedLine]) -> str:
        """The model in OpenCode's export of the session, as provider/model."""
        model = self._exported_model(lines)
        named = isinstance(model.get("providerID"), str) and isinstance(model.get("id"), str)
        return f"{model['providerID']}/{model['id']}" if named else NAME_NOT_AVAILABLE

    def effort_used(self, lines: Sequence[PrintedLine]) -> str:
        """The variant of the model in OpenCode's export of the session."""
        variant = self._exported_model(lines).get("variant")
        return variant if isinstance(variant, str) else NAME_NOT_AVAILABLE

    def requests_used(self, lines: Sequence[PrintedLine]) -> tuple[RequestUsage, ...]:
        """The tokens of each request: every step_finish event of the output is one request."""
        requests = []
        for event, _ in json_events(lines):
            if event["type"] == "step_finish":
                tokens = event.get("part", {}).get("tokens", {})
                requests.append(
                    RequestUsage(
                        input_tokens=tokens.get("input", 0),
                        output_tokens=tokens.get("output", 0),
                        cache_read_tokens=tokens.get("cache", {}).get("read", 0),
                        cache_write_tokens=tokens.get("cache", {}).get("write", 0),
                        long_cache_write_tokens=0,
                    )
                )
        return tuple(requests)

    def _exported_model(self, lines: Sequence[PrintedLine]) -> dict:
        """What OpenCode's export of the session says about the model, empty when it cannot be had."""
        sessions = [event.get("sessionID") for event, _ in json_events(lines)]
        if not sessions or not sessions[0]:
            return {}
        exported = subprocess.run([*self.export, sessions[0]], capture_output=True, text=True)
        if exported.returncode != 0:
            return {}
        try:
            model = json.loads(exported.stdout)["info"]["model"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return {}
        return model if isinstance(model, dict) else {}

    def command(self, request: RunRequest) -> list[str]:
        if request.mcp_servers:
            # OpenCode takes its MCP servers from opencode.json in the project, not from the command line.
            raise NotImplementedError("runs with MCP servers are not supported for OpenCode")
        # OpenCode takes the effort as a variant of the model: provider/model#variant.
        model = request.model if request.effort is None else f"{request.model}#{request.effort}"
        return [
            "opencode", "run", "--format", "json", "--auto", "--archived",
            "--model", model, request.prompt,
        ]  # fmt: skip

    def read_output(self, lines: Sequence[PrintedLine]) -> ProgramOutput:
        events = json_events(lines)
        if not events:
            raise UnreadableOutput(f"no JSON events in the output of {self.name}: {beginning(lines)!r}")

        tool_calls: list[ToolCall] = []
        texts: dict[str, str] = {}  # text parts by id, in the order they first appeared
        steps = 0
        last_reason = None
        cost = NOT_AVAILABLE
        input_tokens = output_tokens = cache_read = cache_write = 0

        for event, arrived in events:
            kind = event["type"]
            part = event.get("part", {})
            if kind == "tool_use":
                tool_calls.append(_tool_call(part, arrived))
            elif kind == "text":
                texts[part["id"]] = texts.get(part["id"], "") + part["text"]
            elif kind == "step_finish":
                steps += 1
                last_reason = part.get("reason")
                cost = (0.0 if cost == NOT_AVAILABLE else cost) + part.get("cost", 0.0)
                tokens = part.get("tokens", {})
                input_tokens += tokens.get("input", 0)
                output_tokens += tokens.get("output", 0)
                cache_read += tokens.get("cache", {}).get("read", 0)
                cache_write += tokens.get("cache", {}).get("write", 0)
            elif kind == "error":
                last_reason = None

        return ProgramOutput(
            finished=last_reason is not None and last_reason != MORE_STEPS_FOLLOW,
            final_message=list(texts.values())[-1] if texts else "",
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                turns=steps,
            ),
            tool_calls=tuple(tool_calls),
            reported_cost_usd=cost,
            mcp_servers={},
        )


def _tool_call(part: dict, arrived: float) -> ToolCall:
    """A call is printed when it has ended, with its own start and end time, so it began `duration` before it arrived."""
    state = part["state"]
    error = None
    exit_code = state.get("metadata", {}).get("metadata", {}).get("exit", 0)
    if state["status"] == "error":
        error = state.get("error", "")
    elif exit_code != 0:
        error = f"exit code {exit_code}: {state.get('output', '')}"
    time = state.get("time", {})
    duration = (time["end"] - time["start"]) / MILLISECONDS if "start" in time and "end" in time else NOT_AVAILABLE
    timed = arrived != NOT_AVAILABLE and duration != NOT_AVAILABLE
    return ToolCall(
        server=None,
        tool=part["tool"],
        arguments=json.dumps(state.get("input", {})),
        started_seconds=arrived - duration if timed else NOT_AVAILABLE,
        duration_seconds=duration,
        error=error,
    )
