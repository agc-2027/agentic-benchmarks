"""Translator for Claude Code, run as `claude -p --output-format stream-json`.

The output is one JSON event per line:
    system/init   the model and the connection status of each MCP server
    assistant     text and tool_use items
    user          tool_result items, with is_error set when the tool failed
    result        the final answer, turns, token usage and cost
MCP tools are named mcp__<server>__<tool>.
"""

from __future__ import annotations

import json

from collections.abc import Sequence
from dataclasses import replace

from agentic_benchmarks.programs.base import (
    AgentProgram,
    PrintedLine,
    ProgramOutput,
    RunRequest,
    UnreadableOutput,
    beginning,
    elapsed,
    json_events,
)
from agentic_benchmarks.record import NOT_AVAILABLE, ToolCall, Usage

# Granted on the command line: with nobody at the keyboard, a tool that needs approval is refused.
BUILT_IN_TOOLS = ("Bash", "Read", "Edit", "Write", "Glob", "Grep")
MCP_PREFIX = "mcp__"


class ClaudeCode(AgentProgram):
    name = "claude-code"
    executable = "claude"

    def command(self, request: RunRequest) -> list[str]:
        command = ["claude", "-p", request.prompt, "--output-format", "stream-json", "--verbose"]
        command += ["--model", request.model]
        if request.effort is not None:
            command += ["--effort", request.effort]
        allowed = list(BUILT_IN_TOOLS)
        # Always strict, so the MCP servers of the person running the suite are not part of the run.
        servers = {name: {"type": "http", "url": url} for name, url in request.mcp_servers.items()}
        command += ["--mcp-config", json.dumps({"mcpServers": servers}), "--strict-mcp-config"]
        if request.skills:
            allowed.append("Skill")
        else:
            command.append("--disable-slash-commands")
        allowed += [f"{MCP_PREFIX}{server}" for server in request.mcp_servers]
        return [*command, "--allowedTools", *allowed]

    def read_output(self, lines: Sequence[PrintedLine]) -> ProgramOutput:
        events = json_events(lines)
        if not events:
            raise UnreadableOutput(f"no stream-json events in the output of {self.name}: {beginning(lines)!r}")

        model = None
        mcp_servers: dict[str, str] = {}
        calls: dict[str, ToolCall] = {}  # by tool_use id, in the order the calls were made
        final_message = ""
        usage = Usage(0, 0, 0, 0, 0)
        reported_cost = NOT_AVAILABLE
        finished = False

        for event, arrived in events:
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                model = event.get("model")
                mcp_servers = {server["name"]: server["status"] for server in event.get("mcp_servers", [])}
            elif kind in ("assistant", "user"):
                for item in _content(event):
                    if item.get("type") == "tool_use":
                        # a call starts when the line asking for it arrives, and ends when its result does
                        calls[item["id"]] = _tool_call(item, arrived)
                    elif item.get("type") == "tool_result" and item.get("tool_use_id") in calls:
                        asked = calls[item["tool_use_id"]]
                        calls[item["tool_use_id"]] = replace(
                            asked,
                            duration_seconds=elapsed(asked.started_seconds, arrived),
                            error=_text(item.get("content")) if item.get("is_error") else None,
                        )
                    elif kind == "assistant" and item.get("type") == "text":
                        final_message = item["text"]
            elif kind == "result":
                finished = True
                final_message = event.get("result") or final_message
                reported_cost = event.get("total_cost_usd", NOT_AVAILABLE)
                counted = event.get("usage", {})
                usage = Usage(
                    input_tokens=counted.get("input_tokens", 0),
                    output_tokens=counted.get("output_tokens", 0),
                    cache_read_tokens=counted.get("cache_read_input_tokens", 0),
                    cache_write_tokens=counted.get("cache_creation_input_tokens", 0),
                    turns=event.get("num_turns", 0),
                )

        return ProgramOutput(
            finished=finished,
            final_message=final_message,
            model=model,
            usage=usage,
            tool_calls=tuple(calls.values()),
            reported_cost_usd=reported_cost,
            mcp_servers=mcp_servers,
        )


def _content(event: dict) -> list[dict]:
    content = event.get("message", {}).get("content") or []
    return [item for item in content if isinstance(item, dict)]


def _tool_call(item: dict, started: float) -> ToolCall:
    name = item["name"]
    server = None
    if name.startswith(MCP_PREFIX):
        server, name = name.removeprefix(MCP_PREFIX).split("__", 1)
    return ToolCall(
        server=server,
        tool=name,
        arguments=json.dumps(item.get("input", {})),
        started_seconds=started,
        duration_seconds=NOT_AVAILABLE,
        error=None,
    )


def _text(content: str | list | None) -> str:
    """The text of a tool result, which is either a string or a list of text items."""
    if isinstance(content, str):
        return content
    return "\n".join(item.get("text", "") for item in content or [] if isinstance(item, dict))
