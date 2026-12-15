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
import os

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from agentic_benchmarks.programs.base import (
    AgentProgram,
    PrintedLine,
    ProgramOutput,
    RunRequest,
    UnreadableOutput,
    beginning,
    elapsed,
    json_events,
    untimed,
)
from agentic_benchmarks.record import NAME_NOT_AVAILABLE, NOT_AVAILABLE, RequestUsage, ToolCall, Usage

# Granted on the command line: with nobody at the keyboard, a tool that needs approval is refused.
BUILT_IN_TOOLS = ("Bash", "Read", "Edit", "Write", "Glob", "Grep")
MCP_PREFIX = "mcp__"


class ClaudeCode(AgentProgram):
    name = "claude-code"
    executable = "claude"

    def __init__(self, projects: Path | None = None):
        # where Claude Code keeps a transcript of every session: in its configuration folder, which
        # the variable CLAUDE_CONFIG_DIR moves away from ~/.claude
        home = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))
        self.projects = projects if projects is not None else home / "projects"

    def model_used(self, lines: Sequence[PrintedLine]) -> str:
        """The model named at the start of the output."""
        models = [event.get("model") for event, _ in json_events(lines) if event.get("subtype") == "init"]
        return models[0] if models and models[0] else NAME_NOT_AVAILABLE

    def effort_used(self, lines: Sequence[PrintedLine]) -> str:
        """The effort of the assistant turns in Claude Code's transcript of the session.

        The transcript is <projects>/<folder of the run>/<session id>.jsonl. Each assistant
        turn in it names its effort.
        """
        for entry in self._assistant_turns(lines):
            if isinstance(entry.get("effort"), str):
                return entry["effort"]
        return NAME_NOT_AVAILABLE

    def requests_used(self, lines: Sequence[PrintedLine]) -> tuple[RequestUsage, ...]:
        """The tokens of each request, from Claude Code's transcript of the session.

        The output names the tokens of a request before the request has ended, so its
        output tokens are too few there; the transcript has the final counts. A request
        appears in the transcript once per piece of its answer, under the same message id.
        """
        by_message: dict[str, RequestUsage] = {}
        for entry in self._assistant_turns(lines):
            message = entry.get("message")
            usage = message.get("usage") if isinstance(message, dict) else None
            if not isinstance(usage, dict) or "id" not in message:
                continue
            written = usage.get("cache_creation") or {}
            long_lived = written.get("ephemeral_1h_input_tokens", 0)
            by_message[message["id"]] = RequestUsage(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
                cache_read_tokens=usage.get("cache_read_input_tokens", 0),
                cache_write_tokens=usage.get("cache_creation_input_tokens", 0) - long_lived,
                long_cache_write_tokens=long_lived,
            )
        return tuple(by_message.values())

    def _assistant_turns(self, lines: Sequence[PrintedLine]) -> list[dict]:
        """The assistant entries of Claude Code's transcript of the session, empty when it cannot be found."""
        sessions = [event.get("session_id") for event, _ in json_events(lines) if event.get("subtype") == "init"]
        if not sessions or not sessions[0]:
            return []
        return [
            entry
            for transcript in self.projects.glob(f"*/{sessions[0]}.jsonl")
            for entry, _ in json_events(untimed(transcript.read_text()))
            if entry.get("type") == "assistant"
        ]

    def command(self, request: RunRequest) -> list[str]:
        command = ["claude", "-p", request.prompt, "--output-format", "stream-json", "--verbose"]
        # No settings of the person running the suite: that leaves out their instructions file,
        # their skills and their plugins, so a run does not depend on whose machine it is on.
        command += ["--setting-sources", ""]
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

        mcp_servers: dict[str, str] = {}
        calls: dict[str, ToolCall] = {}  # by tool_use id, in the order the calls were made
        final_message = ""
        usage = Usage(0, 0, 0, 0, 0)
        reported_cost = NOT_AVAILABLE
        finished = False

        for event, arrived in events:
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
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
