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

from agentic_benchmarks.programs.base import AgentProgram, ProgramOutput, RunRequest, UnreadableOutput
from agentic_benchmarks.record import ToolCall, Usage

# Granted on the command line: with nobody at the keyboard, a tool that needs approval is refused.
BUILT_IN_TOOLS = ("Bash", "Read", "Edit", "Write", "Glob", "Grep")
MCP_PREFIX = "mcp__"


class ClaudeCode(AgentProgram):
    name = "claude-code"

    def command(self, request: RunRequest) -> list[str]:
        command = ["claude", "-p", request.prompt, "--output-format", "stream-json", "--verbose"]
        command += ["--model", request.model]
        allowed = list(BUILT_IN_TOOLS)
        if request.mcp_config is not None:
            command += ["--mcp-config", str(request.mcp_config), "--strict-mcp-config"]
        if request.skills:
            allowed.append("Skill")
        else:
            command.append("--disable-slash-commands")
        allowed += [f"{MCP_PREFIX}{server}" for server in request.mcp_servers]
        return [*command, "--allowedTools", *allowed]

    def read_output(self, stdout: str) -> ProgramOutput:
        events = _events(stdout)
        if not events:
            raise UnreadableOutput(f"no stream-json events in the output of {self.name}: {stdout[:200]!r}")

        model = None
        mcp_servers: dict[str, str] = {}
        calls: dict[str, ToolCall] = {}  # by tool_use id, in the order the calls were made
        final_message = ""
        usage = Usage(0, 0, 0, 0, 0)
        reported_cost = None
        finished = False

        for event in events:
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                model = event.get("model")
                mcp_servers = {server["name"]: server["status"] for server in event.get("mcp_servers", [])}
            elif kind in ("assistant", "user"):
                for item in _content(event):
                    if item.get("type") == "tool_use":
                        calls[item["id"]] = _tool_call(item)
                    elif item.get("type") == "tool_result" and item.get("is_error"):
                        failed = calls[item["tool_use_id"]]
                        calls[item["tool_use_id"]] = ToolCall(
                            failed.server, failed.tool, failed.arguments, failed.duration_seconds, _text(item.get("content"))
                        )
                    elif kind == "assistant" and item.get("type") == "text":
                        final_message = item["text"]
            elif kind == "result":
                finished = True
                final_message = event.get("result") or final_message
                reported_cost = event.get("total_cost_usd")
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


def _events(stdout: str) -> list[dict]:
    events = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and "type" in event:
            events.append(event)
    return events


def _content(event: dict) -> list[dict]:
    content = event.get("message", {}).get("content") or []
    return [item for item in content if isinstance(item, dict)]


def _tool_call(item: dict) -> ToolCall:
    name = item["name"]
    server = None
    if name.startswith(MCP_PREFIX):
        server, name = name.removeprefix(MCP_PREFIX).split("__", 1)
    return ToolCall(server=server, tool=name, arguments=json.dumps(item.get("input", {})), duration_seconds=None, error=None)


def _text(content: str | list | None) -> str:
    """The text of a tool result, which is either a string or a list of text items."""
    if isinstance(content, str):
        return content
    return "\n".join(item.get("text", "") for item in content or [] if isinstance(item, dict))
