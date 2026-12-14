"""Translator for Codex, run as `codex exec --json`.

The output is one JSON event per line:
    thread.started   the id of the session
    item.started     an item begins: a command, a message, ...
    item.completed   the item with its result. A command carries its output, exit code and status
    turn.completed   the token usage of the turn
Codex reports no cost and does not name the model in its output.

Covered by a captured run: agent_message and command_execution items.
Not covered by one: MCP tool calls and the events of a failed turn. Any item that is not a
message is recorded as a tool call named after its type, with the item's fields as arguments.
"""

from __future__ import annotations

import json

from agentic_benchmarks.programs.base import AgentProgram, ProgramOutput, RunRequest, UnreadableOutput, json_events
from agentic_benchmarks.record import ToolCall, Usage

NOT_TOOL_CALLS = ("agent_message", "reasoning")
# The workspace-write sandbox has no network unless asked for; an agent needs it to install packages.
NETWORK_IN_SANDBOX = "sandbox_workspace_write.network_access=true"
RESULT_FIELDS = ("id", "type", "status", "aggregated_output", "exit_code")


class Codex(AgentProgram):
    name = "codex"
    executable = "codex"

    def command(self, request: RunRequest) -> list[str]:
        if request.mcp_servers:
            # Codex takes its MCP servers from config.toml, not from a file given on the command line.
            raise NotImplementedError("runs with MCP servers are not supported for Codex")
        effort = ["--config", f"model_reasoning_effort={request.effort}"] if request.effort is not None else []
        return [
            "codex", "exec", "--json", "--skip-git-repo-check", "--sandbox", "workspace-write",
            "--config", NETWORK_IN_SANDBOX, *effort,
            "--model", request.model, request.prompt,
        ]  # fmt: skip

    def read_output(self, stdout: str) -> ProgramOutput:
        events = json_events(stdout)
        if not events:
            raise UnreadableOutput(f"no JSON events in the output of {self.name}: {stdout[:200]!r}")

        tool_calls: list[ToolCall] = []
        final_message = ""
        turns = 0
        total_input = cached = cache_write = output = 0

        for event in events:
            kind = event["type"]
            if kind == "item.completed":
                item = event["item"]
                if item["type"] == "agent_message":
                    final_message = item["text"]
                elif item["type"] not in NOT_TOOL_CALLS:
                    tool_calls.append(_tool_call(item))
            elif kind == "turn.completed":
                turns += 1
                usage = event.get("usage", {})
                total_input += usage.get("input_tokens", 0)
                cached += usage.get("cached_input_tokens", 0)
                cache_write += usage.get("cache_write_input_tokens", 0)
                output += usage.get("output_tokens", 0)

        return ProgramOutput(
            finished=turns > 0,
            final_message=final_message,
            model=None,
            # Codex counts cached tokens inside input_tokens; the record keeps the two apart.
            usage=Usage(
                input_tokens=total_input - cached,
                output_tokens=output,
                cache_read_tokens=cached,
                cache_write_tokens=cache_write,
                turns=turns,
            ),
            tool_calls=tuple(tool_calls),
            reported_cost_usd=None,
            mcp_servers={},
        )


def _tool_call(item: dict) -> ToolCall:
    arguments = {key: value for key, value in item.items() if key not in RESULT_FIELDS}
    error = None
    if item.get("status") == "failed":
        error = f"exit code {item.get('exit_code')}: {item.get('aggregated_output', '')}"
    return ToolCall(server=None, tool=item["type"], arguments=json.dumps(arguments), duration_seconds=None, error=error)
