"""Translator for Codex, run as `codex exec --json`.

The output is one JSON event per line:
    thread.started   the id of the session
    item.started     an item begins: a command, a message, ...
    item.completed   the item with its result. A command carries its output, exit code and status
    turn.completed   the token usage of the turn
Codex reports no cost. It does not name the model in its output; its own file of the session does.

Covered by a captured run: agent_message and command_execution items.
Not covered by one: MCP tool calls and the events of a failed turn. Any item that is not a
message is recorded as a tool call named after its type, with the item's fields as arguments.
"""

from __future__ import annotations

import json
import os
import subprocess

from collections.abc import Sequence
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

NOT_TOOL_CALLS = ("agent_message", "reasoning")
# The workspace-write sandbox has no network unless asked for; an agent needs it to install packages.
NETWORK_IN_SANDBOX = "sandbox_workspace_write.network_access=true"
# The configuration file and the rules of the person running the suite stay out of a run. The login is kept.
WITHOUT_THE_USERS_SETUP = ("--ignore-user-config", "--ignore-rules")
RESULT_FIELDS = ("id", "type", "status", "aggregated_output", "exit_code")


class Codex(AgentProgram):
    name = "codex"
    executable = "codex"

    def __init__(self, sessions: Path | None = None, models: tuple[str, ...] = ("codex", "debug", "models")):
        self.models = models  # the command that prints Codex's list of models, with the default effort of each
        # where Codex keeps a file for every session: in its home folder, which the variable
        # CODEX_HOME moves away from ~/.codex
        home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
        self.sessions = sessions if sessions is not None else home / "sessions"

    def model_used(self, lines: Sequence[PrintedLine]) -> str:
        """The model of the turns in Codex's file of the session."""
        return self._of_the_turns("model", lines)

    def effort_used(self, lines: Sequence[PrintedLine]) -> str:
        """The effort of the turns in Codex's file of the session.

        A session that set no effort has none in its file. Codex then leaves the effort to
        the model, and its list of models names the default of each: that is the effort used.
        """
        effort = self._of_the_turns("effort", lines)
        if effort != NAME_NOT_AVAILABLE:
            return effort
        model = self.model_used(lines)
        return self._default_effort(model) if model != NAME_NOT_AVAILABLE else NAME_NOT_AVAILABLE

    def _default_effort(self, model: str) -> str:
        """The default effort of `model` in Codex's list of models, NAME_NOT_AVAILABLE when it cannot be found."""
        listed = subprocess.run(list(self.models), capture_output=True, text=True)
        if listed.returncode != 0:
            return NAME_NOT_AVAILABLE
        try:
            models = json.loads(listed.stdout)["models"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return NAME_NOT_AVAILABLE
        defaults = [entry.get("default_reasoning_level") for entry in models if entry.get("slug") == model]
        return defaults[0] if defaults and isinstance(defaults[0], str) else NAME_NOT_AVAILABLE

    def _of_the_turns(self, what: str, lines: Sequence[PrintedLine]) -> str:
        """A setting of the turns in Codex's file of the session, NAME_NOT_AVAILABLE when it cannot be found.

        The file is <sessions>/<year>/<month>/<day>/rollout-<time>-<thread id>.jsonl. Each
        turn_context entry in it names the model and the effort.
        """
        for entry in self._session_entries(lines):
            value = entry.get("payload", {}).get(what) if entry["type"] == "turn_context" else None
            if isinstance(value, str):
                return value
        return NAME_NOT_AVAILABLE

    def requests_used(self, lines: Sequence[PrintedLine]) -> tuple[RequestUsage, ...]:
        """The tokens of each request, from the token_count entries of Codex's file of the session.

        Each entry gives the usage of the last request. Codex counts cached tokens inside
        its input tokens; here they are kept apart.
        """
        requests = []
        for entry in self._session_entries(lines):
            payload = entry.get("payload", {})
            last = (payload.get("info") or {}).get("last_token_usage") if payload.get("type") == "token_count" else None
            if isinstance(last, dict):
                cached = last.get("cached_input_tokens", 0)
                requests.append(
                    RequestUsage(
                        input_tokens=last.get("input_tokens", 0) - cached,
                        output_tokens=last.get("output_tokens", 0),
                        cache_read_tokens=cached,
                        cache_write_tokens=last.get("cache_write_input_tokens", 0),
                        long_cache_write_tokens=0,
                    )
                )
        return tuple(requests)

    def _session_entries(self, lines: Sequence[PrintedLine]) -> list[dict]:
        """The entries of Codex's file of the session, empty when it cannot be found."""
        threads = [event.get("thread_id") for event, _ in json_events(lines) if event["type"] == "thread.started"]
        if not threads or not threads[0]:
            return []
        return [
            entry
            for session in self.sessions.rglob(f"rollout-*-{threads[0]}.jsonl")
            for entry, _ in json_events(untimed(session.read_text()))
        ]

    def command(self, request: RunRequest) -> list[str]:
        if request.mcp_servers:
            # Codex takes its MCP servers from config.toml, not from a file given on the command line.
            raise NotImplementedError("runs with MCP servers are not supported for Codex")
        effort = ["--config", f"model_reasoning_effort={request.effort}"] if request.effort is not None else []
        return [
            "codex", "exec", "--json", "--skip-git-repo-check", *WITHOUT_THE_USERS_SETUP,
            "--sandbox", "workspace-write",
            "--config", NETWORK_IN_SANDBOX, *effort,
            "--model", request.model, request.prompt,
        ]  # fmt: skip

    def read_output(self, lines: Sequence[PrintedLine]) -> ProgramOutput:
        events = json_events(lines)
        if not events:
            raise UnreadableOutput(f"no JSON events in the output of {self.name}: {beginning(lines)!r}")

        tool_calls: dict[str, ToolCall] = {}  # by item id, in the order the calls started
        final_message = ""
        turns = 0
        total_input = cached = cache_write = output = 0

        for event, arrived in events:
            kind = event["type"]
            if kind == "item.started" and event["item"]["type"] not in NOT_TOOL_CALLS:
                # a call that never completes stays as it was when it started
                tool_calls[event["item"]["id"]] = _tool_call(event["item"], arrived, NOT_AVAILABLE)
            elif kind == "item.completed":
                item = event["item"]
                if item["type"] == "agent_message":
                    final_message = item["text"]
                elif item["type"] not in NOT_TOOL_CALLS:
                    begun = tool_calls[item["id"]].started_seconds if item["id"] in tool_calls else NOT_AVAILABLE
                    tool_calls[item["id"]] = _tool_call(item, begun, elapsed(begun, arrived))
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
            # Codex counts cached tokens inside input_tokens; the record keeps the two apart.
            usage=Usage(
                input_tokens=total_input - cached,
                output_tokens=output,
                cache_read_tokens=cached,
                cache_write_tokens=cache_write,
                turns=turns,
            ),
            tool_calls=tuple(tool_calls.values()),
            reported_cost_usd=NOT_AVAILABLE,
            mcp_servers={},
        )


def _tool_call(item: dict, started: float, duration: float) -> ToolCall:
    arguments = {key: value for key, value in item.items() if key not in RESULT_FIELDS}
    error = None
    if item.get("status") == "failed":
        error = f"exit code {item.get('exit_code')}: {item.get('aggregated_output', '')}"
    return ToolCall(
        server=None,
        tool=item["type"],
        arguments=json.dumps(arguments),
        started_seconds=started,
        duration_seconds=duration,
        error=error,
    )
