"""What the suite needs from an agent program, whichever program it is.

An agent program is the command-line tool that drives a model: Claude Code, OpenCode, Codex.
Each one is started differently and prints what happened in its own format.
A translator knows one program: it builds the command that starts it, and reads its
output into the same ProgramOutput. Nothing outside this package knows program details.
"""

from __future__ import annotations

import json
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass

from agentic_benchmarks.record import ToolCall, Usage


class UnreadableOutput(Exception):
    """The program printed something that is not its documented output format."""


@dataclass(frozen=True)
class RunRequest:
    prompt: str
    model: str
    skills: bool  # whether the agent may use skills
    effort: str | None  # how hard the model should think, in the program's own words; None leaves the program's default
    mcp_servers: dict[str, str]  # the MCP servers of the run, name to address; the agent may call their tools without asking


@dataclass(frozen=True)
class ProgramOutput:
    finished: bool  # False when the output stops before the program's closing summary, as after a timeout
    final_message: str
    model: str | None  # the model the program says it used
    usage: Usage
    tool_calls: tuple[ToolCall, ...]
    reported_cost_usd: float | None  # the program's own figure, None when it reports none
    mcp_servers: dict[str, str]  # connection status of each MCP server at the start


class AgentProgram(ABC):
    """Translator for one agent program."""

    name: str
    executable: str  # the command that starts the program

    @abstractmethod
    def command(self, request: RunRequest) -> list[str]:
        """The command line that starts the program for one run, with nobody at the keyboard."""

    @abstractmethod
    def read_output(self, stdout: str) -> ProgramOutput:
        """Turn what the program printed into a ProgramOutput. Raises UnreadableOutput."""

    def version(self) -> str:
        """The first line of what `<executable> --version` prints."""
        printed = subprocess.run([self.executable, "--version"], capture_output=True, text=True).stdout
        return printed.strip().splitlines()[0]


def json_events(stdout: str) -> list[dict]:
    """The JSON objects with a "type", one per line, in what a program printed. Other lines are skipped."""
    events = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and "type" in event:
            events.append(event)
    return events
