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
from collections.abc import Sequence
from dataclasses import dataclass

from agentic_benchmarks.record import NAME_NOT_AVAILABLE, NOT_AVAILABLE, RequestUsage, ToolCall, Usage


class UnreadableOutput(Exception):
    """The program printed something that is not its documented output format."""


@dataclass(frozen=True)
class PrintedLine:
    """One line an agent program printed."""

    text: str
    seconds: float  # when it arrived, in seconds since the program started; NOT_AVAILABLE when that was not measured


def untimed(stdout: str) -> tuple[PrintedLine, ...]:
    """The lines of saved output whose arrival times are not known."""
    return tuple(PrintedLine(text, NOT_AVAILABLE) for text in stdout.splitlines())


def elapsed(start: float, end: float) -> float:
    """Seconds from `start` to `end`, NOT_AVAILABLE when either is not known."""
    if start == NOT_AVAILABLE or end == NOT_AVAILABLE:
        return NOT_AVAILABLE
    return end - start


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
    usage: Usage
    tool_calls: tuple[ToolCall, ...]
    reported_cost_usd: float  # the program's own figure, NOT_AVAILABLE when it reports none
    mcp_servers: dict[str, str]  # connection status of each MCP server at the start


class AgentProgram(ABC):
    """Translator for one agent program."""

    name: str
    executable: str  # the command that starts the program

    @abstractmethod
    def command(self, request: RunRequest) -> list[str]:
        """The command line that starts the program for one run, with nobody at the keyboard."""

    def environment(self, request: RunRequest) -> dict[str, str]:
        """Environment variables to start the program with, on top of those of the suite."""
        return {}

    @abstractmethod
    def read_output(self, lines: Sequence[PrintedLine]) -> ProgramOutput:
        """Turn what the program printed into a ProgramOutput. Raises UnreadableOutput.

        The arrival times of the lines give the start and the duration of each tool call.
        """

    def model_used(self, lines: Sequence[PrintedLine]) -> str:
        """The model the program used in the run that printed `lines`, NAME_NOT_AVAILABLE when it cannot be found.

        Some programs name it in their output, others only in their own record of the session.
        """
        return NAME_NOT_AVAILABLE

    def requests_used(self, lines: Sequence[PrintedLine]) -> tuple[RequestUsage, ...]:
        """The tokens of each request to the model in the run that printed `lines`, empty when they cannot be found.

        The cost of a run is worked out from these, since the price of a token depends on its request.
        """
        return ()

    def effort_used(self, lines: Sequence[PrintedLine]) -> str:
        """The effort the program used in the run that printed `lines`, NAME_NOT_AVAILABLE when it cannot be found.

        Programs do not print the effort. Each keeps its own record of a session, which names it;
        a translator finds that record from the session named in the output.
        """
        return NAME_NOT_AVAILABLE

    def version(self) -> str:
        """The first line of what `<executable> --version` prints."""
        printed = subprocess.run([self.executable, "--version"], capture_output=True, text=True).stdout
        return printed.strip().splitlines()[0]


def json_events(lines: Sequence[PrintedLine]) -> list[tuple[dict, float]]:
    """The JSON objects with a "type" among the printed lines, each with its arrival time. Other lines are skipped."""
    events = []
    for line in lines:
        try:
            event = json.loads(line.text)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and "type" in event:
            events.append((event, line.seconds))
    return events


def beginning(lines: Sequence[PrintedLine]) -> str:
    """The start of what was printed, for an error message."""
    return "\n".join(line.text for line in lines)[:200]
