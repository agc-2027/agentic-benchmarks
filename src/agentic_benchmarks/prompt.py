"""Put together the prompt of one run.

The prompt has three parts, in this order:
    the rules every agent works under, the same for all benchmarks and places;
    where the agent works, from the place, with the folder of this run;
    the question, from the benchmark, with its {name} placeholders filled in from the place.
A benchmark may add a note for one place, in places/<place>.md of its folder. It follows the question.
"""

from __future__ import annotations

import re

from agentic_benchmarks.catalogue import Benchmark
from agentic_benchmarks.places import PLACES_FOLDER, Place

PROMPTS_FOLDER = "prompts"
# A placeholder is a lower-case name in braces. Other braces, as in JSON, are left alone.
PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")


class PromptError(Exception):
    """The prompt of a run cannot be put together."""


def build_prompt(rules: str, place: Place, benchmark: Benchmark, prompt: str, run_id: str) -> str:
    """The full text given to the agent for one run of `benchmark` at `place`."""
    if place.name not in benchmark.runs_on:
        raise PromptError(f"{benchmark.code} does not run at '{place.name}'")
    question_file = benchmark.folder / PROMPTS_FOLDER / f"{prompt}.txt"
    if not question_file.exists():
        raise PromptError(f"{benchmark.code} has no prompt '{prompt}'")

    question = _fill(question_file.read_text(), place, benchmark)
    note_file = benchmark.folder / PLACES_FOLDER / f"{place.name}.md"
    if note_file.exists():
        question += "\n" + _fill(note_file.read_text(), place, benchmark)

    return (
        f"# Rules\n\n{rules.rstrip()}\n\n"
        f"# Where you work\n\n{place.text.rstrip()}\nWork only in a folder called {run_id}.\n\n"
        f"# Question\n\n{question}"
    )


def _fill(text: str, place: Place, benchmark: Benchmark) -> str:
    def value(match: re.Match) -> str:
        name = match.group(1)
        if name not in place.values:
            raise PromptError(f"{benchmark.code} needs '{name}', which place '{place.name}' does not give")
        return place.values[name]

    return PLACEHOLDER.sub(value, text)
