# Agentic benchmarks

Benchmark questions for AI agents doing high-energy physics analysis work.
Each benchmark targets one step of the analysis workflow, asks one question with a known answer, and comes with a check that prints a verdict.

Skills are kept in a separate repository with the same folder tree.
Benchmarks measure, skills are what is measured, so the two do not share a repository.

## Layout

```
<experiment>/<stage>/<area>/<number>-<descriptive-name>/
```

```
cms/
  datasets/      dataset-finder/
  ntuples/       servicex/  skimming/
  histograms/    coffea/
  stats/         cabinetry-pyhf/  combine/  jax/
  facilities/    coffea-casa/
  analyses/      agc/
atlas/
  datasets/      dataset-finder/
  ntuples/
  histograms/
  stats/
  facilities/    uchicago-af/
  analyses/
common/
  stats/         cabinetry-pyhf/  jax/
  facilities/    discovery/  sessions/  notebooks/  batch/  scaling/
places/          one file per place a benchmark can run at
rules.md         the rules every agent works under
_template/       the files of one benchmark, to copy
codes.yaml       the codes of stages and areas, for the code names
prices.yaml      token prices, for the cost of a run
src/, tests/     the suite that runs the benchmarks
runs/            what the suite writes when it runs; not kept in git
mlflow/          the MLflow store filled from the run records; not kept in git
```

- The **experiment** is `cms` or `atlas`. `common` holds benchmarks tied to no experiment, such as a fit to a toy model.
- The **stage** is the step of the workflow, in the order an analysis goes through them.
- The **area** is the tool, the facility or the analysis the benchmark is about.
- Facility benchmarks come in two kinds. Those any facility can run are under `common/facilities`, by service: discovery, sessions, notebooks, batch, scaling. Those about what only one facility has are under that facility's experiment, for example `cms/facilities/coffea-casa`.
- An area folder exists once it holds a benchmark. The README of each stage folder lists its areas.

| Stage | Covers |
| --- | --- |
| `datasets` | finding the data an analysis needs |
| `ntuples` | delivering and reducing data: ServiceX transforms, skims |
| `histograms` | event selection, weights and systematic variations, up to histograms |
| `stats` | statistical models, fits, limits |
| `facilities` | using an analysis facility: sessions, notebooks, batch jobs, scaling out |
| `analyses` | a whole analysis across several stages |

## Code names

Every benchmark has a code name, read off its path:

```
EXPERIMENT_STAGE_AREA_NUMBER
```

```
cms/stats/jax/1-fit-single-poi/        CMS_STAT_JAX_1
common/stats/jax/1-toy-model-fit/      STAT_JAX_1
```

- Benchmarks under `common/` have no experiment part.
- The number counts up within the area. It is never reused and never changed, and it says nothing about difficulty.
- The descriptive name in the folder says what the agent achieves, not which tool it uses.

The codes of the stages and areas are in [`codes.yaml`](codes.yaml). A new area gets a line there before its first benchmark is added.

## What a benchmark holds

| File | Content |
| --- | --- |
| `benchmark.yaml` | code name, title, status, version, the services it needs, where it can run, and the numbers its check compares |
| `README.md` | what it tests and why, for people |
| `prompts/` | one or more wordings of the same question, `prompt1.txt`, `prompt2.txt`, ... |
| `inputs/` | files the agent starts from. The suite copies them into the folder of the run |
| `reference/` | the known answer. Agents are told not to open it |
| `check.py` | compares what the agent wrote with the reference. The suite starts it with `--run <folder of the run>` |

The check ends with one line that an agent can read, and exits with 0 only when the benchmark passed:

```
CHECK {"passed": true, ...}
```

A benchmark whose answer is numbers lists them under `checked` in `benchmark.yaml`, and its `check.py` is three lines that call the shared comparison in `agentic_benchmarks.checking`. Only the listed numbers are judged, each at two levels, as a fraction of the reference:

| Level | A number has it when it is within | Means |
| --- | --- | --- |
| exact | 0.1 % of the reference | the answer is the reference, up to what cannot be reproduced |
| close | 3 % of the reference | a reasonable answer that differs in a detail |

```yaml
checked:
  poi_val: {}                          # the tolerances every number has
  # The minimiser alone moves the uncertainty by 4.3 % for one and the same model.
  poi_err: {exact: 5 %, close: 10 %}
```

Every number of every benchmark has those two tolerances. A benchmark can give a number other ones, written as percentages, with the reason on the line above: that is for a number a correct answer cannot reproduce to 0.1 %.
A run is exact when every listed number is exact, and close when every one is at least close. `"passed"` in the `CHECK` line, and so the outcome of the run, follows exact. The line also says whether the run is close, and how far each number was from the reference.
The suite keeps all of that with the run. MLflow shows `close`, `distance_<name>` and `relative_distance_<name>`, so another tolerance can be applied to old runs without running them again. Changing what is checked, or a tolerance, changes what passes, so it raises the version.

A benchmark has one of three states:

| Status | Meaning |
| --- | --- |
| `draft` | the question is written, the reference is not confirmed |
| `validated` | the reference was produced and checked by a person |
| `runnable` | validated, and every service it needs exists somewhere |

The `version` in `benchmark.yaml` goes up whenever the prompts, the reference or the check change, so results of different versions are not compared.

## Where a benchmark runs

`runs_on` in `benchmark.yaml` lists the places a benchmark can run: `local` for a laptop with nothing else, or the name of a facility.
Each place is one file, `places/<name>.yaml`, with three things: how the agent works there, in words for the agent; the MCP servers that exist there; and named values, such as where the data is or which tools look up datasets.

One question runs at several places. It is written once, with `{name}` placeholders that the place fills in:

```
prompts/prompt1.txt     Find the datasets for this analysis with {dataset_lookup}.
places/local.yaml       dataset_lookup: rucio-mcp, running on this machine
places/<facility>.yaml  dataset_lookup: the Rucio tools of the facility's gateway
```

The suite gives the agent the rules in [`rules.md`](rules.md), then the text of the place, then the question.
A benchmark can add a short note for one place, in `places/<place>.md` of its own folder. It cannot ask a different question at a different place: results under one code name answer one question.

## The suite

The Python package in `src/` runs benchmarks and records what the agent did.
One run is one agent program with one model on one benchmark, with a unique run ID and its own working folder.
Every run leaves one record: the tool calls and their errors, tokens, cost, the check verdict, and whether the agent touched a reference folder.
Opening a reference counts as a failure.

A run is kept apart from everything that is not part of it:

- **From other runs.** Each run has its own folder.
- **From the references.** While the agent works, its folder is in a temporary place outside this repository, so no path leads from where it stands to a reference. The folder is moved to `runs/` afterwards. This makes a reference hard to come across, not impossible to reach: an agent can still search the whole machine. The suite also scans every tool call for a path inside a `reference` folder.
- **From the person running the suite.** Each agent program is started without that person's settings, instructions, skills and MCP servers, so a run does not depend on whose machine it is on:

| Program | Started with |
| --- | --- |
| `claude-code` | no setting sources, which leaves out the user's instructions file, skills and plugins; only the MCP servers of the place |
| `codex` | the user's configuration file and rules ignored; the login is kept |
| `opencode` | the instructions file and skills of Claude Code, which it would otherwise read, switched off |

A run leaves four things in the runs folder:

```
<run id>/                what the agent wrote
<run id>.prompt.md       the prompt it was given
<run id>.output.jsonl    what the agent program printed
<run id>.times.txt       when each of those lines arrived, in seconds since the program started
<run id>.json            the run record
```

| Outcome | Meaning |
| --- | --- |
| `passed` | the check passed |
| `failed_check` | the check did not pass, or printed no verdict. `run` marks such a run `[close]` when its answer was close |
| `looked_at_reference` | a tool call touched a reference folder, whatever the check says |
| `timed_out` | the agent program was stopped at the time limit |
| `harness_error` | the output of the agent program could not be read |

An agent program is the command-line tool that drives a model. Each has one translator in `src/agentic_benchmarks/programs/`, which builds the command that starts it and reads what it printed.

| Module | Does |
| --- | --- |
| `catalogue` | finds the benchmarks and works out their code names |
| `record` | the record of one run, and the run ID |
| `cost` | the cost of a run, each request priced from `prices.yaml` |
| `reference_scan` | finds tool calls that touched a reference folder |
| `programs` | the translators for Claude Code, Codex and OpenCode |
| `places` | reads the places |
| `prompt` | puts the prompt of a run together: rules, place, question |
| `selection` | chooses benchmarks by code name pattern |
| `plan` | reads a run plan and lists every run it stands for |
| `runner` | runs one benchmark once: run folder, prompt, agent program with a time limit, check, record |
| `tracking` | loads the run records into MLflow |
| `selfcheck` | checks that an agent program still gives the suite what it needs |
| `price_update` | brings the price table up to date with the model catalogue |
| `checking` | compares the numbers of an answer with a reference, at the two levels |
| `cli` | the command line |

Runs with MCP servers work with Claude Code only.

```bash
pixi run test
```

## Choosing what to run

Code names form a hierarchy, so a pattern picks a group:

| Pattern | Benchmarks |
| --- | --- |
| `CMS_STAT_PYHF_1` | one |
| `CMS_STAT_*` | the CMS statistics benchmarks |
| `*STAT_*` | statistics, for every experiment and for none |
| `CMS_*` | everything for CMS |
| `all` | everything |

A run plan is a YAML file that stands for every combination of its entries:

```yaml
benchmarks: ["CMS_STAT_*", "CMS_HIST_COFFEA_1"]
places: [local, coffea-casa]
agents:
  - {program: claude-code, model: <model>, effort: high}
  - {program: opencode, model: <provider/model>}
skills: [true, false]
repeats: 5
```

A benchmark is left out at a place it does not run at.

`effort` is how hard the model should think. It is optional, and belongs to the agent like the program and the model: the same model at two efforts is two agents.
It is given in the program's own words and passed on as it is. The record holds two things: `effort_requested`, what the plan asked for, and `effort`, what the agent program says it used.
The programs do not print the effort. Each keeps its own record of a session, and the suite reads it there after the run:

| Program | Where the effort used is read from |
| --- | --- |
| `claude-code` | its transcript of the session, in `~/.claude/projects` |
| `codex` | its file of the session, in `~/.codex/sessions`. A session that set no effort has none there; the effort is then the default of the model in Codex's own list of models |
| `opencode` | `opencode session export`, as the variant of the model. A run that asked for none has the variant `default`, which leaves the effort to the provider of the model |

When that record cannot be found, `effort` is `not available`.
The suite looks where each program keeps its records, and follows `CLAUDE_CONFIG_DIR` and `CODEX_HOME` when they move that place.
A run that asked for one effort and used another is flagged in the output of `run`: `[asked for effort high, used medium]`.

Those records, and the shape of what a program prints, are not promised by the programs and can change with a new version.
After updating a program, check that it still gives the suite what it needs:

```bash
pixi run bench selfcheck --program claude-code --model <model>
```

It runs one small prompt and reports what came back: readable output, tool calls and their timing, tokens, the effort used.
Without `effort` in the plan the program follows the settings of whoever runs the suite, so a plan that must give the same result everywhere names the effort.

| Program | Effort is passed as | Levels |
| --- | --- | --- |
| `claude-code` | `--effort <level>` | low, medium, high, xhigh, max |
| `codex` | the setting `model_reasoning_effort` | as Codex defines them for the model |
| `opencode` | a variant of the model, `provider/model#<level>` | as the provider defines them for the model |

```bash
pixi run bench list                                  # every benchmark: code name, status, places, title
pixi run bench list "CMS_STAT_*" --place local
pixi run bench run "CMS_STAT_*" --program claude-code --model <model> --repeats 5
pixi run bench run CMS_STAT_PYHF_1 --program opencode --model <provider/model> --no-skills
pixi run bench run CMS_STAT_PYHF_1 --program claude-code --model <model> --effort high
pixi run bench run --plan <plan>.yaml
```

The programs are `claude-code`, `codex` and `opencode`. Runs go to `runs/`. `run` exits with 0 only when every run passed.

## Comparing runs

The run records are the source of truth. MLflow shows them as tables and plots.

```bash
pixi run bench mlflow        # load the records in runs/ that the store does not hold
pixi run mlflow-ui           # browse them at http://127.0.0.1:5000
```

| In MLflow | Is |
| --- | --- |
| an experiment | one benchmark, named by its code name |
| a run | one run record, named `<code name> · <program> · <model> · <effort> · <place> · <random part of the run ID>`; the run ID is its tag `run_id` |
| parameters | the setup: program and its version, model, the effort used and the effort asked for, place, skills, prompt, repeat, benchmark version; and where the cost comes from, with the day of the price table |
| metrics | the results: passed (1 or 0), duration, tokens by kind, model steps, tool calls, tool errors, cost |
| the tag `outcome` | passed, failed_check, looked_at_reference, timed_out or harness_error |
| attached files | the record, the prompt, and what the agent program printed |
| a trace | the same run as a timeline: one step per tool call, at the time it happened, with failed calls marked |

A run has three cost numbers, all in US dollars:

| Number | Is | Is -1 when |
| --- | --- | --- |
| `reported_cost_usd` | what the agent program itself reports | the program reports none, as Codex |
| `priced_cost_usd` | each request of the run priced with the rates in [`prices.yaml`](prices.yaml), and added | the model is not in the table, the tokens of the requests cannot be found, or a request used a kind of token the table has no rate for |
| `cost_usd` | the cost to use: the program's own figure when it gives one, else the priced one. `cost_source` says which: `program`, `price table` or `not available` | neither is available |

A run is many requests to the model, and the price of a token depends on its request: providers charge more for a request above a context size, and more for a cache write that is kept for a long time. So the suite reads the tokens of each request from the program's output or from its record of the session, and prices each request by itself. Pricing the totals of a run at one rate gives too little.
The priced cost is at list prices. It is not what a subscription or a free plan was charged.
The table lists a model under the name the agent program reports.

`pixi run bench prices` brings the rates up to date with the model catalogue at https://models.dev/api.json, for every model in the table that names its entry there. A workflow runs it once a week and opens a pull request when a rate changed.
A rate the catalogue does not have, such as `long_cache_write`, is set by hand and left alone by the update.
The table carries the day its rates last changed, `as_of`. Every run record keeps that day in `prices_as_of`, so a run priced before a change can be told apart and priced again.
The times in a trace are measured: the suite notes when each line of the agent program's output arrives. A number that is not available is -1, never a guess: the duration of a call that did not finish, or the start of a call in a record made without timing. A run with a call whose start is not available gets no trace.
The store is the folder `mlflow/`. Loading is safe to repeat: a record is loaded once.

## Adding a benchmark

1. Choose the experiment, stage and area. Add the area to `codes.yaml` if it is new.
2. Take the next free number in that area.
3. Copy `_template/` to `<number>-<descriptive-name>/` and fill it in.
4. If the answer is numbers, list them under `checked`. Comparison code that another benchmark could use goes into the suite, next to `checking`.
