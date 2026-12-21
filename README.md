# Agentic benchmarks

Benchmark questions for AI agents doing high-energy physics analysis work, and the suite that runs them.
Each benchmark targets one step of the analysis workflow, asks one question with a known answer, and comes with a check that prints a verdict.

Skills are kept in a separate repository with the same folder tree: benchmarks measure, skills are what is measured.

## Use

```bash
pixi run bench list                                   # every benchmark: code name, status, places, title
pixi run bench run CMS_STAT_PYHF_1 --program claude-code --model <model>
pixi run bench run "CMS_STAT_*" --program opencode --model <provider/model> --effort high --repeats 5
pixi run bench run --plan <plan>.yaml                 # every combination a plan file stands for
pixi run bench run CMS_STAT_PYHF_1 --program codex --model <model> --mlflow    # and watch it in MLflow while it runs
pixi run bench mlflow                                 # load the runs into MLflow
pixi run mlflow-ui                                    # browse them at http://127.0.0.1:5000
pixi run bench selfcheck --program codex --model <model>   # does this agent program still give what the suite needs?
pixi run bench prices                                 # bring prices.yaml up to date
pixi run bench versions                               # did every change that decides a result come with a higher version?
pixi run test                                         # the tests of the suite
```

The agent programs are `claude-code`, `codex` and `opencode`. `run` exits with 0 only when every run passed.

## Layout

```
agentic-benchmarks/
├── cms/                        benchmarks for CMS
│   ├── datasets/               finding the data an analysis needs
│   │   └── dataset-finder/
│   ├── ntuples/                delivering and reducing data
│   │   ├── servicex/
│   │   └── skimming/
│   ├── histograms/             event selection, weights and systematic variations
│   │   └── coffea/
│   ├── stats/                  statistical models, fits, limits
│   │   ├── cabinetry-pyhf/
│   │   │   └── 1-fit-agc-ttbar-normalisation/     one benchmark: CMS_STAT_PYHF_1
│   │   ├── combine/
│   │   └── jax/
│   ├── facilities/             what only one facility has
│   │   └── coffea-casa/
│   └── analyses/               a whole analysis, across several stages
│       └── agc/
├── atlas/                      benchmarks for ATLAS, with the same stages
│   ├── datasets/
│   │   └── dataset-finder/
│   ├── ntuples/
│   ├── histograms/
│   ├── stats/
│   ├── facilities/
│   │   └── uchicago-af/
│   └── analyses/
├── common/                     benchmarks tied to no experiment
│   ├── stats/                  such as a fit to a toy model
│   │   ├── cabinetry-pyhf/
│   │   └── jax/
│   └── facilities/             what any facility can be asked, by service
│       ├── discovery/          finding the services of a place and how to use them
│       ├── sessions/           starting and stopping a session, keeping users apart
│       ├── notebooks/          running code in a session, reading results back
│       ├── batch/              submitting jobs, finding why one failed
│       └── scaling/            getting workers and using them
├── _template/                  the files of one benchmark, to copy
├── places/                     one file per place a benchmark can run at
├── rules.md                    the rules every agent works under
├── codes.yaml                  the codes of stages and areas, for the code names
├── suite.yaml                  the version of what every benchmark shares
├── prices.yaml                 token prices, for the cost of a run
├── src/                        the suite that runs the benchmarks
├── tests/                      the tests of the suite
├── runs/                       what the suite writes when it runs; not kept in git
└── mlflow/                     the MLflow store filled from the runs; not kept in git
```

A benchmark sits at `<experiment>/<stage>/<area>/<number>-<descriptive-name>/`.
The stages are in the order an analysis goes through them. An area is the tool, the service, the facility or the analysis a benchmark is about; its folder is created with its first benchmark.

## Code names

A benchmark's code name is read off its path, `EXPERIMENT_STAGE_AREA_NUMBER`, with the codes of [`codes.yaml`](codes.yaml):

```
cms/stats/cabinetry-pyhf/1-fit-agc-ttbar-normalisation/    CMS_STAT_PYHF_1
common/facilities/sessions/1-.../                          FAC_SESSION_1      no experiment part under common/
```

The number counts up within the area, is never reused, and says nothing about difficulty.
Code names form a hierarchy, so a pattern picks a group: `CMS_STAT_*`, `*STAT_*`, `CMS_*`, `all`.

## A benchmark

```
1-fit-agc-ttbar-normalisation/
├── benchmark.yaml      code name, title, status, version, where it runs, the numbers its check compares
├── README.md           what it tests and why, for people; it does not contain the answer
├── prompts/            one or more wordings of the same question: prompt1.txt, prompt2.txt, ...
├── inputs/             files the agent starts from; copied into the folder of the run
├── reference/          the known answer; opening it fails the run
└── check.py            compares what the agent wrote with the reference, and prints the verdict
```

| Status | Meaning |
| --- | --- |
| `draft` | the question is written, the reference is not confirmed |
| `validated` | the reference was produced and checked by a person |
| `runnable` | validated, and every service it needs exists somewhere |

The `version` goes up whenever something that decides a result changes: the prompts, the inputs, the reference, the check, the benchmark's notes for a place, or the numbers under `checked`. Results of different versions are not compared.

What every benchmark shares has a version of its own, in [`suite.yaml`](suite.yaml). It goes up whenever one of these changes: `rules.md`, a file in `places/`, how the prompt is put together, or how numbers are compared. Every run keeps both versions, and results are compared only where both agree.

`pixi run bench versions` finds a change that decides a result without a higher version, of the benchmark or of the suite. It runs on every pull request, with the tests.

### What counts as a pass

The check ends with one line, `CHECK {"passed": ..., "close": ..., ...}`.
A benchmark whose answer is numbers lists them under `checked`; only those are judged, each at two levels, as a fraction of the reference:

| Level | Within | Means |
| --- | --- | --- |
| exact | 0.1 % of the reference | the answer is the reference, up to what cannot be reproduced |
| close | 3 % of the reference | a reasonable answer that differs in a detail |

```yaml
checked:
  poi_val: {}                          # the tolerances every number has
  # The minimiser alone moves the uncertainty by 4.3 % for one and the same model.
  poi_err: {exact: 5 %, close: 10 %}
```

Every number of every benchmark has those two tolerances, for every agent. A benchmark may give a number other ones only when a correct answer cannot reproduce it that well, with the reason on the line above.
A run is exact when every listed number is exact, and close when every one is at least close. `passed`, and so the outcome of the run, follows exact.
The line also gives the distance of each number from the reference, so another tolerance can be applied to old runs afterwards.

## Places

A place is where the work happens: `local` for a laptop with nothing else, or an analysis facility. Each is one file, `places/<name>.yaml`:

```
places/<name>.yaml
├── text            how the agent works there, in words for the agent
├── mcp_servers     the MCP servers that exist there
└── values          named values, such as where the data is or which tools look up datasets
```

`runs_on` in `benchmark.yaml` lists the places a benchmark can run at.
One question runs at several places: it is written once, with `{name}` placeholders that the place fills in.

```
prompts/prompt1.txt     Find the datasets for this analysis with {dataset_lookup}.
places/local.yaml       dataset_lookup: rucio-mcp, running on this machine
places/<facility>.yaml  dataset_lookup: the Rucio tools of the facility's gateway
```

A benchmark can add a short note for one place, in `places/<place>.md` of its own folder. It cannot ask a different question there: results under one code name answer one question.

## A run

One run is one agent program with one model on one benchmark at one place.

```
1. a folder for the run, named after its run ID, in a temporary place outside this repository
2. the inputs of the benchmark are copied into it
3. the prompt: the rules in rules.md, then the text of the place, then the question
4. the agent program runs in the folder, with a time limit
5. the folder is moved to runs/, and the check of the benchmark runs on it
6. the record of the run is written
```

It leaves this in `runs/`:

```
runs/
├── <run id>/                what the agent wrote
├── <run id>.prompt.md       the prompt it was given
├── <run id>.output.jsonl    what the agent program printed
├── <run id>.times.txt       when each of those lines arrived, in seconds since the program started
└── <run id>.json            the record of the run
```

| Outcome | Meaning |
| --- | --- |
| `passed` | the check passed |
| `failed_check` | the check did not pass, or printed no verdict; marked `[close]` when the answer was close |
| `looked_at_reference` | a tool call touched a reference folder, whatever the check says |
| `timed_out` | the agent program was stopped at the time limit |
| `harness_error` | the output of the agent program could not be read |

A run is kept apart from three things:

| From | How |
| --- | --- |
| other runs | each has its own folder |
| the references | the agent works outside this repository, so no path leads from where it stands to a reference; and every tool call is scanned for a path inside a `reference` folder. This makes a reference hard to come across, not impossible to reach: an agent can still search the whole machine |
| the person running the suite | each agent program is started without that person's settings, instructions, skills and MCP servers |

### What is recorded

| In the record | Is |
| --- | --- |
| benchmark, `benchmark_version`, `suite_version`, prompt, repeat, place, skills | what was run, under which rules, and where |
| program, its version, `model`, `model_reported` | the agent: the model asked for, and the one the program says it used |
| `effort_requested`, `effort` | the effort asked for, and the one the program says it used |
| `tool_calls` | every call: server, tool, arguments, when it started, how long it took, its error |
| `usage`, `requests` | the tokens of the run, and of each request to the model |
| `reported_cost_usd` | the cost the program reports |
| `priced_cost_usd`, `prices_as_of` | each request priced from `prices.yaml`, and the day of that table |
| `cost_usd`, `cost_source` | the cost to use: the program's own when it gives one, else the priced one |
| `check`, `outcome` | the verdict, with the distance of each number from the reference |
| `reference_touched` | reference paths found in the tool calls |
| `agent_report` | the agent's final message |

A number that is not available is `-1`, and a name is `not available`. Nothing stands in for a value that could not be had.

Times are measured: the suite notes when each line of the program's output arrives.
Cost is worked out request by request, because the price of a token depends on its request: providers charge more for a request above a context size, and more for a cache write that is kept for a long time. The priced cost is at list prices, not what a subscription or a free plan was charged.

### The agent programs

An agent program is the command-line tool that drives a model. The suite has one translator for each, which starts it and reads what it did.

| | `claude-code` | `codex` | `opencode` |
| --- | --- | --- | --- |
| Models | Claude | GPT | any provider, also open-weight |
| Effort is passed as | `--effort <level>` | the setting `model_reasoning_effort` | a variant of the model, `provider/model#<level>` |
| Started without | any setting source of the user | the user's configuration and rules | the instructions and skills of Claude Code, which it would borrow |
| Tool calls and their timing | output | output | output |
| Model used | output | its file of the session | its export of the session |
| Effort used | its transcript of the session | its file of the session, else the default of the model in its list of models | its export of the session; `default` when none was asked for |
| Tokens of each request | its transcript of the session | its file of the session | output |
| Cost | reported | not reported, so priced | reported |
| MCP servers of the place | passed on | not passed on | not passed on |

`effort` is how hard the model should think. It is given in the program's own words and belongs to the agent like the program and the model: the same model at two efforts is two agents. A run that asked for one effort and used another is flagged: `[asked for effort high, used medium]`.

The session records, and the shape of what a program prints, are not promised by the programs. `pixi run bench selfcheck` runs one small prompt through a program and reports whether everything above still comes back; run it after updating a program.

## Run plans

A plan is a YAML file that stands for every combination of its entries. A benchmark is left out at a place it does not run at.

```yaml
benchmarks: ["CMS_STAT_*", "CMS_HIST_COFFEA_1"]
places: [local, coffea-casa]
agents:
  - {program: claude-code, model: <model>, effort: high}
  - {program: opencode, model: <provider/model>}
skills: [true, false]
repeats: 5
```

`effort`, `skills` and `repeats` are optional. Without `effort` an agent program follows its own default.

## MLflow

The records in `runs/` are the source of truth. `pixi run bench mlflow` loads them into the store in `mlflow/`; a record is loaded once.

| In MLflow | Is |
| --- | --- |
| an experiment | one benchmark, named by its code name |
| a run | one record, named `<code name> · <program> · <model> · <effort> · <place> · <random part of the run ID>` |
| parameters | the setup: program, model, effort, place, skills, prompt, repeat, versions, where the cost comes from |
| metrics | the results: passed, close, duration, tokens, tool calls and errors, the costs, the distance of each number from the reference |
| the tags `outcome` and `run_id` | the outcome, and the run ID |
| attached files | the record, the prompt, and what the agent program printed |
| a trace | the run as a timeline: one step per tool call, at the time it happened, with failed calls marked |

A run with a tool call whose start is not available gets no trace.

### While a run happens

With `--mlflow`, `run` writes each run to the store while it happens, and the record is not loaded again afterwards. It looks at the running agent every 2 seconds; `--mlflow-every <seconds>` sets another interval.

| When | In MLflow |
| --- | --- |
| the agent program starts | the run, with the status running |
| the agent program names its effort, seconds after its start | the effort in the name of the run, where `not available` stood |
| a tool call finished | its step in the trace, within a few seconds. A call that is still running has no step |
| the run is over | its name with the effort used, parameters, metrics, files, and the trace closed |

Until the run is over, its trace is among the traces of the experiment but is not linked to the run and has no tags.
The record in `runs/` stays the source of truth. If the store cannot be written, the run goes on, `run` says so at the end, and `bench mlflow` loads the record.

## Prices

[`prices.yaml`](prices.yaml) holds the rates of each model, in US dollars per million tokens, under the name the agent program reports for it.
`pixi run bench prices` brings them up to date with the model catalogue at https://models.dev/api.json, for every model that names its entry there. A workflow runs it once a week and opens a pull request when a rate changed.
A rate the catalogue does not have, such as `long_cache_write`, is set by hand and left alone by the update.
The table carries the day its rates last changed, `as_of`, and every record keeps it, so a run priced before a change can be priced again.

## The suite

```
src/agentic_benchmarks/
├── catalogue.py        finds the benchmarks and works out their code names
├── selection.py        chooses benchmarks by code name pattern
├── plan.py             reads a run plan and lists every run it stands for
├── places.py           reads the places
├── prompt.py           puts the prompt of a run together: rules, place, question
├── runner.py           runs one benchmark once, and writes its record
├── programs/           one translator per agent program
├── record.py           the record of one run
├── reference_scan.py   finds tool calls that touched a reference folder
├── checking.py         compares the numbers of an answer with a reference, at the two levels
├── cost.py             prices the requests of a run
├── price_update.py     brings the price table up to date with the model catalogue
├── tracking.py         loads the records into MLflow, or writes a run there while it happens
├── selfcheck.py        checks that an agent program still gives the suite what it needs
├── versioning.py       checks that a change that decides a result came with a higher version
└── cli.py              the command line
```

## Adding a benchmark

1. Choose the experiment, stage and area. Add the area to `codes.yaml` if it is new.
2. Take the next free number in that area.
3. Copy `_template/` to `<number>-<descriptive-name>/` and fill it in.
4. If the answer is numbers, list them under `checked`.
5. Keep the answer out of every file but those in `reference/`.
