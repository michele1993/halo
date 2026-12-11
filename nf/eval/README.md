# Nextflow agent eval

Measures the Devstral model, base and fine-tuned, as a Nextflow coding agent on held-out tasks from Seqera's typed
nf-core corpus (the snapshot pinned in `corpus_pin.json`). Scoring is
deterministic: no LLM judge, no network, no tokens. The code uses the Python standard library only, except
`serve_modal.py`.

## What the model does in one episode

The model gets the fixed system prompt (`data/system_prompt_v10.txt`), 8 tools (`bash`, `grep`, `read_file`,
`write_file`, `search_replace`, `nextflow_lint`, `nextflow_run`, `search_modules`) and one request, written the way
an orchestrating agent would ask. The request gives the domain facts: tools, inputs, outputs, options and the
software pin.

It works in a fresh workspace that holds the typed module registry under `modules/nf-core/`, and writes its own code
under `modules/local/`, plus `main.nf` for a pipeline. It has at most 24 assistant turns. Some tasks hide registry
modules, which the model must then write itself, `environment.yml` included.

Sampling: temperature 0.15, from Mistral's model card for Devstral-Small-2, top_p 1.0, 8,192 new tokens per turn,
seeds 0, 1, 2.

## Tasks

109 tasks from the held-out part of the split, `data/full_split.json`, with requests in
`data/requests/full_val_v10_r1.jsonl`:

| task kind | tasks | what the model must produce |
|---|---|---|
| `module` | 45 | one process module |
| `workflow` | 32 | a reusable workflow from the registry modules that fit (16 with nothing hidden, 16 with 1–2 modules hidden) |
| `pipeline_registry` | 16 | a runnable pipeline (`main.nf`) when every module it needs is in the registry |
| `pipeline_hidden` | 16 | the same when a module is hidden: the model writes it too |

## Scoring one episode

Before scoring, the workspace is rebuilt from scratch:
- a fresh workspace with the same hidden modules, plus every file the model wrote;
- edits the model made to the registry are discarded, and reported;
- the model's own tests are removed, so it is never graded by tests it wrote itself.

Nothing counts unless the outputs are right. `score.py` checks them in two steps:
- Step A, the stub run succeeds. For module and workflow tasks, the corpus's hand-written stub-run harness for the
  target is run against the model's code. For pipeline tasks, `nextflow run main.nf -params-file params.yaml -stub`
  on the task's params and fixtures. Reported as a rate, not scored.
- Step B, the outputs match the reference. Module and workflow tasks: every record the harness prints (ids,
  field names, file names) must equal the reference's. Pipeline tasks: every published file must match the
  reference's, by path and content. Optional outputs of the modules the model writes may be created or not (the
  system prompt leaves that to the model): the reference is also run with those optional outputs all removed and
  all created, and the model's run must publish everything the first publishes and nothing the second doesn't.
  Required outputs stay strict.

The score is 0 unless step B passes. Then:

| points | check | what is looked at |
|---|---|---|
| **50** | **outputs match the reference** | step B above |
| 15 | lint | `nextflow lint` on every `.nf`/`.config` file the model wrote: no errors 10, no warnings 5 more |
| 15 | conventions | share of written files that pass. Process modules: the corpus's convention checker (`checkers/convention_check.py`) and `nextflow.enable.types = true`. Workflows and launchers: the corpus's layout rules (`checkers/layout_rules.py`). Any written `.nf` file also fails on `task.ext`, `topic:`, `when:`, or `conda` and `container` in the same process |
| 10 | reuse | 4 if no `process` is defined in a workflow or launcher file; 3 × the share of the reference's registry modules the model included; 3 if every process it wrote had to be written (a hidden module) |
| 10 | interface | share of the modules the model had to write whose input and output record fields match the reference: names, types, optionality |

A check with nothing to judge gives its points, for example reuse on a module task. The reference solution scores
100 on every task (`run_eval.py gold`); a task whose reference fails is reported as unscorable, never counted.

A stub run executes each process's `stub:` block, not its `script:`. So it checks that the code parses, the
channels and records are wired right, and the outputs are named and published as expected. It does not check that
the tool commands are right.

## Five scores

`report.py` gives five separate scores, each the mean episode score, 0 to 100, over its own tasks and seeds. They are never merged into
one number.

| score | tasks |
|---|---|
| `module` | `module`, 45 |
| `workflow_retrieve` | `workflow` with nothing hidden, 16 |
| `workflow_write` | `workflow` with 1–2 hidden modules, 16 |
| `pipeline_retrieve` | `pipeline_registry`, 16 |
| `pipeline_write` | `pipeline_hidden`, 16 |

"Retrieve" and "write" use the same 16 workflows, so write − retrieve is a paired measure of what writing modules
costs. Four scores rest on 16 tasks: one task flipping moves such a score by about 6 points.

For each score `summary.md` reports: the mean, and per seed the mean, standard deviation and range; the stub-run
rate of step A and the outputs-match rate of step B; how many episodes did not run, ran with different outputs, or
matched;
pass^k; turns, turn-budget hits and context overflows; post-release vs older items. Post-release means first added
to nf-core on or after 2025-12-01, Devstral Small 2's release month, by tool family for modules
(`data/nfcore_first_added.tsv`). For the write scores, each failure counts as a module error
when the hidden module fails its own test, and otherwise as a wiring or publishing error.

Base vs tuned: `run_eval.py summary --out TUNED --base BASE` adds tuned − base per score, with a 95% CI from a
paired bootstrap over tasks: 10,000 resamples, seed 0.

## Running it

Needs `NF_26107` (the Nextflow 26.10.7 launcher), `JAVA_HOME` and `NXF_HOME` in the environment, or
`AGENT_ENV_SH=<a shell file that exports them>`. Without them, `fetch_toolchain.py` downloads a portable JDK (Temurin
25) and Nextflow 26.10.7's self-contained launcher, at the versions and sha256 pinned in `toolchain_pin.json`, into
`$TMPDIR/nf-eval-toolchain` (no root, no package manager), and prints the `AGENT_ENV_SH` line to use.

The corpus files the scorer reads come from the HF dataset
[`halo-nf-org/nf-eval-corpus`](https://huggingface.co/datasets/halo-nf-org/nf-eval-corpus): one tarball, fetched at
the revision and sha256 pinned in `corpus_pin.json` into `nf/eval/corpus/`. `NF_SFT_CORPUS=<path>` points at another
copy, such as a checkout of the corpus repository at the pinned commit.

```bash
cd nf/eval
python3 -I fetch_corpus.py                                    # once; HF_TOKEN only while the dataset is private
python3 -I fetch_toolchain.py                                 # once, if Nextflow and Java are not set up
export AGENT_ENV_SH=$TMPDIR/nf-eval-toolchain/env.sh
python3 -I run_eval.py gold --out out/gold                    # the reference scores 100 on all 109 tasks
python3 -I run_eval.py run --backend openai --base-url URL --model NAME --seeds 0 1 2 --out out/RUN --jobs 8
python3 -I run_eval.py summary --out out/TUNED --base out/BASE
```

`serve_modal.py` serves base or tuned Devstral with vLLM on Modal (BF16, `--config-format mistral`) and can run the
eval against it in one command; see its docstring. Tests: `python3 -I -m unittest discover -s tests` and
`python3 -I -m unittest discover -s agent_env/tests`; the Nextflow tests are skipped without Nextflow.

## Layout

| path | what |
|---|---|
| `run_eval.py` | CLI: `run`, `gold`, `score`, `summary` |
| `agent.py`, `backends.py` | the agent loop; OpenAI-compatible (vLLM) and replay backends |
| `score.py`, `report.py` | the scorer and the five-score report |
| `tasks.py`, `eval_common.py` | the task list, paths and the fixed Nextflow environment |
| `serve_modal.py`, `replay_build.py` | vLLM on Modal; gold replay trajectories for tests |
| `checkers/` | the corpus's convention checker and layout rules: their code copied unchanged from the pinned snapshot |
| `agent_env/` | the 8 tools, registry search, workspace builder, gold files (`CONTRACT.md`) |
| `data/` | system prompt, split, requests, registry index, nf-core first-added dates, tool stand-ins for stub runs |
| `corpus_pin.json`, `fetch_corpus.py` | the corpus commit and its HF tarball; the fetch script (the corpus is not in git) |
| `toolchain_pin.json`, `fetch_toolchain.py` | the pinned JDK and Nextflow downloads; the fetch script |

## Licences

`agent_env/vibe_tools/` is a port of Mistral Vibe v1.0.6's tools (Apache-2.0): see `agent_env/NOTICE`. The system
prompt includes Mistral Vibe text: see `data/NOTICE`. The nf-core material in the corpus is under nf-core's MIT licence.
