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
  Required outputs stay strict. In the test of a module the model writes, an output the reference declares with a
  glob name (such as `files("*.pdf")`) may hold other file names that fit the glob, since the request gives outputs
  only as globs. A `file` output holds one such name, a `files` output as many as the reference, or any number when
  the request says "one or more".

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

## For judges: one command

`judge.py` scores one model end to end. It fetches the toolchain and the corpus (public, pinned, no token), serves the
model with vLLM, runs the 109 tasks for seeds 0, 1 and 2, writes the five scores, and stops the server:

```bash
python3 nf/eval/judge.py --model halo-nf-org/devstral-small-2-24b-instruct-2512-bf16 --out /tmp/nf-eval/base
python3 nf/eval/judge.py --model <tuned repo> --out /tmp/nf-eval/tuned --compare-to /tmp/nf-eval/base
```

It needs Python 3.12+, one 80 GB+ GPU and `docker` with `--gpus` on the host: it runs Halo's vLLM image
(`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) with the flags `serve_modal.py` used for every reported number
(Mistral-format route, 32k context, 16 sequences, seed 0). Where `vllm` is already on `PATH`, such as inside that
image, it starts vLLM itself (`--serve local`). `--base-url URL` scores a server that is already running. With
`--dry-run` it prints the serve and eval commands and starts nothing.

The reported base is `halo-nf-org/devstral-small-2-24b-instruct-2512-bf16` at its pinned revision: Mistral's release
converted to BF16 (Halo's `convert_mistral4_bf16.py`), the weights the tuned model was merged into. Mistral's own FP8
release also loads, at its pinned revision, and matched the BF16 conversion within 0.03 nats/token past 8k tokens. A
tuned model in HF format (a merged fine-tune) loads with the base release's `params.json`, minus its FP8
`quantization` key, and `tekken.json` beside its weights: a Hub repo must ship both, and a local folder gets them
added in a folder of symlinks without being written.

Outputs land in `--out`, which must be a new folder: `summary.json` and `summary.md` hold the five scores. judge.py
refuses a port that is already in use, and stops its server when it exits or is killed. Episodes are sampled at
temperature 0.15, so the seeds differ.

Where the command runs without `docker` (the Halo training image has neither vLLM nor docker), serve the model from
Halo's vLLM image in one of two ways. Run the same command inside that image, where `vllm` is on `PATH` and judge.py
starts it itself (`--serve local`). Or start the image as a server with the `vllm serve` line that
`judge.py --model MODEL --out DIR --serve local --dry-run` prints, and add `--base-url http://HOST:8000` to the
command. Both use the same flags as every reported number. A tuned model in HF format needs the `params.json` and
`tekken.json` described above in its Hub repo for the second way: judge.py adds them only to a local folder it serves.

### Real runs

The five scores come from stub runs: no tool ever executes. `--real-runs` adds a sixth number, reported apart in
`real_runs.md`: the episodes of five pipelines (`bed_scatter_bedtools`, `bedgraph_bedclip_bedgraphtobigwig`,
`gtf_hybridmerge_gffcompare`, `bam_methyldackel`, `bam_applybqsr`; 10 tasks per seed) run for real on small
nf-core test inputs, after the server has stopped. `real_run.py` downloads the inputs from nf-core/test-datasets at a
pinned commit (sha256-checked) and pulls eight docker images pinned by digest (`real_run_pin.json`).

- Each process runs in the pinned image whose packages and versions are exactly the ones its `conda` line declares
  (the channel is ignored); a process that declares anything else fails the run.
- A task passes when the run exits 0 and publishes gold's files with gold's content. A BAM or CRAM is compared by
  its decoded reads, its index by path, and a file whose content differs between two gold runs by path.
- A task whose gold run fails is reported unscorable and not counted.

The task work folders live under `--work`: a docker VM that shares only some host folders (Colima, Docker Desktop)
must share that one, or `real_run.py` stops with the fix.

### Fresh items

`fresh.py` writes tasks the eval does not use, drawn from the same held-out workflows: a workflow with one or two
other modules hidden, or a pipeline with its workflow hidden and zero to two modules hidden (118 in all). Their
requests come from the same task cards (`data/cards/`) and templates as the eval's, without the rewording the eval's
requests had. `fresh.py` and `run_eval.py gold` read the corpus from `NF_SFT_CORPUS` (default `nf/eval/corpus/`),
and `gold` runs Nextflow through `AGENT_ENV_SH`; after a `judge.py` run both are under
`${TMPDIR:-/tmp}/nf-eval-judge/`.

```bash
J=${TMPDIR:-/tmp}/nf-eval-judge; export NF_SFT_CORPUS=$J/corpus AGENT_ENV_SH=$J/toolchain/env.sh
python3 -I nf/eval/fresh.py draw --seed 1 --n 32 --out /tmp/fresh.jsonl
python3 -I nf/eval/run_eval.py gold --tasks /tmp/fresh.jsonl --out /tmp/nf-eval/gold-fresh   # each reference should score 100
python3 nf/eval/judge.py --model <model> --tasks /tmp/fresh.jsonl --out /tmp/nf-eval/fresh-<model>
```

## Contamination

Training and eval are kept apart at three levels: the corpus items, the request text and the training rows.

**Items.** `data/full_split.json` (seed 42, corpus `b852de393`, sha256 `962bb0bed79afbb0…`) puts every corpus item
on one side:

| | train | sampling pool | eval |
|---|---|---|---|
| workflows | 75 | 16 | 16 |
| standalone modules | 346 | 45 | 45 |

The pool is on the training side: phase 2 trained on rows sampled from it. The split's build fails if a check of
these rules finds a crossing, and none does:
- Workflows are grouped into 58 clusters that never split: a nested workflow with what it includes, near-twins by
  name, and workflows whose module sets overlap by Jaccard ≥ 0.5. Every task built from a workflow (the workflow task,
  both pipeline tasks, every hidden-module draw) stays on its cluster's side.
- An eval workflow shares no process module with any train or pool workflow, whether that module is written there or
  imported from the registry.
- Standalone modules are split by tool family: no eval module's family is used by a train-side item, and the reverse.
- An eval cluster is refused if one of its modules has a 5-gram Jaccard ≥ 0.7 with a module a train-side workflow uses,
  on whitespace-normalised `main.nf`. The highest eval vs train-side module pair left is 0.60.

**Pretraining.** nf-core is public, so Devstral may have seen older items. All 45 eval modules and 8 of the 16 eval
workflows come from tool families or workflows first added to nf-core on or after 2025-12-01, Devstral Small 2's
release month (`data/nfcore_first_added.tsv`). `summary.md` reports post-release and older items separately.

**Request text.** For each of the 109 eval requests, the share of its word 8-grams found in its closest train or pool
request is median 0.07, max 0.33. The maximum pairs two unrelated pipelines that share the request template's wording.

**Training rows.** Halo's own `scripts/before_training/deduplicate_dataset.py`, unmodified in the Halo 1.3.0 image
(`all-MiniLM-L6-v2`, threshold 0.95), compared all 1,683 rows the submitted model trained on with the 217 eval gold
rows (both rewordings of the 109 tasks): eval rows first, one block (`--dedup_batch_size 2000`, `--dedup_steps 1`), on
every message except the shared system prompt. No training row reaches 0.95 against an eval row:

| training rows | rows | highest match | median best match | above 0.90 |
|---|---|---|---|---|
| phase 1 | 1,351 | 0.903 (`flash` vs `fastdup`, two FASTQ tools) | 0.793 | 1 |
| pool gold | 119 | 0.869 | 0.785 | 0 |
| rejection-sampled | 170 | 0.848 | 0.778 | 0 |
| stuck-point continuations | 43 | 0.848 | 0.785 | 0 |

- Two rewordings of the same item score up to 0.993, so the threshold does catch a copy.
- The model reads 512 tokens, mostly the request, so this compares requests, not code.

**Not covered.**
- The similarity checks are textual: a module with the same structure under other tool names and flags passes them.
- Fresh items (above) test held-out workflows the eval does not use.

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
| `judge.py`, `fresh.py` | the one-command eval; fresh tasks from the held-out workflows |
| `real_run.py`, `real_run_pin.json` | real runs of five pipelines (`--real-runs`); their pinned inputs and images |

## Licences

`agent_env/vibe_tools/` is a port of Mistral Vibe v1.0.6's tools (Apache-2.0): see `agent_env/NOTICE`. The system
prompt includes Mistral Vibe text: see `data/NOTICE`. The nf-core material in the corpus is under nf-core's MIT licence.
