# Devstral Small 2 as a typed-Nextflow coding agent, post-trained with Halo

White Circle Halo Competition, track `ft-mistral`. Team lead: @michele1993. Team: @michele1993, @bentsherman,
@mathysgrapotte, @NicoDeVeaux.

<!-- TODO before publishing: model and dataset links once public; X post link; base seeds 1-2 (running). -->

## What we did and why

Nextflow is a workflow language that much of bioinformatics runs on, and nf-core is its community library of
modules and workflows. Nextflow now has a typed syntax (records, typed `take:`/`emit:`, typed `params {}` and
`output {}`), and our team ported nf-core's modules and workflows to it. We wanted a small open model that writes
this typed Nextflow when a larger agent asks it to.

We fine-tuned `mistralai/Devstral-Small-2-24B-Instruct-2512` so that an orchestrating agent can hand it a Nextflow
job and get typed code back. The model works through tools in a sandboxed workspace: it searches a registry of
existing nf-core modules, imports what fits, writes only the modules that are missing, writes the workflow or
pipeline, then checks its work with `nextflow lint` and a stub run and fixes what fails. Composing existing modules is
the main skill. A model that rewrites a module it could have imported has failed the task.

The base model can't do this at all: on seed 0 of our eval it scores between 0 and 6 out of 100 on every task type,
and it runs out of its 24 turns in 107 of 109 episodes. The fine-tuned model scores 85.6 on writing a module and 99.4
on building a pipeline from registry modules.

## Method

**Training data: real code, agent-shaped.** The answer code is never written by a model. It comes from a typed port of
nf-core: 2,040 process modules, 116 workflows and 107 pipeline launchers, ported to typed Nextflow by our team
(repository `nextflow-pipeline-creation-examples`, pinned at commit `b852de393`). From each workflow we built three
tasks that differ only in the request: write a reusable workflow, build a pipeline when the workflow is in the
registry, and build a pipeline when it is hidden. On top of that, k of a workflow's modules (0, 1 or 2) are hidden
from the registry, so the model sees both a search hit to import and a miss to write. Standalone "write a module for
tool X" tasks cover the module skill. Each trajectory replays the real tools (search, file reads and edits, lint, stub
runs) in a fresh workspace, so every tool result in the data is what the tool really printed.

The requests read like an orchestrator's message, not like the code. Task cards were written by Claude Code (Claude
Opus 5.5), rendered through fixed templates, reworded twice per training task, and checked mechanically against the
card's facts. No request contains the module's script.

**Two rounds.**

1. *Phase 1 (EXP-005):* 1,351 clean gold trajectories. This made `checkpoint-66`, already a large jump over base.
2. *Phase 2 (EXP-010, the submitted model):* the same 1,351 rows plus three kinds of rows built from the model's own
   behaviour on 124 pool tasks held out of phase 1 (no overlap with the eval):
   - 119 gold rows for the pool tasks;
   - 170 rejection-sampling rows: `checkpoint-66`'s own episodes that ended correct with every check passing;
   - 43 stuck-point rows. `checkpoint-66` often fixed a lint error, saw the same error come back, and then re-sent
     the same edit until its turns ran out. We cut its episodes at the point where a first fix had failed, sampled
     continuations from there, and kept the ones that recovered. The prefix is masked, so the model learns only the
     recovery.

   Turns that wrote a module whose real command a review judged broken were masked as well (37 turns). In total:
   1,683 training rows, 3.29 M trained tokens.

A first phase-2 attempt with synthetic rows that show an error and its fix (EXP-007) taught the form of a fix but not what to do when it
fails. Its scores dropped and it was not kept.

**Training with Halo.** LoRA SFT on the language model (rank 64, alpha 128, dropout 0.05), learning rate 1e-4 with a
cosine schedule and 3% warmup, one epoch, sequences up to 32,768 tokens with no packing, loss on assistant turns
only, seed 42. FSDP2 on 4×H100, effective batch 16, 106 steps in 54 minutes. Halo has no option to mask single
assistant turns, so the masks are baked into the labels offline and the baked dataset is passed to Halo's SFT
trainer as is.

**Checkpoint choice.** We fixed the rule before the eval: take the checkpoint with the lowest validation loss
(checkpoint-54). It scored about 12 points lower than `checkpoint-66` on both workflow scores, so phase 2 failed its
own rule. The final checkpoint (106) had no score below `checkpoint-66`, and we submit it. That choice was made after
looking at eval results, and its gains over `checkpoint-66` are within noise (see Results).

## Results

**The eval.** 109 held-out tasks: 45 module, 32 workflow (16 with every module in the registry, 16 with one or two
hidden) and 32 pipeline (16 with the workflow in the registry, 16 hidden). Each episode gets 24 turns, a
32,768-token context and up to 8,192 new tokens per turn, at temperature 0.15, for seeds 0, 1 and 2. Both models are
served in BF16 with vLLM. An episode scores 0 unless its stub run publishes the same outputs as the reference
solution. A matching episode gets 50 points, plus up to 50 more for lint (15), the typed conventions (15), module
reuse (10) and the interface (10). The five task types are reported as five separate scores and never merged into one
number. The eval is deterministic and needs no tokens or LLM judge, so the judges can rerun it in one command.

| score | what the agent builds | base, seed 0 | ours, mean of seeds 0–2 (per seed) |
|---|---|---|---|
| module | one process module | 2.0 | **85.6** (89.2, 89.3, 78.3) |
| workflow_retrieve | a workflow from registry modules | 5.9 | **49.8** (62.2, 37.5, 49.7) |
| workflow_write | a workflow that needs 1–2 new modules | 0.0 | **30.4** (30.9, 35.4, 24.7) |
| pipeline_retrieve | a pipeline around a registry workflow | 0.0 | **99.4** (99.4, 99.4, 99.4) |
| pipeline_write | a pipeline whose workflow is hidden | 0.0 | **39.2** (36.1, 46.3, 35.1) |

<!-- TODO: base seeds 1-2 are running; replace "base, seed 0" with the 3-seed mean when they finish. -->

The base model never finishes a task: it uses all 24 turns in 107 of 109 episodes. Ours averages 5–11 turns per
episode depending on the task type.

Against the phase-1 model (`checkpoint-66`, 3 seeds), phase 2 is higher on all five scores: module +2.4 [95% CI −3.2,
9.3], workflow_retrieve +2.3 [−18.4, 24.7], workflow_write +4.1 [−9.5, 19.9], pipeline_retrieve +6.1 [0.0, 18.2],
pipeline_write +8.7 [−7.9, 22.0]. Every interval contains 0, so we claim no gain over phase 1. Most of the
improvement comes from phase 1.

**Real runs.** Stub runs execute each process's `stub:` block, not its command, so a wrong command can still pass.
As a separate check, five small pipelines are rerun for real on nf-core test data, with tool images pinned by digest.
A process only gets an image if its conda line names the exact packages and versions of a pinned image. A task passes
when the run exits 0 and publishes the reference's files with the same content. Out of 10 tasks per seed, the
reference solution passes 10, base passes 0 and ours passes 8 on each of the three seeds. One of those passes was
rerun by hand after an `awk` crash.

**Contamination.** Train and eval tasks are split by clusters of workflows that share no module, with a 5-gram guard
on module code. The closest eval/train module pair has a similarity of 0.60. All 45 eval modules and 8 of the 16 eval
workflows were added to nf-core after the base model's release. Halo's near-duplicate check at 0.95 flags no training
row against the eval (the highest is 0.903). One leak is left: registry search results inside training rows can show
an eval module's name and interface, as they would in real use.

**Where it falls short.** Writing a whole workflow is still hard: most failures are wrong channel wiring, or a loop
of re-sent edits on a lint error. Pipeline_write is 54.7 on tasks older than the base model's release and 23.6 on
newer ones, which could point to memorisation of older nf-core code. We ran no check of general capabilities outside
Nextflow. The real-run check has only run on macOS.

## How to reproduce

The eval, from a clean checkout of our repository. It needs no token and starts Halo's public vLLM image with
`docker run --gpus` on one 80 GB GPU:

```bash
python3 nf/eval/judge.py --model halo-nf-org/devstral-small-2-24b-instruct-2512-bf16 --out /tmp/nf-eval/base
python3 nf/eval/judge.py --model halo-nf-org/devstral-small-2-nextflow-agent --out /tmp/nf-eval/tuned \
    --compare-to /tmp/nf-eval/base
```

Without docker, run the same command inside Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`),
or start that image with the `vllm serve` line `judge.py --serve local --dry-run` prints and add
`--base-url http://HOST:8000`. Adding `--real-runs` also runs the real-run check, which needs docker. On one H100 the tuned
model takes about one hour per seed and the base about 1.6 hours, because it always uses all its turns.

Training: the Halo config `nf/configs/devstral-full-phase2b-lora.yaml` on the dataset
`halo-nf-org/nf-sft-full-phase2b`, seed 42, on 4×H100:

```bash
uv run --project nf nf train nf/configs/devstral-full-phase2b-lora.yaml --exp EXP-010 --desc full-phase2b \
    --method sft --gpu H100 -n 4 -o overwrite_output_dir=true -o gradient_accumulation_steps=4 --timeout-h 3
```

The masked turns are baked into the labels first (`nf/halo_setup/modal/modal_bake.py`), because Halo does not take a
preprocessed dataset by Hub ID. The data code is `nf/rejection_sampling/build_mix.py`, and each step is written up in
`nf/experiments/EXP-005.md` to `EXP-010.md`.

<!-- TODO: link the repository / public fork branch. -->

## Third-party materials

| What | Version | Used for |
|---|---|---|
| `mistralai/Devstral-Small-2-24B-Instruct-2512` (Apache-2.0) | revision `d9ff3a2e` | base model |
| `halo-nf-org/devstral-small-2-24b-instruct-2512-bf16` | revision `4ac78037` | the base converted to BF16 with Halo's `convert_mistral4_bf16.py`; trained and evaluated on |
| nf-core/modules (MIT) | typed ports at `nextflow-pipeline-creation-examples@b852de393` | gold modules, workflows and pipelines; the eval corpus |
| nf-core/test-datasets | commit `5c30c727` | inputs of the real-run check |
| nf-core/modules container lines | commit `262c6fba` | the pinned tool images of the real-run check |
| Nextflow | 26.10.7 | lint and stub runs, in training data and eval |
| Halo | image `hopper-1.3.0`, base commit `db5cca3f` | training |
| vLLM | 0.32.0 (Halo's vLLM image) | sampling and eval serving |
| Claude Opus 5.5, via Claude Code | | task cards and request rewordings; coding agent for the whole project |

Our datasets: `halo-nf-org/nf-sft-full-phase2b` (training, revision `0b1c49fa`) and `halo-nf-org/nf-eval-corpus`
(eval, revision `81b9fc72`). Model: `halo-nf-org/devstral-small-2-nextflow-agent`. They are made for the White Circle
Halo Competition, and the model was trained with Halo.

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | All GPU work, on H100s. Training: three LoRA runs on 4×H100, about 3.3–3.6 GPU-hours each (phase 1, the dropped error-and-fix run, phase 2). Sampling the model's own episodes for phase 2: at least 21 GPU-hours on 1×H100 (EXP-006, 008, 009; part of EXP-006 was not logged). Eval serving with vLLM: about one GPU-hour per model per seed. CPU jobs to bake datasets, merge LoRA weights and push to HuggingFace. |
| HuggingFace | Hosting the training datasets, the eval corpus, the BF16 base and the fine-tuned model; this writeup |
| Weights & Biases | Training curves and eval scores |
| Anthropic (Claude Code, Claude Opus 5.5) | Coding agent for the data pipeline, training setup and eval; wrote the task cards and request rewordings |
