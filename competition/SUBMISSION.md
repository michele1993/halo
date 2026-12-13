# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Devstral-Small-2-24B-Instruct-2512
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal (all GPU work ran on Modal H100s: training, sampling the model's own episodes, eval serving)
- Team lead: @michele1993
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Devstral Small 2 with Halo to work as a coding agent for typed Nextflow (DSL2): from a request it
searches a module registry, writes modules, workflows and pipelines, lints them and stub-runs them. Halo's LoRA SFT
trained it on 1,683 agent trajectories (`halo-nf-org/nf-sft-full-phase2b`): gold trajectories rendered from typed
nf-core ports, the model's own rejection-sampled episodes, and continuations sampled from points where an earlier
checkpoint got stuck in a loop, with turns that wrote broken code masked from the loss. The LoRA is merged into BF16
weights (`halo-nf-org/devstral-small-2-nextflow-agent`). The training code, data builders, configs and eval are
under `nf/`.

## Result

Agentic eval on 109 held-out tasks, five scores out of 100, each the mean over tasks and over eval seeds 0-2;
temperature 0.15, 24 turns, 32,768-token context, both models in BF16 on vLLM 0.32 on 1× H100. Training seed 42.
Headline, the module score (45 tasks): 6.0 for the base model, 85.6 for ours.

- module (45 tasks): 6.0 → 85.6
- workflow_retrieve (16): 11.9 → 49.8
- workflow_write (16): 0.0 → 30.4
- pipeline_retrieve (16): 0.0 → 99.4
- pipeline_write (16): 0.0 → 39.2

Ours minus base, with paired bootstrap 95% CIs over tasks: module +79.7 [70.3, 87.9], workflow_retrieve +37.9
[19.6, 57.0], workflow_write +30.4 [12.5, 50.9], pipeline_retrieve +99.4 [98.5, 100.0], pipeline_write +39.2
[20.5, 59.2]. The base is `halo-nf-org/devstral-small-2-24b-instruct-2512-bf16`.

## How to reproduce

```bash
python3 nf/eval/judge.py --model halo-nf-org/devstral-small-2-nextflow-agent --out /tmp/nf-eval/tuned
```

It fetches the pinned toolchain and eval corpus, serves the model with Halo's vLLM image on one GPU (we measured on
H100), and runs and scores 3 seeds: 76 minutes for our model on 1× H100, 214 for the base, plus the model download
and vLLM start. The base model is scored the same way with
`--model halo-nf-org/devstral-small-2-24b-instruct-2512-bf16`, the BF16 conversion of Mistral's release that our
fine-tune was trained from and merged into. Training: the command in `finetune.command`, 4× H100.

Stub runs never execute the tools. Add `--real-runs` (needs docker) to also run five of the eval pipelines for real,
on nf-core test inputs in containers pinned by digest, after the server stops. They are reported apart from the five
scores, in `real_runs.md`; the writeup has our results.

## What it builds on

- nf-core/modules and nf-core/subworkflows (MIT): the gold modules and the eval corpus are typed ports of them.
- mistralai/Devstral-Small-2-24B-Instruct-2512 (Apache-2.0): the base model.

## Limits

Only typed Nextflow agent tasks in this harness. Workflow-writing scores stay low; most failures are channel wiring
or loops on lint errors. The scorer runs stubs, so a wrong real command passes when its stub outputs match. We ran no
general-capability regression check.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @michele1993, 2026-12-02
- Rules read and accepted by: @bentsherman, 2026-12-13
- Rules read and accepted by: @mathysgrapotte, 2026-12-13
- Rules read and accepted by: @NicoDeVeaux, 2026-12-13
