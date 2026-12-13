# Devstral Small 2 as a Nextflow coding agent, trained with Halo

White Circle Halo Competition, track `ft-mistral`. Team lead: @michele1993. Team: @michele1993, @bentsherman,
@mathysgrapotte, @NicoDeVeaux.

<!-- TODO before publishing: model and fork links, X post, base seeds 1-2. -->

## What we did and why

Nextflow is the workflow language much of bioinformatics runs on. Its new typed syntax is recent, and the base model
can't write it. We fine-tuned `mistralai/Devstral-Small-2-24B-Instruct-2512` to write typed Nextflow modules,
workflows and pipelines when another agent asks it to.

The model works with tools: it searches a registry of existing nf-core modules, imports what fits, writes what is
missing, then checks its code with `nextflow lint` and a stub run and fixes what fails.

## Method

- **Data from real code.** The answers come from our team's typed port of nf-core (2,040 modules, 116 workflows), not
  from a model. Each training example is a full agent episode, with tool results from really running the tools.
- **Two rounds of SFT.** First on 1,351 gold episodes. Then we added 332 rows from the model's own behaviour: its
  successful episodes on held-out tasks, and recoveries from points where it got stuck fixing an error.
- **Halo.** LoRA SFT (rank 64), one epoch, 32k-token sequences, on 4×H100 with FSDP2, in under an hour.

## Results

109 held-out tasks, scored by stub-running the model's code and comparing its outputs with the reference solution
(0 to 100 per task). Three seeds.

| task | base | ours |
|---|---|---|
| write a module | 2.0 | **85.6** |
| build a workflow from registry modules | 5.9 | **49.8** |
| build a workflow that needs new modules | 0.0 | **30.4** |
| build a pipeline around a registry workflow | 0.0 | **99.4** |
| build a pipeline whose workflow is missing | 0.0 | **39.2** |

<!-- TODO: base is seed 0 only; swap in the 3-seed mean when seeds 1-2 finish. -->

The base model almost never finishes: it runs out of turns on 107 of 109 tasks.

We also ran five pipelines for real on nf-core test data. The base passes 0 of 10 tasks, ours 8 of 10.

Workflows that need new modules are still the hardest task.

## How to reproduce

The eval, one command per model, no token needed (one 80 GB GPU and docker):

```bash
python3 nf/eval/judge.py --model halo-nf-org/devstral-small-2-24b-instruct-2512-bf16 --out /tmp/nf-eval/base
python3 nf/eval/judge.py --model halo-nf-org/devstral-small-2-nextflow-agent --out /tmp/nf-eval/tuned --compare-to /tmp/nf-eval/base
```

Training: the Halo config `nf/configs/devstral-full-phase2b-lora.yaml` on `halo-nf-org/nf-sft-full-phase2b`, seed 42.
Details are in `nf/eval/README.md` and `nf/experiments/`.

## Third-party materials

- `mistralai/Devstral-Small-2-24B-Instruct-2512` (Apache-2.0): the base model
- nf-core/modules (MIT): the source of our typed modules and workflows
- nf-core/test-datasets: inputs for the real runs
- Nextflow 26.10.7, Halo 1.3.0, vLLM 0.32.0
- Claude Opus 5.5 (Claude Code): wrote the task requests and helped build the project

## Platforms used

| Platform | What we used it for |
|---|---|
| Modal | All GPU work on H100s: training (about 3.5 GPU-hours per run), sampling the model's own episodes, and eval serving |
| HuggingFace | Datasets, eval corpus, model, and this writeup |
| Weights & Biases | Training and eval tracking |
| Anthropic (Claude Code) | Coding agent and task-request writing |
