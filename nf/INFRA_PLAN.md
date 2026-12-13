# Halo post-training (Nextflow): infrastructure plan

Status: **approved Dec 2**. Team lead: @michele1993. W&B on the Free plan; Modal on 3 seats for now.
Sources: the Halo Participant Guide and its subpages (Post-training, How to submit, Teams, Compute, Credits, Modal,
HuggingFace, White Circle, Best-use, FAQ, Prizes), the Halo repo at the `competition` branch (`human-docs/`,
`agent-docs/`), and our previous `anthropic_adaptyv_challenge` setup.

---

## 0. Rules that shape the infrastructure

| Rule (from the guide) | What it means for our setup |
|---|---|
| Deadline **Dec 10, 23:59 CET** | Infra has to be usable by the end of **Dec 3**. Keep it small. |
| Halo is mandatory. It runs only on **H100/H200/B200/B300/RTX 6000 PRO**, from its prebuilt Docker image (`whitehalo==1.3.0`). | No local GPU work. Every training job runs in the Halo image on Modal, HF Jobs or a Brev VM. |
| **Your team is the set of collaborators on the private repo that `setup.sh` creates under the lead's GitHub account.** "Anyone with access to the repo counts as a member." Max 4 people who ever committed. | The lead (@michele1993) ran `setup.sh`: `michele1993/halo-private` (private, where we work) and `michele1993/halo` (public fork, for the submission). |
| The submission is the code in the public fork, plus `competition/submission.yaml` and `SUBMISSION.md`. The GitHub bot logs every pushed branch of the private repo every 30 min, and those logs decide who had an idea first. | Push early and often. Keep the work on a few named branches. |
| No file over 10 MB, and all changed files together under 100 MB, history included. | Never commit data or checkpoints. They live on HF Hub and on the Modal Volume. The pre-push hook enforces the 10 MB limit. |
| Judges **rerun our eval command** (base and ours, 3 seeds), **generate fresh items**, check **contamination**, run a **general-capability regression** check, read 100 training rows, and **retrain the top 5** from recipe and seed. | The eval must be one deterministic command with a generator for fresh items. The recipe must be a plain Halo YAML. Dedup tooling is needed. A general-capability check runs on every candidate. |
| Reruns use the **public Halo image**, install nothing, have no tokens, use `--report_to=none`, and have 30 min for everything *except training and evaluating the model*. | The eval cannot depend on our private tooling or paid API keys for its main metric. A slow eval is acceptable to the judges. Nextflow is downloaded at runtime (downloads are allowed). |
| Everything goes public at the end: HF model and datasets, a writeup on an HF Space or Lovable, an X post, and agent **trajectories** with secrets removed. | HF org from day 1. Secret scanning on push. Claude Code session logs kept (never set `cleanupPeriodDays: 0`). |
| Score: result 35, usefulness 20, data and evals 20, writeup 25. Best-use prizes need each platform listed in "Platforms used". | Every run logs what ran where and for how long, so the "Platforms used" table can be written from W&B. |

---

## 1. Repos and collaboration

1. **Repos.** `michele1993/halo-private` (private) and `michele1993/halo` (public fork), both with the
   WhiteCircle GitHub App installed. The lead adds the other 3 as collaborators on **both** repos.
2. **Layout:** all our code goes under `nf/`, which keeps the diff against `base_commit` clean:
   ```
   nf/
     README.md                  # team runbook
     INFRA_PLAN.md              # this file
     CLAUDE.md                  # rules for coding agents working in nf/
     pyproject.toml             # our tooling (uv, Python 3.12)
     nf_tools/                  # `nf` CLI: train / ls / pull / budget, Modal launcher, secrets helper
     configs/                   # plain Halo YAML recipes (what judges retrain from)
     data/                      # collect -> generate -> filter -> dedup -> push to HF (code only)
     eval/                      # ONE eval command + fresh-item generator + contamination check
     rewards/                   # only if we do RL
     experiments/EXP-NNN.md     # one page per experiment
     hooks/                     # pre-push guard + installer
   competition/submission.yaml, competition/SUBMISSION.md
   ```
3. **Git workflow.** Only the PR habit comes from Adaptyv; the two-repo part comes from Halo's rules.
   - Everyone clones the **private** repo. `work` is the shared trunk.
   - Each change goes on a short `<name>/<topic>` branch and is merged into `work` through a PR. Shared code
     (`nf/nf_tools`, `nf/eval`) gets one reviewer.
   - Push branches often, because the bot's 30-minute logs are our proof of timing.
   - Nobody pushes to the **public** fork until submission day. The pre-push hook refuses pushes to it unless
     `HALO_SUBMIT=1` is set.
4. **Tooling:** `uv` for our own small dependencies in `nf/pyproject.toml`, kept separate from Halo's own
   `pyproject.toml`, because judges don't install changes to that.

---

## 2. Secrets

- **Shared 1Password vault "halo-team".** `nf/secrets.op.env` holds only `op://` references. Nobody pastes keys.
- **Modal secrets** are created once in the shared workspace from the vault with
  `op run --env-file=nf/secrets.op.env -- uv run --project nf python -m nf_tools.modal_secrets`:
  - `huggingface-secret`: `HF_TOKEN`, a write token on the HF org
  - `wandb-secret`: `WANDB_API_KEY`
  - `llm-apis`: `OPENROUTER_API_KEY`, `NEBIUS_API_KEY`, `OPENAI_API_KEY`, `WHITECIRCLE_API_KEY`
- **gitleaks** runs in the pre-push hook when installed. The repo and the trajectories both become public.

---

## 3. Compute

**Pooled budget:**

| Platform | Pooled | Roughly buys | Our use |
|---|---|---|---|
| **Modal** (one shared workspace, 3 seats) | $600–800 | ~150–200 H100-h | **Primary**: training, eval, Nextflow sandboxes |
| HuggingFace | 600 credits | ~120 H200-h on Jobs | Backup GPUs, the online-GRPO recipe, the demo Space |
| NVIDIA (Brev VMs) | $400 | Full Docker hosts, up to 8 GPUs | Online or async GRPO, where trainer and vLLM must share a host |
| Baseten, Nebius, OpenRouter, OpenAI, Mistral | API credits | API tokens | Synthetic data, judges, evals |
| White Circle | $2,000 | Reward and policy checks | Only if we do RL |

**Modal setup:**
- Members redeem into **one workspace**. The Starter plan includes **3 workspace seats**. We ask #support-modal
  for a 4th seat. Otherwise the 4th person redeems into their own workspace, and the launcher can target it
  with `modal profile activate`. HF Hub is the shared layer for datasets and checkpoints.
- **Workspace budget and alert** under Usage & Billing. A card on file is required even with credits.
- **Image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (H100/H200) or `blackwell-1.3.0` (B200), pinned so
  Modal caches the 45 GB image once, with `.entrypoint([])`.
- **Our code inside the image.** Halo's Modal recipes run the image's own `/workspace` Halo, not our checkout.
  The launcher mounts our checkout and copies `halo/`, `scripts/`, `examples/`, `jinja-templates/`,
  `launcher-configs/` and `nf/` over `/workspace` at job start (a merge, not a replace).
  - The `competition` branch is tag `v1.3.0` plus 43 commits, some of which touch `halo/` itself, so we overlay
    the whole package.
  - The image installs Halo as an editable package from plain source, with no compiled files under `halo/`.
    So the overlay is safe, and the image's libraries match because `pyproject.toml` didn't change.
- **Volume** `halo-runs` (Volumes v2):
  - `/mnt/halo/hf` is the shared HF cache, so each model downloads once.
  - `/mnt/halo/checkpoints/<EXP>/<who>-<ts>-<desc>/` holds the checkpoint, `config.yaml`, `run.json` and `log/run.log`.
- **Launch:** `uv run --project nf nf train <cfg> --exp EXP-004 --desc x --gpu H100 -o key=value`. It runs
  detached, so a sleeping laptop doesn't kill the run. It refuses uncommitted changes unless `--allow-dirty`.
- **GPU etiquette:** debug on 1×H100 with `-o max_steps=20`. Real runs use 1–2× H100/H200. An 8-GPU run needs
  the team's agreement first. Default timeout is 4 h.

**RL on Modal.** Online and async GRPO need a vLLM rollout server beside the trainer, with weights synced over
NCCL after every step. Halo has no Modal recipe for this. Options:
- (a) SFT, DPO, or **batch offline RL** on Modal: generate with vLLM, score with `score-offline-grpo`, train
  with offline GRPO, and repeat in rounds. No rollout server is needed. This is supported from day 1.
- (b) Online or async GRPO on a **Brev VM** (plain Docker; `whitehalo` works as-is) or on **HF Jobs** (Halo
  documents a network-group recipe).
- (c) A Modal online-GRPO recipe of our own (risky).

The method decision comes later.

**Nextflow execution as a verifiable signal.** Halo's `--halo-rollout-backend modal` already runs environment
code in **Modal Sandboxes** with a configurable image. We build one sandbox image with Java and Nextflow. It
serves both the eval harness (`nextflow lint`, `-stub-run`, small test runs) and an RL reward, if we go that way.

---

## 4. Experiment tracking

**W&B (Free plan)**, through Halo's native integration (`report_to: wandb`, `project_name`, `run_name`).
- **Entity and project:** the Free plan blocked creating a second team, so we use the lead's default team
  `michele-garibbo-93-seqera-labs` with the teammates invited, and project `halo-nf`.
- **Conventions,** injected by the launcher:
  - `run_name = <EXP>-<who>-<desc>`
  - `WANDB_RUN_GROUP = EXP`
  - `WANDB_TAGS = who, method, git-<sha7>, <gpu>x<n>`
  - `WANDB_NOTES` holds a one-line hypothesis
- **Cost in every run:** the launcher writes `cost/gpu_hours`, `cost/usd_est` and `infra/gpu` into the run
  summary. The budget check and the "Platforms used" table both read from these.
- **Job types:** `train` (Halo), `eval` (our harness: summary metrics plus a `wandb.Table` of per-item
  results, base vs ours) and `datagen`.
- **No checkpoints in W&B.** Checkpoints live on the Modal Volume; promoted ones go to a private HF model repo,
  with the revision recorded.
- **Leaderboard:** one W&B Report comparing eval runs, plus `nf/experiments/EXP-NNN.md` for the reasoning.

---

## 5. Data and models (HF Hub)

- **HF organization** with all 4 of us as members. Repos are private while we work; the
  final model, its training mix (`nf-sft-full-phase2b`) and the eval corpus are public:
  - `<org>/nf-sft-vN`: training data
  - `<org>/nf-eval-vN`: eval set
  - `<org>/<base>-nf-<method>-vN`: models
  - `<org>/trajectories`
  - a Space for the writeup and demo
- **Data generation:** Halo's `scripts/inference/generation/openai_batched_generation.py` against any
  OpenAI-compatible endpoint (Nebius, OpenRouter, Baseten, OpenAI, Mistral). Firecrawl for nextflow.io docs.
  nf-core from GitHub, with licenses and commits recorded.
- **Contamination:** `scripts/before_training/deduplicate_dataset.py` plus our own train-vs-eval overlap check.
  All configs pin dataset revisions.

---

## 6. Eval harness (infrastructure only; the metric design comes later)

- **One command:** `python nf/eval/run.py --model <hf-id|path> --seed {0,1,2}`. It works on the public Halo
  image with no installs.
- **Generation backend.** The judges' 30-minute cap does not include evaluating the model, so transformers
  `generate` is acceptable for the submitted command. Our own iteration uses the Halo vLLM image
  (`halo:vllm-0.32.0-1.3.0`). Both backends must give the same scores on a fixed seed, which we check once.
  Ask on Discord whether the vLLM image is allowed for the rerun.
- **Main score deterministic** (lint, parse, stub-run, tests in the Nextflow sandbox), because reruns may have
  no API tokens. An LLM judge can only be a secondary metric.
- **`nf/eval/generate.py`** produces fresh items of the same kind.
- **General-capability regression suite** on every candidate.

---

## 7. Cost controls

- Modal workspace budget and alert, a default 4 h timeout, detached runs, and `modal app stop` for leftovers.
- **Automated budget check:** `nf budget` sums the `cost/usd_est` of every W&B run, splits it by person and over
  the last 24 h, and lists Modal apps still running. It can post to Slack (`--slack`). It is meant to run twice a
  day from a scheduled job. Modal's own billing API needs the Team plan, so this is our estimate. The workspace
  Usage page is authoritative.
- Per-key spend limits on OpenRouter, Nebius and OpenAI. Sleep time on HF Spaces.

---

## 8. Adaptyv setup: what carries over and what doesn't

**Keep:** `uv` + `pyproject`, a single launcher CLI, Modal Volume (v2), detached runs, W&B entity/project/
group/tag conventions with `who` and git sha, `run.json` next to the checkpoint, no artifacts in W&B, one config
file plus README per experiment, PR-based work, the pre-push guard, and `CLAUDE.md` rules for agents.

**Drop Hydra:** Halo already is a config system (flat YAML, strict validation, `--key=value` overrides), and
judges retrain from "the Halo config + seed + command".

**Also drop:** the image-YAML zoo (one Halo image), budget-ledger hooks, and interactive prompts.

---

## 9. Rollout

| When | Who | What |
|---|---|---|
| Dec 2–3 | everyone | Claim all credits with the Luma email. Join the HF org, W&B team and 1Password vault. Install uv and gitleaks. |
| Dec 2 | Michele | `setup.sh` done; collaborators added; Modal workspace, W&B team, HF org, vault. |
| Dec 2–3 | Michele + Claude | `nf/` tooling, Modal secrets and Volume, **smoke test** (`nf/configs/smoke-qwen3-4b-lora.yaml`, 20 steps on 1×H100, logging to W&B, writing a checkpoint to the Volume). |
| Dec 3–4 | 1–2 people | Nextflow sandbox image and eval harness skeleton. Data pipeline skeleton. |
| Dec 4–9 | all | Experiments. |
| Dec 10 | all | Freeze at 18:00 CET. Fill in `submission.yaml` and `SUBMISSION.md`, make HF repos public, publish the writeup and X post, scrub and upload trajectories, `HALO_SUBMIT=1 git push public work`. |
