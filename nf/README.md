# nf/ — team runbook

Everything our team adds to Halo lives in this folder, so the diff against `base_commit` stays easy to read.
The infrastructure plan and its reasoning are in [INFRA_PLAN.md](INFRA_PLAN.md).

## One-time setup (each person)

1. Accept the GitHub invitation to `michele1993/halo-private`, then clone it:
   `git clone https://github.com/michele1993/halo-private.git && cd halo-private && git checkout work`
2. Competition rules: read the [Competition Terms](https://whitecircle.com/halo/competition/terms.md) and the
   repo's root [README](../README.md), then give your own acknowledgment
   ([AGENTS.md → Get the participant's acknowledgment](../AGENTS.md#2-get-the-participants-acknowledgment)).
   Your agent asks for it at the start of its first session and adds your GitHub handle and the date to the
   Acknowledgment section of `competition/SUBMISSION.md`. Commit it on `<name>/acknowledgment` and open a PR into
   `work`. Each of us needs our own line there.
3. Install the team hook (blocks pushes to the public fork, files > 10 MB, and secrets):
   `bash nf/hooks/install.sh` and `brew install gitleaks`
4. Install our tooling (Python 3.12, managed by uv): `uv sync --project nf`
5. Modal: accept the invite to the workspace `michele-garibbo-78352`, then `uv run --project nf modal setup` and
   `uv run --project nf modal profile activate michele-garibbo-78352`. The workspace has 3 seats for 4 of us:
   whoever has no seat asks a seat holder to launch. Jobs read the HF and W&B keys from the workspace's Modal
   secrets, so launching needs no key of your own.
6. W&B: accept the lead's invite to the team `michele-garibbo-93-seqera-labs` (the Free plan allows one team per
   account, so the team is the lead's). Only to log from your laptop: `uv run --project nf wandb login` with your own key.
7. HF: join the org `halo-nf-org`. For your laptop, create a **fine-grained** token in Settings → Access Tokens
   with write access to `halo-nf-org` only (plus read access to gated public repos).
8. Claim every partner credit with your Luma email (guide: Credits page). Modal credits go to the workspace
   `michele-garibbo-78352`: wait for the lead's go-ahead before redeeming yours there.

## Daily use

```bash
# launch (detached: it survives your laptop sleeping). Commit first: runs map to commits.
uv run --project nf nf train nf/configs/<cfg>.yaml --exp EXP-004 --desc lr-sweep-1e5 \
    --method sft --gpu H100 -n 1 -o learning_rate=1e-5 --note "lower LR fixes the loss spikes?"

uv run --project nf nf ls /checkpoints/EXP-004          # what is on the shared Volume
uv run --project nf nf pull /checkpoints/EXP-004/<run>   # download a run
uv run --project nf nf budget                            # estimated spend + apps still running
modal app list / modal app stop <app>                    # find and stop anything left running
```

What the launcher does: it runs Halo's pinned image (`hopper-1.3.0` / `blackwell-1.3.0`) and copies our checkout
over the image's `/workspace`, so the job runs *our commit*. It writes the resolved `config.yaml` and `run.json`
next to the checkpoint, logs to W&B, and records GPU-hours and estimated $ in the run summary.

## Conventions

- **Branches:** `work` is the trunk. Do changes on `<name>/<topic>` and open a PR into `work`. Shared code
  (`nf/nf_tools`, `nf/eval`) gets one reviewer. Push often: the competition bot snapshots branches every 30 min.
- **Never push to `public`** until submission day (`HALO_SUBMIT=1 git push public work`).
- **Experiments:** one `nf/experiments/EXP-NNN.md` per idea (copy `TEMPLATE.md`), plus its config in
  `nf/configs/`. Pick the next free number in your PR.
- **W&B:** entity `michele-garibbo-93-seqera-labs`, project `halo-nf`. Run name `<EXP>-<who>-<desc>`, group = EXP, tags = who,
  method, git sha, GPU. No checkpoints in W&B.
- **Storage:** checkpoints on the Modal Volume `halo-runs` (`/checkpoints/<EXP>/<who>-<ts>-<desc>`); promoted
  checkpoints and all datasets on the HF org (private until submission), pinned by revision in configs.
- **Never commit** data, checkpoints, `.env` or keys. Keys live in the 1Password vault (`nf/secrets.op.env`).
- **GPUs:** debug on 1×H100 with `-o max_steps=20`. Ask in the team channel before an 8-GPU run.
- **Agents:** keep Claude Code sessions (don't set `cleanupPeriodDays: 0`); we submit them as trajectories.

## Admin (lead only)

```bash
# Modal secrets from the 1Password vault (no key ever on a command line):
op run --env-file=nf/secrets.op.env -- uv run --project nf python -m nf_tools.modal_secrets
```
