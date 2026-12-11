# nf/ — rules for coding agents (Nextflow post-training team)

Read nf/README.md first. The repo root CLAUDE.md is Halo's and still applies to code under halo/.

- Our code goes in nf/. Change files outside nf/ (halo/, scripts/, examples/) only when the task needs it,
  and say so in the PR: everything outside nf/ is part of our Halo diff that judges read.
- Train only through `uv run --project nf nf train ...`. Never start GPUs another way, never launch more than 1 GPU
  or longer than 4 h without the user's explicit OK, and stop apps you started (`modal app stop`) when done.
- Training recipes are plain Halo YAML in nf/configs/ (judges retrain from them). No wrapper config systems.
- Never commit data, checkpoints, keys or files over 10 MB. Datasets and models go to the team HF org.
- Before making `halo-nf-org/nf-eval-corpus` public, squash its history first
  (`HfApi().super_squash_history(repo_id="halo-nf-org/nf-eval-corpus", repo_type="dataset")`, irreversible): its
  first revisions (`820228e1`, `6cecfc6b`) hold internal files that must not be published. Do it only after no run
  pins those revisions, then check that `nf/eval/corpus_pin.json` still resolves (squashing makes a new revision id:
  re-pin it).
- Never print, echo or store keys. Keys come from 1Password via `op run --env-file=nf/secrets.op.env -- ...`.
- Never push to the `public` remote. Push to `origin` only, on a `<name>/<topic>` branch, and open a PR into `work`.
- Don't change what a training method, reward or eval computes without the user's approval.
