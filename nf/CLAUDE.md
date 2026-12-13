# nf/ — rules for coding agents (Nextflow post-training team)

Read nf/README.md first. The repo root CLAUDE.md is Halo's and still applies to code under halo/.

- Our code goes in nf/. Change files outside nf/ (halo/, scripts/, examples/) only when the task needs it,
  and say so in the PR: everything outside nf/ is part of our Halo diff that judges read.
- Train only through `uv run --project nf nf train ...`. Never start GPUs another way, never launch more than 1 GPU
  or longer than 4 h without the user's explicit OK, and stop apps you started (`modal app stop`) when done.
- Training recipes are plain Halo YAML in nf/configs/ (judges retrain from them). No wrapper config systems.
- Never commit data, checkpoints, keys or files over 10 MB. Datasets and models go to the team HF org.
- To drop a public HF repo's history, delete the repo and recreate it from its verified current files, then re-pin
  every revision id that names it (`nf/eval/corpus_pin.json`, `nf/halo_setup/pins.json`). `super_squash_history`
  is not enough: the old revisions stay downloadable by their full id.
- Never print, echo or store keys. Keys come from 1Password via `op run --env-file=nf/secrets.op.env -- ...`.
- Never push to the `public` remote. Push to `origin` only, on a `<name>/<topic>` branch, and open a PR into `work`.
- Don't change what a training method, reward or eval computes without the user's approval.
