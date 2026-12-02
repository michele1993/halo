"""Team-wide constants. Override any of them with the environment variable named next to it."""

from __future__ import annotations

import os

# Halo release whose prebuilt image every job runs (matches whitehalo==1.3.0, the competition's pinned release).
HALO_VERSION = os.environ.get("NF_HALO_VERSION", "1.3.0")

# Weights & Biases: the team entity and the one project every run logs to. The Free plan gives an account a single
# team, so the team is the lead's default one, with the teammates invited into it.
WANDB_ENTITY = os.environ.get("NF_WANDB_ENTITY", "michele-garibbo-93-seqera-labs")
WANDB_PROJECT = os.environ.get("NF_WANDB_PROJECT", "halo-nf")
# W&B's web app (W&B is now served from CoreWeave Forge; wandb.ai redirects there). Used only to print run links.
WANDB_APP_URL = os.environ.get("NF_WANDB_APP_URL", "https://forge.coreweave.com/wandb")

# Modal: the shared Volume (v2) and the named Secrets created once in the team workspace.
VOLUME_NAME = os.environ.get("NF_MODAL_VOLUME", "halo-runs")
HF_SECRET = "huggingface-secret"  # HF_TOKEN, write access to the team's HF org
WANDB_SECRET = "wandb-secret"  # WANDB_API_KEY
LLM_SECRET = "llm-apis"  # OPENROUTER_API_KEY, NEBIUS_API_KEY, ... (attached only with --llm-apis)

# Where the Volume is mounted inside every job, and where our checkout is mounted before it is copied in.
MNT = "/mnt/halo"
REPO_MNT = "/mnt/repo"

# The checkout folders copied over the image's /workspace at job start, so a job runs our commit's code and
# configs, not the copy of Halo baked into the image. Everything else (CUDA, torch, kernels) comes from the image.
OVERLAY_DIRS = ("halo", "scripts", "examples", "jinja-templates", "launcher-configs", "nf")

# Never uploaded with the checkout.
OVERLAY_IGNORE = [
    "**/__pycache__",
    "**/*.pyc",
    "**/.venv",
    "**/checkpoints",
    "**/wandb",
    "**/outputs",
    "**/*.safetensors",
    "**/*.bin",
    "**/*.pt",
    "**/.env",
    "**/.env.*",
]

# GPU type -> Halo image flavour. Halo supports only Hopper and Blackwell.
GPU_ARCH = {"H100": "hopper", "H200": "hopper", "B200": "blackwell"}

# Modal list price per GPU-hour in USD (modal.com/pricing). Estimates for budget tracking only: the
# authoritative number is the Usage page of the Modal workspace.
GPU_PRICE_PER_HOUR = {"H100": 3.95, "H200": 4.54, "B200": 6.25}

# Pooled Modal credits of the team (3 x $200 while the 4th seat is pending).
MODAL_BUDGET_USD = float(os.environ.get("NF_MODAL_BUDGET_USD", "600"))
