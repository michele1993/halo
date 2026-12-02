"""`nf`: the team's command line. Run from anywhere inside the repo with `uv run --project nf nf ...`."""

from __future__ import annotations

import json
import re
import secrets
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from nf_tools import settings as S

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

# Fields the launcher sets itself; overriding them with -o would break the run layout or the tracking.
OWNED_FIELDS = {"output_dir", "report_to", "project_name", "run_name"}


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _repo_root() -> Path:
    return Path(_git("rev-parse", "--show-toplevel"))


def _who() -> str:
    import os

    if os.environ.get("NF_WHO"):
        return os.environ["NF_WHO"]
    email = _git("config", "user.email") or "unknown"
    return re.sub(r"[^a-z0-9]+", "", email.split("@")[0].lower()) or "unknown"


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()


@app.command()
def train(
    config: Annotated[Path, typer.Argument(help="Halo YAML, relative to the repo root (e.g. nf/configs/sft-x.yaml).")],
    exp: Annotated[str, typer.Option(help="Experiment id, e.g. EXP-003. Groups runs in W&B and on the Volume.")],
    desc: Annotated[str, typer.Option(help="Short run description, becomes part of the run name.")],
    method: Annotated[str, typer.Option(help="Halo method: sft, preference/dpo, grpo/offline, ...")] = "sft",
    gpu: Annotated[str, typer.Option(help="H100 | H200 | B200")] = "H100",
    n_gpus: Annotated[int, typer.Option("--n-gpus", "-n", min=1, max=8)] = 1,
    override: Annotated[
        list[str] | None, typer.Option("--override", "-o", help="Halo field override key=value; repeatable.")
    ] = None,
    note: Annotated[str, typer.Option(help="One-line hypothesis, stored as the W&B run notes.")] = "",
    tag: Annotated[list[str] | None, typer.Option(help="Extra W&B tag; repeatable.")] = None,
    timeout_h: Annotated[float, typer.Option(help="Hard stop for the job, in hours.")] = 4.0,
    llm_apis: Annotated[bool, typer.Option(help="Attach the llm-apis secret (judges, White Circle).")] = False,
    no_wandb: Annotated[bool, typer.Option(help="Log nowhere (report_to=none).")] = False,
    allow_dirty: Annotated[bool, typer.Option(help="Launch with uncommitted changes (debug runs only).")] = False,
    wait: Annotated[bool, typer.Option(help="Block until the job ends and print its record.")] = False,
) -> None:
    """Launch a Halo training job on Modal, detached: it keeps running if your laptop sleeps."""
    from nf_tools.modal_app import launch

    gpu = gpu.upper()
    if gpu not in S.GPU_ARCH:
        raise typer.BadParameter(f"--gpu must be one of {sorted(S.GPU_ARCH)}")
    root = _repo_root()
    config_path = (Path.cwd() / config).resolve() if not config.is_absolute() else config
    try:
        config_rel = config_path.relative_to(root).as_posix()
    except ValueError:
        raise typer.BadParameter(f"{config} is not inside the repo {root}") from None
    if not config_path.is_file():
        raise typer.BadParameter(f"{config_rel} does not exist")

    sha = _git("rev-parse", "HEAD", cwd=root)
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no", cwd=root))
    if dirty and not allow_dirty:
        typer.echo("Uncommitted changes: commit first, so the run maps to a commit (or pass --allow-dirty).")
        raise typer.Exit(1)

    overrides = []
    for item in override or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise typer.BadParameter(f"override {item!r} is not key=value")
        if key in OWNED_FIELDS:
            raise typer.BadParameter(f"{key} is set by the launcher")
        overrides.append(f"--{key}={value}")

    who, ts = _who(), datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    exp, desc = exp.upper(), _slug(desc)
    run_name = f"{exp}-{who}-{desc}"
    run_id = secrets.token_hex(4)
    output_dir = f"{S.MNT}/checkpoints/{exp}/{who}-{ts}-{desc}"
    tags = [who, method.replace("/", "-"), f"git-{sha[:7]}", f"{gpu}x{n_gpus}", *(tag or [])]
    if dirty:
        tags.append("dirty")

    spec = {
        "app_name": f"halo-{exp.lower()}-{who}",
        "config": config_rel,
        "method": method,
        "gpu": gpu,
        "n_gpus": n_gpus,
        "overrides": overrides,
        "output_dir": output_dir,
        "config_updates": {
            "output_dir": output_dir,
            "report_to": "none" if no_wandb else "wandb",
            "project_name": S.WANDB_PROJECT,
            "run_name": run_name,
        },
        "env": {
            "WANDB_ENTITY": S.WANDB_ENTITY,
            "WANDB_RUN_ID": run_id,
            "WANDB_RUN_GROUP": exp,
            "WANDB_TAGS": ",".join(tags),
            "WANDB_NOTES": note,
            "WANDB_JOB_TYPE": "train",
        },
        "git_sha": sha,
        "git_dirty": dirty,
        "who": who,
        "exp": exp,
        "wandb_entity": S.WANDB_ENTITY,
        "wandb_project": S.WANDB_PROJECT,
        "price_per_gpu_hour": S.GPU_PRICE_PER_HOUR[gpu],
        "volume": S.VOLUME_NAME,
        "mnt": S.MNT,
        "repo_mnt": S.REPO_MNT,
        "overlay_dirs": list(S.OVERLAY_DIRS),
    }

    call_id = launch(spec, root, timeout_h=timeout_h, llm_apis=llm_apis, wait=wait)

    vol_path = output_dir.removeprefix(S.MNT)
    summary = {
        "launched_utc": ts,
        "call_id": call_id,
        "run_name": run_name,
        "wandb": None if no_wandb else f"{S.WANDB_APP_URL}/{S.WANDB_ENTITY}/{S.WANDB_PROJECT}/runs/{run_id}",
        "volume_path": vol_path,
        "git_sha": sha,
    }
    log = root / "nf" / ".launches.jsonl"  # gitignored local history of what you launched
    with log.open("a") as fh:
        fh.write(json.dumps(summary) + "\n")
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"\nLogs:     modal app logs {spec['app_name']}")
    typer.echo(f"Console:  modal volume get {S.VOLUME_NAME} {vol_path}/log/run.log -")
    typer.echo(f"Download: uv run --project nf nf pull {vol_path}")


@app.command()
def pull(
    volume_path: Annotated[str, typer.Argument(help="Path on the Volume, e.g. /checkpoints/EXP-001/michele-...")],
    dest: Annotated[Path, typer.Argument(help="Local folder (gitignored checkpoints/ by default).")] = Path(
        "checkpoints"
    ),
) -> None:
    """Download a run folder from the shared Volume."""
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["modal", "volume", "get", S.VOLUME_NAME, volume_path, str(dest)], check=True)


@app.command("ls")
def ls(path: Annotated[str, typer.Argument()] = "/checkpoints") -> None:
    """List run folders on the shared Volume."""
    subprocess.run(["modal", "volume", "ls", S.VOLUME_NAME, path], check=True)


@app.command()
def budget(
    slack: Annotated[bool, typer.Option(help="Also post the report to $NF_SLACK_WEBHOOK_URL.")] = False,
) -> None:
    """Estimated Modal spend from W&B, plus any Modal apps still running."""
    from nf_tools.budget import report

    report(post_to_slack=slack)


if __name__ == "__main__":
    app()
