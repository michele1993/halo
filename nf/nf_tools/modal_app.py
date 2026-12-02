"""Runs one Halo training job on Modal.

The job uses Halo's prebuilt image, copies our checkout over the image's /workspace (so it runs our commit),
writes the resolved config next to the checkpoint, runs `halo launch`, and records GPU-hours and an
estimated cost in the run's W&B summary so the budget check can add them up.

`launch()` is called by `nf train` (cli.py); nothing here is meant to be run with `modal run`.
"""

from __future__ import annotations

from datetime import UTC
from pathlib import Path
from typing import Any

import modal

from nf_tools import settings as S


def build_image(gpu_type: str, repo_root: Path) -> modal.Image:
    arch = S.GPU_ARCH[gpu_type]
    image = (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{arch}-{S.HALO_VERSION}")
        # The NGC entrypoint script is not needed on Modal (Halo's Modal guide).
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": f"{S.MNT}/hf",
                "HF_DATASETS_CACHE": f"{S.MNT}/hf/datasets",
                "TMPDIR": f"{S.MNT}/tmp",
                "HALO_DATA_ROOT": S.MNT,
                "HALO_IN_CONTAINER": "1",
            }
        )
    )
    # Mounted at container start (not baked into the image), so a code change never rebuilds the 45 GB image.
    for folder in S.OVERLAY_DIRS:
        local = repo_root / folder
        if local.is_dir():
            image = image.add_local_dir(local, f"{S.REPO_MNT}/{folder}", ignore=S.OVERLAY_IGNORE)
    # The job function below is sent by reference (nf_tools.modal_app._train_remote), so the container imports it.
    return image.add_local_python_source("nf_tools")


def _train_remote(spec: dict[str, Any]) -> dict[str, Any]:
    """Runs inside the Modal container. Serialized with the call, so it imports only what the image has."""
    import json
    import os
    import shutil
    import subprocess
    import time
    from datetime import datetime
    from pathlib import Path

    import modal
    import yaml

    started = time.time()
    mnt, repo_mnt = Path(spec["mnt"]), Path(spec["repo_mnt"])
    for sub in ("hf/datasets", "tmp"):
        (mnt / sub).mkdir(parents=True, exist_ok=True)
    out = Path(spec["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    # 1. Our checkout over the image's copy of Halo. Merge, don't replace: files only the image has stay.
    for folder in spec["overlay_dirs"]:
        src = repo_mnt / folder
        if src.is_dir():
            shutil.copytree(src, Path("/workspace") / folder, dirs_exist_ok=True)

    # 2. The resolved config: the repo's YAML plus the fields the launcher owns. Saved next to the checkpoint.
    cfg = yaml.safe_load((Path("/workspace") / spec["config"]).read_text())
    cfg.update(spec["config_updates"])
    cfg_path = out / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    cmd = ["halo", "launch", spec["method"], str(cfg_path), "-n", str(spec["n_gpus"]), *spec["overrides"]]
    record = {k: v for k, v in spec.items() if k not in ("env",)}
    record.update(cmd=cmd, started_utc=datetime.now(UTC).isoformat())
    (out / "run.json").write_text(json.dumps(record, indent=2))
    print("launch:", " ".join(cmd), flush=True)

    # 3. Train.
    env = {**os.environ, **spec["env"]}
    returncode = subprocess.run(cmd, cwd="/workspace", env=env, check=False).returncode

    # 4. Cost accounting: container wall time x GPUs x list price, into the W&B summary of the same run.
    gpu_hours = (time.time() - started) / 3600 * spec["n_gpus"]
    usd = gpu_hours * spec["price_per_gpu_hour"]
    record.update(returncode=returncode, gpu_hours=round(gpu_hours, 3), usd_est=round(usd, 2))
    (out / "run.json").write_text(json.dumps(record, indent=2))
    if spec["config_updates"].get("report_to") == "wandb" and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb

            run = wandb.init(
                entity=spec["wandb_entity"],
                project=spec["wandb_project"],
                id=spec["env"]["WANDB_RUN_ID"],
                resume="allow",
            )
            run.summary.update(
                {
                    "cost/gpu_hours": gpu_hours,
                    "cost/usd_est": usd,
                    "infra/gpu": f"{spec['gpu']}x{spec['n_gpus']}",
                    "infra/platform": "modal",
                    "infra/returncode": returncode,
                    "infra/output_dir": str(out),
                }
            )
            run.finish()
        except Exception as exc:  # noqa: BLE001 - cost logging must never fail a finished training run
            print(f"warning: could not write cost to W&B: {exc}", flush=True)

    modal.Volume.from_name(spec["volume"]).commit()
    return record


def launch(spec: dict[str, Any], repo_root: Path, timeout_h: float, llm_apis: bool, wait: bool) -> str:
    """Starts the job detached and returns its Modal function-call id."""
    gpu, n = spec["gpu"], spec["n_gpus"]
    app = modal.App(spec["app_name"], tags={"who": spec["who"], "exp": spec["exp"]})
    secrets = [modal.Secret.from_name(S.HF_SECRET), modal.Secret.from_name(S.WANDB_SECRET)]
    if llm_apis:
        secrets.append(modal.Secret.from_name(S.LLM_SECRET))
    volume = modal.Volume.from_name(S.VOLUME_NAME, create_if_missing=True, version=2)
    fn = app.function(
        image=build_image(gpu, repo_root),
        gpu=gpu if n == 1 else f"{gpu}:{n}",
        volumes={S.MNT: volume},
        secrets=secrets,
        timeout=int(timeout_h * 3600),
        serialized=True,
        name="train",
    )(_train_remote)

    with modal.enable_output(), app.run(detach=True):
        call = fn.spawn(spec)
        if wait:
            print(call.get())
    return call.object_id
