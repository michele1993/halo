"""Build -> bake -> mask -> verify in the team's Halo image on a CPU-only Modal container (scripts/bake_pipeline.sh).

    # End-to-end test on the hand-built fixture rows; nothing is written anywhere but nf/halo_setup/results/:
    uv run --project nf python nf/halo_setup/modal/modal_bake.py e2e
    # A real bake into the Modal Volume (step 15). Rows from local JSONL, or from the HF org at a pinned revision:
    uv run --project nf python nf/halo_setup/modal/modal_bake.py volume --name nf-sft-mock-step1 \
        --hf-repo halo-nf-org/nf-sft-mock-step1 --hf-revision <sha> [--smoke-train-rows 40 --smoke-test-rows 4]

Ephemeral app (app.run): it stops when this script exits. CPU only, never a GPU. Like the team launcher, it copies
the halo-private checkout's halo/ and scripts/ over the image's /workspace, so the bake runs the same Halo code as
training. The `volume` mode mounts the Volume `halo-runs` and, for a private HF dataset, the Modal secret
`huggingface-secret`; the `e2e` mode uses neither.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SETUP = HERE.parent
HALO = SETUP.parent.parent  # the repo root: its halo/ and scripts/ go over the image's /workspace
# Inside the container this file is imported from elsewhere; the pins travel in the image at /setup/pins.json.
PINS = json.loads((SETUP / "pins.json" if modal.is_local() else Path("/setup/pins.json")).read_text())
IGNORE = ["**/__pycache__", "**/*.pyc", "**/.venv", "**/*.safetensors"]
MNT = PINS["volume_mount"]
UPSTREAM_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "params.json",
    "tekken.json",
]

image = (
    modal.Image.from_registry(PINS["halo_image"])
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
            "TMPDIR": "/tmp",
        }
    )
    .add_local_dir(HALO / "halo", "/mnt/repo/halo", ignore=IGNORE)
    .add_local_dir(HALO / "scripts", "/mnt/repo/scripts", ignore=IGNORE)
    .add_local_file(HALO / "tests" / "__init__.py", "/opt/halo_tests/tests/__init__.py")
    .add_local_dir(HALO / "tests" / "common", "/opt/halo_tests/tests/common", ignore=IGNORE)
    .add_local_dir(SETUP / "scripts", "/setup/scripts", ignore=IGNORE)
    .add_local_dir(SETUP.parent / "configs", "/setup/configs")
    .add_local_file(SETUP / "pins.json", "/setup/pins.json")
    .add_local_dir(SETUP / "fixtures", "/setup/fixtures", ignore=["*.py", ".workspaces"])
)
app = modal.App("nf-halo-bake-cpu", tags={"who": "michele", "exp": "halo-setup-bake"})
volume = modal.Volume.from_name(PINS["volume"])


def _overlay() -> None:
    import shutil

    for folder in ("halo", "scripts"):
        shutil.copytree(f"/mnt/repo/{folder}", f"/workspace/{folder}", dirs_exist_ok=True)


def _upstream_files(dest: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        PINS["upstream_model"], revision=PINS["upstream_revision"], local_dir=dest, allow_patterns=UPSTREAM_FILES
    )


def _run(env: dict) -> tuple[int, str]:
    import subprocess

    p = subprocess.run(
        ["bash", "/setup/scripts/bake_pipeline.sh"],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
    )
    return p.returncode, p.stdout + "\n--- STDERR ---\n" + p.stderr


def _tar(path: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(
            path,
            arcname="out",
            filter=lambda t: None if t.name.endswith((".arrow", ".jsonl")) and "reports" not in t.name else t,
        )
    return buf.getvalue()


@app.function(image=image, cpu=8, memory=32768, timeout=3600)
def e2e() -> tuple[int, str, bytes]:
    """The fixture rows, the upstream tokenizer/template files, the loss check on a tiny model. Ephemeral."""
    _overlay()
    model_files = _upstream_files("/tmp/devstral-files")
    code, log = _run(
        {
            "ROWS_TRAIN": "/setup/fixtures/rows_train.jsonl",
            "ROWS_TEST": "/setup/fixtures/rows_test.jsonl",
            "MODEL_FILES": model_files,
            "OUT": "/tmp/out",
            "S": "/setup/scripts",
            "MAX_LENGTH": "32768",
            "LOSS_CHECK": "1",
            "TRAIN_CONFIG": "/setup/configs/devstral-step1-mock-lora.yaml",
            "HALO_TESTS": "/opt/halo_tests",
            "HF_HUB_OFFLINE": "1",
        }
    )
    return code, log, _tar("/tmp/out")


@app.function(
    image=image,
    cpu=8,
    memory=32768,
    timeout=4 * 3600,
    volumes={MNT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def bake_to_volume(spec: dict) -> tuple[int, str, bytes]:
    """A real bake: rows from the HF org (pinned revision) or uploaded, model files from the BF16 checkpoint."""
    import shutil

    from huggingface_hub import snapshot_download

    _overlay()
    rows = "/tmp/rows"
    if spec.get("hf_repo"):
        snapshot_download(
            spec["hf_repo"],
            repo_type="dataset",
            revision=spec["hf_revision"],
            local_dir=rows,
            allow_patterns=["train.jsonl", "test.jsonl", "manifest.json"],
        )
    else:
        os.makedirs(rows, exist_ok=True)
        for split in ("train", "test"):
            Path(f"{rows}/{split}.jsonl").write_text(spec[f"{split}_text"])
    ckpt = PINS["bf16_checkpoint_volume_path"]
    out = f"{MNT}/datasets/{spec['name']}/rev-{spec['rev'][:12]}"
    if os.path.exists(out) and not spec.get("overwrite"):
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    work = "/tmp/out"
    code, log = _run(
        {
            "ROWS_TRAIN": f"{rows}/train.jsonl",
            "ROWS_TEST": f"{rows}/test.jsonl",
            "MODEL_FILES": ckpt,
            "CHECKPOINT": ckpt,
            "OUT": work,
            "S": "/setup/scripts",
            "MAX_LENGTH": str(PINS["bake"]["max_length"]),
            "LOSS_CHECK": "0",
        }
    )
    if code == 0 and spec.get("smoke_train_rows"):
        import subprocess

        p = subprocess.run(
            [
                "python",
                "/setup/scripts/subset_bake.py",
                "--masked",
                f"{work}/masked",
                "--mask-report",
                f"{work}/reports/mask_report.json",
                "--out",
                f"{work}/subset",
                "--train-rows",
                str(spec["smoke_train_rows"]),
                "--test-rows",
                str(spec["smoke_test_rows"]),
                "--steps",
                "20",
                "--effective-batch",
                "8",
                "--report",
                f"{work}/reports/smoke_subset.json",
            ],
            capture_output=True,
            text=True,
            check=False,
            cwd="/workspace",
        )
        code, log = p.returncode, log + p.stdout + p.stderr
    if code == 0:
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(work, out)
        volume.commit()
        log += f"\nWROTE {out}\n"
    return code, log, _tar(work)


def _save(code: int, log: str, blob: bytes, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "run.log").write_text(log)
    tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz").extractall(dest, filter="data")
    print("returncode", code, "->", dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["e2e", "volume"])
    ap.add_argument("--name", help="dataset name, e.g. nf-sft-mock-step1 (volume mode)")
    ap.add_argument("--hf-repo")
    ap.add_argument("--hf-revision")
    ap.add_argument("--train", help="local train JSONL (instead of --hf-repo)")
    ap.add_argument("--test", help="local test JSONL (instead of --hf-repo)")
    ap.add_argument("--smoke-train-rows", type=int)
    ap.add_argument("--smoke-test-rows", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    with modal.enable_output(), app.run():
        if a.mode == "e2e":
            code, log, blob = e2e.remote()
            _save(code, log, blob, SETUP / "results" / f"e2e-{stamp}")
        else:
            if not a.name or bool(a.hf_repo) == bool(a.train):
                sys.exit("volume mode needs --name and either --hf-repo/--hf-revision or --train/--test")
            spec = {
                "name": a.name,
                "smoke_train_rows": a.smoke_train_rows,
                "smoke_test_rows": a.smoke_test_rows,
                "overwrite": a.overwrite,
            }
            if a.hf_repo:
                if not a.hf_revision or len(a.hf_revision) != 40:
                    sys.exit("--hf-revision must be the full 40-character commit sha the push printed")
                spec.update(hf_repo=a.hf_repo, hf_revision=a.hf_revision, rev=a.hf_revision)
            else:
                import hashlib

                train, test = Path(a.train).read_text(), Path(a.test).read_text()
                spec.update(
                    train_text=train, test_text=test, rev="local-" + hashlib.sha256((train + test).encode()).hexdigest()
                )
            code, log, blob = bake_to_volume.remote(spec)
            _save(code, log, blob, SETUP / "results" / f"bake-{a.name}-{stamp}")
    sys.exit(code)


if __name__ == "__main__":
    main()
