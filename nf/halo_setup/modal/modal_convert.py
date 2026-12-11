"""BF16 conversion of Devstral Small 2 (final_SFT_plan.md section 14) on a CPU-only Modal container, in the Halo image.

    # Dry run on a tiny FP8 checkpoint in the release layout (ephemeral; writes only nf/halo_setup/results/):
    uv run --project nf python nf/halo_setup/modal/modal_convert.py dryrun
    # The real conversion into the Volume halo-runs. Needs the user's OK (about 25 GB download, 48 GB written):
    uv run --project nf python nf/halo_setup/modal/modal_convert.py real --approved

The real mode:
1. downloads mistralai/Devstral-Small-2-24B-Instruct-2512 at the pinned revision into the Volume, without the
   consolidated-*.safetensors dump (Mistral-native format, 25.8 GB, not read by the converter: it reads the shards
   model.safetensors.index.json names);
2. runs the tokenizer guard on the download (regex + every tokenizer/template file equal to the Hub's blobs);
3. runs scripts/before_training/convert_mistral4_bf16.py unchanged (it copies the non-weight files with shutil.copy2,
   drops quantization_config and sets dtype bfloat16);
4. checks the result (headers: all BF16, no sidecars, same tensors and shapes, config, files byte-identical) and
   runs the guard on it with --same-as the download;
5. commits the Volume. CPU only; no HF push (push_to_hf.py does that, separately and with approval).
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
    .env({"PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1", "HF_HOME": "/tmp/hf", "TMPDIR": "/tmp"})
    .add_local_dir(HALO / "halo", "/mnt/repo/halo", ignore=IGNORE)
    .add_local_dir(HALO / "scripts", "/mnt/repo/scripts", ignore=IGNORE)
    .add_local_file(HALO / "tests" / "__init__.py", "/opt/halo_tests/tests/__init__.py")
    .add_local_dir(HALO / "tests" / "common", "/opt/halo_tests/tests/common", ignore=IGNORE)
    .add_local_dir(SETUP / "scripts", "/setup/scripts", ignore=IGNORE)
    .add_local_dir(SETUP.parent / "configs", "/setup/configs")
    .add_local_file(SETUP / "pins.json", "/setup/pins.json")
    .add_local_dir(SETUP / "fixtures", "/setup/fixtures", ignore=["*.py", ".workspaces"])
)
app = modal.App("nf-halo-convert-cpu", tags={"who": "michele", "exp": "halo-setup-convert"})
volume = modal.Volume.from_name(PINS["volume"])


def _overlay() -> None:
    import shutil

    for folder in ("halo", "scripts"):
        shutil.copytree(f"/mnt/repo/{folder}", f"/workspace/{folder}", dirs_exist_ok=True)


def _sh(cmd: list[str], env: dict | None = None) -> tuple[int, str]:
    import subprocess

    p = subprocess.run(
        cmd, env={**os.environ, **(env or {})}, capture_output=True, text=True, check=False, cwd="/workspace"
    )
    return p.returncode, p.stdout + "\n--- STDERR ---\n" + p.stderr


def _tar(path: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(
            path,
            arcname="out",
            filter=lambda t: None
            if t.name.endswith((".arrow", ".safetensors")) or (t.name.endswith(".jsonl") and "reports" not in t.name)
            else t,
        )
    return buf.getvalue()


@app.function(image=image, cpu=8, memory=32768, timeout=3600)
def dryrun() -> tuple[int, str, bytes]:
    from huggingface_hub import snapshot_download

    _overlay()
    up = snapshot_download(
        PINS["upstream_model"],
        revision=PINS["upstream_revision"],
        local_dir="/tmp/upstream",
        allow_patterns=UPSTREAM_FILES,
    )
    code, log = _sh(
        ["bash", "/setup/scripts/convert_dryrun.sh"],
        {
            "UPSTREAM": up,
            "S": "/setup/scripts",
            "HALO_TESTS": "/opt/halo_tests",
            "OUT": "/tmp/out",
            "HF_HUB_OFFLINE": "1",
        },
    )
    return code, log, _tar("/tmp/out")


@app.function(image=image, cpu=8, memory=65536, timeout=4 * 3600, volumes={MNT: volume})
def real() -> tuple[int, str, bytes]:
    from huggingface_hub import snapshot_download

    _overlay()
    src, dst = PINS["upstream_download_volume_path"], PINS["bf16_checkpoint_volume_path"]
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists; remove it by hand if a new conversion is really wanted")
    os.environ["HF_HOME"] = f"{MNT}/hf"
    snapshot_download(
        PINS["upstream_model"],
        revision=PINS["upstream_revision"],
        local_dir=src,
        ignore_patterns=["consolidated*", "*.pth"],
    )
    volume.commit()
    out = "/tmp/out/reports"
    os.makedirs(out, exist_ok=True)
    log = ""
    steps = [
        ["python", "-I", "/setup/scripts/tokenizer_guard.py", "--model", src, "--check-upstream"],
        ["python", "scripts/before_training/convert_mistral4_bf16.py", "--model_id", src, "--output_dir", dst],
        [
            "python",
            "/setup/scripts/check_bf16_checkpoint.py",
            "--source",
            src,
            "--output",
            dst,
            "--report",
            f"{out}/check_bf16.json",
        ],
        ["python", "-I", "/setup/scripts/tokenizer_guard.py", "--model", dst, "--check-upstream", "--same-as", src],
    ]
    code = 0
    for cmd in steps:
        code, text = _sh(cmd, {"HF_HUB_OFFLINE": "1"})
        log += f"\n$ {' '.join(cmd)}\n{text}"
        if code:
            break
    Path(f"{out}/convert_real.log").write_text(log)
    volume.commit()
    return code, log, _tar("/tmp/out")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dryrun", "real"])
    ap.add_argument("--approved", action="store_true", help="the user approved the real conversion")
    a = ap.parse_args()
    if a.mode == "real" and not a.approved:
        sys.exit("the real conversion needs the user's OK: rerun with --approved once given")
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    with modal.enable_output(), app.run():
        code, log, blob = (dryrun if a.mode == "dryrun" else real).remote()
    dest = SETUP / "results" / f"convert-{a.mode}-{stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "run.log").write_text(log)
    tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz").extractall(dest, filter="data")
    print("returncode", code, "->", dest)
    sys.exit(code)


if __name__ == "__main__":
    main()
