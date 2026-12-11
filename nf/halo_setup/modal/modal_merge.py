"""Merge a LoRA adapter into the BF16 conversion (final_SFT_plan.md Appendix C: the tuned model is served as BF16
through the Mistral-format route with eval/serve_modal.py's NF_EVAL_PARAMS_FROM). CPU-only Modal container, Halo image.

    uv run --project nf modal run nf/halo_setup/modal/modal_merge.py \
        --adapter /mnt/halo/checkpoints/<EXP>/<run>/checkpoint-N [--out <dir>]

1. runs Halo's scripts/after_training/merge_peft_adapters.py unchanged, with --streaming (shard by shard, no model
   loaded; tensors keep the base's stored dtype and key spelling);
2. checks the result against the BF16 base: same tensor names, same shapes, all BF16;
3. commits the Volume. Writes only the new output folder (default: <adapter>/../merged-<checkpoint>-bf16), and refuses
   an existing one. No HF push.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SETUP = HERE.parent
HALO = SETUP.parent.parent  # the repo root: its halo/ and scripts/ go over the image's /workspace
PINS = json.loads((SETUP / "pins.json" if modal.is_local() else Path("/setup/pins.json")).read_text())
IGNORE = ["**/__pycache__", "**/*.pyc", "**/.venv", "**/*.safetensors"]
MNT = PINS["volume_mount"]
BASE = PINS["bf16_checkpoint_volume_path"]

image = (
    modal.Image.from_registry(PINS["halo_image"])
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1", "HF_HOME": "/tmp/hf", "TMPDIR": "/tmp"})
    .add_local_dir(HALO / "halo", "/mnt/repo/halo", ignore=IGNORE)
    .add_local_dir(HALO / "scripts", "/mnt/repo/scripts", ignore=IGNORE)
    .add_local_file(SETUP / "pins.json", "/setup/pins.json")
)
app = modal.App("nf-halo-merge-cpu", tags={"who": "michele", "exp": "halo-setup-merge"})
volume = modal.Volume.from_name(PINS["volume"])


def _headers(folder: str) -> dict[str, tuple[str, tuple[int, ...]]]:
    """name -> (dtype, shape) over every model*.safetensors of a folder, from the headers only."""
    import struct

    out = {}
    for f in sorted(os.listdir(folder)):
        if f.startswith("model") and f.endswith(".safetensors"):
            with open(os.path.join(folder, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            out.update({k: (v["dtype"], tuple(v["shape"])) for k, v in h.items() if k != "__metadata__"})
    return out


@app.function(image=image, volumes={MNT: volume}, cpu=8, memory=65536, timeout=3 * 3600)
def merge(adapter: str, out: str) -> dict:
    import shutil
    import subprocess

    for folder in ("halo", "scripts"):
        shutil.copytree(f"/mnt/repo/{folder}", f"/workspace/{folder}", dirs_exist_ok=True)
    res: dict = {"adapter": adapter, "out": out, "adapter_files": sorted(os.listdir(adapter))}
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
    res["adapter_config"] = {k: cfg.get(k) for k in ("base_model_name_or_path", "r", "lora_alpha", "target_modules")}
    if os.path.normpath(str(cfg.get("base_model_name_or_path"))) != os.path.normpath(BASE):
        res["error"] = "adapter base is not the BF16 conversion %s" % BASE
        return res
    if os.path.exists(out):
        res["error"] = "output folder exists: %s" % out
        return res
    p = subprocess.run(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter,
            "--output_dir",
            out,
            "--streaming",
        ],
        cwd="/workspace",
        capture_output=True,
        text=True,
    )
    res["merge_rc"] = p.returncode
    res["merge_log"] = (p.stdout + "\n--- STDERR ---\n" + p.stderr)[-4000:]
    if p.returncode != 0:
        return res
    base_h, out_h = _headers(BASE), _headers(out)
    res["check"] = {
        "n_tensors": [len(base_h), len(out_h)],
        "same_names": set(base_h) == set(out_h),
        "same_shapes": all(base_h[k][1] == out_h[k][1] for k in base_h if k in out_h),
        "dtypes": sorted({v[0] for v in out_h.values()}),
        "out_files": sorted(f for f in os.listdir(out) if not f.startswith("model-")),
    }
    volume.commit()
    return res


@app.local_entrypoint()
def main(adapter: str, out: str = ""):
    out = out or os.path.join(
        os.path.dirname(adapter.rstrip("/")), "merged-%s-bf16" % os.path.basename(adapter.rstrip("/"))
    )
    res = merge.remote(adapter, out)
    log = res.pop("merge_log", "")
    print(json.dumps(res, indent=1))
    print(log[-1500:])
