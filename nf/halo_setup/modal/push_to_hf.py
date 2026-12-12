"""Push the raw SFT rows (and, separately, the BF16 checkpoint) to the private HF org halo-nf-org, and print the
revision to pin. Dry run by default: nothing leaves the machine without --push, and --push needs the user's OK.

Dataset (local; the token comes from 1Password, never from a file or the command line):
    python3 nf/halo_setup/modal/push_to_hf.py dataset --name step1 --train rows_train.jsonl --test rows_test.jsonl            # dry run
    op run --env-file=~/.config/claude/secrets.env -- \
        uv run --project nf python nf/halo_setup/modal/push_to_hf.py dataset --name step1 \
        --train rows_train.jsonl --test rows_test.jsonl --push
  It validates every row (validate_rows.py), stages train.jsonl / test.jsonl byte for byte as given plus a
  manifest.json (ids per split, sha256, row counts) and a short dataset card, creates the private dataset repo
  if needed, uploads in one commit, and prints the commit sha. That sha is the pin: the bake reads the rows at it
  (modal_bake.py volume --hf-revision) and the training config's dataset path carries its first 12 characters.

BF16 checkpoint (from the Modal Volume, in a CPU container with the workspace secret `huggingface-secret`):
    uv run --project nf python nf/halo_setup/modal/push_to_hf.py \
        model [--push]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETUP = HERE.parent
sys.path.insert(0, str(SETUP / "scripts"))


def _pins() -> dict:
    return json.loads((SETUP / "pins.json").read_text())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_dataset(name: str, train: list[str], test: list[str], dest: Path) -> dict:
    from validate_rows import check_row

    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    manifest: dict = {
        "name": name,
        "staged_utc": datetime.now(UTC).isoformat(),
        "format": "final_SFT_plan.md section 9",
        "splits": {},
        "sources": {"train": train, "test": test},
    }
    seen: set[str] = set()
    for split, files in (("train", train), ("test", test)):
        ids, masked = [], 0
        with open(dest / f"{split}.jsonl", "w", encoding="utf-8") as out:
            for f in files:
                for line in open(f, encoding="utf-8"):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    check_row(row)
                    if row["id"] in seen:
                        raise SystemExit(f"duplicate id {row['id']}")
                    seen.add(row["id"])
                    ids.append(row["id"])
                    masked += bool(row["masked_assistant_turns"])
                    out.write(line.rstrip("\n") + "\n")
        manifest["splits"][split] = {
            "rows": len(ids),
            "rows_with_masked_turns": masked,
            "ids": ids,
            "sha256": _sha256(dest / f"{split}.jsonl"),
        }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (dest / "README.md").write_text(
        f"---\nlicense: mit\nprivate: true\n---\n# {name}\n\nMulti-turn Nextflow agent trajectories for SFT of "
        "Devstral Small 2 with Halo (one JSON row per trajectory: id, messages, tools, masked_assistant_turns, "
        "meta). `train.jsonl` and `test.jsonl` are the exact input of the bake; `manifest.json` lists the ids per "
        "split. Rows train on assistant turns except those in `masked_assistant_turns`.\n"
    )
    return manifest


def _upload_dataset_on_modal(repo: str, dest: Path, name: str, manifest: dict, pins: dict) -> str:
    """Upload the staged folder from a CPU Modal container that reads the workspace secret `huggingface-secret`."""
    import modal

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("huggingface_hub>=1.0")
        .add_local_dir(str(dest), "/staged")
    )
    app = modal.App(f"nf-push-{name}", tags={"who": "michele", "exp": "halo-setup-push"})
    message = f"{name}: {manifest['splits']['train']['rows']} train / {manifest['splits']['test']['rows']} test rows"

    @app.function(
        image=image,
        cpu=2,
        memory=4096,
        timeout=3600,
        secrets=[modal.Secret.from_name("huggingface-secret")],
        serialized=True,
    )
    def upload() -> str:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        return api.upload_folder(repo_id=repo, repo_type="dataset", folder_path="/staged", commit_message=message).oid

    with modal.enable_output(), app.run():
        return upload.remote()


def push_dataset(a: argparse.Namespace) -> None:
    pins = _pins()
    repo = pins["hf_dataset_repos"][a.name]
    dest = SETUP / "results" / f"push-staging-{a.name}"
    manifest = stage_dataset(repo.split("/")[1], a.train, a.test, dest)
    print(
        json.dumps(
            {"repo": repo, "staged": str(dest), "rows": {k: v["rows"] for k, v in manifest["splits"].items()}}, indent=2
        )
    )
    if not a.push:
        print("dry run: nothing pushed (pass --push once the user has approved)")
        return
    if a.modal:
        sha = _upload_dataset_on_modal(repo, dest, a.name, manifest, pins)
        pins["hf_revisions"][a.name] = sha
        (SETUP / "pins.json").write_text(json.dumps(pins, indent=2) + "\n")
        print(json.dumps({"repo": repo, "revision": sha, "volume_dir": f"rev-{sha[:12]}"}))
        return
    if not os.environ.get("HF_TOKEN"):
        sys.exit("HF_TOKEN is not set: run under `op run --env-file=~/.config/claude/secrets.env --`")
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    info = api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=str(dest),
        commit_message=f"{a.name}: {manifest['splits']['train']['rows']} train / "
        f"{manifest['splits']['test']['rows']} test rows",
    )
    sha = info.oid
    pins["hf_revisions"][a.name] = sha
    (SETUP / "pins.json").write_text(json.dumps(pins, indent=2) + "\n")
    print(json.dumps({"repo": repo, "revision": sha, "volume_dir": f"rev-{sha[:12]}"}))


def push_model(a: argparse.Namespace) -> None:
    import modal

    pins = _pins()
    repo, path = pins["hf_model_repo_bf16"], pins["bf16_checkpoint_volume_path"]
    if not a.push:
        print(json.dumps({"repo": repo, "from_volume": path, "dry_run": True}))
        print("dry run: nothing pushed (pass --push once the user has approved)")
        return
    image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.0")
    app = modal.App("nf-push-bf16", tags={"who": "michele", "exp": "halo-setup-push"})
    volume = modal.Volume.from_name(pins["volume"])

    @app.function(
        image=image,
        cpu=4,
        memory=8192,
        timeout=4 * 3600,
        volumes={pins["volume_mount"]: volume},
        secrets=[modal.Secret.from_name("huggingface-secret")],
        serialized=True,
    )
    def upload() -> str:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo, private=True, exist_ok=True)
        return api.upload_folder(
            repo_id=repo,
            folder_path=path,
            commit_message="BF16 conversion of "
            f"{pins['upstream_model']}@{pins['upstream_revision']} (convert_mistral4_bf16.py)",
        ).oid

    with modal.enable_output(), app.run():
        sha = upload.remote()
    pins["hf_revisions"]["bf16"] = sha
    (SETUP / "pins.json").write_text(json.dumps(pins, indent=2) + "\n")
    print(json.dumps({"repo": repo, "revision": sha}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    d = sub.add_parser("dataset")
    d.add_argument("--name", choices=["step1", "final", "full", "phase2b"], required=True)
    d.add_argument("--train", nargs="+", required=True)
    d.add_argument("--test", nargs="+", required=True)
    d.add_argument("--push", action="store_true")
    d.add_argument("--modal", action="store_true", help="upload from a CPU Modal container (huggingface-secret)")
    m = sub.add_parser("model")
    m.add_argument("--push", action="store_true")
    a = ap.parse_args()
    push_dataset(a) if a.what == "dataset" else push_model(a)


if __name__ == "__main__":
    main()
