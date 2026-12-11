"""Tokenizer guard (final_SFT_plan.md section 10): run before every bake and before every training launch.

    python3 -I tokenizer_guard.py --model DIR [--pins ../pins.json] [--same-as OTHER_DIR]

Checks, each one fails loudly:
1. DIR/tokenizer.json's pre-tokenizer Split regex equals the corrected pattern (the one transformers installs with
   fix_mistral_regex=True), behaviour Isolated, not inverted. The "incorrect regex pattern" warning transformers
   prints for Devstral is then a known false positive (config.json says transformers_version 5.0.0.dev0).
2. With --pins: the tokenizer and template files are byte-identical to the upstream release at the pinned revision
   (git blob ids from the Hub), i.e. the BF16 conversion copied them unchanged.
3. With --same-as: those files are byte-identical between DIR and OTHER_DIR (the bake's model files and the
   checkpoint training loads).
Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PINS = os.path.join(HERE, "..", "pins.json")
# Files that decide token ids, the template or the eos ids: they must match upstream exactly.
CRITICAL = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")


def git_blob_sha1(path: str) -> str:
    with open(path, "rb") as fh:
        data = fh.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def split_regex(tokenizer_json: str) -> dict:
    with open(tokenizer_json, encoding="utf-8") as fh:
        pre = json.load(fh).get("pre_tokenizer") or {}
    split = pre["pretokenizers"][0] if pre.get("type") == "Sequence" else pre
    if split.get("type") != "Split":
        raise SystemExit(f"FAIL {tokenizer_json}: the first pre-tokenizer is {split.get('type')!r}, not Split")
    return split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Folder holding tokenizer.json (checkpoint or bake model files)")
    ap.add_argument("--pins", default=DEFAULT_PINS)
    ap.add_argument("--check-upstream", action="store_true", help="Compare files with the pinned upstream blobs")
    ap.add_argument("--same-as", help="Another folder whose tokenizer/template files must be identical")
    a = ap.parse_args()
    with open(a.pins, encoding="utf-8") as fh:
        pins = json.load(fh)

    result = {"model": a.model}
    split = split_regex(os.path.join(a.model, "tokenizer.json"))
    pattern = (split.get("pattern") or {}).get("Regex")
    if pattern != pins["corrected_split_regex"]:
        raise SystemExit(f"FAIL {a.model}: Split regex differs from the corrected pattern:\n  got  {pattern!r}\n"
                         f"  want {pins['corrected_split_regex']!r}")
    if split.get("behavior") != "Isolated" or split.get("invert"):
        raise SystemExit(f"FAIL {a.model}: Split behaviour {split.get('behavior')!r}, invert {split.get('invert')}")
    result["split_regex"] = "equals the corrected pattern (Isolated, not inverted)"

    if a.check_upstream:
        checked = {}
        for name in pins["tokenizer_files_copied_unchanged"]:
            path = os.path.join(a.model, name)
            if not os.path.isfile(path):
                if name in CRITICAL:
                    raise SystemExit(f"FAIL {a.model}: {name} is missing")
                checked[name] = "absent (not critical)"
                continue
            pin = pins["upstream_files"][name]
            # LFS files (tokenizer.json, tekken.json): the Hub's blob id is the pointer's, so compare the LFS sha256.
            want, got = (pin["lfs_sha256"], sha256(path)) if pin.get("lfs_sha256") else (pin["git_blob"],
                                                                                       git_blob_sha1(path))
            if got != want:
                raise SystemExit(f"FAIL {a.model}/{name}: {got} != upstream {want} at "
                                 f"{pins['upstream_model']}@{pins['upstream_revision'][:12]}")
            checked[name] = "identical to upstream"
        result["upstream_files"] = checked

    if a.same_as:
        for name in CRITICAL:
            x, y = os.path.join(a.model, name), os.path.join(a.same_as, name)
            if sha256(x) != sha256(y):
                raise SystemExit(f"FAIL {name} differs between {a.model} and {a.same_as}")
        result["same_as"] = f"{', '.join(CRITICAL)} identical in {a.same_as}"

    print("TOKENIZER_GUARD_OK " + json.dumps(result))


if __name__ == "__main__":
    sys.exit(main())
