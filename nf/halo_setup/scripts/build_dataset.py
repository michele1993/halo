"""Rows JSONL (plan section 9 format) -> the raw train/test DatasetDict the Halo bake reads.

    python -I build_dataset.py --train a.jsonl [b.jsonl ...] --test t.jsonl [...] --out DIR [--report FILE]
    python -I build_dataset.py --train all.jsonl --test-fraction 0.1 --seed 42 --out DIR

Run it in the Halo image (datasets 5.0.1, as the bake), or anywhere with the same datasets version.

What it does, each step a plan rule (section 9, Appendix B.4):
1. Validates every row (validate_rows.py) and refuses a duplicate id.
2. Drops rows whose every assistant turn is masked (they train nothing) and lists them in the report.
3. Writes the kept rows, byte for byte as given, to <out>.jsonl/{train,test}.jsonl.
4. Loads them with the `json` builder (never Dataset.from_list / pandas, which merge the tool-schema keys and
   render `"content": null`-style fields into other tools' schemas) and saves a train/test DatasetDict with
   save_to_disk.
5. Checks every loaded row against its source: messages and tools must serialise to the same JSON, key order
   included, so no null was injected and no key moved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_rows import RowError, check_row  # noqa: E402


def _resolve(value):
    """As Halo reads a column (halo.data.conversation.resolve_json_value): a JSON string is parsed."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _read(paths: list[str]) -> list[tuple[str, dict]]:
    out = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                try:
                    row["_n_asst"] = check_row(row)
                except RowError as e:
                    raise SystemExit(f"{path}:{n}: {e}") from None
                out.append((line.rstrip("\n"), row))
    return out


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+")
    ap.add_argument("--test-fraction", type=float)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    a = ap.parse_args()
    if bool(a.test) == (a.test_fraction is not None):
        ap.error("give exactly one of --test or --test-fraction")

    splits = {"train": _read(a.train)}
    if a.test:
        splits["test"] = _read(a.test)
    else:
        rows = splits["train"]
        order = list(range(len(rows)))
        random.Random(a.seed).shuffle(order)
        n_test = max(1, round(len(rows) * a.test_fraction))
        test_idx = set(order[:n_test])
        splits = {
            "train": [r for i, r in enumerate(rows) if i not in test_idx],
            "test": [r for i, r in enumerate(rows) if i in test_idx],
        }

    ids = [row["id"] for rows in splits.values() for _, row in rows]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise SystemExit(f"duplicate ids across the inputs: {dupes[:10]}")

    report: dict = {
        "inputs": {"train": a.train, "test": a.test, "test_fraction": a.test_fraction, "seed": a.seed},
        "dropped_all_masked": {},
        "rows": {},
        "rows_with_masked_turns": {},
        "staged_sha256": {},
    }
    stage = a.out.rstrip("/") + ".jsonl"
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    kept: dict[str, list[tuple[str, dict]]] = {}
    for split, rows in splits.items():
        keep, drop = [], []
        for line, row in rows:
            (drop if len(row["masked_assistant_turns"]) == row["_n_asst"] else keep).append((line, row))
        if not keep:
            raise SystemExit(f"split {split} is empty after dropping all-masked rows")
        kept[split] = keep
        report["dropped_all_masked"][split] = [row["id"] for _, row in drop]
        report["rows"][split] = len(keep)
        report["rows_with_masked_turns"][split] = sum(bool(row["masked_assistant_turns"]) for _, row in keep)
        path = os.path.join(stage, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for line, _ in keep:
                fh.write(line + "\n")
        report["staged_sha256"][split] = _sha256(path)

    import datasets
    from datasets import load_dataset

    files = {s: os.path.join(stage, f"{s}.jsonl") for s in kept}
    # One chunk per file: the builder takes column types and mixed-struct paths from its first chunk, so a column
    # that is only empty lists there (masked_assistant_turns before the first masked row) is typed null and fails.
    chunk = max(os.path.getsize(p) for p in files.values()) + 1
    dd = load_dataset("json", data_files=files, chunksize=chunk)
    for split, rows in kept.items():
        if len(dd[split]) != len(rows):
            raise SystemExit(f"{split}: loaded {len(dd[split])} rows, wrote {len(rows)}")
        for loaded, (_, src) in zip(dd[split], rows, strict=True):
            for col in ("id", "messages", "tools", "masked_assistant_turns"):
                got, want = _resolve(loaded[col]), src[col]
                if json.dumps(got, ensure_ascii=False) != json.dumps(want, ensure_ascii=False):
                    raise SystemExit(f"{split}/{src['id']}: column {col} changed on load (json builder typing)")
    shutil.rmtree(a.out, ignore_errors=True)
    dd.save_to_disk(a.out)
    report["datasets_version"] = datasets.__version__
    report["features"] = {s: str(d.features) for s, d in dd.items()}
    report["round_trip"] = "messages, tools, id, masked_assistant_turns identical to the source rows"
    text = json.dumps(report, indent=2)
    print(text)
    if a.report:
        with open(a.report, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
