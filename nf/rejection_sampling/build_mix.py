"""The phase-2.B training mix (EXP-010): phase 1's rows + pool gold + rejection-sampling rows + stuck-point rows.

    python3 -I nf/rejection_sampling/build_mix.py --part phase1=<jsonl> --part pool_gold=<jsonl> \
        --part rs=<jsonl> --part stuck=<jsonl> --test <jsonl> [--mask <review.jsonl> ...] --out <dir>

--mask takes a command review's verdicts (JSONL of {row_id, turn, verdict, reason}); a turn judged "broken" is
masked (it writes a module whose real command would fail; stub runs never execute it), and a row is dropped if
that leaves its final turn or every turn masked. Every row passes the row checker; ids are unique; no train row's
item is a test item. Home-directory paths in `meta` become "~". Writes train.jsonl, test.jsonl and mix.json.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "halo_setup" / "scripts"))
from validate_rows import check_row  # noqa: E402

HOME = os.path.expanduser("~")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def scrub(value):
    if isinstance(value, str):
        return value.replace(HOME, "~")
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    return value


def n_assistant(row: dict) -> int:
    return sum(m["role"] == "assistant" for m in row["messages"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", action="append", required=True, help="name=path, in mix order")
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--mask", type=Path, action="append", default=[], help="command-review verdicts JSONL")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    broken: dict[str, dict[int, str]] = collections.defaultdict(dict)
    for path in a.mask:
        for v in read_jsonl(path):
            if v["verdict"] == "broken":
                broken[v["row_id"]][int(v["turn"])] = v["reason"]
    test = read_jsonl(a.test)
    test_items = {r["meta"]["item"] for r in test}
    train, report, seen = [], {}, set()
    applied = 0
    for spec in a.part:
        name, path = spec.split("=", 1)
        rows = read_jsonl(Path(path))
        kept, dropped = 0, []
        for r in rows:
            if r["id"] in seen:
                sys.exit("duplicate row id %s" % r["id"])
            seen.add(r["id"])
            if r["meta"]["item"] in test_items:
                sys.exit("train row %s has a test item %s" % (r["id"], r["meta"]["item"]))
            if r["id"] in broken:
                turns = broken[r["id"]]
                masked = sorted(set(r["masked_assistant_turns"]) | set(turns))
                if masked[-1] == n_assistant(r) - 1 or len(masked) == n_assistant(r):
                    dropped.append(r["id"])
                    continue
                r = {
                    **r,
                    "masked_assistant_turns": masked,
                    "meta": {**r["meta"], "masked_broken_command": sorted(turns)},
                }
                applied += len(turns)
            r = {**r, "meta": scrub(r["meta"])}
            check_row(r)
            train.append(r)
            kept += 1
        report[name] = {"path": path, "rows_in": len(rows), "rows": kept, "dropped_broken_command": dropped}
    unknown = sorted(set(broken) - seen)
    if unknown:
        sys.exit("review verdicts name rows that are not in the mix: %s" % unknown[:5])
    for r in test:
        check_row(r)
    a.out.mkdir(parents=True, exist_ok=True)
    out = {}
    for split, rows in (("train", train), ("test", test)):
        p = a.out / ("%s.jsonl" % split)
        with open(p, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        out[split] = {"rows": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    mix = {
        "parts": report,
        "masked_broken_command_turns": applied,
        "files": out,
        "train_rows_with_masked_turns": sum(bool(r["masked_assistant_turns"]) for r in train),
    }
    (a.out / "mix.json").write_text(json.dumps(mix, indent=1) + "\n")
    print(json.dumps(mix, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
