"""Compare what reached the loss in sft.py with the edited dataset, and the prefix-split fallback with bake-and-mask.

python check_batches.py --dataset <masked bake dir> --batches <bake run jsonl> [--prefix-batches <prefix run jsonl>]
"""

import argparse
import json
from collections import Counter

from datasets import load_from_disk

IGNORE = -100


def strip(b):
    keep = [i for i, m in enumerate(b["attention_mask"] or [1] * len(b["input_ids"])) if m]
    return tuple(b["input_ids"][i] for i in keep), [b["labels"][i] for i in keep]


def trained_runs(ids, labels):
    """Contiguous runs of trained tokens: one per trained assistant turn."""
    runs, cur = [], []
    for t, lbl in zip(ids, labels, strict=True):
        if lbl != IGNORE:
            cur.append(t)
        elif cur:
            runs.append(tuple(cur))
            cur = []
    if cur:
        runs.append(tuple(cur))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--batches", required=True)
    ap.add_argument("--prefix-batches")
    a = ap.parse_args()
    ds = load_from_disk(a.dataset)
    stored = {split: {tuple(r["input_ids"]): r["labels"] for r in d} for split, d in ds.items()}

    rows = [json.loads(line) for line in open(a.batches)]
    result = {}
    for split, training in (("train", True), ("test", False)):
        seen = [strip(b) for b in rows if b["training"] == training]
        same = sum(stored[split].get(ids) == labels for ids, labels in seen)
        missing = set(stored[split]) - {ids for ids, _ in seen}
        result[split] = {
            "captured_rows": len(seen),
            "labels_identical_to_dataset": same,
            "dataset_rows_never_seen": len(missing),
        }
    print("bake-and-mask run vs edited dataset:", json.dumps(result))

    if a.prefix_batches:
        pre = [strip(b) for b in map(json.loads, open(a.prefix_batches)) if b["training"]]
        bake = [strip(b) for b in rows if b["training"]]
        bake_runs = Counter(r for ids, labels in bake for r in trained_runs(ids, labels))
        pre_runs = Counter(r for ids, labels in pre for r in trained_runs(ids, labels))
        print(
            "prefix-split vs bake-and-mask (train):",
            json.dumps(
                {
                    "rows": [len(bake), len(pre)],
                    "tokens_forwarded": [sum(len(i) for i, _ in bake), sum(len(i) for i, _ in pre)],
                    "tokens_trained": [
                        sum(sum(lbl != IGNORE for lbl in lab) for _, lab in bake),
                        sum(sum(lbl != IGNORE for lbl in lab) for _, lab in pre),
                    ],
                    "trained_turns": [sum(bake_runs.values()), sum(pre_runs.values())],
                    "identical_trained_turn_token_ids": bake_runs == pre_runs,
                }
            ),
        )


if __name__ == "__main__":
    main()
