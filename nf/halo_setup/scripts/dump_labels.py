"""Token-level dump of a baked dataset (or of captured training batches): runs of trained vs masked tokens.

python dump_labels.py --tokenizer <dir> --dataset <save_to_disk dir>      # every split, every row
python dump_labels.py --tokenizer <dir> --batches <jsonl from run_sft_dump.py>
"""

import argparse
import json

from datasets import load_from_disk
from transformers import AutoTokenizer

IGNORE = -100


def runs(ids, labels, tok, clip):
    out, start = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or (labels[i] != IGNORE) != (labels[start] != IGNORE):
            text = tok.decode(ids[start:i])
            if clip and len(text) > clip:
                text = text[: clip // 2] + " ... " + text[-clip // 2 :]
            out.append(f"  [{'TRAIN' if labels[start] != IGNORE else 'mask '} {i - start:4d}] {text!r}")
            start = i
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--dataset")
    ap.add_argument("--batches")
    ap.add_argument("--clip", type=int, default=160)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    if a.dataset:
        for split, ds in load_from_disk(a.dataset).items():
            for n, row in enumerate(ds):
                assert all(lbl == IGNORE or lbl == t for t, lbl in zip(row["input_ids"], row["labels"], strict=True))
                trained = sum(lbl != IGNORE for lbl in row["labels"])
                print(f"{split}[{n}] tokens={len(row['input_ids'])} trained={trained}")
                print("\n".join(runs(row["input_ids"], row["labels"], tok, a.clip)))
    else:
        for n, line in enumerate(open(a.batches)):
            b = json.loads(line)
            keep = [i for i, m in enumerate(b["attention_mask"] or [1] * len(b["input_ids"])) if m]
            ids, labels = [b["input_ids"][i] for i in keep], [b["labels"][i] for i in keep]
            print(
                f"batch-row {n} ({'train' if b['training'] else 'eval'}) tokens={len(ids)} "
                f"trained={sum(lbl != IGNORE for lbl in labels)}"
            )
            print("\n".join(runs(ids, labels, tok, a.clip)))


if __name__ == "__main__":
    main()
