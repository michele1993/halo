"""A row subset of a masked bake, metadata.json kept, for the CPU loss check and the 1xH100 smoke run.

    python -I subset_bake.py --masked <masked bake> --mask-report <mask_report.json> --out <dir>
        --train-rows N --test-rows M [--seed 42] [--max-tokens T] [--steps S --effective-batch B]

Rows with a masked turn come first (so the masking path is exercised), then rows drawn at random with --seed. With
--max-tokens only rows up to T tokens are eligible (off by default; the bake's max_length is unchanged, so the
subset still passes Halo's metadata check). With --steps and --effective-batch it prints the
num_unmasked_output_tokens_seen the run must log at its last step: S*B rows are consumed, so when N divides S*B the
value is (S*B/N) times the subset's trained train tokens.
"""

import argparse
import json
import os
import random
import shutil

from datasets import DatasetDict, load_from_disk

IGNORE = -100


def pick(split, ids, masked_ids, n, rng, max_tokens):
    order = list(range(len(split)))
    lengths = [len(x) for x in split["input_ids"]]
    ok = [i for i in order if max_tokens is None or lengths[i] <= max_tokens]
    first = [i for i in ok if ids[i] in masked_ids]
    rest = [i for i in ok if ids[i] not in masked_ids]
    rng.shuffle(rest)
    chosen = sorted((first + rest)[:n])
    if len(chosen) < n:
        raise SystemExit(f"only {len(chosen)} eligible rows for {n}")
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masked", required=True)
    ap.add_argument("--mask-report", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-rows", type=int, required=True)
    ap.add_argument("--test-rows", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--effective-batch", type=int)
    ap.add_argument("--report")
    a = ap.parse_args()
    with open(a.mask_report) as fh:
        rep = json.load(fh)
    ds = load_from_disk(a.masked)
    rng = random.Random(a.seed)
    out, info = {}, {"source": a.masked, "seed": a.seed, "max_tokens": a.max_tokens}
    for split, n in (("train", a.train_rows), ("test", a.test_rows)):
        ids = rep["row_ids"][split]
        chosen = pick(ds[split], ids, set(rep["masked_row_ids"][split]), n, rng, a.max_tokens)
        out[split] = ds[split].select(chosen)
        info[split] = {
            "ids": [ids[i] for i in chosen],
            "masked_ids": [ids[i] for i in chosen if ids[i] in rep["masked_row_ids"][split]],
            "tokens": [len(ds[split][i]["input_ids"]) for i in chosen],
            "trained_tokens": sum(sum(x != IGNORE for x in r["labels"]) for r in out[split]),
        }
    shutil.rmtree(a.out, ignore_errors=True)
    DatasetDict(out).save_to_disk(a.out)
    shutil.copy(os.path.join(a.masked, "metadata.json"), os.path.join(a.out, "metadata.json"))
    if a.steps and a.effective_batch:
        consumed = a.steps * a.effective_batch
        if consumed % a.train_rows:
            info["expected_num_unmasked_output_tokens_seen"] = None
            info["note"] = f"{consumed} rows consumed is not a multiple of {a.train_rows}: no exact expectation"
        else:
            passes = consumed // a.train_rows
            info["expected_num_unmasked_output_tokens_seen"] = passes * info["train"]["trained_tokens"]
            info["passes"] = passes
    text = json.dumps(info, indent=2)
    print(text)
    if a.report:
        with open(a.report, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
