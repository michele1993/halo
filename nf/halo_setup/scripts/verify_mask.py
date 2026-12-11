"""Dataset-level check of a masked bake against the bake it came from, independent of mask_turns.py's span code.

    python -I verify_mask.py --baked <bake> --masked <masked> --source <raw DatasetDict> --mask-report <json>
                             --tokenizer <model files dir> [--report F]

In a Halo bake with train_on_completions_only, each assistant turn is one contiguous run of trained labels (tool
results, system, tools and user are masked between them), ending at the turn's </s>. For every row this checks:
- input_ids (and attention_mask) are unchanged by the masking;
- the bake has exactly one trained run per assistant message of the source row;
- in the masked bake, the runs listed in masked_assistant_turns are -100 everywhere, their </s> included, and every
  other label equals the bake's;
- every row still trains at least one token.
It prints the trained-token totals per split: one epoch's num_unmasked_output_tokens_seen should equal them.
"""

import argparse
import json

from datasets import load_from_disk
from transformers import AutoTokenizer

IGNORE = -100


def runs(labels):
    out, start = [], None
    for i, lab in enumerate(labels):
        if lab != IGNORE and start is None:
            start = i
        elif lab == IGNORE and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(labels)))
    return out


def resolve(value):
    return json.loads(value) if isinstance(value, str) else value


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("--baked", "--masked", "--source", "--mask-report", "--tokenizer"):
        ap.add_argument(k, required=True)
    ap.add_argument("--report")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    eos = tok.eos_token_id
    baked, masked, source = load_from_disk(a.baked), load_from_disk(a.masked), load_from_disk(a.source)
    with open(a.mask_report) as fh:
        row_ids = json.load(fh)["row_ids"]
    info = {}
    for split in source:
        for r in source[split]:
            n_asst = sum(m["role"] == "assistant" for m in resolve(r["messages"]))
            info[r["id"]] = (sorted(r["masked_assistant_turns"] or []), n_asst)

    report = {"splits": {}, "examples": []}
    for split in baked:
        b, m, ids = baked[split], masked[split], row_ids[split]
        assert len(b) == len(m) == len(ids), f"{split}: row counts differ"
        totals = {
            "rows": len(b),
            "rows_with_masked_turns": 0,
            "masked_turns": 0,
            "trained_tokens_bake": 0,
            "trained_tokens_masked": 0,
        }
        for rb, rm, rid in zip(b, m, ids, strict=True):
            assert rb["input_ids"] == rm["input_ids"], f"{rid}: input_ids changed"
            if "attention_mask" in rb:
                assert rb["attention_mask"] == rm["attention_mask"], f"{rid}: attention_mask changed"
            mask_k, n_asst = info[rid]
            spans = runs(rb["labels"])
            assert len(spans) == n_asst, f"{rid}: {len(spans)} trained runs in the bake for {n_asst} assistant turns"
            for k, (s, e) in enumerate(spans):
                assert rb["input_ids"][e - 1] == eos, f"{rid}: turn {k} does not end at </s>"
                want = [IGNORE] * (e - s) if k in mask_k else rb["labels"][s:e]
                assert rm["labels"][s:e] == want, f"{rid}: turn {k} labels wrong after masking"
            outside = [i for i in range(len(rb["labels"])) if not any(s <= i < e for s, e in spans)]
            assert all(rm["labels"][i] == IGNORE for i in outside), f"{rid}: label outside assistant turns"
            trained = sum(x != IGNORE for x in rm["labels"])
            assert trained > 0, f"{rid}: every token masked"
            totals["rows_with_masked_turns"] += bool(mask_k)
            totals["masked_turns"] += len(mask_k)
            totals["trained_tokens_bake"] += sum(x != IGNORE for x in rb["labels"])
            totals["trained_tokens_masked"] += trained
            if mask_k and len(report["examples"]) < 4:
                s, e = spans[mask_k[0]]
                text = tok.decode(rb["input_ids"][s:e])
                report["examples"].append(
                    {
                        "id": rid,
                        "split": split,
                        "masked_turn": mask_k[0],
                        "tokens": e - s,
                        "text": text[:120] + (" ... " + text[-60:] if len(text) > 180 else ""),
                    }
                )
        report["splits"][split] = totals
    report["verdict"] = "OK: only the listed assistant turns lost their labels, </s> included"
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if a.report:
        with open(a.report, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
