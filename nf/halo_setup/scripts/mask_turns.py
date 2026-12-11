"""Per-turn loss masking on a Halo offline bake: labels = -100 over every assistant turn a source row lists in
`masked_assistant_turns`. Runs in the Halo image after `halo run prepare-dataset`.

    python -I mask_turns.py --baked <bake dir> --source <the --input given to the bake> --out <new dir> [--report F]

From nf-sft-mock/masking_trial/scripts/mask_turns.py (verified 12-09), unchanged in what it computes, plus a report.
Rows are matched to their source by token ids, never by position: the bake drops every source column and filters
over-length rows, so the i-th baked row is not the i-th source row once any row is dropped. It raises if a baked row
matches no source row, if two source rows render alike but mask different turns, or if a row's completion-span count
differs from its number of assistant messages. metadata.json is copied unchanged.
"""

import argparse
import json
import os
import shutil
from types import SimpleNamespace

from datasets import DatasetDict, load_from_disk
from transformers import AutoTokenizer

from halo.data.completion_spans import (
    LABEL_IGNORE_INDEX,
    PADDED_SPAN_POLICY,
    resolve_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import resolve_json_value
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
from halo.data.preprocessed.metadata import load_preprocessed_metadata
from halo.data.sources.loading import load_dataset_from_source
from halo.data.turn_markers import tokenize_response_template


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baked", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    a = ap.parse_args()

    md = load_preprocessed_metadata(a.baked)
    cfg = SimpleNamespace(**md.config)
    assert md.train_on_completions_only and not md.packed and md.num_shards == 1, "needs an unpacked, unsharded bake"
    tok = AutoTokenizer.from_pretrained(cfg.model_name_or_path)
    eos = frozenset(md.eos_token_ids)
    marker = cfg.assistant_message_template
    render = build_chat_row_processor(tok, cfg.max_length, eos_token_ids=eos, **text_render_kwargs(cfg))
    resp, bounds = tokenize_response_template(marker, tok), resolve_span_bounds(tok, marker, eos)

    # Source rows, loaded and rendered exactly as the bake did, keyed by their token ids.
    src = load_dataset_from_source(a.source)
    src = src if isinstance(src, DatasetDict) else DatasetDict({"train": src})
    want: dict[tuple[int, ...], tuple[str, list[int], int]] = {}
    source_ids: dict[str, list[str]] = {}
    for name, split in src.items():
        source_ids[name] = []
        for row in split:
            ids = tuple(render(row)["input_ids"])
            n_asst = sum(m["role"] == "assistant" for m in resolve_json_value(row[cfg.conversation_field]))
            entry = (row["id"], sorted(row["masked_assistant_turns"] or []), n_asst)
            if ids in want and want[ids][1] != entry[1]:
                raise ValueError(f"rows {want[ids][0]} and {entry[0]} render alike but mask different turns")
            want[ids] = entry
            source_ids[name].append(row["id"])

    want_by_id = {rid: masked for rid, masked, _ in want.values()}
    matched: dict[str, list[str]] = {}
    stats = {"masked_turns": 0, "masked_tokens": 0}

    def edit(row):
        key = tuple(row["input_ids"])
        if key not in want:
            raise KeyError("a baked row matches no source row: the bake and --source differ")
        rid, masked, n_asst = want[key]
        starts, ends = resolve_completion_spans(row["input_ids"], resp, eos, span_bounds=bounds, **PADDED_SPAN_POLICY)
        if len(starts) != n_asst or any(e == -1 for e in ends) or any(k >= n_asst for k in masked):
            raise ValueError(f"{rid}: {len(starts)} spans for {n_asst} assistant turns, masked {masked}")
        labels = list(row["labels"])
        for k in masked:
            labels[starts[k] : ends[k] + 1] = [LABEL_IGNORE_INDEX] * (ends[k] - starts[k] + 1)
        return {"labels": labels}

    baked = load_from_disk(a.baked)
    out = {}
    for name, split in baked.items():
        out[name] = split.map(edit, load_from_cache_file=False)
        matched[name] = [want[tuple(r)][0] for r in split["input_ids"]]
        for r in split:
            _, masked, _ = want[tuple(r["input_ids"])]
            stats["masked_turns"] += len(masked)
    out = DatasetDict(out)
    for name in out:
        before = sum(sum(x != LABEL_IGNORE_INDEX for x in lab) for lab in baked[name]["labels"])
        after = sum(sum(x != LABEL_IGNORE_INDEX for x in lab) for lab in out[name]["labels"])
        stats[f"trained_tokens_{name}"] = {"bake": before, "masked": after}
        stats["masked_tokens"] += before - after
    shutil.rmtree(a.out, ignore_errors=True)
    out.save_to_disk(a.out)
    shutil.copy(os.path.join(a.baked, "metadata.json"), os.path.join(a.out, "metadata.json"))
    report = {
        "source_rows": {k: len(v) for k, v in source_ids.items()},
        "baked_rows": {k: len(v) for k, v in out.items()},
        "dropped_by_bake": {k: sorted(set(source_ids.get(k, [])) - set(matched.get(k, []))) for k in source_ids},
        "row_ids": matched,
        "masked_row_ids": {k: [i for i in v if want_by_id[i]] for k, v in matched.items()},
        **stats,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if a.report:
        with open(a.report, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
