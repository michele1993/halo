"""Stuck-point rows (EXP-009): pick verified continuations of stuck points as training rows.

    python3 -I nf/rejection_sampling/select_stuck_rows.py --run <continue_episodes.py output> [...] --out <dir>

A continuation is kept on the same rules as the rejection-sampling rows (`select_rows.py`): the scorer marks it
correct, it ends with a final message, every check it ran passes at the end and the scorer's lint finds no error.
Masked: every prefix turn (the model's own opening, the failed fix included), and in the continuation the fix and
loop/no-op turns of `select_rows.py`. At most 1 row per stuck point (one point per task and error) and 2 per task:
full pass first, then fewest continuation turns, then fewest masked continuation turns, then temperature and k.
Writes `stuck_rows.jsonl` and `stuck_rows.report.json`.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_rows import (  # noqa: E402
    check_row,
    clean_message,
    drop_reason,
    fix_turns,
    kind_label,
    loop_turns,
    parse_turns,
    strip_call_text,
)

ROWS_PER_POINT = 1
ROWS_PER_TASK = 2


def load_run(run_dir: Path) -> tuple[list[dict], dict, str]:
    rows = [json.loads(ln) for ln in (run_dir / "trajectories.jsonl").read_text().splitlines() if ln.strip()]
    scores = {}
    for ln in (run_dir / "scores.jsonl").read_text().splitlines():
        if ln.strip():
            s = json.loads(ln)
            scores[(s["point_id"], s["continuation"])] = s
    temperature = str(float(json.loads((run_dir / "config.json").read_text())["temperature"]))
    return rows, scores, temperature


def rank_key(info: dict) -> tuple:
    return (
        not info["full_pass"],
        info["continuation_turns"],
        info["masked_continuation"],
        info["temperature"],
        info["continuation"],
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, nargs="+", required=True, help="continue_episodes.py output folders")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    by_point: dict[int, list[tuple[dict, dict]]] = collections.defaultdict(list)
    infos: list[dict] = []
    n_cont = 0
    for run_dir in a.run:
        rows, scores, temp = load_run(run_dir)
        for row in rows:
            n_cont += 1
            m = row["meta"]
            sc = scores[(m["point_id"], m["continuation"])]
            if not sc["correct"]:
                continue
            turns = parse_turns(row["messages"])
            n_prefix = m["prefix_assistant_turns"]
            masked_fix, masked_loop = fix_turns(turns), loop_turns(turns)
            masked = sorted(set(range(n_prefix)) | set(masked_fix) | set(masked_loop))
            last = {}
            for t in turns:
                for c in t.calls:
                    if c.is_check:
                        last[c.check_key()] = c
            ends_failing = any(c.failed_check for c in last.values())
            info = {
                "run": run_dir.name,
                "temperature": temp,
                "task_id": m["task_id"],
                "point_id": m["point_id"],
                "continuation": m["continuation"],
                "kind": m["kind"],
                "hidden": m["hidden"],
                "full_pass": bool(sc.get("full_pass")),
                "score": sc.get("score"),
                "prefix_turns": n_prefix,
                "continuation_turns": len(turns) - n_prefix,
                "masked_continuation": sum(1 for i in masked if i >= n_prefix),
                "masked": masked,
            }
            reason = drop_reason(m, sc, turns, masked, ends_failing)
            if reason:
                infos.append({**info, "decision": "dropped", "reason": reason})
                continue
            msgs, n_text = strip_call_text([clean_message(x) for x in row["messages"]])
            meta = {
                "source": "stuck_ckpt66",
                "run": run_dir.name,
                "episode_dir": str(run_dir.resolve() / "episodes"),
                "seed": m["seed"],
                "temperature": temp,
                "task_id": m["task_id"],
                "kind": m["kind"],
                "item": m["item"],
                "hidden": m["hidden"],
                "k": m["k"],
                "point_id": m["point_id"],
                "continuation": m["continuation"],
                "stuck_error_file": m["stuck_error_file"],
                "stuck_error": m["stuck_error"],
                "source_episode": m["source_episode"],
                "prefix_assistant_turns": n_prefix,
                "assistant_turns": len(turns),
                "score": sc.get("score"),
                "full_pass": bool(sc.get("full_pass")),
                "masked_fix": masked_fix,
                "masked_loop": masked_loop,
                "stripped_call_text": n_text,
                "system_prompt_sha256": m.get("system_prompt_sha256"),
                "corpus_commit": m.get("corpus_commit"),
            }
            out = {
                "id": "stuck:%s:%s:p%d:c%d" % (temp, m["task_id"], m["point_id"], m["continuation"]),
                "messages": msgs,
                "tools": row["tools"],
                "masked_assistant_turns": masked,
                "meta": meta,
            }
            check_row(out)
            by_point[m["point_id"]].append((out, info))
    per_point = []
    for lst in by_point.values():
        lst.sort(key=lambda x: rank_key(x[1]))
        for i, (out, info) in enumerate(lst):
            if i < ROWS_PER_POINT:
                per_point.append((out, info))
            else:
                infos.append({**info, "decision": "eligible, over the per-point cap"})
    by_task: dict[str, list[tuple[dict, dict]]] = collections.defaultdict(list)
    for out, info in per_point:
        by_task[info["task_id"]].append((out, info))
    chosen = []
    for lst in by_task.values():
        lst.sort(key=lambda x: rank_key(x[1]))
        for i, (out, info) in enumerate(lst):
            infos.append({**info, "decision": "selected" if i < ROWS_PER_TASK else "eligible, over the per-task cap"})
            if i < ROWS_PER_TASK:
                chosen.append(out)
    chosen.sort(key=lambda r: r["id"])
    a.out.mkdir(parents=True, exist_ok=True)
    rows_path = a.out / "stuck_rows.jsonl"
    with open(rows_path, "w", encoding="utf-8") as fh:
        for r in chosen:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sel = [i for i in infos if i["decision"] == "selected"]
    summary = {
        "continuations": n_cont,
        "correct": len(infos),
        "rows": len(chosen),
        "points": len({i["point_id"] for i in sel}),
        "tasks": len({i["task_id"] for i in sel}),
        "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest()[:16],
        "by_kind": dict(collections.Counter(kind_label(i["kind"], len(i["hidden"])) for i in sel)),
        "by_temperature": dict(collections.Counter(i["temperature"] for i in sel)),
        "full_pass": sum(i["full_pass"] for i in sel),
        "points_with_a_correct_continuation": len({i["point_id"] for i in infos}),
        "dropped": dict(collections.Counter(i["reason"].split(" (")[0] for i in infos if i["decision"] == "dropped")),
    }
    (a.out / "stuck_rows.report.json").write_text(json.dumps({"summary": summary, "episodes": infos}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
