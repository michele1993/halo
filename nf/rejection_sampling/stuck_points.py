"""Stuck points (EXP-009): where a sampled pool episode's first fix of a lint error failed, as prefixes to resample.

    python3 -I nf/rejection_sampling/stuck_points.py --run <run_eval.py run output> [...] --out stuck_points.jsonl

A stuck point is the first place in an episode where a lint error is reported again by the next failing lint after
a successful edit of the file it is in, before any write_file / search_replace / search_modules call repeats an earlier one
(so a prefix never holds a loop) and with at least 4 of the 24 turns left. The prefix ends after that lint's turn.
One point is kept per (task, error), seeded, then at most --per-task per task.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_rows import LOOP_TOOLS, norm_path, ok_run, tool_failed  # noqa: E402

ERR = re.compile(r"^Error (\S+?):\d+:\d+: (.*)$", re.M)
TURN_BUDGET = 24
MIN_TURNS_LEFT = 4


def lint_path(p: str) -> str:
    while p.startswith("../"):
        p = p[3:]
    return norm_path(p) or p


def lint_errors(result: str) -> list[tuple[str, str]]:
    """(file, message) of each error, in the order lint reports them (the first is usually the cause)."""
    out = []
    for f, m in ERR.findall(result):
        e = (lint_path(f), re.sub(r"\s+", " ", m).strip())
        if e not in out:
            out.append(e)
    return out


def find_stuck(messages: list[dict]) -> dict | None:
    """The first stuck point of one episode's messages, or None. Calls are read in order with their results; an
    edit counts only if its tool call succeeded (a failed one left the file as it was)."""
    prev: list[tuple[str, str]] = []
    edited: set[str] = set()
    seen: set[tuple[str, str]] = set()
    n_turns = 0
    i = 0
    while i < len(messages):
        m = messages[i]
        i += 1
        if m["role"] != "assistant":
            continue
        n_turns += 1
        stuck = None
        for tc in m.get("tool_calls") or []:
            if i >= len(messages) or messages[i]["role"] != "tool":
                return None
            result = messages[i]["content"]
            i += 1
            name, args = tc["function"]["name"], tc["function"]["arguments"]
            try:
                a = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                return None
            if not isinstance(a, dict):
                return None
            if name in LOOP_TOOLS:
                if (name, args) in seen:
                    return None
                seen.add((name, args))
            if name in ("write_file", "search_replace") and not tool_failed(result):
                path = norm_path(a.get("path") if name == "write_file" else a.get("file_path"))
                if path:
                    edited.add(path)
            if name != "nextflow_lint":
                continue
            if ok_run(result):
                prev, edited = [], set()
                continue
            errs = lint_errors(result)
            again = [e for e in errs if e in prev and e[0] in edited]
            if again and stuck is None:
                stuck = again[0]
            prev, edited = errs, set()
        if stuck is not None:
            if TURN_BUDGET - n_turns < MIN_TURNS_LEFT:
                return None
            return {"branch": i, "prefix_assistant_turns": n_turns, "error_file": stuck[0], "error": stuck[1]}
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, nargs="+", required=True, help="run_eval.py run output folders")
    ap.add_argument("--out", type=Path, required=True, help="stuck_points.jsonl")
    ap.add_argument("--per-task", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    groups: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    n_eps = 0
    for run_dir in a.run:
        config = json.loads((run_dir / "config.json").read_text())
        tasks = {t["task_id"]: t for t in config["tasks"]}
        for ln in (run_dir / "trajectories.jsonl").read_text().splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            n_eps += 1
            sp = find_stuck(row["messages"])
            if sp is None:
                continue
            m = row["meta"]
            groups[(m["task_id"], sp["error"])].append(
                {
                    "task": tasks[m["task_id"]],
                    "source_run": run_dir.name,
                    "source_episode": row["id"],
                    "source_seed": m["seed"],
                    "source_temperature": config["temperature"],
                    "prefix_assistant_turns": sp["prefix_assistant_turns"],
                    "error_file": sp["error_file"],
                    "error": sp["error"],
                    "prefix": row["messages"][: sp["branch"]],
                }
            )
    rng = random.Random(a.seed)
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for key in sorted(groups):
        by_task[key[0]].append(rng.choice(groups[key]))
    points = []
    for task_id in sorted(by_task):
        cands = by_task[task_id]
        rng.shuffle(cands)
        points.extend(cands[: a.per_task])
    for n, p in enumerate(points):
        p["point_id"] = n
    with open(a.out, "w", encoding="utf-8") as fh:
        for p in points:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    kinds = collections.Counter(p["task"]["kind"] for p in points)
    print(
        json.dumps(
            {
                "episodes": n_eps,
                "episodes_with_a_stuck_point": sum(len(v) for v in groups.values()),
                "task_error_groups": len(groups),
                "tasks": len(by_task),
                "points": len(points),
                "by_kind": dict(kinds),
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
