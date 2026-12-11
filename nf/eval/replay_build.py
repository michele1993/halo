#!/usr/bin/env python3
"""Hand-built replay trajectories: a perfect agent writing the gold files (or a mutated copy of them).

Turns: search the registry -> (pipeline) read params.yaml -> write every file -> lint the written .nf files ->
stub-run each test entry from its folder (and the pipeline with its params file) -> a short final message.
The tool results come from really running the tools when the trajectory is replayed through the agent loop.
Stand-in until the step-10 generator (`trajectories/`) produces rows; its rows can be replayed the same way.

    python3 -I replay_build.py OUT.jsonl [--allow-placeholder]   # gold rows for every val task
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C  # noqa: E402
from backends import assistant_message  # noqa: E402
from tasks import EvalTask, val_tasks  # noqa: E402

import workspace as agent_ws  # noqa: E402
from gold import gold_files  # noqa: E402
from score import corpus_executables  # noqa: E402


def gold_for(task: EvalTask) -> dict[str, str]:
    """Gold files of a task (agent_env.gold.gold_files)."""
    tmp = Path(tempfile.mkdtemp(prefix="goldfiles-"))
    try:
        spec = agent_ws.TaskSpec(task.kind, task.item, tuple(task.hidden))
        ws = agent_ws.build_workspace(spec, tmp / "ws", corpus=C.CORPUS, index=C.INDEX)
        return gold_files(spec, ws)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def trajectory(
    task: EvalTask, files: dict[str, str], *, final: str = "Done: files written, lint and stub runs pass."
) -> list[dict]:
    """Row-shaped messages (system, user, then the assistant turns; tool results are filled in by the replay)."""
    msgs = []
    query = task.item.replace("/", " ").replace("_", " ").replace("-steps", "")
    msgs.append(assistant_message("", [("search_modules", {"query": query})]))
    if task.kind.startswith("pipeline"):
        msgs.append(assistant_message("", [("read_file", {"path": "params.yaml"})]))
    order = sorted(files, key=lambda p: (p == "main.nf", p.startswith("tests/"), p))
    msgs.append(
        assistant_message("", [("write_file", {"path": p, "content": files[p], "overwrite": True}) for p in order])
    )
    exe = corpus_executables(files) if task.suite == "val" else []
    if exe:
        msgs.append(assistant_message("", [("bash", {"command": "chmod +x " + " ".join(exe)})]))
    nfs = [p for p in order if p.endswith(".nf") and not p.startswith("tests/")]
    if nfs:
        msgs.append(assistant_message("", [("nextflow_lint", {"paths": nfs})]))
    runs = [
        ("nextflow_run", {"args": "main.nf -stub", "cwd": t})
        for t in sorted({p.rsplit("/", 1)[0] for p in order if p.startswith("tests/") and p.endswith("/main.nf")})
    ]
    if task.kind.startswith("pipeline"):
        runs.append(("nextflow_run", {"args": "main.nf -params-file params.yaml -stub"}))
    if runs:
        msgs.append(assistant_message("", runs))
    msgs.append(assistant_message(final, []))
    return msgs


def row(task: EvalTask, files: dict[str, str], label: str = "gold") -> dict:
    return {
        "id": "replay:%s:%s" % (label, task.task_id),
        "messages": [{"role": "system", "content": C.system_prompt()}, {"role": "user", "content": task.request}]
        + trajectory(task, files),
        "tools": [],
        "masked_assistant_turns": [],
        "meta": {"task_id": task.task_id, "label": label},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--allow-placeholder", action="store_true")
    a = ap.parse_args(argv)
    tasks = val_tasks(allow_placeholder=a.allow_placeholder)
    with open(a.out, "w") as fh:
        for t in tasks:
            fh.write(json.dumps(row(t, gold_for(t)), ensure_ascii=False) + "\n")
    print("%d rows -> %s" % (len(tasks), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
