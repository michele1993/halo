#!/usr/bin/env python3
"""The eval runner: agent episodes on the S1 val tasks (109 tasks, `eval_common.DEFAULT_REQUESTS`), then
deterministic scoring (score.py) and the five-score summary (report.py). Run from nf/eval/, with NF_26107, JAVA_HOME
and NXF_HOME set (or AGENT_ENV_SH) and the pinned corpus in nf/eval/corpus/ (or NF_SFT_CORPUS).

    # gold must score 100 on every task (and caches the gold references)
    python3 -I run_eval.py gold --out out/gold

    # a model behind an OpenAI-compatible server (vLLM, see serve_modal.py)
    python3 -I run_eval.py run --backend openai --base-url URL --model NAME --seeds 0 1 2 --out out/RUN

    # replay fixed trajectories (tests; or rescoring rows from another run)
    python3 -I run_eval.py run --backend replay --replay rows.jsonl --out DIR --allow-placeholder

    python3 -I run_eval.py score --out DIR      # rescore saved episodes
    python3 -I run_eval.py summary --out DIR    # rebuild summary.json / summary.md (the five scores)
    python3 -I run_eval.py summary --out TUNED_DIR --base BASE_DIR   # plus tuned - base, bootstrap CIs

Outputs in --out: `trajectories.jsonl` (one row per episode), `episodes/<task>__s<seed>/`
(row.json, changes.json, files/), `scores.jsonl`, `summary.json`, `summary.md`, `gold_refs/` (cache), `config.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C  # noqa: E402
import score as S  # noqa: E402
import report as R  # noqa: E402
from agent import run_episode  # noqa: E402
from backends import OpenAIBackend, ReplayBackend  # noqa: E402
from tasks import EvalTask, load_tasks_file, select, val_tasks  # noqa: E402

# Proposed sampling defaults (OPEN DECISION, see eval/REPORT.md): temperature 0.15 is the value in Mistral's
# model card for Devstral-Small-2-24B-Instruct-2512 (Vibe v1.0.6's own default is 0.2); the card gives no top_p,
# so vLLM's default 1.0 is kept; 8,192 new tokens per assistant turn fits the largest corpus file write.
DEFAULT_TEMPERATURE = 0.15
DEFAULT_TOP_P = 1.0
DEFAULT_MAX_TOKENS = 8192


def build_tasks(a) -> list[EvalTask]:
    tasks: list[EvalTask] = []
    if a.tasks:
        tasks = load_tasks_file(a.tasks, requests=a.requests, allow_placeholder=a.allow_placeholder)
    else:
        tasks = val_tasks(requests=a.requests, allow_placeholder=a.allow_placeholder)
    return select(tasks, a.only)


def make_backend_factory(a):
    if a.backend == "openai":
        b = OpenAIBackend(
            a.base_url,
            a.model,
            temperature=a.temperature,
            top_p=a.top_p,
            max_tokens=a.max_tokens,
            api_key_env=a.api_key_env or "VLLM_API_KEY",
        )
        if not a.skip_server_check:
            b.check_server()
        return lambda task: b
    rows = {}
    for ln in Path(a.replay).read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows[r["meta"]["task_id"]] = r

    def factory(task):
        r = rows.get(task.task_id)
        return ReplayBackend(r["messages"] if r else [], label=r["id"] if r else "missing")

    return factory


def score_one(task: EvalTask, ep_dir: Path, out: Path, scratch: Path) -> dict:
    try:
        return S.score_episode(task, ep_dir, refs_dir=out / "gold_refs", scratch=scratch)
    except Exception as e:  # noqa: BLE001 - a scoring crash is reported, never silently dropped
        return {
            "task_id": task.task_id,
            "kind": task.kind,
            "scorable": False,
            "score": None,
            "correct": None,
            "why": "scoring crashed: %r" % e,
        }


def cmd_run(a) -> int:
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(a)
    factory = make_backend_factory(a)
    run_name = a.run_name or out.name
    scratch = Path(tempfile.mkdtemp(prefix="nf-eval-", dir=a.scratch))
    config = {
        "run": run_name,
        "backend": a.backend,
        "base_url": a.base_url,
        "model": a.model,
        "temperature": a.temperature,
        "top_p": a.top_p,
        "max_tokens": a.max_tokens,
        "seeds": a.seeds,
        "turn_budget": a.turn_budget,
        "system_prompt": C.SYSTEM_PROMPT_FILE.name,
        "corpus": str(C.CORPUS),
        "corpus_commit": C.CORPUS_COMMIT,
        "gate": S.GATE,
        "tasks": [t.to_json() for t in tasks],
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    lock = threading.Lock()
    traj = open(out / "trajectories.jsonl", "a")
    scores = open(out / "scores.jsonl", "a")
    jobs = [(t, s) for s in a.seeds for t in tasks]
    print("%d episodes (%d tasks x %d seeds)" % (len(jobs), len(tasks), len(a.seeds)), flush=True)

    def job(ts):
        task, seed = ts
        ep = run_episode(task, factory(task), seed, out, run_name=run_name, scratch=scratch, turn_budget=a.turn_budget)
        sc = None if a.no_score else score_one(task, ep.dir, out, scratch)
        with lock:
            traj.write(json.dumps(ep.row, ensure_ascii=False) + "\n")
            traj.flush()
            if sc is not None:
                sc = {**sc, "seed": seed, "status": ep.status, "turns": ep.row["meta"]["assistant_turns"]}
                scores.write(json.dumps(sc) + "\n")
                scores.flush()
            print(
                "%-70s s%d %-16s turns=%-2d score=%s %s"
                % (
                    task.task_id[:70],
                    seed,
                    ep.status,
                    ep.row["meta"]["assistant_turns"],
                    None if sc is None else sc.get("score"),
                    "" if sc is None else (sc.get("why") or "")[:100],
                ),
                flush=True,
            )

    try:
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            for f in [ex.submit(job, j) for j in jobs]:
                f.result()
    finally:
        traj.close()
        scores.close()
        shutil.rmtree(scratch, ignore_errors=True)
    if not a.no_score:
        write_summary(out)
    return 0


def cmd_score(a) -> int:
    out = a.out
    scratch = Path(tempfile.mkdtemp(prefix="nf-eval-", dir=a.scratch))
    rows = [json.loads(ln) for ln in (out / "trajectories.jsonl").read_text().splitlines() if ln.strip()]
    cfg = json.loads((out / "config.json").read_text())
    by_id = {t["task_id"]: EvalTask.from_json(t) for t in cfg["tasks"]}
    results = []

    def job(r):
        m = r["meta"]
        task = by_id[m["task_id"]]
        ep = out / "episodes" / ("%s__s%d" % (task.safe_id, m["seed"]))
        sc = score_one(task, ep, out, scratch)
        return {**sc, "seed": m["seed"], "status": m["status"], "turns": m["assistant_turns"]}

    try:
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            for sc in ex.map(job, rows):
                results.append(sc)
                print(
                    "%-70s s%d score=%s %s"
                    % (sc["task_id"][:70], sc["seed"], sc.get("score"), (sc.get("why") or "")[:100]),
                    flush=True,
                )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    (out / "scores.jsonl").write_text("".join(json.dumps(s) + "\n" for s in results))
    write_summary(out)
    return 0


def _load_scores(d: Path) -> list[dict]:
    return [json.loads(ln) for ln in (d / "scores.jsonl").read_text().splitlines() if ln.strip()]


def write_summary(out: Path, base: Path | None = None) -> dict:
    """The five scores (report.py), never merged. With `base` (the base model's run folder; `out` is the tuned
    run): also tuned - base per score, paired bootstrap over tasks (report.bootstrap_compare)."""
    scores = [json.loads(ln) for ln in (out / "scores.jsonl").read_text().splitlines() if ln.strip()]
    rows = {
        json.loads(ln)["meta"]["task_id"] + "|%d" % json.loads(ln)["meta"]["seed"]: json.loads(ln)["meta"]
        for ln in (out / "trajectories.jsonl").read_text().splitlines()
        if ln.strip()
    }
    for s in scores:  # turns and status come from the trajectory row when the score record lacks them
        m = rows.get("%s|%d" % (s["task_id"], s.get("seed", 0)), {})
        s.setdefault("turns", m.get("assistant_turns", 0))
        s.setdefault("status", m.get("status"))
    s1 = R.five_scores(scores)
    summary = {"n_episodes": len(scores), "s1": s1}
    lines = R.five_scores_md(s1) if any(v["episodes"] for v in s1["scores"].values()) else []
    if base is not None:
        cmp = R.bootstrap_compare(_load_scores(base), scores)
        cmp["base"] = str(base)
        summary["tuned_minus_base"] = cmp
        lines += [""] + R.compare_md(cmp, str(base), str(out))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return summary


def cmd_summary(a) -> int:
    write_summary(a.out, base=a.base)
    return 0


def cmd_gold(a) -> int:
    """Score every task's gold (gold_files) through the same scorer; all must be 100."""
    a.out.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(a)
    scratch = Path(tempfile.mkdtemp(prefix="nf-eval-gold-", dir=a.scratch))
    bad = []

    def job(t):
        d = Path(tempfile.mkdtemp(prefix="gold-", dir=scratch))
        spec = S.agent_ws.TaskSpec(t.kind, t.item, t.hidden)
        ws = S.agent_ws.build_workspace(spec, d / "ws", corpus=C.CORPUS, index=C.INDEX)
        S.write_gold_with_modes(S.gold_files(spec, ws), d / "files")
        return S.score_val(t, d / "files", [], refs_dir=a.out / "gold_refs", scratch=scratch)

    try:
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex, open(a.out / "gold_scores.jsonl", "w") as fh:
            for t, r in zip(tasks, ex.map(job, tasks)):
                fh.write(json.dumps(r) + "\n")
                if r.get("score") != 100:
                    bad.append(t.task_id)
                print("%-75s %s %s" % (t.task_id[:75], r.get("score"), (r.get("why") or "")[:120]), flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print("%d/%d gold at 100%s" % (len(tasks) - len(bad), len(tasks), (": not " + ", ".join(bad)) if bad else ""))
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    g = sub.add_parser("gold")
    s = sub.add_parser("score")
    m = sub.add_parser("summary")
    m.add_argument("--base", type=Path, help="base model run folder: adds tuned - base (bootstrap CIs) to --out")
    for p in (r, g, s, m):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--jobs", type=int, default=4)
        p.add_argument("--scratch", type=Path, default=None, help="parent of the scratch dir (default: $TMPDIR)")
    for p in (r, g):
        p.add_argument("--tasks", type=Path, help="JSONL of tasks {kind,item,hidden[,request]}; overrides the 109")
        p.add_argument(
            "--requests",
            type=Path,
            help="requests: a JSONL {kind,item,hidden,request} or a directory of "
            "<kind>__<item>[__k<k>].txt (default: data/requests/full_val_v10_r1.jsonl)",
        )
        p.add_argument("--allow-placeholder", action="store_true", help="placeholder requests (replay tests only)")
        p.add_argument("--only", nargs="*", help="keep tasks whose id contains any of these strings")
    r.add_argument("--backend", choices=("openai", "replay"), required=True)
    r.add_argument("--base-url", default="http://localhost:8000")
    r.add_argument("--model", default="devstral")
    r.add_argument(
        "--api-key-env", default=None, help="env var holding the server key (via op run); default VLLM_API_KEY"
    )
    r.add_argument("--skip-server-check", action="store_true")
    r.add_argument("--replay", type=Path, help="rows JSONL for --backend replay (matched by meta.task_id)")
    r.add_argument("--run-name")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    r.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    r.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    r.add_argument("--turn-budget", type=int, default=C.TURN_BUDGET)
    r.add_argument("--no-score", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if a.backend == "replay" and not a.replay:
            ap.error("--backend replay needs --replay")
        return cmd_run(a)
    if a.cmd == "score":
        return cmd_score(a)
    if a.cmd == "summary":
        return cmd_summary(a)
    return cmd_gold(a)


if __name__ == "__main__":
    sys.exit(main())
