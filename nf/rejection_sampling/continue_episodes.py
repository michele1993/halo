"""Resample stuck points (EXP-009): replay each point's prefix in a fresh workspace and let the model continue,
with the eval's agent loop, tools and scorer.

    python3 -I nf/rejection_sampling/continue_episodes.py --points stuck_points.jsonl --ks 0 1 2 --temperature 0.7 \
        --base-url URL --model NAME --out DIR [--gold-refs DIR] [--jobs 8] [--limit N]

Continuation k of point p runs with episode seed 10000 + 10 p + k. Outputs in --out, laid out like `run_eval.py run`'s (config.json differs):
`trajectories.jsonl` (rows; meta adds point_id, k, the stuck error and the source episode), `scores.jsonl`,
`episodes/`, `config.json`, plus `mismatches.jsonl` (points whose replay differed from the recording).
Run from the repo root with the eval's environment (NF_26107/JAVA_HOME/NXF_HOME or AGENT_ENV_SH, the corpus).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import eval_common as C  # noqa: E402
import score as S  # noqa: E402
from agent import PrefixMismatch, run_episode  # noqa: E402
from backends import OpenAIBackend  # noqa: E402
from run_eval import DEFAULT_MAX_TOKENS, score_one  # noqa: E402
from tasks import EvalTask  # noqa: E402

SEED_BASE = 10000


def episode_seed(point_id: int, k: int) -> int:
    return SEED_BASE + 10 * point_id + k


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--points", type=Path, required=True)
    ap.add_argument("--ks", type=int, nargs="+", required=True, help="continuation indices (0-9)")
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="VLLM_API_KEY")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--scratch", type=Path, default=None)
    ap.add_argument("--gold-refs", type=Path, help="a run's gold_refs/ to reuse (same corpus and scorer)")
    ap.add_argument("--limit", type=int, help="only N points, evenly spaced (a pilot)")
    a = ap.parse_args(argv)
    if any(not 0 <= k <= 9 for k in a.ks) or len(set(a.ks)) != len(a.ks):
        ap.error("--ks must be distinct, in 0-9")
    if (a.out / "trajectories.jsonl").exists():
        ap.error("%s already holds a run: the same seeds would overwrite its episodes" % a.out)
    points = [json.loads(ln) for ln in a.points.read_text().splitlines() if ln.strip()]
    if a.limit:
        points = points[:: max(1, len(points) // a.limit)][: a.limit]
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if a.gold_refs and not (out / "gold_refs").exists():
        shutil.copytree(a.gold_refs, out / "gold_refs")
    backend = OpenAIBackend(
        a.base_url,
        a.model,
        temperature=a.temperature,
        top_p=a.top_p,
        max_tokens=a.max_tokens,
        api_key_env=a.api_key_env,
    )
    backend.check_server()
    run_name = out.name
    scratch = Path(tempfile.mkdtemp(prefix="nf-cont-", dir=a.scratch))
    config = {
        "run": run_name,
        "points": str(a.points),
        "n_points": len(points),
        "ks": a.ks,
        "model": a.model,
        "base_url": a.base_url,
        "temperature": a.temperature,
        "top_p": a.top_p,
        "max_tokens": a.max_tokens,
        "turn_budget": C.TURN_BUDGET,
        "system_prompt": C.SYSTEM_PROMPT_FILE.name,
        "corpus": str(C.CORPUS),
        "corpus_commit": C.CORPUS_COMMIT,
        "gate": S.GATE,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    lock = threading.Lock()
    traj = open(out / "trajectories.jsonl", "a", encoding="utf-8")
    scores = open(out / "scores.jsonl", "a")
    mism = open(out / "mismatches.jsonl", "a")
    jobs = [(p, k) for k in a.ks for p in points]
    print("%d continuations (%d points x %d)" % (len(jobs), len(points), len(a.ks)), flush=True)

    def job(pk):
        p, k = pk
        task = EvalTask.from_json(p["task"])
        seed = episode_seed(p["point_id"], k)
        try:
            ep = run_episode(task, backend, seed, out, run_name=run_name, scratch=scratch, prefix=p["prefix"])
        except PrefixMismatch as e:
            with lock:
                mism.write(json.dumps({"point_id": p["point_id"], "continuation": k, "error": str(e)}) + "\n")
                mism.flush()
            print("point %d k%d: prefix mismatch: %s" % (p["point_id"], k, e), flush=True)
            return
        ep.row["meta"].update(
            {
                "point_id": p["point_id"],
                "continuation": k,
                "stuck_error_file": p["error_file"],
                "stuck_error": p["error"],
                "source_episode": p["source_episode"],
                "source_run": p["source_run"],
            }
        )
        sc = score_one(task, ep.dir, out, scratch)
        sc = {
            **sc,
            "seed": seed,
            "point_id": p["point_id"],
            "continuation": k,
            "status": ep.status,
            "turns": ep.row["meta"]["assistant_turns"],
        }
        with lock:
            traj.write(json.dumps(ep.row, ensure_ascii=False) + "\n")
            traj.flush()
            scores.write(json.dumps(sc) + "\n")
            scores.flush()
            print(
                "p%-4d k%d %-60s %-16s turns=%-2d score=%s %s"
                % (
                    p["point_id"],
                    k,
                    task.task_id[:60],
                    ep.status,
                    sc["turns"],
                    sc.get("score"),
                    (sc.get("why") or "")[:80],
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
        mism.close()
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
