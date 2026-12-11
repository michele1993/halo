"""Reporting for the S1 suite (plan section 13.1, the user 12-11): five separate scores, never merged into one number.

    module              `module` tasks                 writing a module from a tool description
    workflow_retrieve   `workflow` k0                  composing a workflow from registry modules
    workflow_write      `workflow` k1/k2               the same, while also writing the hidden modules
    pipeline_retrieve   `pipeline_registry`            the runnable pipeline when its workflow is in the registry
    pipeline_write      `pipeline_hidden`              the runnable pipeline when the model also writes modules

Each score is the mean episode score (score.py, 0-100) over its own scorable episodes, all seeds. Reported with it:
per-seed means (mean, standard deviation, range); the output gate in two steps (stub-run rate = the required run
exits 0, not scored; outputs-match rate = the 50-point gate) and each episode's outcome (`no_run`, `differ`,
`match`); pass^k (share of tasks correct on every seed); turns, turn-budget hits, context overflows; post-release vs
older items (first added to nf-core on or after 2025-12-01, `splits/nfcore_first_added.tsv`, as the split's rule);
for the write scores, why failed episodes failed (a hidden module failed its own test entry, or not: wiring or
publishing). The gaps write - retrieve, for workflow and pipeline: the difference of the two means.

Base vs tuned (`bootstrap_compare`): per score, a paired bootstrap over tasks of (each task's mean over seeds, tuned
minus base), 10,000 resamples with a fixed seed, 95% percentile CI.
Everything here reads score records only: it never changes an episode's score.
"""

from __future__ import annotations

import random
import statistics
from pathlib import Path

import eval_common as C

SCORES = ("module", "workflow_retrieve", "workflow_write", "pipeline_retrieve", "pipeline_write")
WRITE_SCORES = ("workflow_write", "pipeline_write")
GAPS = (("workflow", "workflow_write", "workflow_retrieve"), ("pipeline", "pipeline_write", "pipeline_retrieve"))
NEW_SINCE = "2025-12-01"  # Devstral Small 2's release month, as splits/build_full_split.py
DATES_FILE = C.DATA / "nfcore_first_added.tsv"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0


def caveat(tasks: dict[str, int]) -> str:
    """One task flipping (0 <-> 100 on every seed) moves a score of n tasks by 100/n points."""
    parts = ["%s %d tasks (~%.0f points)" % (n, k, 100 / k) for n, k in tasks.items() if k]
    return "One task flipping moves a score by about 100/n points: " + "; ".join(parts) + "."


def score_name(kind: str, k: int) -> str | None:
    """Which of the five scores an episode belongs to (None for any other kind)."""
    if kind == "module":
        return "module"
    if kind == "workflow":
        return "workflow_write" if k else "workflow_retrieve"
    return {"pipeline_registry": "pipeline_retrieve", "pipeline_hidden": "pipeline_write"}.get(kind)


def outcome(s: dict) -> str | None:
    """`no_run` (step A failed), `differ` (ran, outputs differ from gold), `match`; None if unscorable. Score
    records written before 12-11 have no `outcome`: derived from `correct` and the run-failure reason."""
    if not s.get("scorable"):
        return None
    if s.get("outcome"):
        return s["outcome"]
    if s.get("correct"):
        return "match"
    return "no_run" if (s.get("why") or "").startswith("run failed") else "differ"


def load_dates(path: Path = DATES_FILE) -> dict[tuple[str, str], str]:
    rows = [ln.split("\t") for ln in Path(path).read_text().split("\n") if ln and not ln.startswith(("#", "kind\t"))]
    return {(k, n): d for k, n, d in rows}


def post_release(kind: str, item: str, dates: dict) -> bool:
    """A module task by its tool family; a workflow or pipeline task by its subworkflow (the split's rule)."""
    if kind == "module":
        return dates.get(("family", item.split("/")[0]), "0") >= NEW_SINCE
    return dates.get(("subworkflow", item), "0") >= NEW_SINCE


def _mean(xs) -> float | None:
    xs = list(xs)
    return round(statistics.mean(xs), 4) if xs else None


def _seed_stats(per_seed: dict) -> dict:
    v = [x for x in per_seed.values() if x is not None]
    return {
        "mean": _mean(v),
        "sd": round(statistics.stdev(v), 4) if len(v) > 1 else None,
        "range": [min(v), max(v)] if v else None,
    }


def one_score(ss: list[dict], dates: dict) -> dict:
    sc = [s for s in ss if s.get("scorable")]
    tasks = sorted({s["task_id"] for s in ss})
    seeds = sorted({s.get("seed", 0) for s in sc})
    per_seed = {sd: _mean(s["score"] for s in sc if s.get("seed", 0) == sd) for sd in seeds}
    by_task: dict[str, dict[int, bool]] = {}
    for s in sc:
        by_task.setdefault(s["task_id"], {})[s.get("seed", 0)] = bool(s["correct"])
    full = [t for t, v in by_task.items() if set(v) >= set(seeds)]
    outs = [outcome(s) for s in sc]
    new = [s for s in sc if post_release(s["kind"], s["item"], dates)]
    old = [s for s in sc if not post_release(s["kind"], s["item"], dates)]
    r = {
        "tasks": len(tasks),
        "episodes": len(ss),
        "scorable": len(sc),
        "unscorable": sorted({s["task_id"] for s in ss if not s.get("scorable")}),
        "mean": _mean(s["score"] for s in sc),
        "per_seed": per_seed,
        "seeds": _seed_stats(per_seed),
        "stub_run_rate": _mean(o != "no_run" for o in outs),
        "outputs_match_rate": _mean(o == "match" for o in outs),
        "outcomes": {o: outs.count(o) for o in ("no_run", "differ", "match")},
        "pass_k": {"k": len(seeds), "tasks": len(full), "rate": _mean(all(by_task[t].values()) for t in full)},
        "full_pass_rate": _mean(bool(s.get("full_pass")) for s in sc),
        "mean_turns": _mean(s.get("turns", 0) for s in ss),
        "budget_hits": sum(s.get("status") == "budget" for s in ss),
        "context_overflows": sum(s.get("status") == "context_overflow" for s in ss),
        "backend_errors": sum(s.get("status") == "backend_error" for s in ss),
        "post_release": {"tasks": len({s["task_id"] for s in new}), "mean": _mean(s["score"] for s in new)},
        "older": {"tasks": len({s["task_id"] for s in old}), "mean": _mean(s["score"] for s in old)},
    }
    return r


def hidden_module_diagnosis(ss: list[dict]) -> dict:
    """Failed scorable episodes of a write score: a hidden module failed its own test entry (`module_error`), or
    every hidden module passed (`wiring_or_publishing_error`). Diagnostic only."""
    failed = [s for s in ss if s.get("scorable") and not s.get("correct")]
    mod = [s for s in failed if any(v is False for v in (s.get("diagnostics") or {}).values())]
    return {"failed": len(failed), "module_error": len(mod), "wiring_or_publishing_error": len(failed) - len(mod)}


def _gap(ss_write: list[dict], ss_retrieve: list[dict]) -> float | None:
    """write - retrieve: the difference of the two scores' means."""
    mw = _mean(s["score"] for s in ss_write if s.get("scorable"))
    mr = _mean(s["score"] for s in ss_retrieve if s.get("scorable"))
    return round(mw - mr, 4) if mw is not None and mr is not None else None


def five_scores(scores: list[dict], dates: dict | None = None) -> dict:
    dates = dates if dates is not None else load_dates()
    groups: dict[str, list[dict]] = {n: [] for n in SCORES}
    for s in scores:
        n = score_name(s["kind"], s.get("k", 0))
        if n:
            groups[n].append(s)
    out = {"scores": {n: one_score(ss, dates) for n, ss in groups.items()}}
    out["caveat"] = caveat({n: v["tasks"] for n, v in out["scores"].items()})
    for n in WRITE_SCORES:
        out["scores"][n]["hidden_module_diagnosis"] = hidden_module_diagnosis(groups[n])
    out["gaps"] = {name: _gap(groups[w], groups[r]) for name, w, r in GAPS}
    return out


def _task_means(scores: list[dict]) -> dict[str, dict[str, float]]:
    """score name -> task id -> mean score over that task's scorable seeds."""
    acc: dict[str, dict[str, list[float]]] = {}
    for s in scores:
        n = score_name(s["kind"], s.get("k", 0))
        if n and s.get("scorable"):
            acc.setdefault(n, {}).setdefault(s["task_id"], []).append(s["score"])
    return {n: {t: statistics.mean(v) for t, v in d.items()} for n, d in acc.items()}


def bootstrap_compare(
    base: list[dict], tuned: list[dict], *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> dict:
    """Per score: tuned - base over the tasks scorable in both, with a paired bootstrap 95% CI over tasks."""
    tb, tt = _task_means(base), _task_means(tuned)
    out = {"resamples": resamples, "seed": seed, "scores": {}}
    for n in SCORES:
        common = sorted(set(tb.get(n, {})) & set(tt.get(n, {})))
        if not common:
            out["scores"][n] = {"tasks": 0}
            continue
        diffs = [tt[n][t] - tb[n][t] for t in common]
        rng = random.Random(seed)
        means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples))
        lo, hi = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
        out["scores"][n] = {
            "tasks": len(common),
            "base_mean": round(statistics.mean(tb[n][t] for t in common), 4),
            "tuned_mean": round(statistics.mean(tt[n][t] for t in common), 4),
            "difference": round(statistics.mean(diffs), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }
    return out


# ----------------------------------------------------------------------------- markdown


def _f(x, nd=1):
    return "–" if x is None else ("%.*f" % (nd, x) if isinstance(x, float) else str(x))


def five_scores_md(r: dict) -> list[str]:
    lines = [
        "## S1: five scores (never merged)",
        "",
        "| score | tasks | episodes | mean | per seed | seed sd | seed range | stub runs | outputs match | "
        "no run / differ / match | pass^k | turns | budget hits | overflows | post-release | older |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n in SCORES:
        v = r["scores"][n]
        rng = v["seeds"]["range"]
        lines.append(
            "| %s | %d | %d | %s | %s | %s | %s | %s | %s | %d / %d / %d | %s (k=%d, %d tasks) | %s | %d | %d "
            "| %s (%d) | %s (%d) |"
            % (
                n,
                v["tasks"],
                v["episodes"],
                _f(v["mean"]),
                ", ".join(_f(x) for x in v["per_seed"].values()),
                _f(v["seeds"]["sd"]),
                "%s–%s" % (_f(rng[0]), _f(rng[1])) if rng else "–",
                _f(v["stub_run_rate"], 2),
                _f(v["outputs_match_rate"], 2),
                v["outcomes"]["no_run"],
                v["outcomes"]["differ"],
                v["outcomes"]["match"],
                _f(v["pass_k"]["rate"], 2),
                v["pass_k"]["k"],
                v["pass_k"]["tasks"],
                _f(v["mean_turns"]),
                v["budget_hits"],
                v["context_overflows"],
                _f(v["post_release"]["mean"]),
                v["post_release"]["tasks"],
                _f(v["older"]["mean"]),
                v["older"]["tasks"],
            )
        )
    lines += ["", "| gap (write − retrieve) | difference of the means |", "|---|---|"]
    for g, v in r["gaps"].items():
        lines.append("| %s | %s |" % (g, _f(v)))
    lines += [
        "",
        "| write score: failed episodes | failed | a hidden module failed its own test | wiring or publishing |",
        "|---|---|---|---|",
    ]
    for n in WRITE_SCORES:
        d = r["scores"][n]["hidden_module_diagnosis"]
        lines.append("| %s | %d | %d | %d |" % (n, d["failed"], d["module_error"], d["wiring_or_publishing_error"]))
    unsc = {n: v["unscorable"] for n, v in r["scores"].items() if v["unscorable"]}
    lines += ["", "Caveat: " + r["caveat"]]
    if unsc:
        lines.append("Unscorable (gold fails its own run; never counted): %s" % unsc)
    return lines


def compare_md(r: dict, base: str, tuned: str) -> list[str]:
    lines = [
        "## Tuned − base, paired bootstrap over tasks (%d resamples, seed %d)" % (r["resamples"], r["seed"]),
        "",
        "base: `%s`; tuned: `%s`" % (base, tuned),
        "",
        "| score | tasks | base | tuned | tuned − base | 95% CI |",
        "|---|---|---|---|---|---|",
    ]
    for n in SCORES:
        v = r["scores"][n]
        if not v.get("tasks"):
            lines.append("| %s | 0 | – | – | – | – |" % n)
            continue
        lines.append(
            "| %s | %d | %s | %s | %s | [%s, %s] |"
            % (
                n,
                v["tasks"],
                _f(v["base_mean"]),
                _f(v["tuned_mean"]),
                _f(v["difference"]),
                _f(v["ci95"][0]),
                _f(v["ci95"][1]),
            )
        )
    lines += ["", "Caveat: " + caveat({n: v.get("tasks", 0) for n, v in r["scores"].items()})]
    return lines
