"""Rejection-sampling SFT rows (phases 2.B/2.C, EXP-008): pick a model's verified pool episodes as training rows.

    python3 -I nf/rejection_sampling/select_rows.py --run <run_eval.py run output> [...] --out <dir>

Reads each `run_eval.py run` output folder (trajectories.jsonl, scores.jsonl, config.json) and writes
`rs_rows.jsonl` (rows in the agreed format: id, messages, tools, masked_assistant_turns, meta) and
`rs_rows.report.json` (every correct episode and its decision). The temperature of each run comes from its config.

An episode is kept when:
- the scorer marks it correct, or it is a reviewed stub-naming case (`naming_only`): the tolerant gate forgives which
  optional outputs a stub creates, not a differently named stub file the request never named;
- it ends with a final message: no context overflow, server error or turn-budget hit, no tool-call text in the final
  message, no invalid JSON arguments or unknown tools;
- the last result of every lint and stub check it ran passes, and the scorer's own lint finds no error ("correct"
  only means the stub outputs match gold; lint is the static type check, stricter than the runtime).
Masked assistant turns (no loss; the turn and its tool results stay in the context):
- the turn that last wrote each file a later turn edits after a failing lint or stub check, and any turn whose call
  returned a tool error (the row trains the fix, not the error);
- a turn repeating an identical write_file / search_replace / search_modules call, or making a search_replace whose
  every SEARCH equals its REPLACE (a no-op edit). No cap. A repeated lint or stub run is not a loop.
A row whose final turn would be masked is dropped; text beside tool calls is removed (the row format allows "" only
there). At most 2 rows per task: full pass first, then fewest assistant turns, then fewest masked turns, then
temperature and seed.
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "halo_setup" / "scripts"))
from validate_rows import check_row  # noqa: E402

CHECK_TOOLS = ("nextflow_lint", "nextflow_run")
LOOP_TOOLS = ("write_file", "search_replace", "search_modules")
ROWS_PER_TASK = 2
SR = re.compile(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE", re.S)
DIFF = re.compile(r"missing (\[.*?\]), unexpected (\[.*?\])(?:, different (\[.*?\]))?\s*$", re.S)
# Reviewed by hand (12-12): the only stub-naming false negatives among the sampled failures
NCM_TASK = "pipeline_hidden:bam_ngscheckmate:k1+ngscheckmate/ncm"
NCM_WHY = (
    "published files: missing ['ncm/snp_bed_output_corr_matrix.txt'], "
    "unexpected ['ncm/snp_bed_corr_matrix.txt'], different []"
)
WCX_TASK = "workflow:bam_cnv_wisecondorx:k1+wisecondorx/predict"


def ok_run(result: str) -> bool:
    return result.startswith("exit code 0\n") and "ERROR ~" not in result


def tool_failed(result: str) -> bool:
    return result.startswith(("<tool_error>", "Error: "))


def norm_path(p) -> str | None:
    if not isinstance(p, str) or not p:
        return None
    for pre in ("/workspace/", "./"):
        while p.startswith(pre):
            p = p[len(pre) :]
    return p.rstrip("/") or "."


@dataclass
class Call:
    name: str
    args_str: str
    args: dict | None  # None when the arguments are not a JSON object
    result: str = ""

    @property
    def written(self) -> str | None:
        if self.args is None:
            return None
        if self.name == "write_file":
            return norm_path(self.args.get("path"))
        if self.name == "search_replace":
            return norm_path(self.args.get("file_path"))
        return None

    @property
    def is_check(self) -> bool:
        return self.name in CHECK_TOOLS

    @property
    def failed_check(self) -> bool:
        return self.is_check and not ok_run(self.result)

    @property
    def tool_error(self) -> bool:
        return tool_failed(self.result) or self.args is None

    def check_key(self) -> str:
        if self.name == "nextflow_lint":
            return "lint"
        a = self.args or {}
        return "run:%s|%s" % (norm_path(a.get("cwd") or "."), a.get("args", ""))


@dataclass
class Turn:
    index: int  # 0-based assistant index
    calls: list[Call] = field(default_factory=list)

    @property
    def writes(self) -> list[str]:
        return [c.written for c in self.calls if c.written]

    @property
    def writes_any(self) -> bool:
        return bool(self.writes) or any(c.name == "bash" for c in self.calls)


def parse_turns(messages: list[dict]) -> list[Turn]:
    turns: list[Turn] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if m["role"] != "assistant":
            i += 1
            continue
        t = Turn(len(turns))
        for tc in m.get("tool_calls") or []:
            s = tc["function"]["arguments"]
            try:
                a = json.loads(s)
                a = a if isinstance(a, dict) else None
            except (json.JSONDecodeError, TypeError):
                a = None
            t.calls.append(Call(tc["function"]["name"], s, a))
        j = i + 1
        for c in t.calls:
            if j < len(messages) and messages[j]["role"] == "tool":
                c.result = messages[j]["content"]
                j += 1
        turns.append(t)
        i = j
    return turns


def fix_turns(turns: list[Turn]) -> list[int]:
    """Turns that wrote code a later check reported failing (blamed when a later turn edits files), and turns with a
    tool error."""
    wrong: set[int] = set()
    last_writer: dict[str, int] = {}
    pending: int | None = None
    for t in turns:
        if pending is not None and t.writes_any:
            hit = {last_writer[p] for p in t.writes if p in last_writer}
            if not hit:
                before = [u.index for u in turns[: pending + 1] if u.writes_any]
                hit = {before[-1]} if before else set()
            wrong.update(hit)
            pending = None
        for p in t.writes:
            last_writer[p] = t.index
        if any(c.failed_check for c in t.calls):
            pending = t.index
        if any(c.tool_error for c in t.calls):
            wrong.add(t.index)
    return sorted(wrong)


def loop_turns(turns: list[Turn]) -> list[int]:
    seen, bad = set(), []
    for t in turns:
        flag = False
        for c in t.calls:
            if c.name in LOOP_TOOLS:
                k = (c.name, c.args_str)
                flag |= k in seen
                seen.add(k)
            if c.name == "search_replace" and c.args:
                blocks = SR.findall(c.args.get("content") or "")
                flag |= bool(blocks) and all(a == b for a, b in blocks)
        if flag:
            bad.append(t.index)
    return bad


def naming_only(sc: dict) -> bool:
    why = sc.get("why") or ""
    if sc["task_id"] == NCM_TASK:
        return why.strip() == NCM_WHY
    if sc["task_id"] == WCX_TASK and why.startswith("emitted records differ"):
        m = DIFF.search(why)
        if not m:
            return False
        missing, unexpected = ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2))

        def strip(s: str) -> str:
            return re.sub(r"chr_plots=\[[^\]]*\] ?", "", s)

        return (
            len(missing) == len(unexpected)
            and sorted(map(strip, missing)) == sorted(map(strip, unexpected))
            and all("genome_plot=genome_wide.png" in u for u in unexpected)
        )
    return False


def clean_message(m: dict) -> dict:
    if m["role"] == "assistant":
        out = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("tool_calls"):
            out["tool_calls"] = [
                {
                    "type": "function",
                    "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]},
                }
                for c in m["tool_calls"]
            ]
        return out
    return {"role": m["role"], "content": m["content"]}


def strip_call_text(messages: list[dict]) -> tuple[list[dict], int]:
    out, n = [], 0
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls") and m.get("content"):
            m = {**m, "content": ""}
            n += 1
        out.append(m)
    return out, n


def load_run(run_dir: Path) -> tuple[list[dict], dict, str]:
    rows = [json.loads(ln) for ln in (run_dir / "trajectories.jsonl").read_text().splitlines() if ln.strip()]
    scores = {}
    for ln in (run_dir / "scores.jsonl").read_text().splitlines():
        if ln.strip():
            s = json.loads(ln)
            scores[(s["task_id"], s["seed"])] = s
    temperature = str(float(json.loads((run_dir / "config.json").read_text())["temperature"]))
    return rows, scores, temperature


def drop_reason(m: dict, sc: dict, turns: list[Turn], masked: list[int], ends_failing: bool) -> str | None:
    st = m.get("stats", {})
    if m.get("status") != "final":
        return "status %s (%s)" % (m.get("status"), str(m.get("error") or "")[:60])
    if m.get("final_has_tool_call_text"):
        return "tool-call text in final message"
    if st.get("invalid_json_args") or st.get("unknown_tools"):
        return "invalid arguments or unknown tools"
    if len(turns) - 1 in masked:
        return "final turn would be masked"
    if ends_failing:
        return "a lint or stub check still fails at the end"
    if (sc.get("lint") or {}).get("errors"):
        return "scorer lint errors"
    return None


def kind_label(kind: str, k: int) -> str:
    return kind if kind != "workflow" else ("workflow k0" if k == 0 else "workflow k>0")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, nargs="+", required=True, help="run_eval.py run output folders")
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    a = ap.parse_args(argv)
    cands, infos = collections.defaultdict(list), []
    for run_dir in a.run:
        run = run_dir.name
        rows, scores, temp = load_run(run_dir)
        for row in rows:
            m = row["meta"]
            sc = scores[(m["task_id"], m["seed"])]
            manual = not sc["correct"] and naming_only(sc)
            if not (sc["correct"] or manual):
                continue
            turns = parse_turns(row["messages"])
            masked_fix, masked_loop = fix_turns(turns), loop_turns(turns)
            masked = sorted(set(masked_fix) | set(masked_loop))
            last = {}
            for t in turns:
                for c in t.calls:
                    if c.is_check:
                        last[c.check_key()] = c
            ends_failing = any(c.failed_check for c in last.values())
            info = {
                "run": run,
                "temperature": temp,
                "task_id": m["task_id"],
                "seed": m["seed"],
                "kind": m["kind"],
                "k": m["k"],
                "manual_stub_naming": manual,
                "full_pass": bool(sc.get("full_pass")),
                "score": sc.get("score"),
                "turns": len(turns),
                "masked": masked,
                "masked_fix": masked_fix,
                "masked_loop": masked_loop,
                "ends_with_failing_check": ends_failing,
            }
            reason = drop_reason(m, sc, turns, masked, ends_failing)
            if reason:
                infos.append({**info, "decision": "dropped", "reason": reason})
                continue
            msgs, n_text = strip_call_text([clean_message(x) for x in row["messages"]])
            meta = {
                "source": "rs_ckpt66",
                "run": run,
                "temperature": temp,
                "task_id": m["task_id"],
                "kind": m["kind"],
                "item": m["item"],
                "hidden": m["hidden"],
                "k": m["k"],
                "seed": m["seed"],
                "score": sc.get("score"),
                "full_pass": bool(sc.get("full_pass")),
                "manual_stub_naming": manual,
                "masked_fix": masked_fix,
                "masked_loop": masked_loop,
                "stripped_call_text": n_text,
                "assistant_turns": len(turns),
                "episode_dir": str(run_dir / "episodes"),
                "episode": row["id"],
                "system_prompt_sha256": m.get("system_prompt_sha256"),
                "corpus_commit": m.get("corpus_commit"),
            }
            out = {
                "id": "rs:%s:%s:s%d" % (temp, m["task_id"], m["seed"]),
                "messages": msgs,
                "tools": row["tools"],
                "masked_assistant_turns": masked,
                "meta": meta,
            }
            check_row(out)
            cands[m["task_id"]].append((out, info))
    chosen = []
    for lst in cands.values():
        lst.sort(
            key=lambda x: (not x[1]["full_pass"], x[1]["turns"], len(x[1]["masked"]), x[1]["temperature"], x[1]["seed"])
        )
        for i, (out, info) in enumerate(lst):
            infos.append({**info, "decision": "selected" if i < ROWS_PER_TASK else "eligible, over the cap"})
            if i < ROWS_PER_TASK:
                chosen.append(out)
    chosen.sort(key=lambda r: r["id"])
    a.out.mkdir(parents=True, exist_ok=True)
    rows_path = a.out / "rs_rows.jsonl"
    with open(rows_path, "w", encoding="utf-8") as fh:
        for r in chosen:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sel = [i for i in infos if i["decision"] == "selected"]
    summary = {
        "rows": len(chosen),
        "tasks": len({i["task_id"] for i in sel}),
        "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest()[:16],
        "by_kind": dict(collections.Counter(kind_label(i["kind"], i["k"]) for i in sel)),
        "tasks_by_kind": dict(
            sorted(
                collections.Counter(
                    kind_label(k, kk) for _, k, kk in {(i["task_id"], i["kind"], i["k"]) for i in sel}
                ).items()
            )
        ),
        "by_temperature": dict(collections.Counter(i["temperature"] for i in sel)),
        "full_pass": sum(i["full_pass"] for i in sel),
        "manual_stub_naming": sum(i["manual_stub_naming"] for i in sel),
        "with_masked_turns": sum(bool(i["masked"]) for i in sel),
        "masked_turns": sum(len(i["masked"]) for i in sel),
        "assistant_turns": sum(i["turns"] for i in sel),
        "masked_by_reason": {
            "fix": sum(len(i["masked_fix"]) for i in sel),
            "loop/no-op": sum(len(i["masked_loop"]) for i in sel),
        },
        "ends_with_failing_check": sum(i["ends_with_failing_check"] for i in sel),
        "eligible_episodes": sum(i["decision"] != "dropped" for i in infos),
        "dropped": dict(collections.Counter(i["reason"].split(" (")[0] for i in infos if i["decision"] == "dropped")),
    }
    (a.out / "rs_rows.report.json").write_text(json.dumps({"summary": summary, "episodes": infos}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
