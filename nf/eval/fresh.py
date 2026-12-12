#!/usr/bin/env python3
"""Fresh eval items: tasks the 109-task eval does not use, on its held-out workflows (standard library only).

A fresh task is a workflow task with one or two hideable modules hidden (any choice but the eval's own), or a
pipeline task with its workflow hidden and zero to two modules hidden. Only the split's held-out (val) workflows and
modules are drawn, so no fresh task's code is in a training row. Each request is rendered from task cards
(data/cards/) with the templates the eval's requests were rendered with, without the LLM rewording those then had:
fresh requests are plainer than the eval's. Rendering reads the pinned corpus (NF_SFT_CORPUS, as run_eval.py).

    python3 -I fresh.py draw --seed 1 --n 32 --out fresh.jsonl      # a seeded sample, spread over kinds
    python3 -I fresh.py draw --all --out fresh.jsonl                 # every fresh task
    python3 -I run_eval.py gold --tasks fresh.jsonl --out out/gold-fresh   # each one's reference must score 100
    python3 judge.py --model ... --tasks fresh.jsonl --out ...       # score a model on them
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C  # noqa: E402
import tasks as T  # noqa: E402
import workspace as agent_ws  # noqa: E402  (agent_env/workspace.py)
from registry import INCLUDE_RE, MODULES_REL, resolve_include  # noqa: E402  (agent_env/registry.py)

CARDS = C.DATA / "cards"
# The card fields the renderer reads; `cards` copies only these (the card authors' verdict notes stay out).
CARD_FIELDS = ("item", "kind", "exclude", "tool", "pin", "summary", "inputs", "outputs", "command", "facts", "steps")
CARD_FIELDS_PIPELINE = ("pipeline",)
DETAIL_VISIBLE_SHARE = 0.3  # share of requests that also detail one visible module, so details don't reveal hiding
OPENING_WORDS = ("for", "when", "given", "with", "from", "in", "on", "after", "using", "per", "once", "if")
MAX_HIDDEN = 2  # as in training and the eval


def card_path(item: str, cards: Path = CARDS) -> Path:
    return cards / ("%s.json" % item.replace("/", "__"))


def card(item: str) -> dict:
    return json.loads(card_path(item).read_text())


def has_card(item: str) -> bool:
    return card_path(item).is_file()


def direct_includes(workflow: str) -> list[str]:
    """The corpus paths a workflow's main.nf includes, in file order."""
    text = (C.CORPUS / MODULES_REL / workflow / "main.nf").read_text()
    return [resolve_include(workflow, m.group("path")) for m in INCLUDE_RE.finditer(text)]


def load_entries() -> dict[str, dict]:
    """The registry index by corpus path."""
    return {e["path"]: e for e in (json.loads(ln) for ln in C.INDEX.read_text().splitlines() if ln.strip())}


def _bullets(rows: list) -> str:
    return "\n".join("- %s: %s" % (r["name"], r["text"]) if isinstance(r, dict) else "- %s" % r for r in rows)


def _lower_first(s: str) -> str:
    return s[0].lower() + s[1:]


def _opens_with_clause(summary: str) -> bool:
    """True when the summary starts with a clause ("For each sample, ..."), not a verb."""
    return summary.split(" ", 1)[0].lower().strip(",") in OPENING_WORDS


def _tool_detail(item: str) -> str:
    c = card(item)
    out = ["%s (%s): %s" % (c["tool"], c["pin"], c["summary"])]
    if c["inputs"]:
        out.append("  Inputs: " + "; ".join("%s (%s)" % (r["name"], r["text"]) for r in c["inputs"]) + ".")
    out.append("  Outputs: " + "; ".join("%s (%s)" % (r["name"], r["text"]) for r in c["outputs"]) + ".")
    out.append("  Command: %s" % c["command"])
    out += ["  %s" % f for f in c["facts"]]
    return "\n".join(out)


def _details_block(workflow: str, hidden: tuple[str, ...], rng: random.Random, entries: dict) -> str:
    """Tool details for the hidden modules, plus sometimes one visible module, each once, in workflow order."""
    mods = list(dict.fromkeys(m for m in direct_includes(workflow) if entries[m]["kind"] != "workflow"))
    shown = [m for m in mods if m in hidden]
    visible = [m for m in mods if m not in hidden and has_card(m)]
    if visible and rng.random() < DETAIL_VISIBLE_SHARE:
        shown.append(rng.choice(visible))
    shown = [m for m in mods if m in shown]
    if not shown:
        return ""
    return "Details for some of the tools:\n" + "\n".join(_tool_detail(m) for m in shown)


def render(kind: str, item: str, hidden: tuple[str, ...], seed: int, entries: dict) -> str:
    """The orchestrator's request for one task, from the cards (the eval's render templates, no rewording)."""
    rng = random.Random("%s|%s|%s|%d" % (kind, item, ",".join(hidden), seed))
    c = card(item)
    if c.get("exclude"):
        raise ValueError("%s is excluded: %s" % (item, c["exclude"]))
    parts = []
    if kind == "module":
        parts.append("I need a module that runs %s: %s" % (c["tool"], _lower_first(c["summary"])))
        parts.append("Pin the tool as %s." % c["pin"])
        if c["inputs"]:
            parts.append("Inputs:\n" + _bullets(c["inputs"]))
        parts.append("Outputs:\n" + _bullets(c["outputs"]))
        parts.append("Command: %s" % c["command"])
        if c["facts"]:
            parts.append("Also:\n" + _bullets(c["facts"]))
        parts.append(
            "Name the process `%s` and write it to `modules/local/%s/` in the current directory."
            % (item.replace("/", "_").upper(), item)
        )
    elif kind == "workflow":
        if _opens_with_clause(c["summary"]):
            parts.append("I need a reusable workflow. %s" % c["summary"])
        else:
            parts.append("I need a reusable workflow: %s" % _lower_first(c["summary"]))
        parts.append("Steps:\n" + _bullets(c["steps"]))
        parts.append("Inputs, in this order:\n" + _bullets(c["inputs"]))
        parts.append("Outputs:\n" + _bullets(c["outputs"]))
        if c["facts"]:
            parts.append("Also:\n" + _bullets(c["facts"]))
        d = _details_block(item, hidden, rng, entries)
        if d:
            parts.append(d)
        parts.append(
            "Name the workflow `%s` and write it to `modules/local/%s/` in the current directory."
            % (item.upper(), item)
        )
    elif kind in ("pipeline_registry", "pipeline_hidden"):
        p = c["pipeline"]
        if p is None:
            raise ValueError("%s has no pipeline" % item)
        what = (
            "What it should do: %s" % c["summary"]
            if _opens_with_clause(c["summary"])
            else "It should %s" % _lower_first(c["summary"])
        )
        parts.append(
            "Build me a pipeline that I can run with `nextflow run main.nf -params-file params.yaml`; the params file "
            "and its input files are in the current directory. " + what
        )
        parts.append("Steps:\n" + _bullets(c["steps"]))
        facts = list(dict.fromkeys(c["facts"] + p.get("facts", [])))
        if facts:
            parts.append("Also:\n" + _bullets(facts))
        parts.append("Outputs:\n" + _bullets(p["published"]))
        parts.append("What the published results hold:\n" + _bullets(c["outputs"]))
        d = _details_block(item, hidden, rng, entries)
        if d:
            parts.append(d)
    else:
        raise ValueError("unknown kind %r" % kind)
    return "\n\n".join(parts)


def candidates(split: dict, entries: dict) -> list[tuple[str, str, tuple[str, ...]]]:
    """Every fresh (kind, workflow, hidden): held-out workflows, hidden modules with a card, valid workspaces, and
    none of the eval's own tasks."""
    used = {(k, i, tuple(sorted(h))) for k, i, h in T.default_val_specs(split)}
    out = []
    for w in split["workflows"]["val"]:
        if not has_card(w):
            continue
        hideable = sorted(m for m in split["hideable_all"].get(w, []) if has_card(m))
        draws = [()] + [tuple(c) for r in range(1, MAX_HIDDEN + 1) for c in itertools.combinations(hideable, r)]
        kinds = ["workflow"] + (["pipeline_hidden"] if card(w).get("pipeline") else [])
        for kind, hidden in itertools.product(kinds, draws):
            if kind == "workflow" and not hidden:
                continue  # workflow k0 is an eval task already (one per workflow)
            spec = (kind, w, hidden)
            if spec in used:
                continue
            try:
                agent_ws.validate(agent_ws.TaskSpec(*spec), entries)
            except ValueError:
                continue
            out.append(spec)
    return out


def draw(cands: list, n: int | None, seed: int) -> list:
    """`n` tasks spread evenly over the kinds and hidden counts (all of them with n=None), in a seeded order."""
    rng = random.Random("fresh|%d" % seed)
    groups: dict[tuple[str, int], list] = {}
    for c in cands:
        groups.setdefault((c[0], len(c[2])), []).append(c)
    for g in groups.values():
        rng.shuffle(g)
    order = [c for row in itertools.zip_longest(*(groups[k] for k in sorted(groups))) for c in row if c is not None]
    return order if n is None else order[:n]


def cmd_draw(a) -> int:
    split = T.load_split()
    entries = load_entries()
    picked = draw(candidates(split, entries), None if a.all else a.n, a.seed)
    with open(a.out, "w") as fh:
        for kind, item, hidden in picked:
            fh.write(
                json.dumps(
                    {
                        "kind": kind,
                        "item": item,
                        "hidden": list(hidden),
                        "request": render(kind, item, hidden, a.seed, entries),
                        "request_source": "fresh:seed=%d" % a.seed,
                        "meta": {"fresh_seed": a.seed},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print("%d fresh tasks -> %s" % (len(picked), a.out))
    return 0


def cmd_cards(a) -> int:
    """Copy the cards the held-out items need from a card folder, keeping only the fields the renderer reads: each
    held-out workflow and module, and every module a held-out workflow includes (hidden ones are detailed, and a
    visible one sometimes is)."""
    split = T.load_split()
    entries = load_entries()
    items = set(split["workflows"]["val"]) | set(split["modules"]["val"])
    items |= {m for w in split["workflows"]["val"] for m in direct_includes(w) if entries[m]["kind"] != "workflow"}
    a.dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for item in sorted(items):
        src = card_path(item, a.source)
        if not src.is_file():
            continue
        c = json.loads(src.read_text())
        keep = CARD_FIELDS + (CARD_FIELDS_PIPELINE if c.get("kind") != "module" else ())
        out = {k: c[k] for k in keep if k in c}
        card_path(item, a.dest).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        n += 1
    print("%d of %d cards copied to %s" % (n, len(items), a.dest))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw", help="write fresh tasks (JSONL, for run_eval.py/judge.py --tasks)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--n", type=int, default=32)
    d.add_argument("--all", action="store_true", help="every fresh task, not a sample")
    d.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("cards", help="refresh data/cards/ from a folder of task cards")
    c.add_argument("--source", type=Path, required=True)
    c.add_argument("--dest", type=Path, default=CARDS)
    a = ap.parse_args(argv)
    if not os.path.isdir(C.CORPUS):
        raise SystemExit("no corpus at %s: run fetch_corpus.py or set NF_SFT_CORPUS" % C.CORPUS)
    return cmd_cards(a) if a.cmd == "cards" else cmd_draw(a)


if __name__ == "__main__":
    sys.exit(main())
