#!/usr/bin/env python3
"""Deterministic, token-free scoring of one episode (step 13). Runs in the judges' rerun: Nextflow 26.10.7 and
the pinned corpus, no model, no network.

The final workspace is rebuilt from scratch: a fresh workspace for the task (same hidden modules), then every file
the model wrote outside `modules/nf-core/` (edits to the registry are discarded and reported), then its deletions.
The model's own `tests/` are removed: we never grade with the model's own tests (plan section 7, self-grading guard).

OUTPUT CORRECTNESS FIRST (repo AGENTS.md rule 4): the score is 0 unless the required run succeeds and its outputs
equal gold's: nothing missing, nothing unexpected, nothing different.
- module / workflow task: the corpus's hand-written harness entry for the target (`tests/<path>/main.nf` with its
  fixtures, include rewritten to `modules/local/`, exactly what gold uses) is stub-run against the candidate.
  Compared: the lines it prints (`.view` of every emitted record: ids, field names, file names), as a sorted
  multiset with absolute directories stripped.
- pipeline task: `nextflow run main.nf -params-file params.yaml -stub` in the workspace (the corpus's params file and
  fixtures). Compared: the published files, as relative paths and content (sha256; gzip compared decompressed;
  absolute directories stripped from text).
- Gold is run in the same harness, twice; a published file whose content differs between the two gold runs is
  compared by path only. A task whose gold fails is reported `unscorable`, never counted.
- The comparison above is the `strict` gate (NF_EVAL_GATE=strict). The default `tolerant` gate (prompt v10 lets the model
  choose which optional outputs its stubs create) also runs gold with the stubs of the modules the model writes
  extended to remove (`min`) or create (`max`) every optional output, and then: printed records match gold's
  one-to-one, equal except at token positions a variant changes (`min`: gold's value or the absent one; `max` only:
  any value); a pipeline must publish every path the `min` run publishes, may publish others only where the `max`
  run does, and the content of files gold publishes from a stub the model writes is not compared
  (`compare_tolerant`). In the test of a module the model writes, a field gold declares with a glob name also takes
  other file names that fit that glob (`glob_outputs`, `name_patterns`).
Only then do the other checks add credit (100 in all):
- correct outputs                                   50
- lint: no errors 10, and no warnings 5            15   (every .nf/.config the model wrote, outside tests/)
- convention gate                                   15   x share of written files that pass: a process module
  passes the corpus's `convention_check.check` (checkers/) and has `nextflow.enable.types = true`; a workflow file or
  launcher passes the corpus's `layout` rule order (checkers/layout_rules.py),
  with the licence rule waived (the nf-core copyright header is stripped from every target, plan section 11);
  and any written .nf file fails if it breaks one of the system prompt's rules checked here (`task.ext`, `topic:`, `when:`,
  `conda` and `container` in one process; `prompt_rule_fails`)
- reuse                                             10   = 4 x [no `process` in a workflow file or the launcher]
                                                         + 3 x share of the gold's registry includes the model included
                                                         + 3 x [every process it defines is one gold writes, i.e. a hidden module]
- interface                                         10   x share of the modules gold writes (hidden modules, or the
  module task's target) whose written process has the reference record fields: input names and types, output
  names and optionality (order reported, not scored)
A tier with nothing to judge (no hidden module, a module task's reuse) gets its points.
Diagnostics, never scored: the hidden modules' own harnesses, the hidden workflow's harness in pipeline_hidden
tasks, field order, a pipeline's `Outputs:` summary lines, registry edits.

usage:
    python3 -I nf/eval/score.py episode EPISODE_DIR [--refs DIR]       # rescore a saved episode (row.json + files/)
    python3 -I nf/eval/score.py gold TASK_ID [...] [--refs DIR]        # gold must score 100
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C  # noqa: E402
from tasks import EvalTask, val_tasks  # noqa: E402

import workspace as agent_ws  # noqa: E402  (agent_env)
from gold import gold_files, write_gold  # noqa: E402
from registry import INCLUDE_RE, WORKSPACE_REGISTRY, _record_fields, _ws  # noqa: E402

if str(C.CHECKERS_DIR) not in sys.path:
    sys.path.insert(0, str(C.CHECKERS_DIR))
import convention_check  # noqa: E402  (checkers/, the corpus's checker)
import layout_rules  # noqa: E402  (checkers/, the corpus's verify_workflow.layout)

LOCAL = agent_ws.LOCAL
POINTS = {"correct": 50, "lint_errors": 10, "lint_warnings": 5, "convention": 15, "reuse": 10, "interface": 10}
REUSE_SPLIT = {"no_process_in_workflow": 4, "include_share": 3, "writes_only_hidden": 3}
WAIVED_LICENCE = "// licence header waived by the eval (plan section 11 strips it from every target)\n"
REF_VERSION = 5  # bump when the gold-reference format or comparison changes (5: glob_outputs)
# The output gate: `tolerant` (default since 12-11, the user's yes) = optional outputs of the modules the model writes
# are free (prompt v10, see `compare_tolerant`); `strict` = candidate's records / published files equal gold's (the
# rule before 12-11).
GATES = ("strict", "tolerant")
GATE = os.environ.get("NF_EVAL_GATE", "tolerant")
if GATE not in GATES:
    raise SystemExit("NF_EVAL_GATE must be one of %s, not %r" % (GATES, GATE))

_PROCESS_RE = re.compile(r"^[ \t]*process\s+(\w+)\s*\{", re.M)
_WORKFLOW_RE = re.compile(r"^[ \t]*workflow\s*(\w*)\s*\{", re.M)
_SECTION_RE = re.compile(r"^[ \t]*(input|output|stage|script|stub|exec|shell|when|topic):[ \t]*$", re.M)
_TYPED_RE = re.compile(r"^\s*nextflow\.enable\.types\s*=\s*true", re.M)


# ----------------------------------------------------------------------------- small parsers


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return "\n".join(re.sub(r"(^|\s)//.*$", "", ln) for ln in text.splitlines())


def processes(text: str) -> list[str]:
    return _PROCESS_RE.findall(strip_comments(text))


# System-prompt rules that convention_check does not cover, added to the convention tier 12-10 (user's
# yes): "Never `task.ext`, `versions.yml`, `topic:` or `when:`", and a `container` line only for a tool with no conda
# package. `versions.yml` is already convention_check's. Comments are ignored; `ext = 'txt'` (a variable, 7 corpus
# modules) is not the `ext` directive. Gold never trips them: 0 hits outside comments in the 2,040 modules, 116
# workflows and their pipelines at b852de393.
_PROMPT_RULES = (
    ("task-ext", re.compile(r"\btask\.ext\b|^[ \t]*ext[ \t]+\w+[ \t]*:", re.M)),
    ("topic", re.compile(r"\btopic[ \t]*:", re.M)),
    ("when", re.compile(r"^[ \t]*when[ \t]*:", re.M)),
)
_CONDA_RE = re.compile(r"^[ \t]*conda\b", re.M)
_CONTAINER_RE = re.compile(r"^[ \t]*container\b", re.M)


def prompt_rule_fails(text: str) -> list[str]:
    """The prompt rules above that a written .nf file breaks; `conda-and-container` is judged per process."""
    code = strip_comments(text)
    fails = [name for name, rx in _PROMPT_RULES if rx.search(code)]
    starts = [m.start() for m in _PROCESS_RE.finditer(code)] + [m.start() for m in _WORKFLOW_RE.finditer(code)]
    for m in _PROCESS_RE.finditer(code):
        end = min([s for s in starts if s > m.start()] + [len(code)])
        body = code[m.start() : end]
        if _CONDA_RE.search(body) and _CONTAINER_RE.search(body):
            fails.append("conda-and-container")
            break
    return fails


def workflows(text: str) -> list[str]:
    """Workflow names defined in a file ('' for the entry workflow)."""
    return _WORKFLOW_RE.findall(strip_comments(text))


def process_interface(text: str, name: str) -> dict | None:
    """Input record fields [(name, type)] and output record fields [(name, optional)] of `process name`, read
    leniently (any indentation; the block ends at the next `}` in column 0)."""
    m = re.search(r"^[ \t]*process\s+%s\s*\{" % re.escape(name), text, re.M)
    if not m:
        return None
    end = re.compile(r"^\}", re.M).search(text, m.end())
    body = text[m.end() : end.start() if end else len(text)]
    hits = list(_SECTION_RE.finditer(body))
    sections: dict[str, str] = {}
    for k, h in enumerate(hits):
        stop = hits[k + 1].start() if k + 1 < len(hits) else len(body)
        sections.setdefault(h.group(1), body[h.end() : stop])
    out = {"input": [], "output": []}
    try:
        for f in (_record_fields(sections["input"]) or []) if "input" in sections else []:
            fm = re.match(r"^(\w+)\s*:\s*(.+)$", f, re.S)
            out["input"].append([fm.group(1), _ws(fm.group(2))] if fm else [f, "?"])
        for f in (_record_fields(sections["output"]) or []) if "output" in sections else []:
            fm = re.match(r"^(\w+)\s*:\s*(.+)$", f, re.S)
            if not fm:
                out["output"].append([f, None])
                continue
            expr = _ws(fm.group(2))
            optional = bool(re.search(r"optional\s*:\s*true", expr) or re.search(r":\s*null$", expr))
            out["output"].append([fm.group(1), optional])
    except (ValueError, AttributeError):
        return {"input": None, "output": None}
    return out


def includes(text: str, file_rel: str) -> list[str]:
    """Workspace-relative directories that a file at `file_rel` includes."""
    out = []
    base = os.path.dirname(file_rel)
    for m in INCLUDE_RE.finditer(strip_comments(text)):
        p = os.path.normpath(os.path.join(base, m.group("path")))
        for suf in ("/main.nf", "/main"):
            if p.endswith(suf):
                p = p[: -len(suf)]
        if p.endswith(".nf"):
            p = p[:-3]
        out.append(p)
    return out


def registry_path(ws_dir: str) -> str | None:
    prefix = WORKSPACE_REGISTRY + "/"
    return ws_dir[len(prefix) :] if ws_dir.startswith(prefix) else None


def _digest(rel: str, b: bytes) -> str:
    if b[:2] == b"\x1f\x8b":
        try:
            b = gzip.decompress(b)
        except Exception:  # noqa: BLE001 - a truncated or fake gzip is compared as bytes
            pass
    try:
        b = C._ABS_DIRS.sub("", b.decode("utf-8")).encode("utf-8")
    except UnicodeDecodeError:
        pass
    return hashlib.sha256(b).hexdigest()


# ----------------------------------------------------------------------------- run targets


def run_target(
    root: Path,
    target: str,
    scratch: Path,
    *,
    real_config: Path | None = None,
    timeout: int = C.RUN_TIMEOUT_S,
    normalize: Callable[[str, bytes], bytes] | None = None,
) -> dict:
    """`pipeline`: the launcher with params.yaml; `tests/<path>`: a harness entry, from its folder. `real_config`
    makes the pipeline run real (`eval_common.nextflow_run`); `normalize(rel, bytes)` replaces a published file's
    bytes before its digest."""
    if target == "pipeline":
        r = C.nextflow_run(
            root, ["-params-file", "params.yaml"], scratch_parent=scratch, real_config=real_config, timeout=timeout
        )
    else:
        if not (root / target / "main.nf").is_file():
            return {"ok": False, "lines": [], "files": {}, "error": "no %s/main.nf" % target}
        r = C.nextflow_run(root / target, [], scratch_parent=scratch)
    err = ""
    if not r.ok:
        tail = [ln for ln in (r.stdout + "\n" + r.stderr).splitlines() if ln.strip()]
        if real_config is not None and "Command error:" in tail:  # a real run's cause: the task's stderr
            i = tail.index("Command error:")
            tail = tail[i + 1 : next((k for k in range(i, len(tail)) if tail[k].startswith("Work dir:")), len(tail))]
        err = " | ".join(C._ABS_DIRS.sub("", ln) for ln in tail[-6:])[:800]
    return {
        "ok": r.ok,
        "lines": C.view_lines(r.stdout),
        "files": {rel: _digest(rel, normalize(rel, b) if normalize else b) for rel, b in sorted(r.results.items())},
        "error": err,
        "sources": dict(sorted(r.sources.items())),
    }


# ----------------------------------------------------------------------------- stub variants of gold (tolerant gate)

_FILE_CALL_RE = re.compile(r"""\b(?:file|files)\(\s*(?:(["'])(.*?)\1|(\w+))([^()]*)\)""")
_OPTIONAL_RE = re.compile(r"\boptional\s*:\s*true\b")
_DIR_TYPE_RE = re.compile(r"""\btype\s*:\s*['"]dir['"]""")
_TRIPLE_RE = re.compile(r'"""(.*?)"""', re.S)
_ALT_RE = re.compile(r"(?<!\$)\{([^{}]*?),[^{}]*\}")
_OUTPUT_FILE_RE = re.compile(r"""\b(\w+)\s*:\s*(files?)\(\s*(["'])(.*?)\3""")
_INTERP_RE = re.compile(r"\$\{[^{}]*\}")
OPT = "OPT"  # stands for a glob's `*` in the placeholders the `max` variant creates


def _process_sections(text: str) -> list[tuple[str, dict[str, tuple[int, int]]]]:
    """(process name, {section: (start, end)}) for each process, read as `process_interface` reads it."""
    out = []
    for m in _PROCESS_RE.finditer(text):
        end = re.compile(r"^\}", re.M).search(text, m.end())
        stop = end.start() if end else len(text)
        hits = list(_SECTION_RE.finditer(text, m.end(), stop))
        secs: dict[str, tuple[int, int]] = {}
        for k, h in enumerate(hits):
            secs.setdefault(h.group(1), (h.end(), hits[k + 1].start() if k + 1 < len(hits) else stop))
        out.append((m.group(1), secs))
    return out


def optional_outputs(output_section: str) -> list[tuple[str, bool]]:
    """(file pattern as written, is a directory) of every `file(...)`/`files(...)` declared `optional: true`; a
    bare variable becomes `${name}`."""
    out = []
    for m in _FILE_CALL_RE.finditer(output_section):
        if _OPTIONAL_RE.search(m.group(4)):
            pat = m.group(2) if m.group(1) else "${%s}" % m.group(3)
            out.append((pat, bool(_DIR_TYPE_RE.search(m.group(4))) or pat.endswith("/")))
    return out


def glob_outputs(text: str) -> dict[str, list[str]]:
    """Output field -> [`file` or `files`, last path component of its pattern] for each field a module declares
    with a glob name: that component has a `*`, `?` or `{a,b}` and a literal character besides `${...}` and
    wildcards (a bare wildcard can't tell a file from a folder)."""
    out = {}
    for _name, secs in _process_sections(text):
        if "output" not in secs:
            continue
        for m in _OUTPUT_FILE_RE.finditer(text, *secs["output"]):
            last = m.group(4).rsplit("/", 1)[-1]
            bare = _INTERP_RE.sub("", last)
            if (re.search(r"[*?]", bare) or _ALT_RE.search(bare)) and re.sub(r"[*?]", "", bare):
                out[m.group(1)] = [m.group(2), last]
    return out


def _concrete(pat: str) -> str:
    return _ALT_RE.sub(r"\1", pat).replace("**", OPT).replace("*", OPT).rstrip("/")


def stub_variant(text: str, mode: str) -> tuple[str, int]:
    """Gold module text with every stub script string extended. `min`: also remove each optional output's files
    (`rm -rf <pattern>`). `max`: also create each optional output the stub did not create (a glob's `*` becomes
    `OPT`, `{a,b}` becomes `a`; `mkdir -p` for a directory). Returns (text, number of strings extended)."""
    edits = []
    for _name, secs in _process_sections(text):
        if "output" not in secs or "stub" not in secs:
            continue
        pats = optional_outputs(text[secs["output"][0] : secs["output"][1]])
        if not pats:
            continue
        if mode == "min":
            lines = ["rm -rf %s" % p for p, _ in pats]
        else:
            lines = []
            for p, is_dir in pats:
                c = _concrete(p)
                make = "mkdir -p %s" % c if is_dir else 'mkdir -p "\\$(dirname %s)" && touch %s' % (c, c)
                lines.append("ls -d %s 2>/dev/null | grep -q . || { %s; }" % (p, make))
        add = "".join("\n    %s" % ln for ln in lines) + "\n    "
        for m in _TRIPLE_RE.finditer(text, *secs["stub"]):
            edits.append((m.start(), m.end(), '"""%s%s"""' % (m.group(1).rstrip(), add)))
    for s, e, new in sorted(edits, reverse=True):
        text = text[:s] + new + text[e:]
    return text, len(edits)


# ----------------------------------------------------------------------------- comparison


def line_tokens(line: str) -> list[str]:
    """A printed line split on spaces outside brackets (`a=[x, y]` stays one token)."""
    out, cur, depth = [], "", 0
    for ch in line:
        if ch in "[({":
            depth += 1
        elif ch in "])}":
            depth = max(0, depth - 1)
        if ch == " " and depth == 0:
            if cur:
                out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur:
        out.append(cur)
    return out


def _pair_lines(gold: list[list[str]], var: list[list[str]]) -> list[list[str]] | None:
    """For each gold line, the variant line with the same token count that shares most tokens with it; None when
    the variant printed another number of lines or a line has no partner."""
    if len(gold) != len(var):
        return None
    used: set[int] = set()
    out = []
    for g in gold:
        best = None
        for j, v in enumerate(var):
            if j in used or len(v) != len(g):
                continue
            sc = sum(a == b for a, b in zip(g, v))
            if best is None or sc > best[0]:
                best = (sc, j)
        if best is None:
            return None
        used.add(best[1])
        out.append(var[best[1]])
    return out


def optional_slots(ref: dict) -> tuple[list[dict[int, list[str] | None]], dict]:
    """Per gold line: token position -> the values accepted there, or None for any value. A position is optional
    when a stub variant of gold changes it: `min` (gold's stub creates that optional output) -> gold's value or the
    `min` value (null, [], 0); `max` only (gold's stub doesn't create it) -> any value. Also notes per variant."""
    gold = [line_tokens(ln) for ln in ref["lines"]]
    slots: list[dict[int, list[str] | None]] = [{} for _ in gold]
    notes = {}
    for mode in ("min", "max"):
        v = ref.get("variants", {}).get(mode)
        if v is None:
            continue
        if not v["ok"]:
            notes[mode] = "gold fails with this variant: no tolerance from it"
            continue
        pairs = _pair_lines(gold, [line_tokens(ln) for ln in v["lines"]])
        if pairs is None:
            notes[mode] = "variant prints other records: no tolerance from it"
            continue
        for i, (g, t) in enumerate(zip(gold, pairs)):
            for j, (a, b) in enumerate(zip(g, t)):
                if a != b:
                    if mode == "min":
                        slots[i][j] = sorted({a, b})
                    elif j not in slots[i]:
                        slots[i][j] = None
    return slots, notes


def name_patterns(globs: dict[str, list[str]], request: str) -> dict[str, dict]:
    """Per glob output field of gold's module (`glob_outputs`): its kind, the name patterns a file name may fit
    (`${...}` read as `*`, `{a,b}` expanded) and whether a request line naming the field says "one or more"."""
    out = {}
    for field, (kind, last) in globs.items():
        pats, done = [_INTERP_RE.sub("*", last)], []
        while pats:
            p = pats.pop()
            m = _ALT_RE.search(p)
            if m:
                pats += [p[: m.start()] + alt + p[m.end() :] for alt in m.group(0)[1:-1].split(",")]
            else:
                done.append(p)
        lines = [ln for ln in request.splitlines() if "`%s`" % field in ln]
        out[field] = {
            "kind": kind,
            "patterns": sorted(done),
            "one_or_more": any("one or more" in ln for ln in lines),
        }
    return out


def _printed_names(value: str) -> list[str] | str | None:
    """A printed field value: a list of file names, one name, or None when absent (`null`, `[]`)."""
    if value in ("null", "[]"):
        return None
    if value.startswith("[") and value.endswith("]"):
        return [x.strip() for x in value[1:-1].split(",")]
    return value


def _pattern_field(cand: str, gold: str, patterns: dict[str, dict]) -> str | None:
    """The glob field under which a candidate token `field=value` fits gold's `field=value` by name pattern, else
    None. `file`: one name that fits; `files`: names that all fit, as many as gold's or, for "one or more", any
    number. An absent value on either side never fits here (the optional-output rule decides it)."""
    field, eq, want = gold.partition("=")
    rule = patterns.get(field) if eq else None
    if rule is None or not cand.startswith(field + "="):
        return None
    have, want = _printed_names(cand[len(field) + 1 :]), _printed_names(want)
    as_list = rule["kind"] == "files"
    if have is None or want is None or isinstance(have, list) != as_list or isinstance(want, list) != as_list:
        return None
    names = have if isinstance(have, list) else [have]
    fits = all(any(fnmatch.fnmatchcase(n, p) for p in rule["patterns"]) for n in names)
    if rule["kind"] == "files" and not rule["one_or_more"] and len(names) != len(want):
        return None
    return field if fits else None


def _slot_accepts(slot: dict, j: int, value: str) -> bool:
    return j in slot and (slot[j] is None or value in slot[j])


def _line_fits(cand: list[str], gold: list[str], slot: dict, patterns: dict[str, dict]) -> bool:
    if len(cand) != len(gold):
        return False
    for j, (x, y) in enumerate(zip(cand, gold)):
        if x != y and not _slot_accepts(slot, j, x) and not _pattern_field(x, y, patterns):
            return False
    return True


def _match(fits: list[list[int]], n_gold: int) -> dict[int, int]:
    """Maximum one-to-one matching candidate line -> gold line (Kuhn's algorithm)."""
    owner: dict[int, int] = {}

    def try_(c: int, seen: set[int]) -> bool:
        for g in fits[c]:
            if g in seen:
                continue
            seen.add(g)
            if g not in owner or try_(owner[g], seen):
                owner[g] = c
                return True
        return False

    for c in range(len(fits)):
        try_(c, set())
    return {c: g for g, c in owner.items()}


def _opt_glob(path: str) -> str:
    return re.sub(r"([\[\]?*])", r"[\1]", path).replace(OPT, "*")


def compare_tolerant(target: str, ref: dict, got: dict, request: str = "") -> dict:
    """The v10 gate: the model chooses which optional outputs its stubs create.
    - module / workflow: every gold record must be matched one-to-one by a candidate record and no candidate record
      be left over; tokens must be equal except at optional positions (`optional_slots`). In the test of a module
      the model writes, a field gold declares with a glob name may also hold other names that fit it
      (`_pattern_field`): the request gives outputs as globs, not the names a stub should create.
    - pipeline: gold's published paths that a `min` run still publishes are required; the others may be missing.
      An extra path is allowed only where the `max` run publishes one (`OPT` read as a wildcard). Content is
      compared as in the strict gate, except for files gold publishes from a task of a module the model writes
      (`stub_files`: the content is that stub's placeholder)."""
    if not got["ok"]:
        return {"pass": False, "why": "run failed: " + got.get("error", "")}
    var = ref.get("variants", {})
    if target == "pipeline":
        want, have = ref["files"], got["files"]
        mn, mx = var.get("min"), var.get("max")
        optional = sorted(set(want) - set(mn["files"])) if mn and mn["ok"] else []
        globs = [_opt_glob(p) for p in sorted(set(mx["files"]) - set(want))] if mx and mx["ok"] else []
        missing = sorted(set(want) - set(have) - set(optional))
        extra_all = sorted(set(have) - set(want))
        extra = [p for p in extra_all if not any(fnmatch.fnmatchcase(p, g) for g in globs)]
        skip = set(ref.get("unstable_files", [])) | set(ref.get("stub_files", []))
        both = set(want) & set(have)
        differ = sorted(p for p in both if p not in skip and want[p] != have[p])
        ok = not (missing or extra or differ)
        why = (
            ""
            if ok
            else "published files: missing %s, unexpected %s, different %s" % (missing[:5], extra[:5], differ[:5])
        )
        return {
            "pass": ok,
            "why": why,
            "missing": missing,
            "unexpected": extra,
            "different": differ,
            "optional_missing": sorted(set(optional) - set(have)),
            "optional_extra": sorted(set(extra_all) - set(extra)),
            "content_not_compared": sorted(both & set(ref.get("stub_files", []))),
            "variant_ok": {m: v["ok"] for m, v in var.items()},
        }
    slots, notes = optional_slots(ref)
    patterns = name_patterns(ref.get("glob_outputs", {}), request)
    gold = [line_tokens(ln) for ln in ref["lines"]]
    cand = [line_tokens(ln) for ln in got["lines"]]
    fits = [[i for i, g in enumerate(gold) if _line_fits(c, g, slots[i], {})] for c in cand]
    m = _match(fits, len(gold))
    if patterns and not len(m) == len(gold) == len(cand):  # name patterns only where the match fails without them
        fits = [[i for i, g in enumerate(gold) if _line_fits(c, g, slots[i], patterns)] for c in cand]
        m = _match(fits, len(gold))
    missing = sorted({ref["lines"][i] for i in set(range(len(gold))) - set(m.values())})
    extra = sorted({got["lines"][c] for c in set(range(len(cand))) - set(m)})
    ok = not missing and not extra
    tolerated = sorted(
        {
            "%s @%d" % (ref["lines"][g], j)
            for c, g in m.items()
            for j, (x, y) in enumerate(zip(cand[c], gold[g]))
            if x != y
        }
    )
    by_pattern = sorted(
        {
            _pattern_field(x, y, patterns)
            for c, g in m.items()
            for j, (x, y) in enumerate(zip(cand[c], gold[g]))
            if x != y and not _slot_accepts(slots[g], j, x)
        }
    )
    return {
        "pass": ok,
        "why": "" if ok else "emitted records differ: missing %s, unexpected %s" % (missing[:4], extra[:4]),
        "missing": missing,
        "unexpected": extra,
        "optional_positions": sum(len(s) for s in slots),
        "tolerated": tolerated[:20],
        "variant_notes": notes,
        "name_patterns": patterns,
        "matched_by_pattern": by_pattern,
    }


def compare(target: str, ref: dict, got: dict, gate: str | None = None, request: str = "") -> dict:
    """Candidate run vs gold's: the correctness rule. `strict`: equality (below); `tolerant`: `compare_tolerant`."""
    if (gate or GATE) == "tolerant":
        return compare_tolerant(target, ref, got, request)
    if not got["ok"]:
        return {"pass": False, "why": "run failed: " + got.get("error", "")}
    if target == "pipeline":
        want, have = set(ref["files"]), set(got["files"])
        missing, extra = sorted(want - have), sorted(have - want)
        differ = sorted(
            p for p in want & have if p not in ref.get("unstable_files", []) and ref["files"][p] != got["files"][p]
        )
        ok = not (missing or extra or differ)
        why = (
            ""
            if ok
            else "published files: missing %s, unexpected %s, different %s" % (missing[:5], extra[:5], differ[:5])
        )
        return {"pass": ok, "why": why, "missing": missing, "unexpected": extra, "different": differ}
    want, have = list(ref["lines"]), list(got["lines"])
    missing = [ln for ln in want if ln not in have or want.count(ln) > have.count(ln)]
    extra = [ln for ln in have if ln not in want or have.count(ln) > want.count(ln)]
    ok = want == have
    return {
        "pass": ok,
        "why": ""
        if ok
        else "emitted records differ: missing %s, unexpected %s" % (sorted(set(missing))[:4], sorted(set(extra))[:4]),
        "missing": sorted(set(missing)),
        "unexpected": sorted(set(extra)),
    }


# ----------------------------------------------------------------------------- gold reference


def _targets(task: EvalTask, gold_written: list[str], entries: dict) -> tuple[str, list[str]]:
    """(the correctness target, diagnostic targets)."""
    hidden_mods = [p for p in gold_written if entries[p]["kind"] == "process" and p != task.item]
    if task.kind in ("module", "workflow"):
        main = "tests/%s" % task.item
        diag = ["tests/%s" % p for p in gold_written if p != task.item]
    else:
        main = "pipeline"
        diag = ["tests/%s" % p for p in hidden_mods]
        if task.kind == "pipeline_hidden":
            diag = ["tests/%s" % task.item] + diag
    return main, diag


def gold_reference(task: EvalTask, refs_dir: Path | None, scratch: Path) -> dict:
    spec = agent_ws.TaskSpec(task.kind, task.item, tuple(task.hidden))
    tmp = Path(tempfile.mkdtemp(prefix="goldref-", dir=scratch))
    try:
        ws = agent_ws.build_workspace(spec, tmp / "ws", corpus=C.CORPUS, index=C.INDEX)
        gold = gold_files(spec, ws)
        key = hashlib.sha256(
            json.dumps([REF_VERSION, C.CORPUS_COMMIT, task.task_id, sorted(gold.items())]).encode()
        ).hexdigest()[:16]
        cache = Path(refs_dir) / ("%s.%s.json" % (task.safe_id, key)) if refs_dir else None
        if cache and cache.is_file():
            return json.loads(cache.read_text())
        write_gold_with_modes(gold, ws.root)
        entries = ws.entries
        written = ws.written_paths()
        main, diag = _targets(task, written, entries)
        written_procs = {entries[p]["name"] for p in written if entries[p]["kind"] == "process"}
        mod_tests = {"tests/%s" % p: "%s/%s/main.nf" % (LOCAL, p) for p in written if entries[p]["kind"] == "process"}
        runs = {}
        for t in [main] + diag:
            a = run_target(ws.root, t, tmp)
            b = run_target(ws.root, t, tmp)
            a["unstable_files"] = sorted(p for p in a["files"] if b["files"].get(p) != a["files"][p])
            a["lines_unstable"] = a["lines"] != b["lines"]
            a["ok"] = a["ok"] and b["ok"]
            # published files whose content is the placeholder of a stub the model writes (tolerant gate)
            a["stub_files"] = sorted(p for p, proc in a.pop("sources").items() if proc in written_procs)
            a["variants"] = {}
            # the test of a module the model writes: fields whose file names may fit gold's glob (tolerant gate)
            a["glob_outputs"] = glob_outputs(gold[mod_tests[t]]) if t in mod_tests else {}
            runs[t] = a
        # stub variants of the modules the model writes (tolerant gate): gold with its optional outputs removed
        # (`min`) or all created (`max`); only when some written module declares an optional output
        variant_strings = {}
        for mode in ("min", "max"):
            vg, n = dict(gold), 0
            for f in mod_tests.values():
                vg[f], k = stub_variant(gold[f], mode)
                n += k
            variant_strings[mode] = n
            if not n:
                continue
            vws = agent_ws.build_workspace(spec, tmp / ("ws-" + mode), corpus=C.CORPUS, index=C.INDEX)
            write_gold_with_modes(vg, vws.root)
            for t in [main] + diag:
                v = run_target(vws.root, t, tmp)
                v.pop("sources")
                runs[t]["variants"][mode] = v
        gold_nf = {p: t for p, t in gold.items() if p.endswith(".nf") and not p.startswith("tests/")}
        available = sorted({rp for p, t in gold_nf.items() for d in includes(t, p) if (rp := registry_path(d))})
        ref = {
            "task_id": task.task_id,
            "key": key,
            "main": main,
            "diag": diag,
            "runs": runs,
            "scorable": runs[main]["ok"],
            "gold_written": written,
            "gold_processes": {entries[p]["name"]: p for p in written if entries[p]["kind"] == "process"},
            "available": available,
            "interfaces": {
                p: {"name": entries[p]["name"], "input": entries[p]["input"], "output": entries[p]["output"]}
                for p in written
                if entries[p]["kind"] == "process"
            },
            "tests": {p: gold[p] for p in gold if p.startswith("tests/")},
            "visible_names": sorted(entries[p]["name"] for p in ws.visible()),
            "stub_variant_strings": variant_strings,
        }
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(ref, indent=1) + "\n")
        return ref
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------- candidate workspace


def rebuild(task: EvalTask, files_dir: Path, deleted: list[str], dest: Path) -> tuple[Path, list[str], list[str]]:
    """Fresh workspace + the model's new files outside modules/nf-core and tests/.
    Provided files (params.yaml, samplesheets, fixtures) are never replaced or deleted: the pipeline check runs on
    the corpus's provided inputs (plan section 13). Returns (root, written files, provided files the model edited)."""
    spec = agent_ws.TaskSpec(task.kind, task.item, tuple(task.hidden))
    ws = agent_ws.build_workspace(spec, dest, corpus=C.CORPUS, index=C.INDEX)
    written, provided_edits = [], []
    files_dir = Path(files_dir)
    if files_dir.is_dir():
        for p in sorted(files_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(files_dir).as_posix()
            if rel.startswith(WORKSPACE_REGISTRY + "/") or rel.startswith("tests/"):
                continue
            d = ws.root / rel
            if d.exists():
                provided_edits.append(rel)
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, d)
            os.chmod(d, os.stat(p).st_mode & 0o777)
            written.append(rel)
    provided_edits += [rel for rel in deleted if not rel.startswith(WORKSPACE_REGISTRY + "/")]
    shutil.rmtree(ws.root / "tests", ignore_errors=True)
    return ws.root, written, sorted(set(provided_edits))


def corpus_executables(files) -> list[str]:
    """Gold files under modules/local/ whose corpus source is executable (module scripts/): a perfect agent
    `chmod +x`es them, since write_file creates files without the exec bit."""
    out = []
    for rel in files:
        if rel.startswith(LOCAL + "/"):
            src = C.CORPUS / agent_ws.MODULES_REL / rel[len(LOCAL) + 1 :]
            if src.is_file() and os.access(src, os.X_OK):
                out.append(rel)
    return sorted(out)


def write_gold_with_modes(gold: dict[str, str], root: Path) -> None:
    write_gold(gold, root)
    for rel in corpus_executables(gold):
        os.chmod(Path(root) / rel, 0o755)


def install_tests(root: Path, tests: dict[str, str]) -> None:
    for rel, content in tests.items():
        d = root / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text(content)


# ----------------------------------------------------------------------------- checks


def lint_check(root: Path, written: list[str], scratch: Path) -> dict:
    files = [p for p in written if p.endswith((".nf", ".config"))]
    j = C.nextflow_lint_json(root, files, scratch_parent=scratch)
    errs = [{"file": e.get("filename"), "line": e.get("startLine"), "message": e.get("message")} for e in j["errors"]]
    warns = [
        {"file": e.get("filename"), "line": e.get("startLine"), "message": e.get("message")} for e in j["warnings"]
    ]
    return {"files": files, "errors": errs, "warnings": warns}


def _layout_waived(text: str, scratch: Path) -> str:
    d = Path(tempfile.mkdtemp(prefix="layout-", dir=scratch))
    try:
        (d / "main.nf").write_text(WAIVED_LICENCE + text)
        return layout_rules.layout(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _conv_module(path: Path, scratch: Path) -> list[str]:
    if path.name == "main.nf":
        fails = convention_check.check(path.parent)
    else:
        d = Path(tempfile.mkdtemp(prefix="conv-", dir=scratch))
        try:
            shutil.copyfile(path, d / "main.nf")
            fails = convention_check.check(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    if not _TYPED_RE.search(path.read_text()):
        fails = sorted(set(fails) | {"not-typed"})
    return fails


def convention(root: Path, written: list[str], scratch: Path) -> dict:
    per = {}
    for rel in written:
        if not rel.endswith(".nf"):
            continue
        text = (root / rel).read_text(errors="replace")
        if workflows(text):
            fail = _layout_waived(text, scratch)
            if not _TYPED_RE.search(text):
                fail = fail or "no-types-flag"
            per[rel] = {"kind": "workflow", "fails": [fail] if fail else []}
        elif processes(text):
            per[rel] = {"kind": "module", "fails": _conv_module(root / rel, scratch)}
        else:
            per[rel] = {"kind": "other", "fails": [] if _TYPED_RE.search(text) else ["not-typed"]}
        per[rel]["fails"] = sorted(set(per[rel]["fails"]) | set(prompt_rule_fails(text)))
    n = len(per)
    ok = sum(1 for v in per.values() if not v["fails"])
    return {"files": per, "share": (ok / n) if n else 1.0}


def reuse(task: EvalTask, root: Path, written: list[str], ref: dict) -> dict:
    nf = {rel: (root / rel).read_text(errors="replace") for rel in written if rel.endswith(".nf")}
    in_workflows = {rel: processes(t) for rel, t in nf.items() if workflows(t) and processes(t)}
    defined = sorted({p for t in nf.values() for p in processes(t)})
    defined_wfs = sorted({w for t in nf.values() for w in workflows(t) if w})
    included = sorted({rp for rel, t in nf.items() for d in includes(t, rel) if (rp := registry_path(d))})
    avail = ref["available"]
    share = (len(set(avail) & set(included)) / len(avail)) if avail else 1.0
    gold_procs = set(ref["gold_processes"])
    visible = set(ref["visible_names"])
    unneeded = sorted(set(defined) - gold_procs)
    rewritten_wfs = sorted(set(defined_wfs) & visible)
    r = {
        "process_in_workflow_files": in_workflows,
        "processes_defined": defined,
        "available": avail,
        "included": included,
        "include_share": share,
        "unneeded_processes": unneeded,
        "rewritten_registry_workflows": rewritten_wfs,
        "rewritten_registry_processes": sorted(set(defined) & visible),
    }
    pts = (
        REUSE_SPLIT["no_process_in_workflow"] * (not in_workflows)
        + REUSE_SPLIT["include_share"] * share
        + REUSE_SPLIT["writes_only_hidden"] * (not unneeded and not rewritten_wfs)
    )
    if task.kind == "module":  # no reuse decision to make beyond not writing extra processes
        pts = (
            REUSE_SPLIT["no_process_in_workflow"]
            + REUSE_SPLIT["include_share"]
            + REUSE_SPLIT["writes_only_hidden"] * (not unneeded)
        )
    r["points"] = pts
    return r


def interface(root: Path, written: list[str], ref: dict) -> dict:
    nf = {rel: (root / rel).read_text(errors="replace") for rel in written if rel.endswith(".nf")}
    per = {}
    for p, want in ref["interfaces"].items():
        name = want["name"]
        src = next((rel for rel, t in nf.items() if name in processes(t)), None)
        found_name = name
        if src is None:  # same directory, another process name
            rel = "%s/%s/main.nf" % (LOCAL, p)
            if rel in nf and processes(nf[rel]):
                src, found_name = rel, processes(nf[rel])[0]
        if src is None:
            per[p] = {"match": False, "why": "no process %s and no %s/%s/main.nf" % (name, LOCAL, p)}
            continue
        got = process_interface(nf[src], found_name)
        if got is None or got["input"] is None:
            per[p] = {"match": False, "file": src, "why": "could not read the input/output records"}
            continue
        in_ok = {f: _ws(t) for f, t in got["input"]} == {f: _ws(t) for f, t in want["input"]}
        out_ok = {f: o for f, o in got["output"]} == {f: o for f, o in want["output"]}
        per[p] = {
            "match": in_ok and out_ok,
            "file": src,
            "process": found_name,
            "input_match": in_ok,
            "output_match": out_ok,
            "input_order_match": [f for f, _ in got["input"]] == [f for f, _ in want["input"]],
            "got": got,
            "want": {"input": want["input"], "output": want["output"]},
        }
    n = len(per)
    return {"modules": per, "share": (sum(v["match"] for v in per.values()) / n) if n else 1.0}


# ----------------------------------------------------------------------------- one episode


def score_val(
    task: EvalTask,
    files_dir: Path,
    deleted: list[str],
    *,
    refs_dir: Path | None,
    scratch: Path,
    registry_edits: list[str] | None = None,
    gate: str | None = None,
) -> dict:
    gate = gate or GATE
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    ref = gold_reference(task, refs_dir, scratch)
    res: dict = {
        "task_id": task.task_id,
        "kind": task.kind,
        "item": task.item,
        "k": task.k,
        "registry_edits": registry_edits or [],
        "gate": gate,
    }
    if not ref["scorable"]:
        res.update(
            scorable=False,
            score=None,
            correct=None,
            why="gold fails its own run: " + ref["runs"][ref["main"]].get("error", ""),
        )
        return res
    tmp = Path(tempfile.mkdtemp(prefix="score-", dir=scratch))
    try:
        root, written, provided_edits = rebuild(task, files_dir, deleted, tmp / "ws")
        res["written"] = written
        res["provided_edits"] = provided_edits
        lint = lint_check(root, written, tmp)  # before the harness files are added
        conv = convention(root, written, tmp)
        reu = reuse(task, root, written, ref)
        itf = interface(root, written, ref)
        install_tests(root, ref["tests"])
        runs = {}
        for t in [ref["main"]] + ref["diag"]:
            got = run_target(root, t, tmp)
            runs[t] = {
                **compare(t, ref["runs"][t], got, gate, task.request),
                "error": got.get("error", ""),
                "ran": got["ok"],
            }
            if t == "pipeline":
                want_lines = [ln for ln in ref["runs"][t]["lines"] if ln.lstrip().startswith("- ")]
                have_lines = [ln for ln in got["lines"] if ln.lstrip().startswith("- ")]
                runs[t]["outputs_summary_match"] = want_lines == have_lines
        main = runs[ref["main"]]
        correct = bool(main["pass"])
        pts = {
            "correct": POINTS["correct"] if correct else 0,
            "lint_errors": POINTS["lint_errors"] * (not lint["errors"]),
            "lint_warnings": POINTS["lint_warnings"] * (not lint["errors"] and not lint["warnings"]),
            "convention": POINTS["convention"] * conv["share"],
            "reuse": reu["points"],
            "interface": POINTS["interface"] * itf["share"],
        }
        score = round(sum(pts.values()), 2) if correct else 0.0
        # step A of the output gate (reported, not scored; plan section 13.1): the required run exits 0 and its
        # results are read; step B: they match gold (`correct`)
        res.update(
            scorable=True,
            correct=correct,
            score=score,
            points=pts,
            why=main.get("why", ""),
            full_pass=score == 100,
            stub_run=bool(main["ran"]),
            outcome="match" if correct else ("differ" if main["ran"] else "no_run"),
            lint={
                "errors": len(lint["errors"]),
                "warnings": len(lint["warnings"]),
                "messages": (lint["errors"] + lint["warnings"])[:8],
            },
            convention=conv,
            reuse=reu,
            interface=itf,
            runs=runs,
            diagnostics={t: r["pass"] for t, r in runs.items() if t != ref["main"]},
        )
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------- entry points


def score_episode(
    task: EvalTask, ep_dir: Path, *, refs_dir: Path | None, scratch: Path, gate: str | None = None
) -> dict:
    ch = json.loads((Path(ep_dir) / "changes.json").read_text())
    return score_val(
        task,
        Path(ep_dir) / "files",
        ch.get("deleted", []),
        refs_dir=refs_dir,
        scratch=scratch,
        registry_edits=ch.get("registry_edits", []),
        gate=gate,
    )


def task_by_id(task_id: str) -> EvalTask:
    kind, item, rest = task_id.split(":", 2)
    hidden = tuple(rest.split("+")[1:])
    return val_tasks(specs=[(kind, item, hidden)], allow_placeholder=True)[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("episode", help="score a saved episode dir (row.json, changes.json, files/)")
    e.add_argument("episode", type=Path)
    g = sub.add_parser("gold", help="score the gold files of tasks (must be 100)")
    g.add_argument("task_ids", nargs="+")
    for s in (e, g):
        s.add_argument("--refs", type=Path, default=None, help="gold-reference cache dir")
        s.add_argument("--scratch", type=Path, default=None)
    a = ap.parse_args(argv)
    scratch = a.scratch or Path(tempfile.mkdtemp(prefix="nf-eval-"))
    if a.cmd == "episode":
        row = json.loads((a.episode / "row.json").read_text())
        task = task_by_id(row["meta"]["task_id"])
        print(json.dumps(score_episode(task, a.episode, refs_dir=a.refs, scratch=scratch), indent=1))
        return 0
    bad = 0
    for tid in a.task_ids:
        task = task_by_id(tid)
        d = Path(tempfile.mkdtemp(prefix="gold-", dir=scratch))
        spec = agent_ws.TaskSpec(task.kind, task.item, task.hidden)
        ws = agent_ws.build_workspace(spec, d / "ws", corpus=C.CORPUS, index=C.INDEX)
        write_gold_with_modes(gold_files(spec, ws), d / "files")
        r = score_val(task, d / "files", [], refs_dir=a.refs, scratch=scratch)
        bad += r.get("score") != 100
        print("%s\t%s\t%s\t%s" % (tid, r.get("score"), r.get("correct"), r.get("why", "")[:300]), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
