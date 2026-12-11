"""Gold files per task: what a perfect agent writes into a built workspace.

`gold_files(spec, ws)` -> {workspace-relative path: content}:
- module:            modules/local/<tool>/<sub>/ (main.nf, environment.yml, and any other file the
                     module reads from ${moduleDir}: scripts/, environment.gpu.yml) + its test entry
- workflow:          modules/local/<wf>/main.nf, every hidden module or workflow it uses
                     (transitively) under modules/local/, and a test entry for each
- pipeline_hidden:   as workflow, plus the launcher main.nf
- pipeline_registry: the launcher main.nf only

Only include paths change, mechanically (asserted: with include paths normalised, every gold `.nf`
file is byte-identical to its corpus source after the copyright strip). The nf-core copyright
header is stripped from every gold file. Test entries are the corpus's hand-written harness
entries (`data/nf-core-support/harness/<path>/run/main.nf`) with model-writable fixtures: text
kept as is, a real gzip `.gz` becomes an empty file, any other binary a 1-byte `x`. A harness
`nextflow.config` or `bin/` is never part of the gold (the model doesn't write either).
"""

from __future__ import annotations

import gzip
import os
import re
from pathlib import Path

try:
    from .registry import INCLUDE_RE, MODULES_REL, PIPELINES_REL, WORKSPACE_REGISTRY, resolve_include
    from .workspace import LOCAL, TaskSpec, Workspace
except ImportError:
    from registry import INCLUDE_RE, MODULES_REL, PIPELINES_REL, WORKSPACE_REGISTRY, resolve_include
    from workspace import LOCAL, TaskSpec, Workspace

HARNESS_REL = Path("data/nf-core-support/harness")

# files in a harness run/ dir that are not fixtures
NOT_FIXTURE_TOP = {"main.nf", "nextflow.config"}
NOT_FIXTURE_DIRS = {"bin", "classic", "work", ".nextflow"}
# module files a perfect agent never writes (conda lock files are generated, not authored)
NOT_MODULE_DIRS = {".conda-lock"}

COPYRIGHT_RE = re.compile(r"^// Copyright \(c\) the nf-core community\b.*\n?", re.M)
SEE_RE = re.compile(r"^// See https://github\.com/nf-core/modules\b.*\n?", re.M)


# ---------------------------------------------------------------------------------------------
# copyright strip
# ---------------------------------------------------------------------------------------------


def strip_copyright(text: str) -> str:
    """Remove the nf-core copyright header (both lines) and the blank or bare `//` lines that it
    leaves empty at the top of the file. Text without the header is returned unchanged."""
    lines = text.splitlines(keepends=True)
    idx = [i for i, ln in enumerate(lines) if COPYRIGHT_RE.match(ln) or SEE_RE.match(ln)]
    if not idx:
        return text
    keep = [ln for i, ln in enumerate(lines) if i not in set(idx)]
    first = idx[0]
    # the lines that now sit where the header was: drop blank lines and a lone `//` left behind
    # (only when it isn't the opening of a `//` description block)
    while first < len(keep):
        s = keep[first].strip()
        if s == "":
            del keep[first]
        elif s == "//" and not (first + 1 < len(keep) and keep[first + 1].strip().startswith("// ")):
            del keep[first]
        else:
            break
    return "".join(keep)


# ---------------------------------------------------------------------------------------------
# fixtures (model-writable: text kept; real gzip .gz -> empty; other binary -> 'x')
# ---------------------------------------------------------------------------------------------


def list_fixtures(run_dir: Path) -> list[str]:
    out = []
    for root, dirs, files in os.walk(run_dir):
        rel_root = os.path.relpath(root, run_dir)
        if rel_root == ".":
            dirs[:] = [d for d in dirs if d not in NOT_FIXTURE_DIRS]
        dirs.sort()
        for f in sorted(files):
            rel = os.path.normpath(os.path.join(rel_root, f))
            if rel_root == "." and (f in NOT_FIXTURE_TOP or f.startswith(".nextflow")):
                continue
            out.append(rel)
    return out


def _is_text(data: bytes) -> bool:
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def fixture_content(path: Path) -> str:
    data = path.read_bytes()
    if _is_text(data):
        return data.decode("utf-8")
    if path.name.endswith(".gz") and data.startswith(b"\x1f\x8b"):
        try:
            gzip.decompress(data)
            return ""
        except Exception:
            pass
    return "x"


# ---------------------------------------------------------------------------------------------
# include rewriting
# ---------------------------------------------------------------------------------------------


def _rel(from_dir: str, to_dir: str) -> str:
    r = os.path.relpath(to_dir, from_dir)
    return r if r.startswith(".") else "./" + r


def rewrite_includes(text: str, resolve, dest_dir: str, location) -> str:
    """Replace each include path. `resolve(path)` gives the corpus path of the included entry;
    `location(corpus_path)` its workspace dir; `dest_dir` is the including file's workspace dir."""
    out, last = [], 0
    for m in INCLUDE_RE.finditer(text):
        tgt = resolve(m.group("path"))
        out.append(text[last : m.start("path")])
        out.append(_rel(dest_dir, location(tgt)))
        last = m.end("path")
    out.append(text[last:])
    return "".join(out)


def normalise_includes(text: str, resolve) -> str:
    """Include paths replaced by `<corpus path>`: two files that differ only in include paths
    normalise to the same text."""
    out, last = [], 0
    for m in INCLUDE_RE.finditer(text):
        out.append(text[last : m.start("path")])
        out.append("<%s>" % resolve(m.group("path")))
        last = m.end("path")
    out.append(text[last:])
    return "".join(out)


def _harness_target(path: str) -> str:
    marker = "nf-core-typed/modules/nf-core/"
    if marker not in path:
        raise ValueError("unexpected harness include %r" % path)
    return path.split(marker, 1)[1]


def _pipeline_target(path: str) -> str:
    p = os.path.normpath(path)
    prefix = WORKSPACE_REGISTRY + "/"
    if not p.startswith(prefix):
        raise ValueError("unexpected launcher include %r" % path)
    return p[len(prefix) :]


def _ws_resolver(dest_dir: str):
    """Resolve an include written in a workspace file back to its corpus path."""

    def resolve(path: str) -> str:
        p = os.path.normpath(os.path.join(dest_dir, path))
        for base in (LOCAL, WORKSPACE_REGISTRY):
            if p.startswith(base + "/"):
                return p[len(base) + 1 :]
        raise ValueError("include %r from %s leaves the module trees" % (path, dest_dir))

    return resolve


class GoldError(AssertionError):
    pass


def _check_same(src: str, gold: str, src_resolve, dest_dir: str, what: str) -> None:
    a = normalise_includes(src, src_resolve)
    b = normalise_includes(gold, _ws_resolver(dest_dir))
    if a != b:
        raise GoldError("%s: gold differs from its source beyond include paths" % what)


# ---------------------------------------------------------------------------------------------
# gold files
# ---------------------------------------------------------------------------------------------


def gold_files(spec: TaskSpec, ws: Workspace) -> dict[str, str]:
    if ws.corpus is None:
        raise ValueError("workspace has no corpus path")
    corpus = Path(ws.corpus)
    mroot = corpus / MODULES_REL
    harness = corpus / HARNESS_REL
    entries = ws.entries
    written = ws.written_paths()
    written_set = set(written)

    def location(p: str) -> str:
        return "%s/%s" % (LOCAL if p in written_set else WORKSPACE_REGISTRY, p)

    for p in written:
        if p not in ws.hidden_paths:
            raise GoldError("%s is written but visible" % p)
    gold: dict[str, str] = {}
    # modules and workflows, dependencies first
    for p in reversed(written):
        e = entries[p]
        dest_dir = location(p)
        for rel in e["files"]:
            if rel.split("/")[0] in NOT_MODULE_DIRS:
                continue
            src = (mroot / p / rel).read_text()
            text = strip_copyright(src)
            if rel == "main.nf":
                resolve = lambda path, p=p: resolve_include(p, path)  # noqa: E731
                text = rewrite_includes(text, resolve, dest_dir, location)
                _check_same(strip_copyright(src), text, resolve, dest_dir, "%s/main.nf" % p)
            gold["%s/%s" % (dest_dir, rel)] = text
    # test entries
    for p in reversed(written):
        run = harness / p / "run"
        dest_dir = "tests/%s" % p
        src = (run / "main.nf").read_text()
        text = strip_copyright(src)
        text = rewrite_includes(text, _harness_target, dest_dir, location)
        _check_same(strip_copyright(src), text, _harness_target, dest_dir, "tests/%s/main.nf" % p)
        gold["%s/main.nf" % dest_dir] = text
        for rel in list_fixtures(run):
            gold["%s/%s" % (dest_dir, rel)] = fixture_content(run / rel)
    # launcher
    if spec.kind.startswith("pipeline"):
        src = (corpus / PIPELINES_REL / spec.item / "main.nf").read_text()
        text = rewrite_includes(strip_copyright(src), _pipeline_target, ".", location)
        _check_same(strip_copyright(src), text, _pipeline_target, ".", "launcher main.nf")
        gold["main.nf"] = text
    return gold


def write_gold(gold: dict[str, str], root: Path) -> None:
    root = Path(root)
    for rel, content in gold.items():
        d = root / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text(content)
