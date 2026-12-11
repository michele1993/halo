"""The module registry: index build, BM25 search, the `search_modules` schema and its result text.

Index: one JSONL file for the whole registry, one entry per corpus module or workflow
(`data/nf-core-typed/modules/nf-core/<path>/main.nf`), sorted by path. Build it once with

    python3 -I agent_env/registry.py build --corpus <corpus repo> --out <index.jsonl>

and query it with

    python3 -I agent_env/registry.py search --index <index.jsonl> "samtools sort" [--limit N]

Search is BM25 over each entry's name, description, keywords and tool names, computed over the
entries visible in one workspace only (hidden entries never score, never appear). Deterministic:
ties are broken by the workspace directory. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

MODULES_REL = Path("data/nf-core-typed/modules/nf-core")
UPSTREAM_REL = Path("data/nf-core-support/upstream")
PIPELINES_REL = Path("data/nf-core-typed/pipelines")
WORKSPACE_REGISTRY = "modules/nf-core"

DEFAULT_LIMIT = 4
MAX_LIMIT = 20
DESCRIPTION_CHARS = 120

SEARCH_MODULES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_modules",
        "description": (
            "Search the registry of existing Nextflow modules and workflows (under modules/nf-core/) "
            "before you write a new one. Each hit gives the directory, the process or workflow name, "
            "a short description, and the fields of its input and output records."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A few words naming the tool or the step, for example `samtools sort` or `align reads bwa`",
                },
                "limit": {
                    "type": "integer",
                    "description": "The maximum number of hits (default %d, at most %d)" % (DEFAULT_LIMIT, MAX_LIMIT),
                },
            },
            "required": ["query"],
        },
    },
}

# ---------------------------------------------------------------------------------------------
# meta.yml: a small reader for the four top-level keys we need (no PyYAML on the host)
# ---------------------------------------------------------------------------------------------

_TOP_KEY = re.compile(r"^([A-Za-z_][\w-]*):(?:\s+(.*?))?\s*$")
_BLOCK_SCALAR = re.compile(r"^[|>][-+]?\d*$")


def _top_level_blocks(text: str) -> dict[str, tuple[str, list[str]]]:
    """Top-level key -> (inline value, following block lines)."""
    lines = text.splitlines()
    out: dict[str, tuple[str, list[str]]] = {}
    i = 0
    while i < len(lines):
        m = _TOP_KEY.match(lines[i])
        if not m:
            i += 1
            continue
        key, val = m.group(1), (m.group(2) or "")
        j = i + 1
        block = []
        while j < len(lines):
            ln = lines[j]
            if ln.strip() == "" or ln[0] in " \t" or (ln.startswith("-") and not val):
                block.append(ln)
                j += 1
                continue
            break
        out.setdefault(key, (val, block))
        i = j
    return out


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        body = s[1:-1]
        return body.replace("''", "'") if s[0] == "'" else body.replace('\\"', '"').replace("\\\\", "\\")
    return s


def _scalar(val: str, block: list[str]) -> str:
    if _BLOCK_SCALAR.match(val):
        return " ".join(ln.strip() for ln in block if ln.strip())
    parts = [val] + [ln.strip() for ln in block if ln.strip() and not ln.lstrip().startswith("#")]
    return _unquote(" ".join(p for p in parts if p))


def _list(val: str, block: list[str]) -> list[str]:
    if val.startswith("["):
        inner = val.strip()[1:-1]
        return [_unquote(x) for x in inner.split(",") if x.strip()]
    items = []
    for ln in block:
        m = re.match(r"^\s*-\s+(.*?)\s*$", ln)
        if m:
            items.append(_unquote(m.group(1)))
    return items


def _tool_names(block: list[str]) -> list[str]:
    """Keys of the items of the `tools:` list (`- samtools:`), at the list's own indent."""
    dash = [len(ln) - len(ln.lstrip()) for ln in block if re.match(r"^\s*-\s", ln)]
    if not dash:
        return []
    ind = min(dash)
    names = []
    for ln in block:
        m = re.match(r'^(\s*)-\s+(["\']?)([^"\':]+)\2\s*:', ln)
        if m and len(m.group(1)) == ind:
            names.append(m.group(3).strip())
    return names


def parse_meta(text: str) -> dict:
    b = _top_level_blocks(text)
    get = lambda k: b.get(k, ("", []))  # noqa: E731
    return {
        "meta_name": _scalar(*get("name")),
        "description": _scalar(*get("description")),
        "keywords": _list(*get("keywords")),
        "tools": _tool_names(get("tools")[1]),
    }


# ---------------------------------------------------------------------------------------------
# main.nf: interface parsing
# ---------------------------------------------------------------------------------------------

INCLUDE_RE = re.compile(r"^include\s*\{(?P<names>.*?)\}\s*from\s*(?P<q>['\"])(?P<path>[^'\"]+)(?P=q)", re.M | re.S)
_SECTION = re.compile(r"^    (input|stage|output|script|stub|exec|topic|when|shell):\s*$", re.M)


def _strip_line_comments(s: str) -> str:
    return "\n".join(re.sub(r"(^|\s)//.*$", "", ln) for ln in s.splitlines())


def _balanced(s: str, start: int) -> int:
    """Index of the bracket closing the one at s[start]; strings are skipped."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    i = 0 + start
    quote = None
    while i < len(s):
        c = s[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c in pairs:
            stack.append(pairs[c])
        elif stack and c == stack[-1]:
            stack.pop()
            if not stack:
                return i
        i += 1
    raise ValueError("unbalanced bracket at %d" % start)


def _split_top(s: str) -> list[str]:
    """Split on commas outside brackets and strings."""
    parts, depth, cur, quote = [], 0, [], None
    i = 0
    while i < len(s):
        c = s[i]
        if quote:
            cur.append(c)
            if c == "\\" and i + 1 < len(s):
                cur.append(s[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
            cur.append(c)
        elif c in "([{<":
            depth += 1
            cur.append(c)
        elif c in ")]}>":
            depth -= 1
            cur.append(c)
        elif c == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def _record_fields(section: str) -> list[str] | None:
    """Field strings of the first `record(...)` in a process section, or None."""
    section = _strip_line_comments(section)
    m = re.search(r"\brecord\s*\(", section)
    if not m:
        return None
    start = m.end() - 1
    end = _balanced(section, start)
    return _split_top(section[start + 1 : end])


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _block_body(text: str, keyword: str, name: str) -> str:
    """Body of a top-level `process NAME {` / `workflow NAME {` block (formatted code: it ends at `}` in column 0)."""
    m = re.search(r"^%s\s+%s\s*\{" % (keyword, re.escape(name)), text, re.M)
    end = re.compile(r"^\}", re.M).search(text, m.end())
    return text[m.end() : end.start()]


def parse_process(text: str, name: str) -> dict:
    body = _block_body(text, "process", name)
    sections = {}
    hits = list(_SECTION.finditer(body))
    for k, h in enumerate(hits):
        end = hits[k + 1].start() if k + 1 < len(hits) else len(body)
        sections.setdefault(h.group(1), body[h.end() : end])
    inputs = []
    if "input" in sections:
        fields = _record_fields(sections["input"])
        if fields is None:
            raise ValueError("%s: input is not a record" % name)
        for f in fields:
            fm = re.match(r"^(\w+)\s*:\s*(.+)$", f, re.S)
            inputs.append([fm.group(1), _ws(fm.group(2))])
    outputs = []
    if "output" in sections:
        fields = _record_fields(sections["output"])
        if fields is None:
            raise ValueError("%s: output is not a record" % name)
        for f in fields:
            fm = re.match(r"^(\w+)\s*:\s*(.+)$", f, re.S)
            expr = _ws(fm.group(2))
            optional = bool(re.search(r"optional\s*:\s*true", expr) or re.search(r":\s*null$", expr))
            outputs.append([fm.group(1), optional])
    return {"input": inputs, "output": outputs}


def _labelled(body: str, label: str, stop: tuple[str, ...]) -> str:
    m = re.search(r"^    %s:\s*$" % label, body, re.M)
    if not m:
        return ""
    rest = body[m.end() :]
    s = re.search(r"^    (%s):\s*$" % "|".join(stop), rest, re.M)
    return rest[: s.start()] if s else rest


def parse_workflow(text: str, name: str) -> dict:
    body = _block_body(text, "workflow", name)
    take = []
    for ln in _strip_line_comments(_labelled(body, "take", ("main", "emit", "publish"))).splitlines():
        tm = re.match(r"^\s+(\w+)\s*(?::\s*(.+?))?\s*$", ln)
        if tm:
            take.append([tm.group(1), _ws(tm.group(2) or "")])
    emit = []
    for ln in _labelled(body, "emit", ("publish",)).splitlines():
        em = re.match(r"^    (\w+)\s*(?::\s*([^=]+?))?\s*(?:=|$)", ln)
        if em:
            emit.append([em.group(1), _ws(em.group(2) or "")])
    records = {}
    for rm in re.finditer(r"^record\s+(\w+)\s*\{(.*?)^\}", text, re.M | re.S):
        fields = []
        for ln in _strip_line_comments(rm.group(2)).splitlines():
            fm = re.match(r"^\s+(\w+)\s*:\s*(.+?)\s*$", ln)
            if fm:
                fields.append([fm.group(1), _ws(fm.group(2))])
        records[rm.group(1)] = fields
    used = []
    todo = [t for _, t in take + emit]
    while todo:
        for ident in re.findall(r"[A-Za-z_]\w*", todo.pop(0)):
            if ident in records and ident not in used:
                used.append(ident)
                todo.extend(t for _, t in records[ident])
    return {"take": take, "emit": emit, "records": {r: records[r] for r in used}}


def own_files(mod_dir: Path, all_paths: set[str], rel: str) -> list[str]:
    """Files of one module dir, without the subtrees that are other registry entries."""
    out = []
    for root, dirs, files in os.walk(mod_dir):
        r = os.path.relpath(root, mod_dir)
        keep = []
        for d in sorted(dirs):
            sub = os.path.normpath(os.path.join(rel, r, d))
            if sub not in all_paths:
                keep.append(d)
        dirs[:] = keep
        for f in sorted(files):
            out.append(os.path.normpath(os.path.join(r, f)))
    return sorted(out)


def resolve_include(from_dir: str, path: str) -> str:
    """Corpus path of an include, given the including file's corpus dir."""
    tgt = os.path.normpath(os.path.join(from_dir, path))
    for suf in ("/main.nf", "/main"):
        if tgt.endswith(suf):
            tgt = tgt[: -len(suf)]
    return tgt


def build_index(corpus: Path) -> list[dict]:
    corpus = Path(corpus).expanduser()
    mroot = corpus / MODULES_REL
    upstream = corpus / UPSTREAM_REL
    paths = []
    for root, _dirs, files in os.walk(mroot):
        if "main.nf" in files:
            paths.append(os.path.relpath(root, mroot))
    paths.sort()
    all_paths = set(paths)
    entries = []
    for p in paths:
        text = (mroot / p / "main.nf").read_text()
        wfs = re.findall(r"^workflow\s+(\w+)\s*\{", text, re.M)
        procs = re.findall(r"^process\s+(\w+)\s*\{", text, re.M)
        kind = "workflow" if wfs else "process"
        meta_path = upstream / ("subworkflows" if kind == "workflow" else "modules") / p / "meta.yml"
        meta = (
            parse_meta(meta_path.read_text())
            if meta_path.exists()
            else {"meta_name": "", "description": "", "keywords": [], "tools": []}
        )
        e = {"path": p, "dir": "%s/%s" % (WORKSPACE_REGISTRY, p), "kind": kind}
        if kind == "workflow":
            if len(wfs) != 1:
                raise ValueError("%s: %d workflows" % (p, len(wfs)))
            e["name"] = wfs[0]
            e["local_processes"] = procs
            e["includes"] = sorted({resolve_include(p, m.group("path")) for m in INCLUDE_RE.finditer(text)})
            for inc in e["includes"]:
                if inc not in all_paths:
                    raise ValueError("%s: include %s does not resolve" % (p, inc))
            e.update(parse_workflow(text, wfs[0]))
            e["pipeline"] = (corpus / PIPELINES_REL / p / "main.nf").exists()
        else:
            if len(procs) != 1:
                raise ValueError("%s: %d processes" % (p, len(procs)))
            e["name"] = procs[0]
            e.update(parse_process(text, procs[0]))
        e.update(meta)
        e["files"] = own_files(mroot / p, all_paths, p)
        entries.append(e)
    # workflows: tool names of everything they use (transitively), for search
    by = {e["path"]: e for e in entries}

    def used_tools(path, seen):
        e = by[path]
        if e["kind"] == "process":
            return list(e["tools"])
        out = []
        for inc in e["includes"]:
            if inc not in seen:
                seen.add(inc)
                out += used_tools(inc, seen)
        return out

    for e in entries:
        if e["kind"] == "workflow":
            e["component_tools"] = sorted(set(used_tools(e["path"], set())))
    return entries


def write_index(entries: list[dict], out: Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        for e in entries:
            fh.write(json.dumps(e, sort_keys=True, ensure_ascii=False) + "\n")


def load_index(index: Path) -> list[dict]:
    with open(index) as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


# ---------------------------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------------------------

STOPWORDS = frozenset(
    """a an and are as at be by for from in into is it its of on or that the this to
using use used via with without which per their than then these those""".split()
)

# field weights: a token is counted this many times in the document
W_NAME, W_TOOL, W_KEYWORD, W_DESC, W_COMPONENT_TOOL = 3, 2, 2, 1, 1
K1, B = 1.2, 0.75


_DOUBLE_END = re.compile(r"([bdfglmnprt])\1$")


def _stem(t: str) -> str:
    """A tiny deterministic stemmer: plurals, -ment, -ing, -ed (sorting/sorted/sorts -> sort)."""
    if t.isdigit() or len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    for suf in ("ment", "ing", "ed"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            t = t[: -len(suf)]
            if suf != "ment" and _DOUBLE_END.search(t):
                t = t[:-1]
            break
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def doc_tokens(e: dict) -> list[str]:
    name = set(tokenize(e["path"].replace("/", " ")) + tokenize(e["name"]) + tokenize(e["meta_name"]))
    toks = []
    for t in sorted(name):
        toks += [t] * W_NAME
    for tool in e["tools"]:
        toks += tokenize(tool) * W_TOOL
    for kw in e["keywords"]:
        toks += tokenize(kw) * W_KEYWORD
    toks += tokenize(e["description"]) * W_DESC
    for tool in e.get("component_tools", []):
        toks += tokenize(tool) * W_COMPONENT_TOOL
    return toks


class Registry:
    """BM25 over a fixed set of visible entries."""

    def __init__(self, entries: list[dict]):
        self.entries = sorted(entries, key=lambda e: e["dir"])
        self.tf = []
        df: dict[str, int] = {}
        total = 0
        for e in self.entries:
            counts: dict[str, int] = {}
            toks = doc_tokens(e)
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append((counts, len(toks)))
            total += len(toks)
            for t in counts:
                df[t] = df.get(t, 0) + 1
        n = len(self.entries)
        self.avgdl = total / n if n else 1.0
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, limit: int = DEFAULT_LIMIT) -> list[tuple[float, dict]]:
        q = []
        for t in tokenize(query):
            if t not in q:
                q.append(t)
        scored = []
        for (counts, dl), e in zip(self.tf, self.entries):
            s = 0.0
            for t in q:
                f = counts.get(t)
                if f:
                    s += self.idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / self.avgdl))
            if s > 0:
                scored.append((round(s, 9), e))
        scored.sort(key=lambda x: (-x[0], x[1]["dir"]))
        return scored[:limit]


# ---------------------------------------------------------------------------------------------
# result text
# ---------------------------------------------------------------------------------------------


def one_line(desc: str, n: int = DESCRIPTION_CHARS) -> str:
    d = _ws(desc)
    if len(d) <= n:
        return d
    cut = d[: n - 3].rsplit(" ", 1)[0].rstrip(" ,;:.")
    return cut + "..."


def format_hit(e: dict) -> str:
    lines = [e["dir"], "  %s %s: %s" % (e["kind"], e["name"], one_line(e["description"]) or "(no description)")]
    if e["kind"] == "process":
        if e["input"]:
            lines.append("  input: record(%s)" % ", ".join("%s: %s" % (n, t) for n, t in e["input"]))
        else:
            lines.append("  input: none")
        lines.append("  output: record(%s)" % ", ".join(n + ("?" if opt else "") for n, opt in e["output"]))
    else:
        lines.append("  take: %s" % (", ".join("%s: %s" % (n, t) if t else n for n, t in e["take"]) or "none"))
        lines.append("  emit: %s" % (", ".join("%s: %s" % (n, t) if t else n for n, t in e["emit"]) or "none"))
        for r, fields in e["records"].items():
            lines.append("  record %s(%s)" % (r, ", ".join("%s: %s" % (n, t) for n, t in fields)))
    return "\n".join(lines)


def format_results(query: str, hits: list[tuple[float, dict]]) -> str:
    if not hits:
        return 'No modules match "%s". If no module does what the step needs, write it under modules/local/.' % _ws(
            query
        )
    head = '%d hit%s for "%s":' % (len(hits), "" if len(hits) == 1 else "s", _ws(query))
    return head + "\n\n" + "\n\n".join(format_hit(e) for _, e in hits)


def search_text(registry: Registry, query: str, limit: int | None = None) -> str:
    """The `search_modules` tool result. Raises ValueError for a bad call (the dispatcher reports it)."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if limit is None:
        limit = DEFAULT_LIMIT
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("limit must be an integer")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    limit = min(limit, MAX_LIMIT)
    return format_results(query, registry.search(query, limit))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--corpus", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("search")
    s.add_argument("--index", type=Path, required=True)
    s.add_argument("--limit", type=int)
    s.add_argument("--hide", nargs="*", default=[])
    s.add_argument("query")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        entries = build_index(a.corpus)
        write_index(entries, a.out)
        n = {k: sum(1 for e in entries if e["kind"] == k) for k in ("process", "workflow")}
        print("%d entries (%d process, %d workflow) -> %s" % (len(entries), n["process"], n["workflow"], a.out))
    else:
        entries = [e for e in load_index(a.index) if e["path"] not in set(a.hide)]
        print(search_text(Registry(entries), a.query, a.limit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
