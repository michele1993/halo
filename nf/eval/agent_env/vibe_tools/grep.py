"""`grep`, ported from Mistral Vibe v1.0.6 `vibe/core/tools/builtins/grep.py` (Apache-2.0).

Vibe shells out to ripgrep (`rg --line-number --no-heading --smart-case --no-binary
--max-count N+1 --glob '!<exclude>' ... -e PATTERN PATH`), or GNU grep when rg is missing.
This port reproduces ripgrep's behaviour in Python, so the result is the same on every machine:

Kept exactly: the schema; the result fields (`matches`, `match_count`, `was_truncated`); the
100-match default and the cap of `max_matches` lines in total after ripgrep's per-file
`--max-count max_matches+1`; the 64,000-character output cap; the error messages; Vibe's
exclude list; ripgrep's output (`./path:LINE:text` for `.`, the path as given joined with the
file's path below it, `LINE:text` when the path is one file); smart case (case-insensitive when
the pattern has no upper-case letter outside an escape); hidden files and directories skipped;
binary files (a NUL byte) skipped; symlinks not followed.
Changed: files are listed in sorted path order (ripgrep's order depends on thread timing); the
regex is Python's `re`, not Rust's (they agree on ordinary patterns; a parse error is reported in
ripgrep's shape with Python's message); `work/` and `.nextflow/` are always excluded (Nextflow
run folders); paths outside the workspace are refused. Dropped: `.gitignore`/`.ignore`/`.vibeignore`
handling (workspaces have none, and ripgrep reads `.gitignore` only inside a git repository), so
`use_default_ignore` has no effect; the GNU grep fallback; the search history state.
"""

from __future__ import annotations

import fnmatch
import os
import re
from typing import Any

from ._common import DISPLAY_ROOT, Ctx, Field, ToolError, ws_path

NAME = "grep"
MODEL = "GrepArgs"
DESCRIPTION = (
    "Recursively search files for a regex pattern using ripgrep (rg) or grep. "
    "Respects .gitignore and .codeignore files by default when using ripgrep."
)
PARAMETERS = {
    "properties": {
        "pattern": {"type": "string"},
        "path": {"default": ".", "type": "string"},
        "max_matches": {
            "anyOf": [{"type": "integer"}, {"type": "null"}],
            "default": None,
            "description": "Override the default maximum number of matches.",
        },
        "use_default_ignore": {
            "default": True,
            "description": "Whether to respect .gitignore and .ignore files.",
            "type": "boolean",
        },
    },
    "required": ["pattern"],
    "type": "object",
}
FIELDS = [
    Field("pattern", "str", required=True),
    Field("path", "str", default="."),
    Field("max_matches", "int", nullable=True),
    Field("use_default_ignore", "bool", default=True),
]

MAX_OUTPUT_BYTES = 64_000
DEFAULT_MAX_MATCHES = 100
EXCLUDE_PATTERNS = [
    ".venv/",
    "venv/",
    ".env/",
    "env/",
    "node_modules/",
    ".git/",
    "__pycache__/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".tox/",
    ".nox/",
    ".coverage/",
    "htmlcov/",
    "dist/",
    "build/",
    ".idea/",
    ".vscode/",
    "*.egg-info",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    ".DS_Store",
    "Thumbs.db",
    # added for Nextflow: never search run folders
    "work/",
    ".nextflow/",
]
_DIR_EXCLUDES = [p.rstrip("/") for p in EXCLUDE_PATTERNS if p.endswith("/")]
_ANY_EXCLUDES = [p for p in EXCLUDE_PATTERNS if not p.endswith("/")]


def _excluded(name: str, is_dir: bool) -> bool:
    if name.startswith("."):
        return True  # ripgrep skips hidden entries unless --hidden (Vibe never passes it)
    if any(fnmatch.fnmatchcase(name, p) for p in _ANY_EXCLUDES):
        return True
    return is_dir and any(fnmatch.fnmatchcase(name, p) for p in _DIR_EXCLUDES)


def _smart_case_insensitive(pattern: str) -> bool:
    literal = re.sub(r"\\.", "", pattern)
    return not any(c.isupper() for c in literal)


def _walk_files(top: str) -> list[str]:
    """Files under `top` in sorted order, relative to it, as ripgrep would visit them."""
    out: list[str] = []

    def visit(d: str, rel: str) -> None:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            return
        for name in names:
            full = os.path.join(d, name)
            if os.path.islink(full):
                continue
            is_dir = os.path.isdir(full)
            if _excluded(name, is_dir):
                continue
            r = f"{rel}/{name}" if rel else name
            if is_dir:
                visit(full, r)
            elif os.path.isfile(full):
                out.append(r)

    visit(top, "")
    return out


def _search_file(path: str, rx: re.Pattern, max_count: int) -> list[tuple[int, str]]:
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return []
    if b"\x00" in data:
        return []
    hits = []
    text = data.decode("utf-8", errors="ignore")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for i, line in enumerate(lines, 1):
        if rx.search(line):
            hits.append((i, line))
            if len(hits) >= max_count:
                break
    return hits


def _regex_error(pattern: str, exc: re.error) -> str:
    """ripgrep's parse-error shape (`rg` shows the pattern wrapped in a non-capturing group)."""
    shown = f"(?:{pattern})"
    pos = (exc.pos or 0) + 3 if exc.pos is not None else 3
    return f"rg: regex parse error:\n    {shown}\n    {' ' * pos}^\nerror: {exc.msg}\n"


def run(args: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    """Search; returns Vibe's GrepResult fields in order."""
    pattern = args["pattern"]
    if not pattern.strip():
        raise ToolError("Empty search pattern provided.")
    p = ws_path(ctx, args["path"])
    if not p.inside:
        raise ToolError(
            f"Security error: Cannot search path '{p.joined}' outside of the project directory '{DISPLAY_ROOT}'."
        )
    if not p.real.exists():
        raise ToolError(f"Path does not exist: {args['path']}")

    max_matches = args["max_matches"] or DEFAULT_MAX_MATCHES
    flags = re.IGNORECASE if _smart_case_insensitive(pattern) else 0
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        raise ToolError(f"grep error: {_regex_error(pattern, exc)}")

    output_lines: list[str] = []
    if p.real.is_file():
        output_lines = [f"{n}:{t}" for n, t in _search_file(str(p.real), rx, max_matches + 1)]
    else:
        given = args["path"]
        base = given.rstrip("/") or "/"
        prefix = base if base.endswith("/") else base + "/"
        for rel in _walk_files(str(p.real)):
            for n, t in _search_file(os.path.join(p.real, rel), rx, max_matches + 1):
                output_lines.append(f"{prefix}{rel}:{n}:{t}")

    truncated_lines = output_lines[:max_matches]
    truncated_output = "\n".join(truncated_lines)
    was_truncated = len(output_lines) > max_matches or len(truncated_output) > MAX_OUTPUT_BYTES
    final_output = truncated_output[:MAX_OUTPUT_BYTES]
    return {"matches": final_output, "match_count": len(truncated_lines), "was_truncated": was_truncated}
