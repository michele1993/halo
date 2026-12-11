"""`nextflow_lint` and `nextflow_run`: Nextflow 26.10.7 behind deterministic result text.

Result text (plan section 6): `exit code {rc}\\n{output}`, or `timed out after {s}s\\n{output}`.
Output over 4,000 characters keeps its last 4,000, prefixed `[... truncated ...]`. A failure of
the tool itself reads `Error: {ExceptionType}: {message}`.

Both run Nextflow with a fixed environment, never the host's: `NXF_ANSI_LOG=false NXF_OFFLINE=true
NXF_DISABLE_CHECK_LATEST=true NXF_SYNTAX_PARSER=v2`, plus JAVA_HOME and NXF_HOME from
the environment (or a shell file named by `AGENT_ENV_SH` that exports them). Inheriting the host environment would change the output:
Nextflow 26.10 switches to a different "agent" log format when it sees `CLAUDECODE` or `AI_AGENT`.

`nextflow_run` puts `work/`, the cache (`NXF_CACHE_DIR`, normally `.nextflow/`), the log, the
temp dir, HOME and the published outputs (`-output-dir`, unless the call sets it) in a scratch
directory outside the workspace, deleted after the call, so a run leaves nothing in the workspace.
The generic tool stand-ins (`nf/eval/data/standins`) are first on PATH.

The run output is normalised so it is the same in every run (see `normalise_run_output`).
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

try:  # as part of the agent_env package, or with agent_env/ on sys.path
    from .vibe_tools._common import Ctx, Field, ws_path
except ImportError:
    from vibe_tools._common import Ctx, Field, ws_path

HERE = Path(__file__).resolve().parent
AGENT_ENV_SH = Path(os.environ.get("AGENT_ENV_SH", "")).expanduser() if os.environ.get("AGENT_ENV_SH") else None
STANDINS = Path(os.environ.get("NF_STANDINS", HERE.parent / "data" / "standins"))
SCRATCH_PARENT = os.environ.get("NF_TOOLS_SCRATCH") or None  # None: the system temp dir
SYSTEM_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

TIMEOUT_S = 180
MAX_OUTPUT_CHARS = 4000
TRUNCATED_MARK = "[... truncated ...]"
RUN_NAME = "nf_run"  # every run is shown with this run name
SCRATCH_DISPLAY = "/tmp/nextflow"  # the scratch directory as the model sees it
STANDINS_DISPLAY = "/usr/local/bin"  # the stand-ins directory as the model sees it
LINT_EXCLUDE_DIRS = {".git", ".lineage", ".nextflow", ".nf-test", "work"}  # `nextflow lint`'s defaults

# ----------------------------------------------------------------------------- schemas

LINT_NAME = "nextflow_lint"
LINT_MODEL = "NextflowLintArgs"
LINT_SCHEMA = {
    "type": "function",
    "function": {
        "name": LINT_NAME,
        "description": "Check Nextflow scripts and config files with `nextflow lint` (Nextflow 26.10).",
        "parameters": {
            "properties": {
                "paths": {
                    "anyOf": [{"items": {"type": "string"}, "type": "array"}, {"type": "null"}],
                    "default": None,
                    "description": "The files to check. With no paths, it checks every `.nf` and `.config` "
                    "file in the working directory",
                },
            },
            "type": "object",
        },
    },
}
LINT_FIELDS = [Field("paths", "list[str]", nullable=True)]

RUN_NAME_TOOL = "nextflow_run"
RUN_MODEL = "NextflowRunArgs"
RUN_SCHEMA = {
    "type": "function",
    "function": {
        "name": RUN_NAME_TOOL,
        "description": "Run a pipeline or a test entry with `nextflow run` (Nextflow 26.10).",
        "parameters": {
            "properties": {
                "args": {
                    "description": "Everything after `nextflow run`",
                    "type": "string",
                },
                "cwd": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                    "description": "The directory to run in, relative to the working directory "
                    "(default: the working directory)",
                },
            },
            "required": ["args"],
            "type": "object",
        },
    },
}
RUN_FIELDS = [Field("args", "str", required=True), Field("cwd", "str", nullable=True)]


# ----------------------------------------------------------------------------- environment


@lru_cache(maxsize=1)
def toolchain() -> dict[str, str]:
    """NF_26107, JAVA_HOME and NXF_HOME: from the environment, else from the AGENT_ENV_SH file."""
    names = ("NF_26107", "JAVA_HOME", "NXF_HOME")
    found = {k: os.environ.get(k, "") for k in names}
    if not found["NF_26107"] and AGENT_ENV_SH and AGENT_ENV_SH.is_file():
        script = '. "$1" >/dev/null 2>&1; printf "%s\\0%s\\0%s" "$NF_26107" "$JAVA_HOME" "$NXF_HOME"'
        out = subprocess.run(
            ["/bin/bash", "-c", script, "_", str(AGENT_ENV_SH)],
            capture_output=True,
            text=True,
            timeout=30,
            env={"PATH": SYSTEM_PATH, "HOME": os.path.expanduser("~")},
        )
        found = dict(zip(names, out.stdout.split("\0")))
    if not found.get("NF_26107"):
        raise FileNotFoundError(
            "NF_26107 is not set: export NF_26107 (Nextflow 26.10.7), JAVA_HOME and NXF_HOME, "
            "or AGENT_ENV_SH=<a shell file that exports them>"
        )
    return found


def nextflow_env(scratch: Path, *, path_prefix: str = "") -> dict[str, str]:
    """The fixed environment Nextflow runs in; HOME and the temp dir live in `scratch`."""
    tc = toolchain()
    env = {
        "PATH": (path_prefix + os.pathsep if path_prefix else "") + SYSTEM_PATH,
        "HOME": str(scratch / "home"),
        "TMPDIR": str(scratch / "tmp"),
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "NXF_ANSI_LOG": "false",
        "NXF_OFFLINE": "true",
        "NXF_DISABLE_CHECK_LATEST": "true",
        "NXF_SYNTAX_PARSER": "v2",
        "NXF_TEMP": str(scratch / "tmp"),
    }
    if tc.get("JAVA_HOME"):
        env["JAVA_HOME"] = tc["JAVA_HOME"]
    if tc.get("NXF_HOME"):
        env["NXF_HOME"] = tc["NXF_HOME"]
    for d in ("home", "tmp"):
        (scratch / d).mkdir(parents=True, exist_ok=True)
    return env


def _run(cmd: list[str], cwd: Path, env: dict[str, str], out_dir: Path, timeout: int) -> tuple[int | None, str, str]:
    """Run in its own process group with output in files; returns (rc or None on timeout, stdout, stderr)."""
    out_p, err_p = out_dir / "stdout.txt", out_dir / "stderr.txt"
    with open(out_p, "wb") as out, open(err_p, "wb") as err:
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True
        )
        rc: int | None
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = None
            _kill_group(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        _kill_group(proc, signal.SIGKILL)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    read = lambda p: p.read_bytes().decode("utf-8", errors="replace")  # noqa: E731
    return rc, read(out_p), read(err_p)


def _kill_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _result(rc: int | None, output: str, timeout: int) -> str:
    if len(output) > MAX_OUTPUT_CHARS:
        output = TRUNCATED_MARK + "\n" + output[-MAX_OUTPUT_CHARS:]
    head = f"timed out after {timeout}s" if rc is None else f"exit code {rc}"
    return f"{head}\n{output}"


def _scrub_paths(text: str, ctx: Ctx, scratch: Path | None) -> str:
    """Scratch dir -> SCRATCH_DISPLAY, stand-ins -> STANDINS_DISPLAY, then root and home (Ctx.scrub)."""
    pairs: list[tuple[str, str]] = []
    if scratch is not None:
        pairs += [(s, SCRATCH_DISPLAY) for s in {str(scratch), os.path.realpath(scratch)}]
    pairs += [(s, STANDINS_DISPLAY) for s in {str(STANDINS), os.path.realpath(STANDINS)}]
    for real, shown in sorted(pairs, key=lambda p: len(p[0]), reverse=True):
        text = text.replace(real, shown)
    return ctx.scrub(text)


def _tool_error(e: BaseException) -> str:
    return f"Error: {type(e).__name__}: {e}"


# ----------------------------------------------------------------------------- nextflow_lint


def _lint_files(root: Path, top: Path) -> list[str]:
    """Every .nf/.config file below `top`, sorted, relative to `root` (lint's default excludes skipped)."""
    found: list[str] = []
    for d, dirs, files in os.walk(top):
        dirs[:] = sorted(x for x in dirs if x not in LINT_EXCLUDE_DIRS)
        for f in sorted(files):
            if f.endswith((".nf", ".config")) and f != "nf-test.config":
                found.append(os.path.relpath(os.path.join(d, f), root))
    return found


def nextflow_lint(args: dict[str, Any], ctx: Ctx) -> str:
    """`nextflow lint` on the given files (directories expanded in sorted order), or on every
    .nf/.config file in the workspace; run in the workspace root."""
    try:
        files: list[str] = []
        if args.get("paths") is None:
            files = _lint_files(ctx.root, ctx.root)
        else:
            for a in args["paths"]:
                p = ws_path(ctx, a)
                if not p.inside:
                    raise ValueError(f"path is outside the working directory: '{a}'")
                rel = os.path.relpath(p.real, ctx.root)
                files.extend(_lint_files(ctx.root, p.real) if p.real.is_dir() else [rel])
        scratch = Path(tempfile.mkdtemp(prefix="nflint-", dir=SCRATCH_PARENT))
        try:
            env = nextflow_env(scratch)
            rc, out, err = _run([toolchain()["NF_26107"], "lint", *files], ctx.root, env, scratch, TIMEOUT_S)
            text = _scrub_paths(out + err, ctx, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return _result(rc, text, TIMEOUT_S)
    except Exception as e:
        return ctx.scrub(_tool_error(e))


# ----------------------------------------------------------------------------- nextflow_run


def _has_option(tokens: list[str], *names: str) -> bool:
    return any(t in names or any(t.startswith(n + "=") for n in names) for t in tokens)


def nextflow_run(args: dict[str, Any], ctx: Ctx) -> str:
    """`nextflow run {args}` in `cwd` (default the workspace root), run folders kept outside the workspace."""
    try:
        tokens = shlex.split(args["args"])
        cwd_arg = args.get("cwd")
        if cwd_arg is None:
            cwd = ctx.root
        else:
            p = ws_path(ctx, cwd_arg)
            if not p.inside:
                raise ValueError(f"cwd is outside the working directory: '{cwd_arg}'")
            if not p.real.is_dir():
                raise FileNotFoundError(f"cwd is not a directory in the working directory: '{cwd_arg}'")
            cwd = p.real
        scratch = Path(tempfile.mkdtemp(prefix="nfrun-", dir=SCRATCH_PARENT))
        try:
            env = nextflow_env(scratch, path_prefix=str(STANDINS))
            env["NXF_CACHE_DIR"] = str(scratch / ".nextflow")
            env["NXF_WORK"] = str(scratch / "work")
            cmd = [toolchain()["NF_26107"], "-log", str(scratch / "nextflow.log"), "run"]
            if not _has_option(tokens, "-o", "-output-dir"):
                cmd += ["-output-dir", str(scratch / "results")]
            dag = scratch / "dag.dot"
            if not _has_option(tokens, "-with-dag"):
                cmd += ["-with-dag", str(dag)]
            cmd += tokens
            rc, out, err = _run(cmd, cwd, env, scratch, TIMEOUT_S)
            out = _scrub_paths(out, ctx, scratch)
            err = _scrub_paths(err, ctx, scratch)
            order = process_order(dag.read_text(errors="replace")) if dag.is_file() else {}
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        text = normalise_run_output(out, err, keep_run_name=_has_option(tokens, "-name"), order=order)
        return _result(rc, text, TIMEOUT_S)
    except Exception as e:
        return ctx.scrub(_tool_error(e))


# ----------------------------------------------------------------------------- normalisation

_LAUNCH_RE = re.compile(r"^(Launching `[^`]*` \[)([^\]]+)(\] .*)$")
_TASK_RE = re.compile(r"^\[([0-9a-f]{2})/([0-9a-f]{6})\] ((?:Submitted|Cached|Re-submitted) process > (.*))$")
_HASH_RE = re.compile(r"\[([0-9a-f]{2})/([0-9a-f]{6})\]")
_WORKDIR_RE = re.compile(re.escape(SCRATCH_DISPLAY) + r"/work/([0-9a-f]{2})/([0-9a-f]{30})")
_DROP_RE = re.compile(r"^WARN: Killing running tasks \(\d+\)$")
_DAG_NODE_RE = re.compile(r'^v(\d+) \[label="([^"]+)"\];$', re.M)
_TASK_NAME_RE = re.compile(r"^(.*?)(?: \((.*)\))?$")


def process_order(dag_dot: str) -> dict[str, int]:
    """Process name -> rank, from the DAG Nextflow writes with `-with-dag x.dot`. Its vertex numbers
    follow the order the script builds the workflow, so they do not depend on thread timing."""
    first: dict[str, int] = {}
    for m in _DAG_NODE_RE.finditer(dag_dot):
        first.setdefault(m.group(2), int(m.group(1)))
    return {name: rank for rank, name in enumerate(sorted(first, key=first.get))}


def _task_key(line: str, order: dict[str, int]) -> tuple:
    """Sort key of a normalised task line: process in workflow order, then name, then tag."""
    task = line.split(" process > ", 1)[1]
    proc, tag = _TASK_NAME_RE.match(task).groups()
    return (order.get(proc, len(order)), proc, tag or "", line)


def _section(lines: list[str], title: str) -> tuple[int, int] | None:
    """(start, end) of the indented lines under `title` in an ERROR block, or None."""
    try:
        i = lines.index(title)
    except ValueError:
        return None
    j = i + 1
    while j < len(lines) and lines[j].startswith("  "):
        j += 1
    return i + 1, j


def _canonical_command_error(lines: list[str]) -> list[str]:
    """Nextflow's `Command error:` shows the task's stdout and stderr interleaved in the order they
    were written, which varies between runs. Rewrite it as the stderr lines, then the lines that
    `Command output:` shows came from stdout, each stream in its own order."""
    out_sec, err_sec = _section(lines, "Command output:"), _section(lines, "Command error:")
    if not out_sec or not err_sec:
        return lines
    out_lines = lines[out_sec[0] : out_sec[1]]
    if not out_lines or out_lines == ["  (empty)"]:
        return lines
    err_lines = lines[err_sec[0] : err_sec[1]]
    rest, k = [], 0
    for ln in err_lines:  # remove the stdout lines, in order, from the merged block
        if k < len(out_lines) and ln == out_lines[k]:
            k += 1
        else:
            rest.append(ln)
    if k < len(out_lines):
        return lines  # Command output is not all inside the merged block: leave it as printed
    return lines[: err_sec[0]] + rest + out_lines + lines[err_sec[1] :]


def _drop_tips(lines: list[str]) -> list[str]:
    """Drop Nextflow's `Tip: ...` line (chosen at random on each failure) and the blank line after it."""
    out: list[str] = []
    skip_blank = False
    for ln in lines:
        if ln.startswith("Tip: "):
            skip_blank = True
            continue
        if skip_blank and ln == "":
            skip_blank = False
            continue
        skip_blank = False
        out.append(ln)
    return out


def _fake_hash(name: str) -> str:
    """A task hash that depends only on the task name, so it is the same in every run."""
    return hashlib.md5(name.encode("utf-8")).hexdigest()


def _sort_runs(lines: list[str], is_item) -> list[str]:
    """Sort each run of consecutive lines for which is_item(line) is true; other lines stay put."""
    out: list[str] = []
    run: list[str] = []
    for ln in lines + [None]:
        if ln is not None and is_item(ln):
            run.append(ln)
            continue
        out.extend(sorted(run))
        run = []
        if ln is not None:
            out.append(ln)
    return out


_FILE_LIST_RE = re.compile(r"\[([^\[\]{}()\n]*)\]")


def _sort_file_lists(line: str) -> str:
    """Sort the items of each one-line `[a, b, c]` list (no nested brackets, braces or parentheses):
    Nextflow prints the files a glob collected in an order that changes from run to run."""
    return _FILE_LIST_RE.sub(lambda m: "[%s]" % ", ".join(sorted(m.group(1).split(", "))), line)


def _normalise_stdout(stdout: str) -> list[str]:
    """Sort the workflow's printed lines (`view`, `println`): their order follows task timing.
    The `Outputs:` summary Nextflow prints at the end keeps its layout; its list items are sorted.
    In every line, the items of one-line `[a, b, c]` file lists are sorted first (_sort_file_lists)."""
    lines = [_sort_file_lists(ln) for ln in stdout.split("\n")]
    if lines and lines[-1] == "":
        lines.pop()
    cut = len(lines)
    for i, ln in enumerate(lines):
        if ln == "Outputs:" and (i == 0 or lines[i - 1] == ""):
            cut = i - 1 if i > 0 else 0
            break
    body, trailer = lines[:cut], lines[cut:]
    return sorted(body) + _sort_runs(trailer, lambda s: s.lstrip().startswith("- "))


def normalise_run_output(
    stdout: str, stderr: str, *, keep_run_name: bool = False, order: dict[str, int] | None = None
) -> str:
    """Make `nextflow run` output identical across runs, keeping Nextflow's own lines.

    Nextflow (ANSI log off) prints its log to stderr and the workflow's own output to stdout.
    - The run name in `Launching ... [name]` becomes RUN_NAME (unless the call set `-name`).
    - Task hashes `[ab/123456]` become a hash of the task name, and the matching work directory
      `.../work/ab/1234...` the same full hash, so a task's line and its `Work dir:` still agree.
    - `Submitted/Cached process >` lines, whose order follows thread timing, are kept together and
      sorted: by the process's place in the workflow (`order`, from the DAG), then name, then tag.
      The workflow's printed lines follow them, sorted (see _normalise_stdout), with the items of
      one-line `[a, b, c]` file lists sorted too: Nextflow prints the files a glob collected in an
      order that changes from run to run.
    - `WARN: Killing running tasks (N)`, whose count depends on timing, is dropped, and so is the
      `Tip:` line Nextflow picks at random after an error.
    - The `Command error:` block, which interleaves the task's stdout and stderr by timing, lists
      the stderr lines first, then the stdout lines (see _canonical_command_error).
    - Absolute paths were already rewritten: workspace -> /workspace, scratch -> /tmp/nextflow.
    Layout: the banner and `Launching` line, other log lines before the first `ERROR ~`, the
    sorted task lines, the workflow's output, then the log from `ERROR ~` on.
    """
    hashes: dict[str, str] = {}
    err_lines = stderr.split("\n")
    if err_lines and err_lines[-1] == "":
        err_lines.pop()

    header: list[str] = []
    rest = err_lines
    for i, ln in enumerate(err_lines):
        m = _LAUNCH_RE.match(ln)
        if m:
            if not keep_run_name:
                ln = m.group(1) + RUN_NAME + m.group(3)
            header = err_lines[:i] + [ln]
            rest = err_lines[i + 1 :]
            break

    tasks: list[str] = []
    before: list[str] = []
    after: list[str] = []
    seen_error = False
    for ln in rest:
        m = _TASK_RE.match(ln)
        if m:
            fake = _fake_hash(m.group(4))
            hashes[m.group(1) + "/" + m.group(2)] = fake
            tasks.append(f"[{fake[:2]}/{fake[2:8]}] {m.group(3)}")
            continue
        if _DROP_RE.match(ln):
            continue
        if ln.startswith("ERROR ~"):
            seen_error = True
        (after if seen_error else before).append(ln)

    after = _drop_tips(_canonical_command_error(after))
    lines = header + before + sorted(tasks, key=lambda s: _task_key(s, order or {})) + _normalise_stdout(stdout) + after
    text = "\n".join(lines) + ("\n" if lines else "")

    def short(m: re.Match) -> str:
        fake = hashes.get(m.group(1) + "/" + m.group(2), "0" * 32)
        return f"[{fake[:2]}/{fake[2:8]}]"

    def full(m: re.Match) -> str:
        fake = hashes.get(m.group(1) + "/" + m.group(2)[:6], "0" * 32)
        return f"{SCRATCH_DISPLAY}/work/{fake[:2]}/{fake[2:]}"

    text = _WORKDIR_RE.sub(full, text)
    # task lines already carry fake hashes; rewrite any other `[ab/123456]` that maps to a task
    return _HASH_RE.sub(lambda m: short(m) if (m.group(1) + "/" + m.group(2)) in hashes else m.group(0), text)
