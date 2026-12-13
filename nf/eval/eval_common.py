"""Shared paths, the fixed Nextflow environment and small helpers for the eval (step 13).

Everything here is deterministic and token-free: it runs in the judges' rerun. Nextflow runs use the same fixed
environment as the agent's own tools (`agent_env.nextflow_tools.nextflow_env`: never the host's environment, the
generic tool stand-ins first on PATH), with one NXF cache dir, work dir and log per run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent  # nf/eval/
AGENT_ENV = HERE / "agent_env"
DATA = HERE / "data"
for p in (str(HERE), str(AGENT_ENV)):
    if p not in sys.path:
        sys.path.insert(0, p)

import nextflow_tools  # noqa: E402  (agent_env, flat import like tools.py does)

PIN_FILE = HERE / "corpus_pin.json"
DEFAULT_CORPUS = HERE / "corpus"  # where fetch_corpus.py unpacks the corpus subset (not in git)


def _corpus() -> tuple[Path, str]:
    """The pinned corpus (the snapshot named in corpus_pin.json): NF_SFT_CORPUS if
    set, else nf/eval/corpus/."""
    pin = json.loads(PIN_FILE.read_text())
    return Path(os.environ.get("NF_SFT_CORPUS") or DEFAULT_CORPUS).expanduser(), pin.get("commit", "")


CORPUS, CORPUS_COMMIT = _corpus()
INDEX = Path(os.environ.get("NF_SFT_INDEX", DATA / "registry_index.jsonl"))
# The fixed system prompt v10 (user, 12-11) and the full split; NF_EVAL_SYSTEM_PROMPT / NF_EVAL_SPLIT select other
# files (relative to nf/eval/data/, or absolute).
SYSTEM_PROMPT_FILE = DATA / os.environ.get("NF_EVAL_SYSTEM_PROMPT", "system_prompt_v10.txt")
SPLIT_FILE = DATA / os.environ.get("NF_EVAL_SPLIT", "full_split.json")
DEFAULT_REQUESTS = DATA / "requests" / "full_val_v10_r1.jsonl"  # the S1 eval set (109 tasks)
CHECKERS_DIR = HERE / "checkers"  # convention_check.py, layout_rules.py: copied from the corpus at the pinned snapshot
STANDINS = nextflow_tools.STANDINS

TURN_BUDGET = 24  # plan section 9: 24 assistant turns for sampling and the eval
RUN_TIMEOUT_S = 300  # one stub run while scoring


def system_prompt() -> str:
    return SYSTEM_PROMPT_FILE.read_text(encoding="utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_args(s: str) -> tuple[str, bool]:
    """(canonical argument JSON, parsed ok). Plan section 9: `json.dumps(json.loads(s), ensure_ascii=False)`."""
    try:
        return json.dumps(json.loads(s), ensure_ascii=False), True
    except (json.JSONDecodeError, TypeError):
        return s, False


# ----------------------------------------------------------------------------- Nextflow runs while scoring


@dataclass
class RunResult:
    ok: bool  # exit code 0 and no `ERROR ~`
    rc: int | None  # None on timeout
    stdout: str
    stderr: str
    results: dict[str, bytes]  # published files (pipeline runs), relative path -> bytes; symlinks resolved
    # published file -> the process of the task whose work dir it links into (simple name, e.g. `SAMTOOLS_MERGE`);
    # absent for a file that is not a symlink into a task's work dir (a copy, collectFile output)
    sources: dict[str, str] = field(default_factory=dict)


_TASK_NAME_RE = re.compile(r'^### name: "(?:[\w]+:)*(\w+)')


def _result_sources(d: Path, work: Path) -> dict[str, str]:
    """Published file -> process name of the task that made it, read from the `### name:` header of the
    `.command.run` in the work dir its symlink resolves into."""
    out: dict[str, str] = {}
    work = Path(os.path.realpath(work))
    if not d.is_dir():
        return out
    for root, _dirs, files in os.walk(d, followlinks=True):
        for f in files:
            p = Path(root) / f
            real = Path(os.path.realpath(p))
            try:
                parts = real.relative_to(work).parts
            except ValueError:
                continue
            if len(parts) < 3:
                continue
            run = work / parts[0] / parts[1] / ".command.run"
            try:
                head = run.read_text(errors="replace")[:2000]
            except OSError:
                continue
            for ln in head.splitlines():
                m = _TASK_NAME_RE.match(ln)
                if m:
                    out[p.relative_to(d).as_posix()] = m.group(1)
                    break
    return out


def _read_results(d: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    if not d.is_dir():
        return out
    for root, dirs, files in os.walk(d, followlinks=True):
        dirs.sort()
        for f in sorted(files):
            p = Path(root) / f
            rel = p.relative_to(d).as_posix()
            try:
                out[rel] = p.read_bytes()
            except OSError:  # a dangling symlink: published but unreadable
                out[rel] = b""
    return out


def _docker_env() -> tuple[str, dict[str, str]]:
    """(the directory holding `docker`, the docker client settings to keep): the run's HOME is a scratch dir, so
    the client's config dir (contexts, e.g. Docker Desktop's socket) is named explicitly."""
    docker = shutil.which("docker")
    if not docker:
        raise FileNotFoundError("a real run needs `docker` on PATH")
    keep = {k: os.environ[k] for k in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CERT_PATH") if k in os.environ}
    keep["DOCKER_CONFIG"] = os.environ.get("DOCKER_CONFIG") or os.path.expanduser("~/.docker")
    return os.path.dirname(docker), keep


def nextflow_run(
    cwd: Path,
    args: list[str],
    *,
    scratch_parent: Path | None = None,
    timeout: int = RUN_TIMEOUT_S,
    real_config: Path | None = None,
) -> RunResult:
    """`nextflow -q run main.nf -stub <args>` in `cwd`, with its own cache, work dir, log and output dir.
    With `real_config`: a real run instead (no `-stub`, that config added with `-c`, `docker` in place of the
    stand-ins on PATH)."""
    scratch = Path(tempfile.mkdtemp(prefix="evalrun-", dir=str(scratch_parent) if scratch_parent else None))
    try:
        if real_config is None:
            env = nextflow_tools.nextflow_env(scratch, path_prefix=str(STANDINS))
            mode = ["-stub"]
        else:
            docker_dir, docker_env = _docker_env()
            env = {**nextflow_tools.nextflow_env(scratch, path_prefix=docker_dir), **docker_env}
            mode = ["-c", str(real_config)]
        env["NXF_CACHE_DIR"] = str(scratch / "cache")
        cmd = [
            nextflow_tools.toolchain()["NF_26107"],
            "-log",
            str(scratch / "nextflow.log"),
            "-q",
            "run",
            "main.nf",
            *mode,
            "-w",
            str(scratch / "work"),
            "-output-dir",
            str(scratch / "results"),
            *args,
        ]
        try:
            p = subprocess.run(
                cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL
            )
            rc, out, err = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            rc = None
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        ok = rc == 0 and "ERROR ~" not in out + err
        results = _read_results(scratch / "results") if ok else {}
        sources = _result_sources(scratch / "results", scratch / "work") if ok else {}
        return RunResult(ok, rc, out, err, results, sources)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def nextflow_lint_json(cwd: Path, files: list[str], *, scratch_parent: Path | None = None) -> dict:
    """`nextflow lint -o json <files>` in `cwd`: {'errors': [...], 'warnings': [...]} (each with filename/line/message)."""
    if not files:
        return {"errors": [], "warnings": []}
    scratch = Path(tempfile.mkdtemp(prefix="evallint-", dir=str(scratch_parent) if scratch_parent else None))
    try:
        env = nextflow_tools.nextflow_env(scratch)
        p = subprocess.run(
            [nextflow_tools.toolchain()["NF_26107"], "lint", "-o", "json", *files],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=RUN_TIMEOUT_S,
        )
        out = p.stdout
        try:
            j = json.loads(out[out.index("{") :])
        except ValueError:
            return {
                "errors": [{"filename": "*", "startLine": 0, "message": "lint crashed: " + (out + p.stderr)[-300:]}],
                "warnings": [],
            }
        return {"errors": j.get("errors", []), "warnings": j.get("warnings", [])}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ----------------------------------------------------------------------------- output normalisation

_ABS_DIRS = re.compile(r"(?<![\w.~-])/(?:[^\s/,\[\]()'\"=:]+/)+")


_FLAT_LIST = re.compile(r"\[([^\[\]]*)\]")


def _sort_lists(line: str) -> str:
    """Sort the items of every innermost printed list: a glob-collected list of files comes in file-system order,
    which differs between runs (seen on snpclustering's metric plots)."""
    return _FLAT_LIST.sub(lambda m: "[%s]" % ", ".join(sorted(x.strip() for x in m.group(1).split(","))), line)


def view_lines(stdout: str) -> list[str]:
    """The workflow's printed lines, sorted, with absolute directories stripped (a file shows as its name) and the
    items of printed lists sorted, so a run in another scratch dir prints the same lines."""
    lines = [_sort_lists(_ABS_DIRS.sub("", ln.rstrip())) for ln in stdout.splitlines()]
    return sorted(ln for ln in lines if ln.strip())


def published_digest(results: dict[str, bytes]) -> dict[str, str]:
    """Relative path -> sha256 of the published bytes, with absolute directories stripped from text files (an
    index file that lists work-dir paths stays comparable)."""
    out = {}
    for rel, b in sorted(results.items()):
        try:
            text = b.decode("utf-8")
            b = _ABS_DIRS.sub("", text).encode("utf-8")
        except UnicodeDecodeError:
            pass
        out[rel] = sha256_bytes(b)
    return out
