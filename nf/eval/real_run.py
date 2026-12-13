#!/usr/bin/env python3
"""Real runs: five eval pipelines run for real (no `-stub`) on small nf-core test inputs, with docker images pinned
per process (real_run_pin.json). An extra check reported beside the five scores, never merged into them.

A task passes when its pipeline run exits 0 and publishes the paths gold's real run publishes, with the same
content; a file whose content differs between two gold runs is compared by path only. A BAM or CRAM is compared by
its decoded alignment records (`samtools view`, header excluded: the header holds run-random IDs), and its index by
path only. A task whose gold run fails is `unscorable` (inputs or images unavailable), never counted.
Each process runs in the pinned image whose packages are exactly the ones its `conda` line declares (name and
version; channel ignored); a process with no such image fails the run, whatever its name.

    python3 -I real_run.py fetch --inputs DIR             # test inputs (sha256-checked) and the docker images
    python3 -I real_run.py gold --inputs DIR --out DIR    # gold's real runs, twice per task: all must pass
    python3 -I real_run.py check --run RUN --inputs DIR   # the episodes of an eval run folder (run_eval.py)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C  # noqa: E402
import score as S  # noqa: E402
from fetch_toolchain import download  # noqa: E402
from registry import INCLUDE_RE  # noqa: E402  (agent_env/registry.py)
from tasks import EvalTask, val_tasks  # noqa: E402

PIN_FILE = C.HERE / "real_run_pin.json"
PIN = json.loads(PIN_FILE.read_text())
REAL_RUN_TIMEOUT_S = 1200  # one real run, image already pulled (x86 images run emulated on an arm64 host)
RESULTS = "real_runs.jsonl"
SUMMARY = "real_runs.md"
REF_FORMAT = 3  # bump when what a gold reference holds changes (3: images chosen by declared packages)
DECODER = "SAMTOOLS_MERGE"  # the pinned process whose image decodes BAM/CRAM
INDEX_OF = {".bai": ".bam", ".crai": ".cram", ".csi": ".bam"}  # index suffix -> the data file type it indexes
NO_IMAGE = "nf-eval.invalid/no-pinned-image:0"  # every process the package lookup misses: its run fails
_PROCESS_RE = re.compile(r"^[ \t]*process\s+(\w+)\s*\{", re.M)
_CONDA_RE = re.compile(r"""^[ \t]*conda\s+(["'])(.*?)\1""", re.M)
_ALIAS_RE = re.compile(r"\b(\w+)\s+as\s+(\w+)")


class DecodeError(Exception):
    """A published BAM/CRAM that samtools cannot read."""


def is_real_task(task: EvalTask) -> bool:
    return task.kind.startswith("pipeline") and task.item in PIN["pipelines"]


def images() -> list[str]:
    return sorted({p["container"] for p in PIN["processes"].values()})


def fetch_inputs(dest: Path) -> Path:
    """Download the pinned test inputs into `dest` once (sha256-checked); returns `dest`."""
    for rel, sha in PIN["test_datasets"]["files"].items():
        f = dest / rel
        if f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest() == sha:
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        download(PIN["test_datasets"]["url"] + rel, sha, f)
    return dest


def pull_images() -> None:
    for image in images():
        r = subprocess.run(["docker", "pull", "-q", image], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit("docker pull %s failed: %s" % (image, (r.stderr or r.stdout).strip()[-400:]))
        print("pulled", image, flush=True)


def _docker(mount: Path, image: str, args: list[str]) -> subprocess.CompletedProcess:
    """`args` in `image` as the calling user, with `mount` at its own path; output captured as bytes."""
    d = str(mount)
    user = "%d:%d" % (os.getuid(), os.getgid())
    cmd = ["docker", "run", "--rm", "--platform", "linux/amd64", "-u", user, "-v", "%s:%s" % (d, d), image, *args]
    return subprocess.run(cmd, capture_output=True)


def verify_docker_sees(scratch: Path) -> None:
    """Raise unless a container sees files written in `scratch` (the task work dirs live there): a docker VM
    that shares only some host folders mounts the others empty."""
    probe = scratch / "docker-probe.txt"
    probe.write_text("ok\n")
    r = _docker(scratch, images()[0], ["cat", str(probe)])
    probe.unlink()
    if r.stdout.strip() != b"ok":
        err = r.stderr.decode(errors="replace").strip() or "mounted empty"
        raise SystemExit(
            "docker cannot see files under %s (%s): pass --scratch with a folder your docker VM shares "
            "(Colima: its `mounts`; Docker Desktop: File sharing)" % (scratch, err[-200:])
        )


def package_set(deps) -> frozenset[str]:
    """`name=version` of each conda dependency, channel dropped (`bioconda::bedtools=2.31.1` -> `bedtools=2.31.1`)."""
    return frozenset(d.split("::")[-1].replace("==", "=") for d in deps)


def env_dependencies(text: str) -> list[str]:
    """The top-level `dependencies:` items of an environment.yml (a nested `pip:` list is not one)."""
    out, inside, indent = [], False, None
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if not ln[0].isspace() and not s.startswith("-"):
            inside = s.startswith("dependencies:")
            continue
        if inside and s.startswith("- "):
            here = len(ln) - len(ln.lstrip())
            indent = here if indent is None else indent
            item = s[2:].strip().strip("'\"")
            if here == indent and not item.endswith(":"):
                out.append(item)
    return out


PINNED_IMAGES = {package_set(p["conda"].split()): p["container"] for p in PIN["processes"].values()}


def _declared(body: str, module_dir: Path) -> frozenset[str] | str:
    """The packages a process body's `conda` line declares, or why there are none."""
    m = _CONDA_RE.search(body)
    if not m:
        return "no conda line"
    spec = m.group(2).replace("${moduleDir}", str(module_dir)).replace("$moduleDir", str(module_dir))
    if not spec.endswith((".yml", ".yaml")):
        return package_set(spec.split())
    env = Path(spec)
    if not env.is_file():
        return "its environment file %s is missing" % os.path.relpath(env, module_dir)
    return package_set(env_dependencies(env.read_text()))


def assign_images(root: Path) -> tuple[dict[str, str], list[str]]:
    """(process or alias name -> pinned image, problems) for every process `root/main.nf` reaches through its
    includes: the image is the one whose packages equal the process's declared ones."""
    names: dict[str, str] = {}
    problems: list[str] = []
    aliases: list[tuple[str, str]] = []
    todo, seen = [root / "main.nf"], set()
    while todo:
        f = todo.pop()
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        text = S.strip_comments(f.read_text(errors="replace"))
        for m in INCLUDE_RE.finditer(text):
            aliases += _ALIAS_RE.findall(m.group("names"))
            tgt = Path(os.path.normpath(f.parent / m.group("path")))
            todo.append(tgt / "main.nf" if tgt.is_dir() else tgt if tgt.suffix else tgt.with_suffix(".nf"))
        starts = list(_PROCESS_RE.finditer(text))
        for i, m in enumerate(starts):
            body = text[m.start() : starts[i + 1].start() if i + 1 < len(starts) else len(text)]
            name, want = m.group(1), _declared(body, f.parent)
            image = PINNED_IMAGES.get(want) if isinstance(want, frozenset) else None
            if image is None:
                why = want if isinstance(want, str) else "declares %s" % (" ".join(sorted(want)) or "nothing")
                problems.append("%s: %s, which no pinned image provides" % (name, why))
            elif names.setdefault(name, image) != image:
                problems.append("%s: defined twice with different packages" % name)
    for orig, alias in aliases:
        if orig in names:
            names.setdefault(alias, names[orig])
    return names, problems


def write_config(dest: Path, images_by_name: dict[str, str]) -> Path:
    """The Nextflow config of a real run: docker, each named process's image (config beats the process's own
    directives), and an image that cannot exist for any other process."""
    lines = ["docker.enabled = true", "docker.runOptions = '-u $(id -u):$(id -g) --platform linux/amd64'", "process {"]
    lines.append("    container = '%s'" % NO_IMAGE)
    for name, image in sorted(images_by_name.items()):
        lines.append("    withName: '%s' { container = '%s' }" % (name, image))
    lines.append("}")
    dest.write_text("\n".join(lines) + "\n")
    return dest


def overlay_inputs(root: Path, item: str, inputs: Path) -> None:
    """Replace the pipeline's stub-sized fixtures with the real test inputs (same names, so params.yaml holds)."""
    for name, rel in PIN["pipelines"][item].items():
        dst = root / name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        shutil.copyfile(inputs / rel, dst)


def indexed_file(rel: str) -> str | None:
    """The BAM/CRAM a published index file indexes (`x.cram.crai` -> `x.cram`, `x.bai` -> `x.bam`), else None."""
    for suffix, data in INDEX_OF.items():
        if rel.endswith(suffix):
            base = rel[: -len(suffix)]
            return base if base.endswith(tuple(INDEX_OF.values())) else base + data
    return None


def reads_normalizer(root: Path, scratch: Path, item: str) -> Callable[[str, bytes], bytes]:
    """`normalize` for score.run_target: a BAM/CRAM becomes its decoded alignment records (`samtools view` in the
    pinned image, header excluded; a CRAM against the pipeline's `cram_reference` input), other files are kept.
    Raises DecodeError for a file samtools cannot read, SystemExit for a CRAM of a pipeline with no reference."""

    def normalize(rel: str, b: bytes) -> bytes:
        if not rel.endswith((".bam", ".cram")):
            return b
        args = []
        if rel.endswith(".cram"):
            ref = PIN.get("cram_reference", {}).get(item)
            if not ref:
                raise SystemExit("%s publishes a CRAM (%s) but real_run_pin.json names no cram_reference" % (item, rel))
            args = ["-T", str(root / ref)]
        d = Path(tempfile.mkdtemp(prefix="decode-", dir=scratch))
        try:
            f = d / Path(rel).name
            f.write_bytes(b)
            r = _docker(scratch, PIN["processes"][DECODER]["container"], ["samtools", "view", *args, str(f)])
        finally:
            shutil.rmtree(d, ignore_errors=True)
        if r.returncode != 0:
            raise DecodeError("%s does not decode: %s" % (rel, r.stderr.decode(errors="replace").strip()[-300:]))
        return r.stdout

    return normalize


def _run(root: Path, scratch: Path, item: str) -> dict:
    images_by_name, problems = assign_images(root)
    if problems:
        return {"ok": False, "files": {}, "error": "no pinned image: " + "; ".join(problems)}
    return S.run_target(
        root,
        "pipeline",
        scratch,
        real_config=write_config(scratch / "real.config", images_by_name),
        timeout=REAL_RUN_TIMEOUT_S,
        normalize=reads_normalizer(root, scratch, item),
    )


def reference(task: EvalTask, inputs: Path, refs_dir: Path | None, scratch: Path) -> dict:
    """Gold's real run, twice: {ok, files, unstable_files, error}; cached in `refs_dir`."""
    spec = S.agent_ws.TaskSpec(task.kind, task.item, tuple(task.hidden))
    tmp = Path(tempfile.mkdtemp(prefix="realref-", dir=scratch))
    try:
        ws = S.agent_ws.build_workspace(spec, tmp / "ws", corpus=C.CORPUS, index=C.INDEX)
        gold = S.gold_files(spec, ws)
        key = hashlib.sha256(
            json.dumps([REF_FORMAT, PIN, C.CORPUS_COMMIT, task.task_id, sorted(gold.items())]).encode()
        ).hexdigest()[:16]
        cache = refs_dir / ("%s.%s.json" % (task.safe_id, key)) if refs_dir else None
        if cache and cache.is_file():
            return json.loads(cache.read_text())
        S.write_gold_with_modes(gold, ws.root)
        overlay_inputs(ws.root, task.item, inputs)
        try:
            a, b = _run(ws.root, tmp, task.item), _run(ws.root, tmp, task.item)
        except DecodeError as e:
            return {"task_id": task.task_id, "ok": False, "files": {}, "unstable_files": [], "error": str(e)}
        ref = {
            "task_id": task.task_id,
            "ok": a["ok"] and b["ok"] and bool(a["files"]),
            "files": a["files"],
            "unstable_files": sorted(p for p in a["files"] if b["files"].get(p) != a["files"][p]),
            "error": a["error"] or b["error"] or ("" if a["files"] else "gold published nothing"),
        }
        if cache and ref["ok"]:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(ref, indent=1) + "\n")
        return ref
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def compare(ref: dict, got: dict) -> dict:
    """The pass rule: the run exits 0, publishes gold's paths and nothing else, with gold's content where gold's
    two runs agree; an index of a BAM/CRAM gold publishes is compared by path (its reads are compared)."""
    if not got["ok"]:
        return {"pass": False, "why": "run failed: " + got["error"]}
    want, have = ref["files"], got["files"]
    path_only = set(ref["unstable_files"]) | {p for p in want if indexed_file(p) in want}
    missing = sorted(set(want) - set(have))
    extra = sorted(set(have) - set(want))
    differ = sorted(p for p in set(want) & set(have) if p not in path_only and want[p] != have[p])
    why = "; ".join(
        "%s: %s" % (k, ", ".join(v[:4]) + (" ..." if len(v) > 4 else ""))
        for k, v in (("missing", missing), ("unexpected", extra), ("differ", differ))
        if v
    )
    return {"pass": not why, "why": why, "missing": missing, "unexpected": extra, "differ": differ}


def check_episode(task: EvalTask, ep_dir: Path, ref: dict, inputs: Path, scratch: Path) -> dict:
    res = {"task_id": task.task_id, "kind": task.kind, "item": task.item}
    if not ref["ok"]:
        return {**res, "scorable": False, "pass": None, "why": "gold's real run fails: " + ref["error"]}
    ch = json.loads((ep_dir / "changes.json").read_text())
    tmp = Path(tempfile.mkdtemp(prefix="realrun-", dir=scratch))
    try:
        root, _written, _edits = S.rebuild(task, ep_dir / "files", ch.get("deleted", []), tmp / "ws")
        overlay_inputs(root, task.item, inputs)
        try:
            got = _run(root, tmp, task.item)
        except DecodeError as e:
            return {**res, "scorable": True, "pass": False, "why": "differ: " + str(e)}
        return {**res, "scorable": True, **compare(ref, got)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def summary_lines(results: list[dict]) -> list[str]:
    """Passed / scorable per seed and overall."""
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for r in results:
        by_seed[r["seed"]].append(r)
    lines = ["## Real runs (%d pipelines, pinned containers; not part of the five scores)" % len(PIN["pipelines"])]
    lines += ["", "| seed | passed | scorable | unscorable |", "|---|---|---|---|"]
    tot = [0, 0, 0]
    for seed in sorted(by_seed):
        rs = by_seed[seed]
        ok = sum(r["pass"] is True for r in rs)
        sc = sum(r["scorable"] for r in rs)
        tot = [tot[0] + ok, tot[1] + sc, tot[2] + len(rs) - sc]
        lines.append("| %d | %d | %d | %d |" % (seed, ok, sc, len(rs) - sc))
    lines.append("| all | %d | %d | %d |" % tuple(tot))
    return lines


def cmd_fetch(a) -> int:
    fetch_inputs(a.inputs)
    pull_images()
    return 0


def cmd_gold(a) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="nf-real-gold-", dir=a.scratch))
    verify_docker_sees(scratch)
    tasks = [t for t in val_tasks() if is_real_task(t)]
    try:
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            refs = list(ex.map(lambda t: reference(t, a.inputs, a.out / "real_refs", scratch), tasks))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    bad = [r["task_id"] for r in refs if not r["ok"]]
    for r in refs:
        print(
            "%-70s ok=%s files=%d unstable=%s %s"
            % (r["task_id"][:70], r["ok"], len(r["files"]), r["unstable_files"], r["error"][:200]),
            flush=True,
        )
    print("%d/%d gold real runs pass" % (len(refs) - len(bad), len(refs)))
    return 1 if bad else 0


def cmd_check(a) -> int:
    run = a.run.resolve()
    dest = (a.dest or run).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((run / "config.json").read_text())
    by_id = {t["task_id"]: EvalTask.from_json(t) for t in cfg["tasks"]}
    rows = [json.loads(ln)["meta"] for ln in (run / "trajectories.jsonl").read_text().splitlines() if ln.strip()]
    jobs = [(by_id[m["task_id"]], m["seed"]) for m in rows if is_real_task(by_id[m["task_id"]])]
    scratch = Path(tempfile.mkdtemp(prefix="nf-real-", dir=a.scratch))
    verify_docker_sees(scratch)
    refs_dir = a.refs or dest / "real_refs"
    refs = {}
    try:
        for task in {t.task_id: t for t, _ in jobs}.values():  # one gold reference per task, before the episodes
            refs[task.task_id] = reference(task, a.inputs, refs_dir, scratch)

        def job(ts):
            task, seed = ts
            ep = run / "episodes" / ("%s__s%d" % (task.safe_id, seed))
            return {**check_episode(task, ep, refs[task.task_id], a.inputs, scratch), "seed": seed}

        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            results = []
            for r in ex.map(job, jobs):
                results.append(r)
                print("%-70s s%d pass=%s %s" % (r["task_id"][:70], r["seed"], r["pass"], r["why"][:160]), flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    (dest / RESULTS).write_text("".join(json.dumps(r) + "\n" for r in results))
    lines = summary_lines(results)
    (dest / SUMMARY).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the test inputs and pull the pinned images")
    g = sub.add_parser("gold", help="gold's real runs (all must pass)")
    c = sub.add_parser("check", help="real runs of the episodes in an eval run folder")
    g.add_argument("--out", type=Path, required=True, help="where the gold reference cache goes")
    c.add_argument("--run", type=Path, required=True, help="a run_eval.py run folder")
    c.add_argument("--dest", type=Path, help="where real_runs.jsonl / real_runs.md go (default: --run)")
    c.add_argument("--refs", type=Path, help="gold reference cache (default: DEST/real_refs)")
    for p in (f, g, c):
        p.add_argument("--inputs", type=Path, required=True, help="test-input folder (fetch fills it)")
    for p in (g, c):
        p.add_argument("--jobs", type=int, default=2)
        p.add_argument("--scratch", type=Path, default=None, help="parent of the scratch dir (default: $TMPDIR)")
    a = ap.parse_args(argv)
    a.inputs = a.inputs.expanduser().resolve()
    return {"fetch": cmd_fetch, "gold": cmd_gold, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
