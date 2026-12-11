"""The eval's task list (S1): the val tasks of the full split (`eval_common.SPLIT_FILE`) with the orchestrator's
request from the request file (`eval_common.DEFAULT_REQUESTS`, or `--requests`). A placeholder request is used only
when explicitly allowed (replay tests, where the request text is never read by a model).

A val task is (kind, item, hidden). Default val tasks per val workflow W with its two fixed hideable modules h (the
split's `hideable`):
    workflow k=0, workflow k=len(h) (both hidden), pipeline_registry k=0, pipeline_hidden k=1 (h[0] hidden)
and one `module` task per val module: 16 x 4 + 45 = 109. A `--tasks` JSONL overrides this.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C  # noqa: E402


@dataclass(frozen=True)
class EvalTask:
    suite: str  # 'val'
    kind: str  # module | workflow | pipeline_registry | pipeline_hidden
    item: str  # corpus path
    hidden: tuple[str, ...] = ()
    request: str = ""
    request_source: str = ""  # 'file:<path>' | 'placeholder'
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def k(self) -> int:
        return len(self.hidden)

    @property
    def task_id(self) -> str:
        h = ("+" + "+".join(self.hidden)) if self.hidden else ""
        return "%s:%s:k%d%s" % (self.kind, self.item, self.k, h)

    @property
    def safe_id(self) -> str:
        return self.task_id.replace("/", "__").replace(":", "-").replace("+", "_")

    def to_json(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        d["task_id"] = self.task_id
        return d

    @staticmethod
    def from_json(d: dict) -> "EvalTask":
        return EvalTask(
            suite=d.get("suite", "val"),
            kind=d["kind"],
            item=d["item"],
            hidden=tuple(d.get("hidden", ())),
            request=d.get("request", ""),
            request_source=d.get("request_source", ""),
            meta=d.get("meta", {}),
        )


def load_split(path: Path = C.SPLIT_FILE) -> dict:
    return json.loads(Path(path).read_text())


def default_val_specs(split: dict) -> list[tuple[str, str, tuple[str, ...]]]:
    specs = []
    for w in split["workflows"]["val"]:
        h = tuple(split["hideable"].get(w, []))
        specs.append(("workflow", w, ()))
        if h:
            specs.append(("workflow", w, tuple(sorted(h))))
        specs.append(("pipeline_registry", w, ()))
        specs.append(("pipeline_hidden", w, (h[0],) if h else ()))
    for m in split["modules"]["val"]:
        specs.append(("module", m, ()))
    return specs


# ----------------------------------------------------------------------------- requests


def _request_files(requests: Path) -> dict:
    """Index a requests directory (`<kind>__<item with / as __>[__k<k>].txt`, the pilot's naming) or a JSONL file
    (`{"kind", "item", "hidden", "request"}` per line, preferred: it names the hidden modules)."""
    out: dict = {}
    if requests.is_file():
        for ln in requests.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                out[(r["kind"], r["item"], tuple(sorted(r.get("hidden", ()))))] = (r["request"], "file:%s" % requests)
        return out
    kinds = ("pipeline_registry", "pipeline_hidden", "workflow", "module")
    for f in sorted(requests.glob("*.txt")):
        stem = f.stem
        kind = next((k for k in kinds if stem.startswith(k + "__")), None)
        if not kind:
            continue
        rest = stem[len(kind) + 2 :]
        k = None
        if "__k" in rest and rest.rsplit("__k", 1)[1].isdigit():
            rest, ks = rest.rsplit("__k", 1)
            k = int(ks)
        out[(kind, rest, k)] = (f.read_text().strip(), "file:%s" % f)
    return out


def find_request(kind: str, item: str, hidden: tuple[str, ...], index: dict) -> tuple[str, str] | None:
    key = (kind, item.replace("/", "__"), len(hidden))
    for cand in ((kind, item, tuple(sorted(hidden))), key, (kind, item.replace("/", "__"), None)):
        if cand in index:
            if cand[2] is None and hidden:
                continue  # a file without k is the k=0 request
            return index[cand]
    return None


def placeholder_request(kind: str, item: str, hidden: tuple[str, ...]) -> str:
    return "PLACEHOLDER request (no card or request file yet): task %s for %s, hidden %s." % (
        kind,
        item,
        ",".join(hidden) or "none",
    )


def val_tasks(
    *,
    requests: Path | None = None,
    allow_placeholder: bool = False,
    specs: list[tuple[str, str, tuple[str, ...]]] | None = None,
    split: dict | None = None,
) -> list[EvalTask]:
    split = split or load_split()
    specs = specs if specs is not None else default_val_specs(split)
    index = _request_files(requests or C.DEFAULT_REQUESTS)
    tasks, missing = [], []
    for kind, item, hidden in specs:
        found = find_request(kind, item, hidden, index)
        if found:
            req, src = found
        elif allow_placeholder:
            req, src = placeholder_request(kind, item, hidden), "placeholder"
        else:
            missing.append("%s %s %s" % (kind, item, ",".join(hidden)))
            continue
        tasks.append(EvalTask("val", kind, item, tuple(hidden), req, src))
    if missing:
        raise SystemExit(
            "no request for %d val tasks (pass --requests, or --allow-placeholder for replay tests):\n  %s"
            % (len(missing), "\n  ".join(missing))
        )
    return tasks


def load_tasks_file(path: Path, *, requests: Path | None = None, allow_placeholder: bool = False) -> list[EvalTask]:
    rows = [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]
    tasks = []
    specs = []
    for r in rows:
        if r.get("request"):
            tasks.append(EvalTask.from_json({**r, "request_source": r.get("request_source", "file:%s" % path)}))
        else:
            specs.append((r["kind"], r["item"], tuple(r.get("hidden", ()))))
    if specs:
        tasks.extend(val_tasks(requests=requests, allow_placeholder=allow_placeholder, specs=specs))
    return tasks


def select(tasks: list[EvalTask], patterns: list[str] | None) -> list[EvalTask]:
    if not patterns:
        return tasks
    return [t for t in tasks if any(p in t.task_id for p in patterns)]


if __name__ == "__main__":
    for t in val_tasks(allow_placeholder=True):
        print(t.task_id, t.request_source, len(t.request), sep="\t")
