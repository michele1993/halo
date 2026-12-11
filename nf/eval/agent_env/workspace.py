"""A fresh workspace per task: the visible registry in `modules/nf-core/`, an empty `modules/local/`,
and for pipeline tasks the pipeline's `params.yaml`, samplesheets and fixtures at the root.

Hidden = the spec's `hidden` paths, plus the target itself for `module`, `workflow` and
`pipeline_hidden` tasks, plus, transitively, every registry workflow that includes something hidden.

Registry module directories are copied (never symlinked or hard-linked): the model can't learn
where modules physically live, and a write into `modules/nf-core/` never reaches the corpus.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

try:  # as part of the agent_env package, or with agent_env/ on sys.path
    from .registry import MODULES_REL, PIPELINES_REL, WORKSPACE_REGISTRY, Registry, load_index, search_text
except ImportError:
    from registry import MODULES_REL, PIPELINES_REL, WORKSPACE_REGISTRY, Registry, load_index, search_text

TASK_KINDS = ("module", "workflow", "pipeline_registry", "pipeline_hidden")
LOCAL = "modules/local"
# pipeline folder entries that are never given to the model
PIPELINE_SKIP = {"main.nf", "modules", "results", "bin", "work", ".nextflow"}

_INDEX_CACHE: dict[str, list[dict]] = {}


@dataclass(frozen=True)
class TaskSpec:
    kind: str  # 'module' | 'workflow' | 'pipeline_registry' | 'pipeline_hidden'
    item: str  # corpus path: 'samtools/sort' (module) or 'bam_sort_stats_samtools' (workflow/pipeline)
    hidden: tuple[str, ...] = ()  # extra corpus paths hidden from the registry (the k hidden modules)


@dataclass
class Workspace:
    root: Path
    spec: TaskSpec
    hidden_paths: frozenset[str]  # every corpus path left out of this workspace
    entries: dict[str, dict] = field(repr=False)  # the full index, by corpus path
    corpus: Path | None = None  # where the registry was copied from (for gold files)
    _registry: Registry | None = field(default=None, repr=False)

    def visible(self) -> list[str]:
        return sorted(p for p in self.entries if p not in self.hidden_paths)

    @property
    def registry(self) -> Registry:
        if self._registry is None:
            self._registry = Registry([self.entries[p] for p in self.visible()])
        return self._registry

    def search_modules(self, query: str, limit: int | None = None) -> str:
        """The `search_modules` result text. Raises ValueError for a bad query or limit."""
        return search_text(self.registry, query, limit)

    def written_paths(self) -> list[str]:
        """Corpus paths a perfect agent writes under modules/local/ (target first, then its hidden closure)."""
        return written_paths(self.spec, self.entries, self.hidden_paths)


def _load(index: Path) -> dict[str, dict]:
    key = str(Path(index).resolve())
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = load_index(Path(index))
    return {e["path"]: e for e in _INDEX_CACHE[key]}


def hidden_closure(spec: TaskSpec, entries: dict[str, dict]) -> frozenset[str]:
    hidden = set(spec.hidden)
    if spec.kind in ("module", "workflow", "pipeline_hidden"):
        hidden.add(spec.item)
    changed = True
    while changed:
        changed = False
        for p, e in entries.items():
            if e["kind"] == "workflow" and p not in hidden and any(i in hidden for i in e["includes"]):
                hidden.add(p)
                changed = True
    return frozenset(hidden)


def validate(spec: TaskSpec, entries: dict[str, dict]) -> None:
    if spec.kind not in TASK_KINDS:
        raise ValueError("unknown task kind %r" % spec.kind)
    if spec.item not in entries:
        raise ValueError("unknown item %r" % spec.item)
    e = entries[spec.item]
    if spec.kind == "module" and e["kind"] != "process":
        raise ValueError("%s is a workflow, not a process module" % spec.item)
    if spec.kind != "module" and e["kind"] != "workflow":
        raise ValueError("%s is a process module, not a workflow" % spec.item)
    if spec.kind.startswith("pipeline") and not e.get("pipeline"):
        raise ValueError("%s has no pipeline" % spec.item)
    if spec.kind == "pipeline_registry" and spec.hidden:
        raise ValueError("pipeline_registry tasks hide nothing (k=0); got hidden=%r" % (spec.hidden,))
    for h in spec.hidden:
        if h not in entries:
            raise ValueError("unknown hidden path %r" % h)
        if h == spec.item:
            raise ValueError("hidden repeats the item %r" % h)
    if len(set(spec.hidden)) != len(spec.hidden):
        raise ValueError("hidden has duplicates: %r" % (spec.hidden,))


def written_paths(spec: TaskSpec, entries: dict[str, dict], hidden: frozenset[str]) -> list[str]:
    """What a perfect agent writes under modules/local/: the target (unless it's in the registry)
    and every hidden module or workflow it uses, transitively, in dependency order (target first)."""
    if spec.kind == "pipeline_registry":
        roots = []
        # a pipeline_registry launcher includes visible workflows only: nothing to write
    else:
        roots = [spec.item]
    out: list[str] = []
    seen: set[str] = set()

    def visit(p: str) -> None:
        if p in seen:
            return
        seen.add(p)
        out.append(p)
        for inc in entries[p].get("includes", []):
            if inc in hidden:
                visit(inc)

    for r in roots:
        visit(r)
    return out


def _copy_file(src: Path, dst: Path) -> None:
    shutil.copyfile(src, dst)
    os.chmod(dst, os.stat(src).st_mode & 0o777)


def build_workspace(spec: TaskSpec, dest: Path, *, corpus: Path, index: Path) -> Workspace:
    """Create the workspace for `spec` at `dest` (which must not exist or be empty)."""
    entries = _load(index)
    validate(spec, entries)
    hidden = hidden_closure(spec, entries)
    corpus = Path(corpus).expanduser()
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("workspace dir is not empty: %s" % dest)
    mroot = corpus / MODULES_REL
    reg = dest / WORKSPACE_REGISTRY
    for p in sorted(entries):
        if p in hidden:
            continue
        for rel in entries[p]["files"]:
            d = reg / p / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            _copy_file(mroot / p / rel, d)
    (dest / LOCAL).mkdir(parents=True, exist_ok=True)
    if spec.kind.startswith("pipeline"):
        proot = corpus / PIPELINES_REL / spec.item
        for name in sorted(os.listdir(proot)):
            if name in PIPELINE_SKIP or name.startswith(".nextflow"):
                continue
            src = proot / name
            if src.is_symlink():
                continue
            if src.is_dir():
                shutil.copytree(src, dest / name, symlinks=False, copy_function=shutil.copyfile)
            else:
                _copy_file(src, dest / name)
    return Workspace(root=dest, spec=spec, hidden_paths=hidden, entries=entries, corpus=corpus)


def module_includes(entries: dict[str, dict], path: str) -> list[str]:
    """Process modules a workflow uses, directly or through inner workflows (for k draws)."""
    out: list[str] = []

    def visit(p: str) -> None:
        for inc in entries[p].get("includes", []):
            if entries[inc]["kind"] == "workflow":
                visit(inc)
            elif inc not in out:
                out.append(inc)

    visit(path)
    return sorted(out)
