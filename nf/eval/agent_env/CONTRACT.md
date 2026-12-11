# agent_env: the interface between the tools (sub-agent A) and the registry/workspace (sub-agent B)

Decisions live in `../final_SFT_plan.md` (sections 0, 5, 6, 7, 9, 11). This file fixes only the Python interface, so the two halves fit. Python 3.11+, standard library only (plus PyYAML if needed). Run every script with `python3 -I`.

## Package layout

```
agent_env/
  CONTRACT.md        this file
  tools.py           A: tool schemas + dispatcher
  vibe_tools/        A: the five Vibe tools, ported from Vibe v1.0.6 (Apache-2.0, attribution in NOTICE)
  nextflow_tools.py  A: nextflow_lint, nextflow_run
  registry.py        B: index build, BM25 search, search_modules schema and result text
  workspace.py       B: Workspace, build_workspace
  gold.py            B: gold files per task (include rewrite, copyright strip, test entries, fixtures)
  tests/             both: test_*.py, runnable with `python3 -I -m unittest discover agent_env/tests`
```

## Shared types (B owns `workspace.py`; A codes against this protocol and fakes it in tests)

```python
@dataclass(frozen=True)
class TaskSpec:
    kind: str            # 'module' | 'workflow' | 'pipeline_registry' | 'pipeline_hidden'
    item: str            # corpus path: 'samtools/sort' (module) or 'bam_sort_stats_samtools' (workflow/pipeline)
    hidden: tuple[str, ...] = ()   # extra corpus paths hidden from the registry (the k hidden modules)

class Workspace:
    root: Path                       # the workspace directory; every tool path is relative to it
    def search_modules(self, query: str, limit: int | None = None) -> str: ...   # result text, B defines the format
    # B may add more (e.g. visible(), hidden_paths), A must not depend on them.

def build_workspace(spec: TaskSpec, dest: Path, *, corpus: Path, index: Path) -> Workspace: ...
```

## Tools (A owns `tools.py`)

```python
TOOL_SCHEMAS: list[dict]   # OpenAI function format: {"type": "function", "function": {"name", "description", "parameters"}}
                           # all 8 tools, sorted by name; search_modules' entry imported from registry.SEARCH_MODULES_SCHEMA
def run_tool(name: str, arguments: dict, ws: Workspace) -> str   # the exact tool-result text the model sees
```

- `run_tool` never raises for a bad call by the model: it returns the error text the real tool would return.
- Same code path for data generation, sampling and the eval.

## Paths and environment

- Corpus (read-only): nextflow-pipeline-creation-examples at the commit in `../corpus_pin.json`, in `../corpus/`
  or `NF_SFT_CORPUS`. Never edit it.
- `NF_26107` (Nextflow 26.10.7), `JAVA_HOME` and `NXF_HOME` from the environment, or from the shell file `AGENT_ENV_SH`.
- Generic tool stand-ins for stub runs: `../data/standins/` on `PATH` (environment, not taught).
- Scratch output: a directory under `$TMPDIR` or a path given on the command line, never inside the corpus.
