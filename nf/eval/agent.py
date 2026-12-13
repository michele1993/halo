"""The agent loop: one episode = one task, one seed, one fresh workspace.

The fixed system prompt (`eval_common.SYSTEM_PROMPT_FILE`: v10) + the 8 tools + the single user request go to the backend; every tool call is run with
`agent_env.tools.run_tool` (the dispatcher used for data generation, so results match training); the loop stops at
the first assistant turn without tool calls (the final message) or after 24 assistant turns (plan section 9).

The trajectory is saved as a row in the plan's section 9 shape (`id`, `messages`, `tools`,
`masked_assistant_turns`, `meta`), so step 18 can sample from it. What the model wrote is saved next to it
(`files/`, every file outside `modules/nf-core/` that is new or changed, and `deleted.json`), so scoring can rebuild
the final workspace without re-running the model.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C  # noqa: E402
from backends import AssistantTurn, Backend, BackendError, ContextOverflow  # noqa: E402
from tasks import EvalTask  # noqa: E402

import tools as agent_tools  # noqa: E402  (agent_env/tools.py)
import workspace as agent_ws  # noqa: E402  (agent_env/workspace.py)
from registry import WORKSPACE_REGISTRY  # noqa: E402

SKIP_DIRS = {"work", ".nextflow", ".git"}  # run folders a `bash` call could leave behind


# ----------------------------------------------------------------------------- workspaces


def build_task_workspace(task: EvalTask, dest: Path) -> agent_ws.Workspace:
    """A fresh workspace: `build_workspace` (hidden modules left out)."""
    spec = agent_ws.TaskSpec(task.kind, task.item, tuple(task.hidden))
    return agent_ws.build_workspace(spec, dest, corpus=C.CORPUS, index=C.INDEX)


def manifest(root: Path) -> dict[str, str]:
    out = {}
    for r, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for f in files:
            p = Path(r) / f
            if p.is_symlink() or not p.is_file():
                continue
            if f.startswith(".nextflow.log"):
                continue
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def snapshot(root: Path, before: dict[str, str], dest: Path) -> dict:
    """Copy new or changed files to dest/files; record deletions and registry edits."""
    after = manifest(root)
    changed = sorted(p for p, h in after.items() if before.get(p) != h)
    deleted = sorted(p for p in before if p not in after)
    files = dest / "files"
    if files.exists():
        shutil.rmtree(files)
    for p in changed:
        d = files / p
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / p, d)
        os.chmod(d, os.stat(root / p).st_mode & 0o777)  # keep the exec bit (convention rule on scripts/)
    reg = WORKSPACE_REGISTRY + "/"
    info = {
        "written": [p for p in changed if not p.startswith(reg)],
        "registry_edits": [p for p in changed + deleted if p.startswith(reg)],
        "deleted": [p for p in deleted if not p.startswith(reg)],
    }
    (dest / "changes.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


# ----------------------------------------------------------------------------- the loop


class PrefixMismatch(Exception):
    """A replayed prefix call returned something other than the recorded episode saw."""


def _same_result(name: str, got: str, want: str) -> bool:
    if name == "nextflow_run":  # run output holds run names and timings: compare the exit status line
        return got.splitlines()[:1] == want.splitlines()[:1]
    return got == want


def replay_prefix(prefix: list[dict], ws: agent_ws.Workspace) -> int:
    """Run the tool calls of a recorded episode's opening turns (`prefix`, after the system and user messages) in
    `ws` and return its assistant-turn count. Raises PrefixMismatch when a result differs from the recorded one."""
    n, i = 0, 0
    while i < len(prefix):
        m = prefix[i]
        i += 1
        if m["role"] != "assistant":
            continue
        n += 1
        for tc in m.get("tool_calls") or []:
            if i >= len(prefix) or prefix[i]["role"] != "tool":
                raise PrefixMismatch("turn %d: a call without its recorded result" % (n - 1))
            name = tc["function"]["name"]
            got = agent_tools.run_tool(name, tc["function"]["arguments"], ws)
            if not _same_result(name, got, prefix[i]["content"]):
                raise PrefixMismatch("turn %d: %s returned a different result" % (n - 1, name))
            i += 1
    return n


@dataclass
class Episode:
    row: dict
    dir: Path  # holds files/ and changes.json
    status: str


def episode_id(run_name: str, task: EvalTask, seed: int) -> str:
    return "eval:%s:%s:s%d" % (run_name, task.task_id, seed)


def sample_seed(seed: int, task: EvalTask) -> int:
    """The per-episode sampling seed sent to the server: fixed by (seed, task), so reruns repeat."""
    return int.from_bytes(hashlib.sha256(("%d|%s" % (seed, task.task_id)).encode()).digest()[:4], "big") & 0x7FFFFFFF


def run_episode(
    task: EvalTask,
    backend: Backend,
    seed: int,
    out_dir: Path,
    *,
    run_name: str,
    scratch: Path,
    turn_budget: int = C.TURN_BUDGET,
    keep_workspace: bool = False,
    prefix: list[dict] | None = None,
) -> Episode:
    """One episode. With `prefix` (a recorded episode's messages up to a turn boundary, opening with this task's
    system prompt and request), its tool calls are replayed first and the model continues from there; the turn
    budget counts the prefix's turns. Raises PrefixMismatch if the replay differs from the recording."""
    eid = episode_id(run_name, task, seed)
    ep_dir = Path(out_dir) / "episodes" / ("%s__s%d" % (task.safe_id, seed))
    ep_dir.mkdir(parents=True, exist_ok=True)
    ws_parent = Path(tempfile.mkdtemp(prefix="ws-%s-s%d-" % (task.safe_id[:60], seed), dir=str(scratch)))
    ws_dir = ws_parent / "ws"
    t0 = time.time()
    ws = build_task_workspace(task, ws_dir)
    before = manifest(ws.root)
    sys_prompt = C.system_prompt()  # read at run time: the prompt file may change between runs
    messages: list[dict] = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": task.request}]
    tools = agent_tools.TOOL_SCHEMAS
    status, error = "budget", ""
    stats = {
        "tool_calls": 0,
        "tool_errors": 0,
        "invalid_json_args": 0,
        "unknown_tools": 0,
        "by_tool": {},
        "finish_reasons": [],
        "completion_tokens": 0,
        "prompt_tokens_last": 0,
    }
    n_turns = 0
    if prefix is not None:
        if prefix[:2] != messages:
            shutil.rmtree(ws_parent, ignore_errors=True)
            raise ValueError("the prefix must open with this task's system prompt and request")
        try:
            n_turns = replay_prefix(prefix[2:], ws)
        except PrefixMismatch:
            shutil.rmtree(ws_parent, ignore_errors=True)
            raise
        messages = [dict(m) for m in prefix]
    n_prefix = n_turns
    s_seed = sample_seed(seed, task)
    try:
        while n_turns < turn_budget:
            turn: AssistantTurn = backend.complete(messages, tools, seed=s_seed + n_turns, episode_id=eid)
            n_turns += 1
            stats["finish_reasons"].append(turn.finish_reason)
            stats["completion_tokens"] += int(turn.usage.get("completion_tokens") or 0)
            stats["prompt_tokens_last"] = int(turn.usage.get("prompt_tokens") or stats["prompt_tokens_last"])
            msg: dict = {"role": "assistant", "content": turn.content or ""}
            if turn.tool_calls:
                calls = []
                for tc in turn.tool_calls:
                    args, ok = C.canonical_args(tc.arguments)
                    if not ok:
                        stats["invalid_json_args"] += 1
                    calls.append({"type": "function", "function": {"name": tc.name, "arguments": args}})
                msg["tool_calls"] = calls
            messages.append(msg)
            if not turn.tool_calls:
                status = "final"
                break
            for tc in msg["tool_calls"]:
                name, args = tc["function"]["name"], tc["function"]["arguments"]
                result = agent_tools.run_tool(name, args, ws)
                stats["tool_calls"] += 1
                stats["by_tool"][name] = stats["by_tool"].get(name, 0) + 1
                if name not in agent_tools.TOOL_NAMES:
                    stats["unknown_tools"] += 1
                if result.startswith(("<tool_error>", "Error: ")):
                    stats["tool_errors"] += 1
                messages.append({"role": "tool", "content": result})
    except ContextOverflow as e:
        status, error = "context_overflow", str(e)[:500]
    except BackendError as e:
        status, error = "backend_error", str(e)[:500]
    changes = snapshot(ws.root, before, ep_dir)
    final = messages[-1]["content"] if messages[-1]["role"] == "assistant" and status == "final" else ""
    row = {
        "id": eid,
        "messages": messages,
        "tools": tools,
        "masked_assistant_turns": [],
        "meta": {
            "source": "eval",
            "run": run_name,
            "suite": task.suite,
            "task_id": task.task_id,
            "kind": task.kind,
            "item": task.item,
            "hidden": list(task.hidden),
            "k": task.k,
            "seed": seed,
            "sample_seed": s_seed,
            "request_source": task.request_source,
            "corpus_commit": C.CORPUS_COMMIT,
            "system_prompt": C.SYSTEM_PROMPT_FILE.name,
            "system_prompt_sha256": C.sha256_bytes(sys_prompt.encode("utf-8")),
            "backend": backend.describe(),
            "status": status,
            "error": error,
            "assistant_turns": n_turns,
            **({"prefix_assistant_turns": n_prefix} if prefix is not None else {}),
            "turn_budget": turn_budget,
            "final_message_chars": len(final),
            "final_has_tool_call_text": "[TOOL_CALLS]" in final,
            "stats": stats,
            "written": changes["written"],
            "registry_edits": changes["registry_edits"],
            "deleted": changes["deleted"],
            "seconds": round(time.time() - t0, 1),
        },
    }
    (ep_dir / "row.json").write_text(json.dumps(row, ensure_ascii=False) + "\n")
    if not keep_workspace:
        shutil.rmtree(ws_parent, ignore_errors=True)
    return Episode(row, ep_dir, status)
