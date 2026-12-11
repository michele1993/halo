"""The tool list and the one dispatcher shared by data generation, sampling and the eval.

    TOOL_SCHEMAS                       all 8 tools, OpenAI function format, sorted by name
    run_tool(name, arguments, ws)      the exact tool-result text the model sees; never raises

The five Vibe tools come from `vibe_tools` (Mistral Vibe v1.0.6, Apache-2.0, see NOTICE),
`nextflow_lint` and `nextflow_run` from `nextflow_tools`, and `search_modules` from sub-agent B's
`registry.SEARCH_MODULES_SCHEMA` and `Workspace.search_modules`.

The dispatcher behaves like Vibe's for every tool: an unknown tool gives
`<tool_error>{name}: Unknown tool '{name}'</tool_error>`; arguments that fail the tool's schema give
`<tool_error>{name}: Invalid arguments: {pydantic-style message}</tool_error>`; extra arguments are
ignored. Errors inside our own tools read `Error: {ExceptionType}: {message}` (plan section 6).
`arguments` may be a dict or the JSON string from the model's call (unparseable JSON counts as `{}`,
as in Vibe).

The workspace root is shown as `/workspace` in every result, and the host's home directory as `/root`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Protocol

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:  # flat imports of the sibling modules, whichever way this is imported
    sys.path.insert(0, str(_HERE))

import nextflow_tools  # noqa: E402
import vibe_tools  # noqa: E402
from vibe_tools import Ctx, Field  # noqa: E402

try:
    from registry import SEARCH_MODULES_SCHEMA  # noqa: E402

    SEARCH_MODULES_PLACEHOLDER = False
except ImportError:  # PLACEHOLDER until registry.py exists: keep the name and arguments of plan section 5
    SEARCH_MODULES_PLACEHOLDER = True
    SEARCH_MODULES_SCHEMA = {
        "type": "function",
        "function": {
            "name": "search_modules",
            "description": "PLACEHOLDER: registry.py is missing",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["query"],
            },
        },
    }


class Workspace(Protocol):
    """What the tools need from sub-agent B's Workspace."""

    root: Path

    def search_modules(self, query: str, limit: int | None = None) -> str: ...


SEARCH_MODULES_MODEL = "SearchModulesArgs"
SEARCH_MODULES_FIELDS = [Field("query", "str", required=True), Field("limit", "int", nullable=True)]

TOOL_SCHEMAS: list[dict] = sorted(
    [vibe_tools.schema(n) for n in vibe_tools.TOOLS]
    + [nextflow_tools.LINT_SCHEMA, nextflow_tools.RUN_SCHEMA, SEARCH_MODULES_SCHEMA],
    key=lambda s: s["function"]["name"],
)
TOOL_NAMES = [s["function"]["name"] for s in TOOL_SCHEMAS]

# our own tools: name -> (args model name, fields, function(args, ctx, ws) -> text)
_OWN = {
    nextflow_tools.LINT_NAME: (
        nextflow_tools.LINT_MODEL,
        nextflow_tools.LINT_FIELDS,
        lambda a, ctx, ws: nextflow_tools.nextflow_lint(a, ctx),
    ),
    nextflow_tools.RUN_NAME_TOOL: (
        nextflow_tools.RUN_MODEL,
        nextflow_tools.RUN_FIELDS,
        lambda a, ctx, ws: nextflow_tools.nextflow_run(a, ctx),
    ),
    "search_modules": (
        SEARCH_MODULES_MODEL,
        SEARCH_MODULES_FIELDS,
        lambda a, ctx, ws: ws.search_modules(a["query"], a["limit"]),
    ),
}


def _parse_arguments(arguments: Any) -> Any:
    if isinstance(arguments, (str, bytes)):
        try:
            return json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return {}
    if arguments is None:
        return {}
    return arguments


def run_tool(name: str, arguments: Any, ws: Workspace) -> str:
    """Run one tool call in `ws` and return the text the model sees. Never raises for a bad call."""
    ctx = Ctx(root=Path(ws.root))
    try:
        raw = _parse_arguments(arguments)
        if name in vibe_tools.TOOLS:
            return ctx.scrub(vibe_tools.call(name, raw, ctx))
        if name not in _OWN:
            return vibe_tools.failed_call_text(name, f"Unknown tool '{name}'")
        model, fields, fn = _OWN[name]
        try:
            args = vibe_tools.validate(model, fields, raw)
        except vibe_tools.ArgsError as e:
            return vibe_tools.failed_call_text(name, f"Invalid arguments: {e}")
        return ctx.scrub(fn(args, ctx, ws))
    except Exception as e:  # last resort: a bug in a tool must not stop an episode
        return ctx.scrub(f"Error: {type(e).__name__}: {e}")
