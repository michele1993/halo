"""The five Mistral Vibe v1.0.6 tools (bash, grep, read_file, search_replace, write_file), ported
to the standard library so their schemas, result text and error text match Vibe's.

Source: https://github.com/mistralai/mistral-vibe, tag v1.0.6 (commit cf54a47),
`vibe/core/tools/builtins/`, Apache License 2.0; see ../NOTICE. Each module says what it keeps
exactly, what it changes and what it drops.

Each tool module defines NAME, MODEL (Vibe's args class name, used in validation errors),
DESCRIPTION, PARAMETERS (the JSON schema Vibe sends, from pydantic, titles removed), FIELDS, and
`run(args, ctx) -> dict` returning the result fields in Vibe's order or raising ToolError.
"""

from __future__ import annotations

from typing import Any

from . import bash, grep, read_file, search_replace, write_file
from ._common import (
    DISPLAY_ROOT,
    ArgsError,
    Ctx,
    Field,
    ToolError,
    failed_call_text,
    result_text,
    tool_error_text,
    validate,
)

TOOLS = {m.NAME: m for m in (bash, grep, read_file, search_replace, write_file)}


def schema(name: str) -> dict[str, Any]:
    """The tool's entry in the tool list, in Vibe's AvailableTool shape."""
    m = TOOLS[name]
    return {"type": "function", "function": {"name": m.NAME, "description": m.DESCRIPTION, "parameters": m.PARAMETERS}}


def call(name: str, raw_args: Any, ctx: Ctx) -> str:
    """Validate and run one Vibe tool; returns the exact text Vibe would send back."""
    m = TOOLS[name]
    try:
        args = validate(m.MODEL, m.FIELDS, raw_args)
    except ArgsError as e:
        return failed_call_text(name, f"Invalid arguments: {e}")
    try:
        return result_text(m.run(args, ctx))
    except ToolError as e:
        return tool_error_text(name, str(e))
    except Exception as e:  # Vibe wraps most failures in ToolError; never let one escape
        return tool_error_text(name, str(e))


__all__ = [
    "DISPLAY_ROOT",
    "TOOLS",
    "ArgsError",
    "Ctx",
    "Field",
    "ToolError",
    "call",
    "failed_call_text",
    "result_text",
    "schema",
    "tool_error_text",
    "validate",
]
