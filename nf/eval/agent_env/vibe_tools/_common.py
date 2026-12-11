"""Shared pieces of the Vibe tool ports: errors, workspace paths, argument validation, result text.

Mistral Vibe v1.0.6 (Apache-2.0, see ../NOTICE) builds a tool's result text in
`vibe/core/agent.py` as `"\\n".join(f"{k}: {v}" for k, v in result.model_dump().items())`,
wraps a `ToolError` as `<tool_error>{tool} failed: {message}</tool_error>`, and rejects a call
before it runs (`vibe/core/llm/format.py`) as `<tool_error>{tool}: Unknown tool '{tool}'</tool_error>`
or `<tool_error>{tool}: Invalid arguments: {pydantic ValidationError}</tool_error>`.
This module reproduces that text without pydantic: `validate` emulates pydantic 2's lax
validation and its error message for the argument types our tools use.

Paths: the model sees the workspace as `DISPLAY_ROOT` (`/workspace`), whatever its real location,
so results are the same in every run. Every path argument is normalised lexically and must stay
inside the workspace.
"""

from __future__ import annotations

import math
import os
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

DISPLAY_ROOT = "/workspace"
"""The absolute path the model sees for the workspace root."""

DISPLAY_HOME = "/root"
"""What `~` expands to, and what the host's home directory is shown as (outside the workspace)."""

TOOL_ERROR_TAG = "tool_error"
PYDANTIC_DOCS = "https://errors.pydantic.dev/2.12/v/"  # Vibe v1.0.6's uv.lock pins pydantic 2.12.5


class ToolError(Exception):
    """A failure the tool reports to the model (Vibe's `ToolError`)."""


class ArgsError(Exception):
    """Arguments that fail validation; the message is pydantic's `ValidationError` text."""


def tool_error_text(tool: str, message: str) -> str:
    """Vibe's text for a `ToolError` raised while the tool ran."""
    return f"<{TOOL_ERROR_TAG}>{tool} failed: {message}</{TOOL_ERROR_TAG}>"


def failed_call_text(tool: str, error: str) -> str:
    """Vibe's text for a call rejected before it ran (unknown tool, invalid arguments)."""
    return f"<{TOOL_ERROR_TAG}>{tool}: {error}</{TOOL_ERROR_TAG}>"


def result_text(fields: dict[str, Any]) -> str:
    """Vibe's success text: one `key: value` line per result field, values as `str()` prints them."""
    return "\n".join(f"{k}: {v}" for k, v in fields.items())


# ----------------------------------------------------------------------------- paths


@dataclass(frozen=True)
class Ctx:
    """Where a tool call runs: the real workspace root on this machine."""

    root: Path

    @property
    def real_roots(self) -> list[str]:
        """The spellings of the real root that can appear in output, longest first."""
        roots = {str(self.root), os.path.realpath(self.root), os.path.abspath(self.root)}
        return sorted(roots, key=len, reverse=True)

    def scrub(self, text: str) -> str:
        """Show the real root as DISPLAY_ROOT and the host home as DISPLAY_HOME."""
        for r in self.real_roots:
            text = text.replace(r, DISPLAY_ROOT)
        home = os.path.expanduser("~")
        if home not in ("", "/") and home != DISPLAY_HOME:
            for h in sorted({home, os.path.realpath(home)}, key=len, reverse=True):
                text = text.replace(h, DISPLAY_HOME)
        return text

    def unscrub_command(self, command: str) -> str:
        """Map DISPLAY_ROOT in a shell command back to the real root, so `/workspace/...` works."""
        real = str(self.root)
        if real == DISPLAY_ROOT:
            return command
        return re.sub(re.escape(DISPLAY_ROOT) + r"(?=/|\b|$)", lambda _m: real, command)


@dataclass(frozen=True)
class WsPath:
    """A path argument seen from the model's side and from the host's side."""

    joined: PurePosixPath  # DISPLAY_ROOT / arg, as pathlib joins it ('..' kept): Vibe's unresolved path
    display: str  # lexically normalised absolute path, as the model sees it
    inside: bool  # display is DISPLAY_ROOT or below it
    real: Path | None  # the host path, when inside

    def __str__(self) -> str:
        return self.display


def ws_path(ctx: Ctx, arg: str) -> WsPath:
    """Resolve a path argument against the workspace (relative, `/workspace/...` or `~/...`)."""
    p = PurePosixPath(arg)
    if arg == "~" or arg.startswith("~/"):
        p = PurePosixPath(DISPLAY_HOME + arg[1:])
    joined = p if p.is_absolute() else PurePosixPath(DISPLAY_ROOT) / p
    display = posixpath.normpath(str(joined))
    if display.startswith("//"):
        display = "/" + display.lstrip("/")
    inside = display == DISPLAY_ROOT or display.startswith(DISPLAY_ROOT + "/")
    real = None
    if inside:
        rel = posixpath.relpath(display, DISPLAY_ROOT)
        real = ctx.root if rel == "." else ctx.root / rel
    return WsPath(joined=joined, display=display, inside=inside, real=real)


def real_inside(ctx: Ctx, real: Path) -> bool:
    """True if `real`, with symlinks followed, is still inside the workspace."""
    root = os.path.realpath(ctx.root)
    target = os.path.realpath(real)
    return target == root or target.startswith(root + os.sep)


# ----------------------------------------------------------------------------- validation


@dataclass(frozen=True)
class Field:
    """One argument: name, type ('str', 'int', 'bool', 'list[str]'), whether None is allowed, default."""

    name: str
    type: str
    required: bool = False
    nullable: bool = False
    default: Any = None


def _input_repr(v: Any) -> str:
    r = repr(v)
    if len(r) > 50:
        r = r[:25] + "..." + r[-24:]
    return r


def _err(loc: str, msg: str, kind: str, value: Any) -> dict:
    return {"loc": loc, "msg": msg, "type": kind, "value": value}


_INT_STR = re.compile(r"[+-]?[0-9]+(?:_[0-9]+)*(?:\.0+)?")
_TRUE = {"1", "on", "t", "true", "y", "yes"}
_FALSE = {"0", "off", "f", "false", "n", "no"}


def _coerce(kind: str, v: Any, loc: str, errors: list[dict]) -> Any:
    """Pydantic 2 lax-mode coercion of a JSON value; appends an error and returns None on failure."""
    if kind == "str":
        if isinstance(v, str):
            return v
        errors.append(_err(loc, "Input should be a valid string", "string_type", v))
    elif kind == "int":
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, int):
            return v
        if isinstance(v, float):
            if math.isnan(v) or math.isinf(v):
                errors.append(_err(loc, "Input should be a finite number", "finite_number", v))
            elif not v.is_integer():
                errors.append(
                    _err(
                        loc, "Input should be a valid integer, got a number with a fractional part", "int_from_float", v
                    )
                )
            elif abs(v) >= 2**63:
                errors.append(
                    _err(
                        loc, "Unable to parse input string as an integer, exceeded maximum size", "int_parsing_size", v
                    )
                )
            else:
                return int(v)
        elif isinstance(v, str):
            s = v.strip()
            if _INT_STR.fullmatch(s):
                return int(s.split(".")[0].replace("_", ""))
            errors.append(
                _err(loc, "Input should be a valid integer, unable to parse string as an integer", "int_parsing", v)
            )
        else:
            errors.append(_err(loc, "Input should be a valid integer", "int_type", v))
    elif kind == "bool":
        if isinstance(v, bool):
            return v
        if isinstance(v, int):
            if v in (0, 1):
                return bool(v)
            errors.append(_err(loc, "Input should be a valid boolean, unable to interpret input", "bool_parsing", v))
        elif isinstance(v, float) and v in (0.0, 1.0):
            return bool(v)
        elif isinstance(v, str):
            if v.lower() in _TRUE:
                return True
            if v.lower() in _FALSE:
                return False
            errors.append(_err(loc, "Input should be a valid boolean, unable to interpret input", "bool_parsing", v))
        else:
            errors.append(_err(loc, "Input should be a valid boolean", "bool_type", v))
    elif kind == "list[str]":
        if isinstance(v, (list, tuple)):
            n = len(errors)
            out = [_coerce("str", item, f"{loc}.{i}", errors) for i, item in enumerate(v)]
            return out if len(errors) == n else None
        errors.append(_err(loc, "Input should be a valid list", "list_type", v))
    else:  # pragma: no cover - a programming error in a field spec
        raise ValueError(kind)
    return None


def validate(model: str, fields: list[Field], raw: Any) -> dict[str, Any]:
    """Validate `raw` like pydantic's `model_validate` on a Vibe args model; unknown keys are ignored.

    Returns the validated arguments in field order, or raises ArgsError with pydantic's message.
    """
    errors: list[dict] = []
    out: dict[str, Any] = {}
    if not isinstance(raw, dict):
        errors.append(_err("", f"Input should be a valid dictionary or instance of {model}", "model_type", raw))
    else:
        for f in fields:
            if f.name not in raw:
                if f.required:
                    errors.append(_err(f.name, "Field required", "missing", raw))
                else:
                    out[f.name] = f.default
                continue
            v = raw[f.name]
            if v is None and f.nullable:
                out[f.name] = None
                continue
            out[f.name] = _coerce(f.type, v, f.name, errors)
    if errors:
        n = len(errors)
        lines = [f"{n} validation error{'s' if n > 1 else ''} for {model}"]
        for e in errors:
            if e["loc"]:
                lines.append(e["loc"])
            lines.append(
                f"  {e['msg']} [type={e['type']}, input_value={_input_repr(e['value'])}, "
                f"input_type={type(e['value']).__name__}]"
            )
            lines.append(f"    For further information visit {PYDANTIC_DOCS}{e['type']}")
        raise ArgsError("\n".join(lines))
    return out
