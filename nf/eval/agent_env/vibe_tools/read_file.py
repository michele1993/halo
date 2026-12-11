"""`read_file`, ported from Mistral Vibe v1.0.6 `vibe/core/tools/builtins/read_file.py` (Apache-2.0).

Kept exactly: the schema, the result fields, the error messages, and the reading logic:
`offset` is the 0-based index of the first line returned (the number of lines skipped), so
`offset=99, limit=101` returns lines 100-200; reading stops at `limit` lines or before the line
that would pass 64,000 bytes (`was_truncated: True`); the file is decoded as UTF-8 with
undecodable bytes dropped and universal newlines.
Changed: the path is shown under DISPLAY_ROOT, and a path outside the workspace is refused with
the message Vibe defines for it (Vibe itself never reaches that branch). Dropped: the UI display
hooks, the allow/deny lists and the recently-read-files state, which never change the result.
"""

from __future__ import annotations

from typing import Any

from ._common import DISPLAY_ROOT, Ctx, Field, ToolError, ws_path

NAME = "read_file"
MODEL = "ReadFileArgs"
DESCRIPTION = (
    "Read a UTF-8 file, returning content from a specific line range. Reading is capped by a byte limit for safety."
)
PARAMETERS = {
    "properties": {
        "path": {"type": "string"},
        "offset": {
            "default": 0,
            "description": "Line number to start reading from (0-indexed, inclusive).",
            "type": "integer",
        },
        "limit": {
            "anyOf": [{"type": "integer"}, {"type": "null"}],
            "default": None,
            "description": "Maximum number of lines to read.",
        },
    },
    "required": ["path"],
    "type": "object",
}
FIELDS = [
    Field("path", "str", required=True),
    Field("offset", "int", default=0),
    Field("limit", "int", nullable=True),
]

MAX_READ_BYTES = 64_000


def run(args: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    """Read the file; returns Vibe's ReadFileResult fields in order."""
    if not args["path"].strip():
        raise ToolError("Path cannot be empty")
    if args["offset"] < 0:
        raise ToolError("Offset cannot be negative")
    if args["limit"] is not None and args["limit"] <= 0:
        raise ToolError("Limit, if provided, must be a positive number")

    p = ws_path(ctx, args["path"])
    file_path = p.joined
    if not p.inside:
        raise ToolError(
            f"Security error: Cannot read path '{file_path}' outside of the project directory '{DISPLAY_ROOT}'."
        )
    if not p.real.exists():
        raise ToolError(f"File not found at: {file_path}")
    if p.real.is_dir():
        raise ToolError(f"Path is a directory, not a file: {file_path}")

    lines: list[str] = []
    bytes_read = 0
    was_truncated = False
    try:
        with open(p.real, encoding="utf-8", errors="ignore") as f:
            line_index = 0
            for line in f:
                if line_index < args["offset"]:
                    line_index += 1
                    continue
                if args["limit"] is not None and len(lines) >= args["limit"]:
                    break
                line_bytes = len(line.encode("utf-8"))
                if bytes_read + line_bytes > MAX_READ_BYTES:
                    was_truncated = True
                    break
                lines.append(line)
                bytes_read += line_bytes
                line_index += 1
    except OSError as exc:
        raise ToolError(f"Error reading {file_path}: {exc}") from exc

    return {
        "path": str(file_path),
        "content": "".join(lines),
        "lines_read": len(lines),
        "was_truncated": was_truncated,
    }
