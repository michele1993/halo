"""`write_file`, ported from Mistral Vibe v1.0.6 `vibe/core/tools/builtins/write_file.py` (Apache-2.0).

Kept exactly: the schema, the result fields (the result echoes the whole content, as Vibe's does),
the error messages and the checks, in Vibe's order: empty path, the 64,000-byte limit, a path
outside the workspace, an existing file without `overwrite`, then parent directories are created.
Changed: paths are shown under DISPLAY_ROOT, and a write that would leave the workspace through a
symlink is refused like any other outside write. Dropped: the UI display hooks, the allow/deny
lists and the recently-written-files state.
"""

from __future__ import annotations

from typing import Any

from ._common import Ctx, Field, ToolError, real_inside, ws_path

NAME = "write_file"
MODEL = "WriteFileArgs"
DESCRIPTION = "Create or overwrite a UTF-8 file. Fails if file exists unless 'overwrite=True'."
PARAMETERS = {
    "properties": {
        "path": {"type": "string"},
        "content": {"type": "string"},
        "overwrite": {
            "default": False,
            "description": "Must be set to true to overwrite an existing file.",
            "type": "boolean",
        },
    },
    "required": ["path", "content"],
    "type": "object",
}
FIELDS = [
    Field("path", "str", required=True),
    Field("content", "str", required=True),
    Field("overwrite", "bool", default=False),
]

MAX_WRITE_BYTES = 64_000


def run(args: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    """Write the file; returns Vibe's WriteFileResult fields in order."""
    if not args["path"].strip():
        raise ToolError("Path cannot be empty")
    content_bytes = len(args["content"].encode("utf-8"))
    if content_bytes > MAX_WRITE_BYTES:
        raise ToolError(f"Content exceeds {MAX_WRITE_BYTES} bytes limit")

    p = ws_path(ctx, args["path"])
    file_path = p.display
    if not p.inside or not real_inside(ctx, p.real):
        raise ToolError(f"Cannot write outside project directory: {file_path}")

    file_existed = p.real.exists()
    if file_existed and not args["overwrite"]:
        raise ToolError(f"File '{file_path}' exists. Set overwrite=True to replace.")
    p.real.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(p.real, mode="w", encoding="utf-8") as f:
            f.write(args["content"])
    except Exception as e:
        raise ToolError(f"Error writing {file_path}: {e}") from e

    return {
        "path": file_path,
        "bytes_written": content_bytes,
        "file_existed": file_existed,
        "content": args["content"],
    }
