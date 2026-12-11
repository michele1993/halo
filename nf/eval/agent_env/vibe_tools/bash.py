"""`bash`, ported from Mistral Vibe v1.0.6 `vibe/core/tools/builtins/bash.py` (Apache-2.0).

Kept exactly: the schema; the command runs through `/bin/sh -c` (asyncio's
`create_subprocess_shell`) in the workspace, stdin closed, in its own process group, which is
killed afterwards; the default 30 s timeout (`timeout` 0 or missing means the default); stdout and
stderr decoded as UTF-8 with replacement and each cut to 16,000 characters; the result fields
(`stdout`, `stderr`, `returncode`); the failure text for a non-zero exit
(`Command failed: '...'` / `Return code:` / `Stderr:` / `Stdout:`) and for a timeout.
Changed: the environment is fixed instead of inheriting the host's (Vibe passes `os.environ`
plus its non-interactive variables), so output never depends on, or leaks, the host environment;
`/workspace` in the command means the workspace, and the real root is shown as `/workspace` in the
output. Dropped: the allow/deny lists and approval prompts (an interactive-UI feature) and the
Windows branches.
"""

from __future__ import annotations

import os
import signal
import subprocess
from typing import Any

from ._common import Ctx, Field, ToolError

NAME = "bash"
MODEL = "BashArgs"
DESCRIPTION = "Run a one-off bash command and capture its output."
PARAMETERS = {
    "properties": {
        "command": {"type": "string"},
        "timeout": {
            "anyOf": [{"type": "integer"}, {"type": "null"}],
            "default": None,
            "description": "Override the default command timeout.",
        },
    },
    "required": ["command"],
    "type": "object",
}
FIELDS = [
    Field("command", "str", required=True),
    Field("timeout", "int", nullable=True),
]

MAX_OUTPUT_BYTES = 16_000
DEFAULT_TIMEOUT = 30
SYSTEM_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"


def base_env(ctx: Ctx) -> dict[str, str]:
    """Vibe's non-interactive variables on a fixed base (no host variables)."""
    return {
        "PATH": SYSTEM_PATH,
        "HOME": str(ctx.root),
        "CI": "true",
        "NONINTERACTIVE": "1",
        "NO_TTY": "1",
        "NO_COLOR": "1",
        "TERM": "dumb",
        "DEBIAN_FRONTEND": "noninteractive",
        "GIT_PAGER": "cat",
        "PAGER": "cat",
        "LESS": "-FX",
        "LC_ALL": "en_US.UTF-8",
    }


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def run(args: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    """Run the command; returns Vibe's BashResult fields, or raises ToolError like Vibe."""
    command = args["command"]
    timeout = args["timeout"] or DEFAULT_TIMEOUT
    proc = None
    try:
        proc = subprocess.Popen(
            ["/bin/sh", "-c", ctx.unscrub_command(command)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            cwd=ctx.root,
            env=base_env(ctx),
            start_new_session=True,
        )
        try:
            if timeout <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            stdout_bytes, stderr_bytes = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            proc.communicate()
            raise ToolError(f"Command timed out after {timeout}s: {command!r}")

        stdout = stdout_bytes.decode("utf-8", errors="replace")[:MAX_OUTPUT_BYTES] if stdout_bytes else ""
        stderr = stderr_bytes.decode("utf-8", errors="replace")[:MAX_OUTPUT_BYTES] if stderr_bytes else ""
        returncode = proc.returncode or 0

        if returncode != 0:
            error_msg = f"Command failed: {command!r}\n"
            error_msg += f"Return code: {returncode}"
            if stderr:
                error_msg += f"\nStderr: {stderr}"
            if stdout:
                error_msg += f"\nStdout: {stdout}"
            raise ToolError(error_msg.strip())

        return {"stdout": stdout, "stderr": stderr, "returncode": returncode}
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"Error running command {command!r}: {exc}") from exc
    finally:
        if proc is not None:
            _kill_group(proc)
