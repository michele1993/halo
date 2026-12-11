"""`search_replace`, ported from Mistral Vibe v1.0.6 `vibe/core/tools/builtins/search_replace.py` (Apache-2.0).

Kept exactly: the schema, the result fields, the SEARCH/REPLACE block parsing (both regexes, the
fenced form first), the order blocks are applied in, every error message, the context analysis,
the fuzzy closest-match diff (threshold 0.9) and the "appears N times" warning. Note Vibe's real
behaviour: a SEARCH text that appears several times is NOT an error; the first occurrence is
replaced and a warning is returned.
Changed: paths are shown under DISPLAY_ROOT; a path outside the workspace (lexically, or through a
symlink) is refused. Dropped: the UI display hooks and the optional `.bak` backup (off by default).
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any, NamedTuple

from ._common import Ctx, Field, ToolError, real_inside, ws_path

NAME = "search_replace"
MODEL = "SearchReplaceArgs"
DESCRIPTION = (
    "Replace sections of files using SEARCH/REPLACE blocks. "
    "Supports fuzzy matching and detailed error reporting. "
    "Format: <<<<<<< SEARCH\\n[text]\\n=======\\n[replacement]\\n>>>>>>> REPLACE"
)
PARAMETERS = {
    "properties": {
        "file_path": {"type": "string"},
        "content": {"type": "string"},
    },
    "required": ["file_path", "content"],
    "type": "object",
}
FIELDS = [
    Field("file_path", "str", required=True),
    Field("content", "str", required=True),
]

MAX_CONTENT_SIZE = 100_000
FUZZY_THRESHOLD = 0.9

_BLOCK_RE = re.compile(r"<{5,} SEARCH\r?\n(.*?)\r?\n?={5,}\r?\n(.*?)\r?\n?>{5,} REPLACE", flags=re.DOTALL)

_BLOCK_WITH_FENCE_RE = re.compile(
    r"```[\s\S]*?\n<{5,} SEARCH\r?\n(.*?)\r?\n?={5,}\r?\n(.*?)\r?\n?>{5,} REPLACE\s*\n```",
    flags=re.DOTALL,
)


class SearchReplaceBlock(NamedTuple):
    search: str
    replace: str


class FuzzyMatch(NamedTuple):
    similarity: float
    start_line: int
    end_line: int
    text: str


class BlockApplyResult(NamedTuple):
    content: str
    applied: int
    errors: list[str]
    warnings: list[str]


def run(args: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    """Apply the blocks; returns Vibe's SearchReplaceResult fields in order."""
    file_path, real, blocks = _prepare_and_validate_args(args, ctx)

    try:
        with open(real, encoding="utf-8") as f:
            original_content = f.read()
    except UnicodeDecodeError as e:
        raise ToolError(f"Unicode decode error reading {file_path}: {e}") from e
    except PermissionError:
        raise ToolError(f"Permission denied reading file: {file_path}")
    except Exception as e:
        raise ToolError(f"Unexpected error reading {file_path}: {e}") from e

    block_result = _apply_blocks(original_content, blocks, file_path, FUZZY_THRESHOLD)

    if block_result.errors:
        error_message = "SEARCH/REPLACE blocks failed:\n" + "\n\n".join(block_result.errors)
        if block_result.warnings:
            error_message += "\n\nWarnings encountered:\n" + "\n".join(block_result.warnings)
        raise ToolError(error_message)

    modified_content = block_result.content

    if modified_content == original_content:
        lines_changed = 0
    else:
        original_lines = len(original_content.splitlines())
        new_lines = len(modified_content.splitlines())
        lines_changed = new_lines - original_lines
        try:
            with open(real, mode="w", encoding="utf-8") as f:
                f.write(modified_content)
        except PermissionError:
            raise ToolError(f"Permission denied writing to file: {file_path}")
        except OSError as e:
            raise ToolError(f"OS error writing to {file_path}: {e}") from e
        except Exception as e:
            raise ToolError(f"Unexpected error writing to {file_path}: {e}") from e

    return {
        "file": str(file_path),
        "blocks_applied": block_result.applied,
        "lines_changed": lines_changed,
        "content": args["content"],
        "warnings": block_result.warnings,
    }


def _prepare_and_validate_args(args: dict[str, Any], ctx: Ctx) -> tuple[str, Path, list[SearchReplaceBlock]]:
    file_path_str = args["file_path"].strip()
    content = args["content"].strip()

    if not file_path_str:
        raise ToolError("File path cannot be empty")

    if len(content) > MAX_CONTENT_SIZE:
        raise ToolError(f"Content size ({len(content)} bytes) exceeds max_content_size ({MAX_CONTENT_SIZE} bytes)")

    if not content:
        raise ToolError("Empty content provided")

    p = ws_path(ctx, file_path_str)
    file_path = p.display
    if not p.inside or not real_inside(ctx, p.real):
        raise ToolError(f"Cannot edit outside project directory: {file_path}")

    if not p.real.exists():
        raise ToolError(f"File does not exist: {file_path}")

    if not p.real.is_file():
        raise ToolError(f"Path is not a file: {file_path}")

    blocks = _parse_search_replace_blocks(content)
    if not blocks:
        raise ToolError(
            "No valid SEARCH/REPLACE blocks found in content.\n"
            "Expected format:\n"
            "<<<<<<< SEARCH\n"
            "[exact content to find]\n"
            "=======\n"
            "[new content to replace with]\n"
            ">>>>>>> REPLACE"
        )

    return file_path, p.real, blocks


def _apply_blocks(
    content: str, blocks: list[SearchReplaceBlock], filepath: str, fuzzy_threshold: float = 0.9
) -> BlockApplyResult:
    applied = 0
    errors: list[str] = []
    warnings: list[str] = []
    current_content = content

    for i, (search, replace) in enumerate(blocks, 1):
        if search not in current_content:
            context = _find_search_context(current_content, search)
            fuzzy_context = _find_fuzzy_match_context(current_content, search, fuzzy_threshold)

            error_msg = (
                f"SEARCH/REPLACE block {i} failed: Search text not found in {filepath}\n"
                f"Search text was:\n{search!r}\n"
                f"Context analysis:\n{context}"
            )

            if fuzzy_context:
                error_msg += f"\n{fuzzy_context}"

            error_msg += (
                "\nDebugging tips:\n"
                "1. Check for exact whitespace/indentation match\n"
                "2. Verify line endings match the file exactly (\\r\\n vs \\n)\n"
                "3. Ensure the search text hasn't been modified by previous blocks or user edits\n"
                "4. Check for typos or case sensitivity issues"
            )

            errors.append(error_msg)
            continue

        occurrences = current_content.count(search)
        if occurrences > 1:
            warning_msg = (
                f"Search text in block {i} appears {occurrences} times in the file. "
                f"Only the first occurrence will be replaced. Consider making your "
                f"search pattern more specific to avoid unintended changes."
            )
            warnings.append(warning_msg)

        current_content = current_content.replace(search, replace, 1)
        applied += 1

    return BlockApplyResult(content=current_content, applied=applied, errors=errors, warnings=warnings)


def _find_fuzzy_match_context(content: str, search_text: str, threshold: float = 0.9) -> str | None:
    best_match = _find_best_fuzzy_match(content, search_text, threshold)

    if not best_match:
        return None

    diff = _create_unified_diff(search_text, best_match.text, "SEARCH", "CLOSEST MATCH")

    similarity_pct = best_match.similarity * 100

    return (
        f"Closest fuzzy match (similarity {similarity_pct:.1f}%) "
        f"at lines {best_match.start_line}–{best_match.end_line}:\n"
        f"```diff\n{diff}\n```"
    )


def _find_best_fuzzy_match(content: str, search_text: str, threshold: float = 0.9) -> FuzzyMatch | None:
    content_lines = content.split("\n")
    search_lines = search_text.split("\n")
    window_size = len(search_lines)

    if window_size == 0:
        return None

    non_empty_search = [line for line in search_lines if line.strip()]
    if not non_empty_search:
        return None

    first_anchor = non_empty_search[0]
    last_anchor = non_empty_search[-1] if len(non_empty_search) > 1 else first_anchor

    candidate_starts = set()
    spread = 5

    for i, line in enumerate(content_lines):
        if first_anchor in line or last_anchor in line:
            start_min = max(0, i - spread)
            start_max = min(len(content_lines) - window_size + 1, i + spread + 1)
            for s in range(start_min, start_max):
                candidate_starts.add(s)

    if not candidate_starts:
        max_positions = min(len(content_lines) - window_size + 1, 100)
        candidate_starts = set(range(0, max_positions))

    best_match = None
    best_similarity = 0.0

    # A set of ints iterates in the same order in every CPython run (int hashes are not salted).
    for start in candidate_starts:
        end = start + window_size
        window_text = "\n".join(content_lines[start:end])

        matcher = difflib.SequenceMatcher(None, search_text, window_text)
        similarity = matcher.ratio()

        if similarity >= threshold and similarity > best_similarity:
            best_similarity = similarity
            best_match = FuzzyMatch(
                similarity=similarity,
                start_line=start + 1,  # 1-based line numbers
                end_line=end,
                text=window_text,
            )

    return best_match


def _create_unified_diff(text1: str, text2: str, label1: str = "SEARCH", label2: str = "CLOSEST MATCH") -> str:
    lines1 = text1.splitlines(keepends=True)
    lines2 = text2.splitlines(keepends=True)

    lines1 = [line if line.endswith("\n") else line + "\n" for line in lines1]
    lines2 = [line if line.endswith("\n") else line + "\n" for line in lines2]

    diff = difflib.unified_diff(lines1, lines2, fromfile=label1, tofile=label2, lineterm="", n=3)

    diff_lines = list(diff)

    if diff_lines and not diff_lines[0].startswith("==="):
        diff_lines.insert(2, "=" * 67 + "\n")

    result = "".join(diff_lines)

    max_chars = 2000
    if len(result) > max_chars:
        result = result[:max_chars] + "\n...(diff truncated)"

    return result.rstrip()


def _parse_search_replace_blocks(content: str) -> list[SearchReplaceBlock]:
    """Parse SEARCH/REPLACE blocks from content, with code fences first, then without."""
    matches = _BLOCK_WITH_FENCE_RE.findall(content)

    if not matches:
        matches = _BLOCK_RE.findall(content)

    return [
        SearchReplaceBlock(search=search.rstrip("\r\n"), replace=replace.rstrip("\r\n")) for search, replace in matches
    ]


def _find_search_context(content: str, search_text: str, max_context: int = 5) -> str:
    lines = content.split("\n")
    search_lines = search_text.split("\n")

    if not search_lines:
        return "Search text is empty"

    first_search_line = search_lines[0].strip()
    if not first_search_line:
        return "First line of search text is empty or whitespace only"

    matches = []
    for i, line in enumerate(lines):
        if first_search_line in line:
            matches.append(i)

    if not matches:
        return f"First search line '{first_search_line}' not found anywhere in file"

    context_lines = []
    for match_idx in matches[:3]:
        start = max(0, match_idx - max_context)
        end = min(len(lines), match_idx + max_context + 1)

        context_lines.append(f"\nPotential match area around line {match_idx + 1}:")
        for i in range(start, end):
            marker = ">>>" if i == match_idx else "   "
            context_lines.append(f"{marker} {i + 1:3d}: {lines[i]}")

    return "\n".join(context_lines)
