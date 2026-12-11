"""Check that SFT rows follow the agreed row format (final_SFT_plan.md section 9). Standard library only.

    python3 -I validate_rows.py rows.jsonl [more.jsonl ...]

A row is `id`, `messages` (OpenAI shape, no tool-call ids), `tools`, `masked_assistant_turns`, `meta`.
Every rule below is one the plan states; a violation raises, so a bad row never reaches the bake:
- system message first, exactly one user message right after it (section 9, Appendix B.4)
- never two assistant messages in a row; one tool message per call, in order
- `content` present on every message (a string; empty beside tool calls); tool content a string
- no tool-call ids (`tool_calls[].id`, `tool_call_id`)
- arguments stored as a JSON string with s == json.dumps(json.loads(s), ensure_ascii=False), no floats
- only declared tools are called
- `masked_assistant_turns`: distinct 0-based assistant indices inside the row
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Iterator

REQUIRED_KEYS = ("id", "messages", "tools", "masked_assistant_turns", "meta")


class RowError(ValueError):
    pass


def _has_float(value) -> bool:
    if isinstance(value, float):
        return True
    if isinstance(value, dict):
        return any(_has_float(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_float(v) for v in value)
    return False


def check_row(row: dict) -> int:
    """Raise RowError on the first rule the row breaks; return its number of assistant turns."""
    rid = row.get("id")
    missing = [k for k in REQUIRED_KEYS if k not in row]
    if missing:
        raise RowError(f"{rid}: missing keys {missing}")
    if not isinstance(rid, str) or not rid:
        raise RowError(f"{rid!r}: id must be a non-empty string")
    if not isinstance(row["meta"], dict):
        raise RowError(f"{rid}: meta must be an object")

    tools = row["tools"]
    if not isinstance(tools, list) or not tools:
        raise RowError(f"{rid}: tools must be a non-empty list")
    names = set()
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if t.get("type") != "function" or not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            raise RowError(f"{rid}: every tool must be {{'type': 'function', 'function': {{'name': ...}}}}")
        names.add(fn["name"])

    msgs = row["messages"]
    if not isinstance(msgs, list) or len(msgs) < 3:
        raise RowError(f"{rid}: messages must hold system, user and at least one assistant message")
    roles = [m.get("role") for m in msgs]
    if roles[0] != "system":
        raise RowError(f"{rid}: the first message must be the system message")
    if roles[1] != "user" or roles.count("user") != 1:
        raise RowError(f"{rid}: exactly one user message, right after the system message")
    if roles.count("system") != 1:
        raise RowError(f"{rid}: exactly one system message")

    n_asst = 0
    i = 2
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") != "assistant":
            raise RowError(f"{rid}: message {i} is {m.get('role')!r} where an assistant message is due")
        if not isinstance(m.get("content"), str):
            raise RowError(f"{rid}: assistant message {i} needs a string content ('' beside tool calls)")
        calls = m.get("tool_calls") or []
        for c in calls:
            if "id" in c:
                raise RowError(f"{rid}: message {i} has a tool-call id; training rows carry none")
            fn = c.get("function") or {}
            if fn.get("name") not in names:
                raise RowError(f"{rid}: message {i} calls undeclared tool {fn.get('name')!r}")
            s = fn.get("arguments")
            if not isinstance(s, str):
                raise RowError(f"{rid}: message {i}: arguments must be stored as a JSON string")
            parsed = json.loads(s)
            if s != json.dumps(parsed, ensure_ascii=False):
                raise RowError(f"{rid}: message {i}: arguments are not canonical json.dumps(..., ensure_ascii=False)")
            if _has_float(parsed):
                raise RowError(f"{rid}: message {i}: floats in arguments")
        if not calls and not m["content"]:
            raise RowError(f"{rid}: assistant message {i} is empty")
        n_asst += 1
        i += 1
        for k in range(len(calls)):
            if i >= len(msgs) or msgs[i].get("role") != "tool":
                raise RowError(f"{rid}: assistant message {i - k - 1} made {len(calls)} calls; result {k} missing")
            t = msgs[i]
            if "tool_call_id" in t:
                raise RowError(f"{rid}: message {i} has a tool_call_id; training rows carry none")
            if not isinstance(t.get("content"), str):
                raise RowError(f"{rid}: tool message {i} content must be a string")
            i += 1
        if not calls and i < len(msgs):
            raise RowError(f"{rid}: assistant message {i - 1} has no tool call but the conversation goes on")

    masked = row["masked_assistant_turns"]
    if not isinstance(masked, list) or any(not isinstance(k, int) or isinstance(k, bool) for k in masked):
        raise RowError(f"{rid}: masked_assistant_turns must be a list of integers")
    if len(set(masked)) != len(masked) or any(k < 0 or k >= n_asst for k in masked):
        raise RowError(f"{rid}: masked_assistant_turns {masked} must be distinct and within 0..{n_asst - 1}")
    return n_asst


def iter_rows(paths: Iterable[str]) -> Iterator[tuple[str, int, dict]]:
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if line.strip():
                    yield path, n, json.loads(line)


def main(argv: list[str]) -> None:
    seen: set[str] = set()
    count = masked_rows = 0
    for path, n, row in iter_rows(argv):
        try:
            check_row(row)
        except (RowError, json.JSONDecodeError) as e:
            raise SystemExit(f"{path}:{n}: {e}") from None
        if row["id"] in seen:
            raise SystemExit(f"{path}:{n}: duplicate id {row['id']}")
        seen.add(row["id"])
        count += 1
        masked_rows += bool(row["masked_assistant_turns"])
    print(json.dumps({"rows": count, "rows_with_masked_turns": masked_rows}))


if __name__ == "__main__":
    main(sys.argv[1:])
