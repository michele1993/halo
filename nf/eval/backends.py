"""Model backends behind one interface: `complete(messages, tools, *, seed, episode_id) -> AssistantTurn`.

`messages` is the trajectory so far in the plan's row shape (section 9: OpenAI shape, no tool-call ids, `content`
always a string). A backend returns the next assistant turn: its text and its tool calls (name + raw argument
string). The agent loop runs the calls and appends the results.

- `OpenAIBackend`: an OpenAI-compatible `/v1/chat/completions` server (vLLM). Standard library only, so it runs
  in the judges' image with no installs. Plan section 13 constraints, applied here:
  - every tool call sent back gets a 9-character [a-zA-Z0-9] id and its result the matching `tool_call_id`
    (vLLM and mistral-common reject the request otherwise; ids are not stored in rows, as in training);
  - the caller always sends our system prompt (the agent loop puts it first; this backend refuses a history
    without a system message, because the upstream template would inject Vibe's default prompt);
  - server-side flags (`--tokenizer-mode`, `--enable-auto-tool-choice --tool-call-parser mistral`,
    `--config-format mistral`) are set by `serve_modal.py`; `check_server()` reads `/v1/models` before a run.
- `ReplayBackend`: plays the assistant turns of a fixed trajectory (gold or mutated), ignoring what the tools
  returned. For tests and for rescoring.
"""

from __future__ import annotations

import hashlib
import json
import os
import string
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

ID_ALPHABET = string.ascii_letters + string.digits


@dataclass
class ToolCall:
    name: str
    arguments: str  # the raw JSON string the model produced


@dataclass
class AssistantTurn:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)


class ContextOverflow(Exception):
    """The conversation no longer fits the server's context window."""


class BackendError(Exception):
    pass


class Backend(Protocol):
    name: str

    def complete(self, messages: list[dict], tools: list[dict], *, seed: int, episode_id: str) -> AssistantTurn: ...

    def describe(self) -> dict: ...


def make_id(episode_id: str, n: int) -> str:
    """Deterministic 9-char alphanumeric tool-call id (vLLM's MistralToolCall format; tokenizer_check/compare.py)."""
    h = hashlib.sha256(f"{episode_id}:{n}".encode()).digest()
    return "".join(ID_ALPHABET[b % len(ID_ALPHABET)] for b in h[:9])


def with_ids(messages: list[dict], episode_id: str) -> list[dict]:
    """Copy of `messages` with an id on every tool call and the matching tool_call_id on each result (in order)."""
    out, pending, n = [], [], 0
    for m in messages:
        m = json.loads(json.dumps(m))
        if m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                tc["id"] = make_id(episode_id, n)
                tc.setdefault("type", "function")
                pending.append(tc["id"])
                n += 1
            if m.get("tool_calls") and not m.get("content"):
                m["content"] = ""
        elif m["role"] == "tool":
            if not pending:
                raise BackendError("a tool result without a pending tool call")
            m["tool_call_id"] = pending.pop(0)
        out.append(m)
    return out


# ----------------------------------------------------------------------------- OpenAI-compatible (vLLM)


class OpenAIBackend:
    name = "openai"

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        api_key_env: str | None = "VLLM_API_KEY",
        timeout_s: float = 900.0,
        retries: int = 4,
        min_tokens_on_overflow: int = 1024,
        extra_body: dict | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.retries = retries
        self.min_tokens_on_overflow = min_tokens_on_overflow
        self.extra_body = extra_body or {}

    def describe(self) -> dict:
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body,
        }

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if key:
            h["Authorization"] = "Bearer " + key  # never logged
        return h

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            self.base_url + path, data=json.dumps(body).encode("utf-8"), headers=self._headers(), method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def check_server(self) -> dict:
        req = urllib.request.Request(self.base_url + "/v1/models", headers=self._headers())
        with urllib.request.urlopen(req, timeout=120) as r:
            models = json.loads(r.read().decode("utf-8"))
        ids = [m.get("id") for m in models.get("data", [])]
        if self.model not in ids:
            raise BackendError("model %r not served; the server has %s" % (self.model, ids))
        return models

    def complete(self, messages: list[dict], tools: list[dict], *, seed: int, episode_id: str) -> AssistantTurn:
        if not messages or messages[0].get("role") != "system":
            raise BackendError("always send our system prompt first (plan section 8)")
        body = {
            "model": self.model,
            "messages": with_ids(messages, episode_id),
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": seed,
            **self.extra_body,
        }
        attempt = 0
        while True:
            try:
                resp = self._post("/v1/chat/completions", body)
                break
            except urllib.error.HTTPError as e:
                text = e.read().decode("utf-8", errors="replace")[:2000]
                if e.code == 400 and (
                    "context length" in text
                    or "maximum model length" in text
                    or "max_tokens" in text
                    or "too long" in text
                ):
                    if body["max_tokens"] > self.min_tokens_on_overflow:
                        body["max_tokens"] = max(self.min_tokens_on_overflow, body["max_tokens"] // 2)
                        continue
                    raise ContextOverflow(text) from None
                if e.code >= 500 and attempt < self.retries:
                    attempt += 1
                    time.sleep(min(60, 5 * 2**attempt))
                    continue
                raise BackendError("HTTP %d: %s" % (e.code, text)) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < self.retries:
                    attempt += 1
                    time.sleep(min(60, 5 * 2**attempt))
                    continue
                raise BackendError("connection failed: %s" % e) from None
        choice = resp["choices"][0]
        msg = choice.get("message") or {}
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args if args is not None else {}, ensure_ascii=False)
            calls.append(ToolCall(fn.get("name", ""), args))
        return AssistantTurn(
            content=msg.get("content") or "",
            tool_calls=calls,
            finish_reason=choice.get("finish_reason") or "",
            usage=resp.get("usage") or {},
        )


# ----------------------------------------------------------------------------- replay


class ReplayBackend:
    """Plays the assistant turns of `messages` (a row's messages, or a list of assistant messages) in order.
    After the last one, it returns an empty final message."""

    name = "replay"

    def __init__(self, messages: list[dict], label: str = "replay"):
        self.turns = [m for m in messages if m.get("role") == "assistant"]
        self.label = label
        self._i: dict[str, int] = {}

    def describe(self) -> dict:
        return {"backend": self.name, "label": self.label, "turns": len(self.turns)}

    def complete(self, messages: list[dict], tools: list[dict], *, seed: int, episode_id: str) -> AssistantTurn:
        i = self._i.get(episode_id, 0)
        self._i[episode_id] = i + 1
        if i >= len(self.turns):
            return AssistantTurn(content="", finish_reason="replay_exhausted")
        m = self.turns[i]
        calls = []
        for tc in m.get("tool_calls") or []:
            fn = tc["function"]
            args = (
                fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"], ensure_ascii=False)
            )
            calls.append(ToolCall(fn["name"], args))
        return AssistantTurn(content=m.get("content") or "", tool_calls=calls, finish_reason="replay")


def assistant_message(content: str, calls: list[tuple[str, dict[str, Any]]]) -> dict:
    """An assistant message in row shape, with canonical argument JSON (helper for building replay trajectories)."""
    m: dict = {"role": "assistant", "content": content}
    if calls:
        m["tool_calls"] = [
            {"type": "function", "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}}
            for n, a in calls
        ]
    return m
