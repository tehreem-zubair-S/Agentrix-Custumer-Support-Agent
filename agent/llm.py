"""Safe model calls. The model is optional for correctness: every caller has a deterministic
fallback, so a failed, empty, cut-off or refused call never breaks a case."""

from __future__ import annotations

import json
import re
import threading
from typing import Any, Callable

from agent.context import Ctx

# The turn limit is 60 s. The OpenAI client retries a timed-out request several times, so a
# hanging gateway could outlast any per-request timeout; past this point we stop waiting for the
# model (the call finishes or fails on its own in the background) and answer from templates.
HARD_DEADLINE = 48.0

_THINK = re.compile(r"<think>.*?(</think>|$)", re.S | re.I)


def ask(ctx: Ctx, system: str, user: str, max_tokens: int = 150, reserve: int = 0) -> str | None:
    """One model call. Returns the text, or None when the call is not possible or fails.
    reserve: model calls that must stay available after this one (e.g. for the reply)."""
    if ctx.model is None or ctx.model_calls_left() <= reserve:
        return None
    remaining = HARD_DEADLINE - ctx.elapsed()
    if ctx.late() or remaining < 3:
        return None
    ctx.mem["model_calls"] = ctx.mem.get("model_calls", 0) + 1
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    # model.chat passes extra keywords to the OpenAI client; a per-request timeout keeps one slow
    # attempt from eating the turn (the client's own default is 40 s per attempt)
    timeout = max(3.0, min(25.0, remaining - 1.0))

    def call() -> Any:
        try:
            return ctx.model.chat(messages, max_tokens=max_tokens, timeout=timeout)
        except TypeError:  # a client without the timeout keyword
            return ctx.model.chat(messages, max_tokens=max_tokens)

    msg = _within(call, remaining)
    if msg is None:
        return None
    text = getattr(msg, "content", None)
    if text is None and isinstance(msg, dict):
        text = msg.get("content")
    if not isinstance(text, str):
        return None
    text = _THINK.sub("", text).strip()
    return text or None


def _within(fn: Callable[[], Any], seconds: float) -> Any:
    """Runs fn in a daemon thread and waits at most `seconds`. Returns its result, or None when it
    raised (ModelLimitError included) or is still running at the deadline."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException:  # noqa: BLE001 - any failure just means "no model answer"
            box["value"] = None

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(max(0.0, seconds))
    return None if worker.is_alive() else box.get("value")


def extract_json(text: str | None) -> dict[str, Any] | None:
    """The first JSON object in a model reply, tolerating code fences, prose around it,
    single quotes, trailing commas and an object cut off by the token limit."""
    if not text:
        return None
    s = re.sub(r"```(?:json)?", "", text, flags=re.I).strip()
    start = s.find("{")
    if start < 0:
        return None
    s = s[start:]
    for candidate in (_balanced(s), s):
        if candidate is None:
            continue
        for fixed in (candidate, _tidy(candidate), _close(_tidy(candidate))):
            try:
                value = json.loads(fixed)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(value, dict):
                return value
    return None


def _balanced(s: str) -> str | None:
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return s[: i + 1]
    return None


def _tidy(s: str) -> str:
    s = re.sub(r",\s*([}\]])", r"\1", s)
    s = re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", re.sub(r"\bNone\b", "null", s)))
    if "'" in s and '"' not in s:
        s = s.replace("'", '"')
    return s


def _close(s: str) -> str:
    """Closes an object that the token limit cut off: drops a dangling key or partial value,
    then closes open strings, arrays and objects."""
    stack, in_str, esc = [], False, False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    out = s
    if in_str:
        out += '"'
    out = re.sub(r',\s*"[^"]*"\s*:?\s*$', "", out)       # dangling key
    out = re.sub(r':\s*$', ": null", out)
    out = re.sub(r",\s*$", "", out)
    return out + "".join(reversed(stack))
