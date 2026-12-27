"""What happens to a request before it goes upstream. Every stage is always on,
and none of them takes away anything the model still needs:

  tools     whitespace in long tool descriptions
  system    whitespace and repeated banner lines in the system prompt
  messages  blank lines and trailing spaces outside code blocks
  budget    the oldest messages go when the conversation no longer fits
  dedup     old repeats of a tool result point to the first copy

Nothing is written to disk. The caller's request is never modified.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional

from .message_minify import minify_message_content
from .system_minify import minify_system
from .token_budget import enforce_budget
from .tokencount import count_obj
from .tool_minify import minify_tools

MIN_REPEAT_CHARS = 200
REPEAT_STEP = 16

@dataclass
class MinifyConfig:
    """How large a request may get, and how many new messages stay as they are."""
    token_budget: int = 131072
    keep_last: int = 8

    @classmethod
    def from_env(cls) -> "MinifyConfig":
        """SLIMTOKEN_MINIFY_BUDGET (0: no limit) and SLIMTOKEN_KEEP_LAST."""
        def number(name: str, default: int) -> int:
            try:
                return max(0, int(os.environ.get(name) or default))
            except ValueError:
                return default
        return cls(number("SLIMTOKEN_MINIFY_BUDGET", cls.token_budget),
                   number("SLIMTOKEN_KEEP_LAST", cls.keep_last))

@dataclass
class MinifyStats:
    """What the pipeline changed."""
    tokens_in: int = 0
    tokens_out: int = 0
    dedup_count: int = 0
    budget_dropped: int = 0
    budget_tokens_before: int = 0
    budget_tokens_after: int = 0
    errors: list = field(default_factory=list)

    def summary(self) -> str:
        """One line for the log."""
        saved = self.tokens_in - self.tokens_out
        pct = saved / self.tokens_in * 100 if self.tokens_in else 0.0
        return (f"in={self.tokens_in} out={self.tokens_out} -{saved}({pct:.0f}%) "
                f"repeats={self.dedup_count} dropped={self.budget_dropped}"
                + (f" ERRORS={self.errors}" if self.errors else ""))

def _minify_system_field(system):
    if isinstance(system, str):
        return minify_system(system)
    if isinstance(system, list):
        out = []
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                nb = dict(block)
                nb["text"] = minify_system(block["text"])
                out.append(nb)
            else:
                out.append(block)
        return out
    return system

def _minify_messages(messages: list) -> list:
    out = []
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        new = minify_message_content(content)
        out.append(msg if new is content else {**msg, "content": new})
    return out

def _plain_text(content) -> Optional[str]:
    """The text of a tool result, or None when it holds anything else (an image)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content and all(
            isinstance(b, dict) and b.get("type") == "text" for b in content):
        return "".join(str(b.get("text") or "") for b in content)
    return None

def point_to_first_copy(messages: list, keep_last: int, stats: MinifyStats) -> list:
    """Replace old repeats of a tool result by a pointer to the first copy.

    The first copy stays in the conversation, and so do the newest ``keep_last``
    messages: the model always reads what it just asked for. Repeats are replaced
    in steps of 16 messages, not one by one: each replacement changes a message
    the backend has already cached, so it is done rarely and all at once.
    """
    recent = (len(messages) - max(1, keep_last)) // REPEAT_STEP * REPEAT_STEP
    names: Dict[str, str] = {}
    first: Dict[str, str] = {}
    out = list(messages)
    for i, msg in enumerate(messages):
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        blocks = list(content)
        for k, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                names[str(block.get("id"))] = str(block.get("name") or "")
            if block.get("type") != "tool_result":
                continue
            text = _plain_text(block.get("content"))
            if text is None or len(text) < MIN_REPEAT_CHARS:
                continue
            name = names.get(str(block.get("tool_use_id"))) or "tool"
            if text not in first:
                first[text] = name
                continue
            if i >= recent:
                continue
            stub = (f"[identical to an earlier tool_result: the first one of {first[text]!r} above that starts "
                    f"with {text.strip()[:60]!r}. Its full text ({len(text)} characters) stands there.]")
            blocks[k] = {**block, "content": stub if isinstance(block["content"], str)
                         else [{"type": "text", "text": stub}]}
            out[i] = {**msg, "content": blocks}
            stats.dedup_count += 1
    return out

def minify_request(body: dict, cfg: Optional[MinifyConfig] = None) -> tuple:
    """Shorten a request in Anthropic form; returns (body, MinifyStats)."""
    cfg, stats = cfg or MinifyConfig.from_env(), MinifyStats()
    if not isinstance(body, dict):
        return body, stats
    stats.tokens_in = count_obj(body)
    out = dict(body)

    def stage(name: str, key: str, work) -> None:
        if out.get(key):
            try:
                out[key] = work(out[key])
            except Exception as e:  # a stage that fails leaves its part as it was
                stats.errors.append(f"{name}: {type(e).__name__}: {e}")

    stage("tools", "tools", minify_tools)
    stage("system", "system", _minify_system_field)
    if isinstance(out.get("messages"), list):
        stage("messages", "messages", _minify_messages)
        stage("budget", "messages", lambda _m: enforce_budget(
            out, cfg.token_budget, keep_last=cfg.keep_last, stats=stats.__dict__)["messages"])
        # After the budget: a pointer must never point at a copy that was dropped.
        stage("repeats", "messages", lambda m: point_to_first_copy(m, cfg.keep_last, stats))
    stats.tokens_out = count_obj(out)
    return out, stats
