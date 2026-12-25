"""Drop the oldest messages whose sacrifice brings a request under a token budget.

A short note takes their place, so the model knows that the start is missing and
what the user first asked for. The client still has the whole conversation.
"""

from __future__ import annotations

from typing import Dict

from .tokencount import (count_messages, count_system, count_tools,
                         message_prefix_sums)

def _has_tool_use(msg) -> bool:
    if not isinstance(msg, dict):
        return False
    c = msg.get("content")
    if isinstance(c, list):
        return any(isinstance(b, dict) and b.get("type") == "tool_use" for b in c)
    return False

def _has_tool_result(msg) -> bool:
    if not isinstance(msg, dict):
        return False
    c = msg.get("content")
    if isinstance(c, list):
        return any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c)
    return False

def _tool_pairs(msgs):
    open_uses = {}
    pairs = []
    for i, msg in enumerate(msgs):
        if not isinstance(msg, dict):
            continue
        c = msg.get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use" and b.get("id") is not None:
                open_uses[b["id"]] = i
            elif b.get("type") == "tool_result":
                uid = b.get("tool_use_id")
                if uid in open_uses:
                    pairs.append((open_uses[uid], i))
                    del open_uses[uid]
    return pairs

def _valid_drop_points(msgs, k_max):
    pairs = _tool_pairs(msgs)

    forbidden = [(u + 1, r) for (u, r) in pairs]
    for k in range(0, k_max + 1):
        bad = any(lo <= k <= hi for (lo, hi) in forbidden)
        if not bad:
            yield k

def _first_ask(msgs) -> str:
    """The first thing the user wrote: usually the task itself."""
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(str(b.get("text") or "") for b in c if isinstance(b, dict) and b.get("type") == "text")
            if isinstance(c, str) and c.strip() and not c.startswith(NOTE_HEAD):
                return c.strip()
    return ""

NOTE_HEAD = "[slimtoken: the conversation did not fit"

def _with_note(kept, dropped, room_chars: int):
    """Say in the conversation itself that something is missing, and what the task was."""
    ask = _first_ask(dropped)
    note = f"{NOTE_HEAD}; its {len(dropped)} oldest messages were left out."
    if ask and room_chars > 200:
        cut = ask[:room_chars] + (" ..." if len(ask) > room_chars else "")
        note += f' It began with the user asking: "{cut}"'
    note += "]"
    first = kept[0] if kept else None
    if isinstance(first, dict) and first.get("role") == "user":
        c = first.get("content")
        if isinstance(c, str):
            return [{**first, "content": f"{note}\n\n{c}"}] + kept[1:]
        if isinstance(c, list) and not _has_tool_result(first):
            return [{**first, "content": [{"type": "text", "text": note}] + c}] + kept[1:]
    return [{"role": "user", "content": note}] + kept

def enforce_budget(body: dict, token_budget: int, keep_last: int = 8,
                   stats: Dict | None = None) -> dict:
    """Drop the oldest whole messages that are safe to drop until under ``token_budget``.

    It drops in steps of an eighth of the budget. Dropping just enough each time
    moves the cut on every request, and the backend then has to read the whole
    conversation again every time; in steps the cut stays put for a while.
    """
    msgs = body.get("messages")
    if token_budget <= 0 or not isinstance(msgs, list) or len(msgs) <= keep_last:
        return body

    msg_total, per_msg = count_messages(msgs)
    prefix = message_prefix_sums(per_msg)
    total = count_system(body.get("system")) + count_tools(body.get("tools")) + msg_total
    if total <= token_budget:
        return body

    valid = [k for k in _valid_drop_points(msgs, len(msgs) - keep_last) if k > 0]
    if not valid:
        return body
    over, step = total - token_budget, max(1, token_budget // 8)
    goal = -(-over // step) * step
    chosen = next((k for k in valid if prefix[k] >= goal),
                  next((k for k in valid if prefix[k] >= over), valid[-1]))

    if stats is not None:
        stats["budget_dropped"] = chosen
        stats["budget_tokens_before"] = total
        stats["budget_tokens_after"] = total - prefix[chosen]
    return {**body, "messages": _with_note(msgs[chosen:], msgs[:chosen], min(1500, token_budget // 3))}
