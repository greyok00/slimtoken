"""Wire-format adapters between Anthropic (canonical), OpenAI, and Ollama
request bodies, plus path-based format detection.
"""

from __future__ import annotations

import json
from typing import Any, Optional

CANONICAL = "anthropic"
OPENAI = "openai"
OLLAMA = "ollama"

_REBUILD = {"messages", "tools", "system"}

# Message fields the canonical form models itself. Every other field (reasoning,
# reasoning_content, thinking, images, name, tool_name, ...) rides along under
# "_extra" and is put back by from_canonical: a converter that drops what it does
# not recognise takes the model's own reasoning away from it mid-task.
_KNOWN = {"role", "content", "tool_calls", "tool_call_id"}

def _extra(m: dict) -> dict:
    return {k: v for k, v in m.items() if k not in _KNOWN and v is not None}

def _has_media(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") not in (None, "text") for b in content)

def detect(path: str) -> Optional[str]:
    """Detect which wire format a request path targets."""
    p = path.split("?", 1)[0].rstrip("/")
    if p.endswith("/v1/messages"):
        return CANONICAL
    if p.endswith("/v1/chat/completions"):
        return OPENAI
    if p.endswith("/api/chat") or p.endswith("/api/generate"):
        return OLLAMA
    return None

def _flatten_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and b.get("type") in ("text", None) and "text" in b:
                parts.append(b.get("text", ""))
            elif isinstance(b, str):
                parts.append(b)
        return "".join(parts)
    return str(content)

def _parse_args(args: Any) -> Any:
    if isinstance(args, str):
        try:
            return json.loads(args)
        except Exception:
            return {"_raw": args}
    return args if isinstance(args, dict) else {}

def _openai_tool_to_anthropic(t: dict) -> dict:
    fn = t.get("function", {}) if isinstance(t, dict) else {}
    return {
        "name": fn.get("name", ""),
        "description": fn.get("description", ""),
        "input_schema": fn.get("parameters", {}) or {"type": "object", "properties": {}},
        "_fn": {k: v for k, v in fn.items() if k not in ("name", "description", "parameters")},
    }

def to_canonical(body: dict, fmt: str) -> dict:
    """Convert an OpenAI or Ollama request body into canonical Anthropic format."""
    if fmt == CANONICAL or not isinstance(body, dict):
        return body
    if "messages" not in body:  # e.g. Ollama /api/generate: nothing to convert
        return body
    out = {k: v for k, v in body.items() if k not in _REBUILD}

    msgs_in = body.get("messages") or []
    sys_parts: list = []
    canon_msgs: list = []
    pending_tool_results: list = []

    def _flush_results():
        nonlocal pending_tool_results
        if pending_tool_results:
            canon_msgs.append({"role": "user", "content": pending_tool_results})
            pending_tool_results = []

    for m in msgs_in:
        if not isinstance(m, dict):
            canon_msgs.append(m)
            continue
        role = m.get("role")
        content = m.get("content")

        if role == "system" and not canon_msgs and not pending_tool_results:
            sys_parts.append(_flatten_text(content))
            continue

        if role == "tool":
            result = {
                "type": "tool_result",
                "tool_use_id": m.get("tool_call_id", ""),
                "content": content if _has_media(content) else _flatten_text(content),
            }
            extra = _extra(m)
            if "tool_call_id" not in m:
                extra["_no_id"] = True
            if extra:
                result["_extra"] = extra
            pending_tool_results.append(result)
            continue

        _flush_results()

        if role == "assistant":
            blocks: list = []
            txt = _flatten_text(content)
            if txt:
                blocks.append({"type": "text", "text": txt})
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function", {}) if isinstance(tc.get("function"), dict) else {}
                raw_args = fn.get("arguments", "{}")
                block = {
                    "type": "tool_use",
                    "id": tc.get("id", ""),
                    "name": fn.get("name", ""),
                    "input": _parse_args(raw_args),
                    # Re-emitted verbatim: re-serialising changes spacing and
                    # escapes, and Ollama needs an object, not a string.
                    "_raw_args": raw_args,
                    "_call": {k: v for k, v in tc.items() if k != "function"},
                }
                blocks.append(block)
            extra = _extra(m)
            if blocks or extra:
                canon = {"role": "assistant", "content": blocks}
                if extra:
                    canon["_extra"] = extra
                if not txt:
                    canon["_empty"] = "" if content is not None else None
                canon_msgs.append(canon)
            continue

        if role == "user":
            if _has_media(content):
                canon = {"role": "user", "content": content}
            elif isinstance(content, list) and not _flatten_text(content):
                continue
            else:
                canon = {"role": "user", "content": _flatten_text(content)}
            extra = _extra(m)
            if extra:
                canon["_extra"] = extra
            canon_msgs.append(canon)
            continue

        canon_msgs.append(m)

    _flush_results()

    if sys_parts:
        out["system"] = "\n\n".join(s for s in sys_parts if s)
    out["messages"] = canon_msgs

    tools_in = body.get("tools")
    if tools_in:
        out["tools"] = [_openai_tool_to_anthropic(t) for t in tools_in]
    return out

def _anthropic_tool_to_openai(t: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": t.get("name", ""),
            "description": t.get("description", ""),
            "parameters": t.get("input_schema", {}) or {"type": "object", "properties": {}},
            **(t.get("_fn") or {}),
        },
    }

def from_canonical(body: dict, fmt: str) -> dict:
    """Convert a canonical Anthropic request body into the given wire format."""
    if fmt == CANONICAL or not isinstance(body, dict):
        return body
    if "messages" not in body:
        return body
    out = {k: v for k, v in body.items() if k not in _REBUILD}

    msgs_out: list = []
    sys = body.get("system")
    if sys is not None:
        if isinstance(sys, list):
            sys_text = "\n\n".join(b.get("text", "") for b in sys
                                   if isinstance(b, dict) and b.get("type") == "text")
        else:
            sys_text = sys if isinstance(sys, str) else _flatten_text(sys)
        if sys_text:
            msgs_out.append({"role": "system", "content": sys_text})

    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            msgs_out.append(m)
            continue
        role = m.get("role")
        content = m.get("content")

        if role == "user":
            extra = m.get("_extra") or {}
            if isinstance(content, list):
                rest = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_result":
                        tc = b.get("content", "")
                        if isinstance(tc, list) and not _has_media(tc):
                            tc = _flatten_text(tc)
                        bx = dict(b.get("_extra") or {})
                        no_id = bx.pop("_no_id", False)
                        res = {"role": "tool"}
                        if not no_id:
                            res["tool_call_id"] = b.get("tool_use_id", "")
                        res["content"] = tc if isinstance(tc, (str, list)) else str(tc)
                        res.update(bx)
                        msgs_out.append(res)
                    else:
                        rest.append(b)
                if _has_media(rest):
                    msgs_out.append({"role": "user", "content": rest, **extra})
                elif rest:
                    msgs_out.append({"role": "user", "content": _flatten_text(rest), **extra})
            else:
                msgs_out.append({"role": "user",
                                 "content": content if content is not None else "", **extra})
            continue

        if role == "assistant":
            if isinstance(content, list):
                text_parts, tool_calls = [], []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_use":
                        inp = b.get("input", {})
                        if "_raw_args" in b:
                            args = b["_raw_args"]
                        elif fmt == OLLAMA or isinstance(inp, str):
                            args = inp
                        else:
                            args = json.dumps(inp, ensure_ascii=False)
                        call = b.get("_call")
                        if call is None:
                            call = {"id": b.get("id", ""), "type": "function"}
                        tool_calls.append({
                            **call,
                            "function": {"name": b.get("name", ""), "arguments": args},
                        })
                    elif b.get("type") == "text" or "text" in b:
                        text_parts.append(b.get("text", ""))
                msg: dict = {"role": "assistant"}
                msg["content"] = "".join(text_parts) if text_parts else m.get("_empty")
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                msg.update(m.get("_extra") or {})
                msgs_out.append(msg)
            else:
                msgs_out.append({"role": "assistant",
                                 "content": content if content is not None else ""})
            continue

        msgs_out.append(m)

    out["messages"] = msgs_out

    tools = body.get("tools")
    if tools:
        out["tools"] = [_anthropic_tool_to_openai(t) for t in tools]
    return out

def roundtrip(body: dict, fmt: str) -> dict:
    """Convert a body to the wire format and back, checking for loss."""
    return from_canonical(to_canonical(body, fmt), fmt) if fmt != CANONICAL else body
