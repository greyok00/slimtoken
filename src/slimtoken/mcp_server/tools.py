"""Tool registry and handlers for the MCP server: optimization, token
counting and budget inspection.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, List

from ..pipeline import MinifyConfig, minify_request
from ..tokencount import count_messages, count_obj, count_system, count_tools
from ..token_budget import enforce_budget
from ..adapters import to_canonical, from_canonical, CANONICAL

def _schema_tools() -> List[Dict[str, Any]]:
    return [
        {
            "name": "slimtoken.optimize_messages",
            "description": ("Reduce prompt size while preserving message structure and "
                            "tool-call validity (pair-safe, fence-aware). Returns the minified "
                            "messages plus token counts. Old repeats of a tool result point to the "
                            "first copy; the oldest messages go only when the budget is exceeded."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "messages": {"type": "array", "description": "Anthropic-style messages array"},
                    "system": {"description": "system prompt (string or list of text blocks)",
                               "type": ["string", "array"]},
                    "tools": {"type": "array", "description": "tool definitions to minify"},
                    "max_input_tokens": {"type": "integer",
                                         "description": "override the token_budget (hard prune cap)"},
                    "format": {"type": "string", "enum": ["anthropic", "openai", "ollama"],
                               "default": "anthropic",
                               "description": "request format (anthropic=identity; openai/ollama "
                                              "are normalized to canonical, minified, then returned)"},
                },
                "required": ["messages"],
            },
        },
        {
            "name": "slimtoken.estimate_tokens",
            "description": ("Count tokens in a request body using the real cl100k_base tokenizer "
                            "(bundled, offline). Returns total + per-message breakdown. The "
                            "`model` arg is accepted for forward-compat but the count is "
                            "cl100k-approximate for non-cl100k models."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "messages": {"type": "array"},
                    "system": {"type": ["string", "array"]},
                    "tools": {"type": "array"},
                    "model": {"type": "string", "description": "model name (informational only)"},
                    "format": {"type": "string", "enum": ["anthropic", "openai", "ollama"],
                               "default": "anthropic",
                               "description": "request format of the body (normalized to canonical before counting)"},
                },
                "required": ["messages"],
            },
        },
        {
            "name": "slimtoken.inspect_budget",
            "description": ("Read-only token-budget inspection: counts system/tools/messages, "
                            "reports headroom against a token_budget, and whether the pair-safe "
                            "pruner would drop any leading messages. Does not modify the body."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "messages": {"type": "array"},
                    "system": {"type": ["string", "array"]},
                    "tools": {"type": "array"},
                    "token_budget": {"type": "integer", "default": 131072},
                    "keep_last": {"type": "integer", "default": 8},
                    "format": {"type": "string", "enum": ["anthropic", "openai", "ollama"],
                               "default": "anthropic",
                               "description": "request format of the body (normalized to canonical before inspection)"},
                },
                "required": ["messages"],
            },
        },
    ]

def tools_list() -> List[Dict[str, Any]]:
    """Return the tool schema descriptions."""
    return _schema_tools()

def _as_body(arguments: Dict[str, Any]) -> dict:
    body: dict = {}
    if "messages" in arguments:
        body["messages"] = arguments["messages"]
    if arguments.get("system") is not None:
        body["system"] = arguments["system"]
    if arguments.get("tools") is not None:
        body["tools"] = arguments["tools"]
    return body

def _canonical_body(arguments: Dict[str, Any]) -> tuple:
    fmt = arguments.get("format", "anthropic") or "anthropic"
    body = _as_body(arguments)
    if fmt != CANONICAL:
        body = to_canonical(body, fmt)
    return body, fmt

class ToolError(Exception):
    """Tool-level failure reported to the caller as an MCP error result."""
    pass

def handle(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch a tool call by name to its handler."""
    if name == "slimtoken.optimize_messages":
        return _t_optimize_messages(arguments)
    if name == "slimtoken.estimate_tokens":
        return _t_estimate_tokens(arguments)
    if name == "slimtoken.inspect_budget":
        return _t_inspect_budget(arguments)
    raise ToolError(f"unknown tool: {name}")

def _t_optimize_messages(a: Dict[str, Any]) -> Dict[str, Any]:
    msgs = a.get("messages")
    if not isinstance(msgs, list):
        raise ToolError("messages must be an array")
    fmt = a.get("format", "anthropic") or "anthropic"
    cfg = MinifyConfig.from_env()
    if a.get("max_input_tokens") is not None:
        cfg.token_budget = int(a["max_input_tokens"])
    body, _ = _canonical_body(a)
    tin = count_obj(body)
    out, stats = minify_request(copy.deepcopy(body), cfg)
    tout = count_obj(out)

    if fmt != CANONICAL:
        out = from_canonical(out, fmt)
    return {
        "messages": out.get("messages", msgs),
        "system": out.get("system") if "system" in out else None,
        "tools": out.get("tools") if "tools" in out else None,
        "tokens_in": tin, "tokens_out": tout,
        "reduction_pct": round(100 * (tin - tout) / tin, 1) if tin else 0.0,
        "format": fmt,
        "stats": {
            "dedup_count": stats.dedup_count,
            "budget_dropped": stats.budget_dropped,
            "errors": list(stats.errors),
        },
    }

def _t_estimate_tokens(a: Dict[str, Any]) -> Dict[str, Any]:
    msgs = a.get("messages")
    if not isinstance(msgs, list):
        raise ToolError("messages must be an array")
    body, fmt = _canonical_body(a)
    total = count_obj(body)
    sys_tok = count_system(body.get("system")) if "system" in body else 0
    tools_tok = count_tools(body.get("tools")) if "tools" in body else 0

    canon_msgs = body.get("messages", msgs)
    msg_total, per_msg = count_messages(canon_msgs)
    return {
        "tokens": total,
        "system_tokens": sys_tok,
        "tools_tokens": tools_tok,
        "messages_tokens": msg_total,
        "per_message": per_msg,
        "tokenizer": "cl100k_base (bundled, offline)",
        "note": ("count is exact for cl100k-family tokenizers; approximate for "
                 "others (Llama, Qwen, Gemma) — used for budgeting, not billing"),
        "model": a.get("model"),
        "format": fmt,
    }

def _t_inspect_budget(a: Dict[str, Any]) -> Dict[str, Any]:
    msgs = a.get("messages")
    if not isinstance(msgs, list):
        raise ToolError("messages must be an array")
    body, fmt = _canonical_body(a)
    canon_msgs = body.get("messages", msgs)
    budget = int(a.get("token_budget", 131072))
    keep_last = int(a.get("keep_last", 8))
    sys_tok = count_system(body.get("system")) if "system" in body else 0
    tools_tok = count_tools(body.get("tools")) if "tools" in body else 0
    msg_total, per_msg = count_messages(canon_msgs)
    total = sys_tok + tools_tok + msg_total
    stats: Dict[str, Any] = {}
    would_drop = 0
    after = total
    if budget > 0 and "messages" in body:
        probe = copy.deepcopy(body)
        enforce_budget(probe, budget, keep_last=keep_last, stats=stats)
        would_drop = int(stats.get("budget_dropped", 0) or 0)
        after = int(stats.get("budget_tokens_after", total) or total)
    return {"total_tokens": total, "system_tokens": sys_tok,
            "tools_tokens": tools_tok, "messages_tokens": msg_total,
            "token_budget": budget, "headroom": budget - total,
            "over_budget": total > budget, "would_drop_messages": would_drop,
            "tokens_after_drop": after, "keep_last": keep_last,
            "per_message": per_msg, "format": fmt}

def to_content(result: Any) -> Dict[str, Any]:
    """Wrap a handler result as a successful MCP result object."""
    text = json.dumps(result, ensure_ascii=False, default=str)
    return {"content": [{"type": "text", "text": text}], "isError": False}

def to_error(msg: str) -> Dict[str, Any]:
    """Wrap an error message as a failed MCP result object."""
    return {"content": [{"type": "text", "text": f"slimtoken error: {msg}"}], "isError": True}
