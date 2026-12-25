"""Lossless-ish minification of tool definitions: trim boilerplate prose and
schema noise while keeping behavior-essential text.
"""

from __future__ import annotations

from typing import Dict, Set

from .message_minify import minify_text

_SCHEMA_NOISE_LEAF = {"$comment", "title", "examples"}

def _strip_schema(schema, names=False):
    """Drop noise keywords. ``names`` marks a map whose keys are parameter names,
    where "title" or "examples" is a real parameter and must stay."""
    if isinstance(schema, dict):
        return {k: _strip_schema(v, not names and k in ("properties", "$defs", "definitions"))
                for k, v in schema.items()
                if names or k not in _SCHEMA_NOISE_LEAF}
    if isinstance(schema, list):
        return [_strip_schema(x) for x in schema]
    return schema

def _compress_description(desc: str) -> str:
    """Whitespace only: every sentence and example is an instruction the model
    calls the tool by."""
    return minify_text(desc).strip() if desc else desc

def minify_tool(tool: Dict, skip: Set[str]) -> Dict:
    """Compress a tool description and strip schema noise leaves unless skipped."""
    if not isinstance(tool, dict):
        return tool
    name = tool.get("name", "")
    if name in skip:
        return tool
    desc = tool.get("description", "")
    if not isinstance(desc, str) or len(desc) < 200:
        nt = dict(tool)
        if "input_schema" in nt:
            nt["input_schema"] = _strip_schema(nt["input_schema"])
        return nt
    nt = dict(tool)
    nt["description"] = _compress_description(desc)
    if "input_schema" in nt:
        nt["input_schema"] = _strip_schema(nt["input_schema"])
    return nt

def minify_tools(tools, skip: Set[str]):
    """Minify a list of tool definitions, skipping names in ``skip``."""
    if not isinstance(tools, list):
        return tools
    return [minify_tool(t, skip) for t in tools]
