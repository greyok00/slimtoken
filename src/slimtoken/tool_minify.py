"""Tool definitions: whitespace in long descriptions only. Schemas are passed
through untouched, because every key in them can matter to a call.
"""

from __future__ import annotations

from typing import Dict, Set

from .message_minify import minify_text

def _compress_description(desc: str) -> str:
    """Whitespace only: every sentence and example is an instruction the model
    calls the tool by."""
    return minify_text(desc).strip() if desc else desc

def minify_tool(tool: Dict, skip: Set[str]) -> Dict:
    """Tidy a long description's whitespace unless the tool is skipped."""
    if not isinstance(tool, dict):
        return tool
    name = tool.get("name", "")
    if name in skip:
        return tool
    desc = tool.get("description", "")
    if not isinstance(desc, str) or len(desc) < 200:
        return tool
    return {**tool, "description": _compress_description(desc)}

def minify_tools(tools, skip: Set[str]):
    """Minify a list of tool definitions, skipping names in ``skip``."""
    if not isinstance(tools, list):
        return tools
    return [minify_tool(t, skip) for t in tools]
