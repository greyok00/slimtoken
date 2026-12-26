"""Tool definitions: whitespace in long descriptions only. Schemas are passed
through untouched, because every key in them can matter to a call.
"""

from __future__ import annotations

from typing import Dict

from .message_minify import minify_text

def minify_tool(tool: Dict) -> Dict:
    """Tidy a long description's whitespace; every word of it stays."""
    desc = tool.get("description") if isinstance(tool, dict) else None
    if not isinstance(desc, str) or len(desc) < 200:
        return tool
    return {**tool, "description": minify_text(desc).strip()}

def minify_tools(tools):
    """Minify a list of tool definitions."""
    return [minify_tool(t) for t in tools] if isinstance(tools, list) else tools
