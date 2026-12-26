"""Minify system prompts: collapse repeated banner lines and blank space."""

from __future__ import annotations

import re

from .message_minify import minify_text, split_fences

_BANNERISH = re.compile(r"^[=\-─│*_~#]+$")

def minify_system(text: str) -> str:
    """Collapse blank lines, trailing spaces and repeated banners in a system prompt."""
    if not text:
        return text
    out = []
    last_banner: str | None = None
    for is_fence, seg in split_fences(text):
        if is_fence:
            out.append(seg)
            last_banner = None
            continue

        # Whitespace only. Dropping words, "..." or indentation changes what the
        # prompt says (paths, commands, YAML).
        nl = "\n" if seg.endswith("\n") else ""
        seg = minify_text(seg) + nl

        lines = []
        for ln in seg.split("\n"):
            if _BANNERISH.match(ln.strip()):
                if ln == last_banner:
                    continue
                last_banner = ln
            else:
                last_banner = None
            lines.append(ln)
        out.append("\n".join(lines))
    result = "".join(out)
    return result.strip() or text
