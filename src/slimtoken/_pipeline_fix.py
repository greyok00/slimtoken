"""Cache-aware dedup stage (audit F4, 2026-10-31).

Why: the shipped ``dedup`` stage stubs the OLDER copy of a byte-identical
tool_result ("identical to a later tool_result"). The first time a duplicate
appears, an EARLIER message in the request changes — which invalidates an
exact-prefix (Anthropic-style / llama.cpp) prompt cache from that point on.

This module implements the append-only policy instead:
  * the FIRST occurrence of a tool_result is kept byte-exact;
  * every LATER byte-identical occurrence is replaced by a digest stub once it
    is older than the newest ``keep_last`` messages (never while it is fresh);
  * earlier messages therefore never change, so the cached prefix stays
    valid and only the newly appended tail is (re)processed.

All other stages still run through the compiled pipeline. The artifact flow is
unchanged: dropped bytes are stored under their sha256 digest and are
recoverable with ``slimtoken recall <digest>``.

Activation: ``SLIMTOKEN_DEDUP_APPEND_ONLY=1`` (default ON; set ``0`` to fall
back to the shipped oldest-copy-stubbing behavior). Registered by
``slimtoken/__init__.py`` before any compiled module imports the pipeline.
"""
from __future__ import annotations
import copy
import os
from typing import Dict, List, Tuple

_NATIVE = None        # compiled pipeline module
_HOOKED = False

_STUB_HEAD = "[slimtoken: identical to an earlier tool_result; omitted"


def _append_only_enabled() -> bool:
    return os.environ.get("SLIMTOKEN_DEDUP_APPEND_ONLY", "1") not in ("0", "false", "no")


def _iter_tool_results(messages: List[dict]):
    """Yield (message index, block) for every tool_result block in order."""
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    yield i, b
        elif isinstance(c, dict) and c.get("type") == "tool_result":
            yield i, c


def _text_of(block) -> Tuple[object, str]:
    """Return (shape, text). shape: 'str' for plain-string content,
    'list' for the Anthropic content-block list form, else None."""
    c = block.get("content")
    if isinstance(c, str):
        return "str", c
    if isinstance(c, list):
        parts = [b.get("text", "") if isinstance(b, dict) else b for b in c]
        return "list", "".join(str(p) for p in parts)
    return None, ""


def _put_text(block, shape, text):
    if shape == "str":
        block["content"] = text
    elif shape == "list":
        first = next((b for b in block["content"]
                      if isinstance(b, dict) and b.get("type") == "text"), None)
        if first is not None:
            first["text"] = text
        else:
            block["content"] = [{"type": "text", "text": text}]


def _stub(text: str, digest: str) -> str:
    return "%s %d chars - digest %s - recall: slimtoken recall %s]" % (
        _STUB_HEAD, len(text), digest, digest)


def _dedup_append_only(messages: List[dict], cfg, store_func, stats) -> int:
    seen: Dict[str, str] = {}
    n = 0
    min_chars = getattr(cfg, "dedup_min_chars", 200) or 0
    # A result the model has just asked for must reach it whole. Stubbing it
    # ("identical to an earlier tool_result; omitted") hides the answer, so the
    # model asks again, and loops. Only copies older than keep_last are stubbed.
    recent = len(messages) - max(1, int(getattr(cfg, "keep_last", 8) or 0))
    for i, block in _iter_tool_results(messages):
        shape, text = _text_of(block)
        if shape is None or len(text) < min_chars:
            continue
        dig = seen.get(text)
        if dig is None:
            seen[text] = ""
            try:
                d = store_func(text.encode("utf-8"), kind="tool_result", origin="dedup-append")
            except Exception:
                d = None
            if d:
                seen[text] = d
            continue  # first occurrence: keep byte-exact
        if i >= recent:
            continue
        if not dig:
            continue  # first copy could not be stored -> never rewrite
        _put_text(block, shape, _stub(text, dig))
        n += 1
    if n and stats is not None:
        try:
            stats.dedup_count = (stats.dedup_count or 0) + n
        except Exception:
            pass
    return n


def apply_fix() -> None:
    global _NATIVE, _HOOKED
    if _HOOKED:
        return
    import importlib
    _NATIVE = importlib.import_module("slimtoken.pipeline")
    _HOOKED = True


def minify_request(body: dict, cfg):
    if not _HOOKED:
        apply_fix()
    if not _append_only_enabled():
        return _NATIVE.minify_request(body, cfg)
    cfg = copy.copy(cfg)
    stages = set(getattr(cfg, "enabled_stages") or set())
    dedup_on = "dedup" in stages  # SLIMTOKEN_MINIFY_DEDUP=0 must really turn it off
    if dedup_on:
        stages.discard("dedup")
        cfg.enabled_stages = stages
    out, stats = _NATIVE.minify_request(body, cfg)
    messages = out.get("messages") if isinstance(out, dict) else None
    if messages is not None:
        # 2026-11-21: minify_request is the public library API; when no
        # stage rebuilt the list, out["messages"] IS the caller's list and
        # the dedup shim below rewrites tool_result blocks in place. Copy
        # first so a caller holding the original body (retry, cache entry)
        # keeps its real tool output instead of inheriting the stubs.
        if messages is body.get("messages"):
            messages = copy.deepcopy(messages)
            out["messages"] = messages
        try:
            import slimtoken.artifacts as art
            store_func = art.store
        except Exception:
            store_func = None
        if dedup_on and store_func is not None:
            _dedup_append_only(messages, cfg, store_func, stats)
        # 2026-11-09: the loop-guard rides the same seam (owner-reported
        # compaction loop: an answered steering message kept re-serving as
        # fresh). Signs live in the served history itself; no request
        # state; runs whenever messages exist, dedup on or off.
        try:
            from ._loopguard_fix import apply_loopguard
            apply_loopguard(messages, stats)
        except Exception:
            pass
        # 2026-11-16: the native pass measured tokens_out BEFORE these
        # append-only shims shrank the served messages. Re-measure the final
        # body so the ledger credits the real, post-pass savings.
        try:
            from .tokencount import count_obj
            if out:
                stats.tokens_out = count_obj(out)
        except Exception:
            pass
    return out, stats


def __getattr__(name):
    return getattr(_NATIVE, name)


def __dir__():
    return sorted(set(dir(_NATIVE)) | {"minify_request", "apply_fix"})