"""Local optimization proxy: minifies request bodies bound upstream,
streams responses back through the optional output filter, and exports
usage/latency metrics on GET /metrics.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, Tuple

import httpx

from .pipeline import minify_request
from .upstream import Upstream
from ._deps import jloads, jdumps
from . import adapters
from . import __version__

_metrics: Dict = {
    "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
    "requests": 0, "total_time_s": 0.0, "started_at": datetime.now().isoformat(),
    "current_tok_s": 0.0, "avg_tok_s": 0.0,
    # 2026-11-19: true generation speed, separate from end-to-end average.
    "gen_tok_s": 0.0, "generation_time_s": 0.0,

    "latency": {
        "proxy_ingress": 0.0,
        "optimize": 0.0,
        "ttft": 0.0,
        "generation": 0.0,
        "total": 0.0,
        "samples": 0,
    },
}
_HOP_BY_HOP = {"host", "content-length", "transfer-encoding", "expect",
               "connection", "keep-alive", "proxy-connection", "te", "trailer",
               "upgrade"}

# ===================== WEB LANES (web_search / web_fetch) =====================
# 2026-11-11 (owner order: "make a proxy for web search to use or somehow fix
# slimtoken to do that ... if others use it then it will work"): pi's web tools
# POST /api/web_search|/api/web_fetch at the local ollama address — which was
# dead (or lacking the routes) on every box that hit the "fetch failed" loop.
# Serving the routes HERE means every slimtoken deployment exposes them on the
# same port as the model lane; any ollama client + pi tool just works.

_WEB_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
_SEARXNG_URL = os.environ.get("SLIMTOKEN_SEARXNG", "http://127.0.0.1:8888")


def _readable_text(html: str) -> str:
    import re as _re
    import html as _html
    html = _re.sub(r"(?is)<script.*?</script>", " ", html)
    html = _re.sub(r"(?is)<style.*?</style>", " ", html)
    html = _re.sub(r"(?is)<(nav|footer|aside|form|svg).*?</\1>", " ", html)
    html = _re.sub(r"(?is)<(h[1-6]|p|li|tr|br|div|pre|blockquote)[^>]*>", "\n", html)
    text = _re.sub(r"(?s)<[^>]+>", " ", html)
    text = _html.unescape(text)
    text = _re.sub(r"[ \t]+", " ", text)
    text = _re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def web_search_sync(query: str, max_results: int = 8) -> Tuple[str, list]:
    """SearXNG lane first, DuckDuckGo-lite keyless fallback. Returns (lane, results)."""
    import urllib.parse as _up
    q = _up.quote_plus(query)
    try:
        with httpx.Client(timeout=12.0, follow_redirects=True) as c:
            r = c.get(f"{_SEARXNG_URL}/search?q={q}&format=json&language=en",
                      headers={"User-Agent": _WEB_UA, "Accept": "application/json"})
        data = json.loads(r.text)
        results = [dict(title=x.get("title", ""), url=x.get("url", ""),
                        description=x.get("content", ""))
                   for x in data.get("results", [])[:max_results]]
        if results:
            return "searxng", results
    except Exception:
        pass
    # fallback: DDG lite HTML
    with httpx.Client(timeout=15.0, follow_redirects=True) as c:
        r = c.get(f"https://lite.duckduckgo.com/lite/?q={q}",
                  headers={"User-Agent": _WEB_UA})
    import re as _re
    import html as _html
    import urllib.parse as _up
    results = []
    for cell, link in _re.findall(
            r'<td[^>]*>(.*?)</td>\s*<td[^>]*>.*?<a[^>]+href="([^"]+)"', r.text, _re.S):
        m = _re.search(r"uddg=([^&]+)", link)
        if not m:
            continue
        url = _up.unquote(m.group(1))
        if url.startswith("https://duckduckgo.com/y.js") or url.startswith("//duckduckgo.com/l"):
            continue  # promoted/ad rows
        title = _re.sub(r"<[^>]+>", "", _html.unescape(cell))[:200].strip()
        results.append(dict(title=title or url, url=url, description=""))
        if len(results) >= max_results:
            break
    if not results:
        raise RuntimeError("all search lanes failed")
    return "duckduckgo-lite", results


def web_fetch_sync(url: str, limit: int = 200_000) -> dict:
    import urllib.parse as _up
    if not url.startswith(("http://", "https://")):
        raise RuntimeError("url required (http/https)")
    if not _up.urlparse(url).netloc:
        raise RuntimeError("malformed url")
    with httpx.Client(timeout=25.0, follow_redirects=True) as c:
        r = c.get(url, headers={"User-Agent": _WEB_UA})
    text = _readable_text(r.text)
    return dict(url=str(r.url), status=r.status_code, text=text[:limit],
                content_type=r.headers.get("content-type", ""))

def _record(pt: int, ct: int, elapsed: float, lat: dict):
    _metrics["prompt_tokens"] += pt
    _metrics["completion_tokens"] += ct
    _metrics["total_tokens"] += pt + ct
    _metrics["requests"] += 1
    _metrics["total_time_s"] += elapsed
    # 2026-11-19 (owner: "it's not tracking correctly"): generation speed is
    # completion tokens over time spent generating, not over total time. Total
    # time includes prefill, so a 1.7k-token prompt made a 6.8 tok/s turn read
    # as 0.6 tok/s. avg_tok_s stays as the end-to-end average for the record.
    gen_s = float(lat.get("generation") or 0)
    if gen_s > 0 and ct > 0:
        _metrics["current_tok_s"] = round(ct / gen_s, 1)
        _metrics["generation_time_s"] = round(
            _metrics["generation_time_s"] + gen_s, 4)
    if _metrics["generation_time_s"] > 0 and _metrics["completion_tokens"] > 0:
        _metrics["gen_tok_s"] = round(
            _metrics["completion_tokens"] / _metrics["generation_time_s"], 1)
    if _metrics["total_time_s"] > 0 and _metrics["completion_tokens"] > 0:
        _metrics["avg_tok_s"] = round(
            _metrics["completion_tokens"] / _metrics["total_time_s"], 1)
    L = _metrics["latency"]
    L["proxy_ingress"] = round(L["proxy_ingress"] + lat.get("proxy_ingress", 0), 4)
    L["optimize"] = round(L["optimize"] + lat.get("optimize", 0), 4)
    L["ttft"] = round(L["ttft"] + lat.get("ttft", 0), 4)
    L["generation"] = round(L["generation"] + lat.get("generation", 0), 4)
    L["total"] = round(L["total"] + lat.get("total", 0), 4)
    L["samples"] += 1

def _metrics_json() -> str:
    m = dict(_metrics)
    m = {**m, "latency": dict(m["latency"]), "minify": dict(_minify_stats)}
    m["minify"].pop("history_60s", None)
    return json.dumps(m, indent=2)

# 2026-11-08 owner: the stats path is read from env at _record_minify() time,
# so `slimtoken serve` started by a systemd unit (env set there) still emits
# the ledger even if this module was imported before the env was visible.
_MINIFY_STATS_FILE = os.environ.get("SLIMTOKEN_STATS_FILE") or None
_minify_stats = {
    "runs": 0, "tokens_in": 0, "tokens_out": 0, "tokens_saved": 0,
    "ratio_pct": 0.0, "last_run_ts": "", "last_saved_pct": 0.0,
    "history_60s": [],
}
_MINIFY_HIST_CAP = 60
_STATS_WARNED = False

def _record_minify(stats) -> None:
    global _MINIFY_STATS_FILE
    # late env read: unit files / launchers set SLIMTOKEN_STATS_FILE in their
    # own Environment=, which may land after this module was first imported.
    if not _MINIFY_STATS_FILE:
        _MINIFY_STATS_FILE = os.environ.get("SLIMTOKEN_STATS_FILE") or None
    if not _MINIFY_STATS_FILE:
        return
    try:
        tin = getattr(stats, "tokens_in", 0) or 0
        tout = getattr(stats, "tokens_out", 0) or 0
        saved = max(0, tin - tout)
        saved_pct = round(saved / tin * 100, 1) if tin else 0.0
        _minify_stats["runs"] += 1
        _minify_stats["tokens_in"] += tin
        _minify_stats["tokens_out"] += tout
        _minify_stats["tokens_saved"] += saved
        if _minify_stats["tokens_in"] > 0:
            _minify_stats["ratio_pct"] = round(
                _minify_stats["tokens_saved"] / _minify_stats["tokens_in"] * 100, 1)
        _minify_stats["last_run_ts"] = datetime.now().isoformat()
        _minify_stats["last_saved_pct"] = saved_pct
        hist = _minify_stats["history_60s"]
        hist.append({"ts": _minify_stats["last_run_ts"], "saved_pct": saved_pct})
        if len(hist) > _MINIFY_HIST_CAP:
            del hist[:-_MINIFY_HIST_CAP]
        tmp = _MINIFY_STATS_FILE + ".tmp"
        # the README's systemd unit points SLIMTOKEN_STATS_FILE at
        # /var/lib/slimtoken/stats.json; without this the write dies on the
        # missing parent dir and the ledger never appears, silently.
        parent = os.path.dirname(_MINIFY_STATS_FILE)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(_minify_stats, f, default=str)
        os.replace(tmp, _MINIFY_STATS_FILE)
    except Exception as e:
        # stats are best-effort, but a dead write path should be visible at
        # least once — a permanently silent ledger reads as "no savings".
        global _STATS_WARNED
        if not _STATS_WARNED:
            _STATS_WARNED = True
            print(f"[proxy] stats ledger unavailable at "
                  f"{_MINIFY_STATS_FILE}: {e}", file=sys.stderr)

def _bool_env(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")

from .profiles import build_config as build_minify_cfg  # noqa: E402

_CFG = build_minify_cfg()

def _build_out_filter():
    try:
        from .output_filter import from_env
        return from_env()
    except Exception as e:
        print(f"[proxy] output_filter unavailable: {e}", file=sys.stderr)
        return None

@dataclass
class RequestContext:
    """Per-request timestamps (t0-t4) and token counts."""
    request_id: int = 0
    t0: float = 0.0
    t1: float = 0.0
    t2: float = 0.0
    t3: float = 0.0
    t4: float = 0.0
    pt: int = 0
    ct: int = 0

    def lat(self) -> dict:
        """Latency breakdown (ingress, optimize, ttft, generation, total)."""
        return {
            "proxy_ingress": max(0.0, self.t1 - self.t0),
            "optimize": max(0.0, self.t2 - self.t1),
            "ttft": max(0.0, self.t3 - self.t2),
            "generation": max(0.0, self.t4 - self.t3),
            "total": max(0.0, self.t4 - self.t0),
        }

def _dechunk(data: bytes):
    out = bytearray(); i = 0; n = len(data)
    while True:
        crlf = data.find(b"\r\n", i)
        if crlf < 0:
            return None
        try:
            size = int(data[i:crlf].split(b";")[0].strip(), 16)
        except ValueError:
            return None
        i = crlf + 2
        if size == 0:
            break
        if i + size + 2 > n:
            return None
        out += data[i:i + size]
        i += size + 2
    return bytes(out)

_FAST_PATH_MAX = 4096

def _is_fast_path(body: bytes) -> bool:
    if not _CFG.enabled_stages:
        return True
    if len(body) > _FAST_PATH_MAX:
        return False

    if (b'"tool_result"' in body or b'"tools"' in body or b'"system"' in body
            or b'"tool_calls"' in body or b'"role": "tool"' in body
            or b'"role":"tool"' in body):
        return False

    return False

def _minify_body(body: bytes, fmt: str = "anthropic") -> bytes:
    try:
        parsed = jloads(body)
    except Exception as e:
        print(f"[proxy] body parse failed (passthrough): {e}", file=sys.stderr)
        return body
    if isinstance(parsed, dict):
        try:
            if fmt != "anthropic":
                parsed = adapters.to_canonical(parsed, fmt)
            if _CFG.enabled_stages:
                parsed, stats = minify_request(parsed, _CFG)
                print(f"[proxy] minify ({fmt}): {stats.summary()}", file=sys.stderr)
                _record_minify(stats)
            if fmt != "anthropic":
                parsed = adapters.from_canonical(parsed, fmt)
        except Exception as e:
            # parsed may be half-converted here: forward the untouched original.
            print(f"[proxy] minify failed (passthrough): {e}", file=sys.stderr)
            return body
        return jdumps(parsed)
    return body

def _extract_usage(tail: bytes) -> tuple:
    pt, ct = 0, 0

    has_data = b"\ndata:" in tail or tail.lstrip().startswith(b"data:")
    if has_data:
        for line in tail.split(b"\n"):
            s = line.strip()
            if not s.startswith(b"data:"):
                continue
            payload = s[5:].lstrip()
            if b"usage" not in payload and b"_tokens" not in payload:
                continue
            try:
                obj = jloads(payload)
            except Exception:
                continue
            u = obj.get("usage", {}) if isinstance(obj, dict) else {}
            if not isinstance(u, dict) or not u:
                continue
            pt = u.get("prompt_tokens") or u.get("input_tokens") or pt
            ct = u.get("completion_tokens") or u.get("output_tokens") or ct
            if pt or ct:
                return pt, ct

    if not has_data:
        try:
            obj = jloads(tail)
        except Exception:
            return pt, ct
        if isinstance(obj, dict):
            u = obj.get("usage")
            if isinstance(u, dict) and u:
                pt = u.get("prompt_tokens") or u.get("input_tokens") or 0
                ct = u.get("completion_tokens") or u.get("output_tokens") or 0
    return pt, ct

async def _read_request(reader: asyncio.StreamReader) -> Optional[tuple]:
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
        return None
    text = head.decode("utf-8", errors="replace")
    lines = text.split("\r\n")
    parts = lines[0].split(" ", 2)
    if len(parts) < 2:
        return None
    method, path = parts[0].upper(), parts[1]
    headers: Dict[str, str] = {}
    for line in lines[1:]:
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        headers[k.strip().lower()] = v.strip()
    body = b""
    te = headers.get("transfer-encoding", "").lower()
    cl = headers.get("content-length")
    if "chunked" in te:
        term = b"\r\n0\r\n\r\n"
        try:
            body = await reader.readuntil(term)
        except Exception:
            pass
        body = _dechunk(body or b"") or body
    elif cl is not None:
        try:
            body = await reader.readexactly(int(cl))
        except Exception:
            pass
    return method, path, headers, body

def _forward_headers(headers: dict, host: str, length: int) -> dict:
    out = {}
    for k, v in headers.items():
        if k in _HOP_BY_HOP:
            continue
        if k == "user-agent":
            out["User-Agent"] = f"slimtoken/{__version__}"
        else:
            out[k] = v
    out["Host"] = host
    out["Content-Length"] = str(length)
    out["Connection"] = "close"
    return out

async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                   client: httpx.AsyncClient, upstream: Upstream, req_id: int):
    ctx = RequestContext(request_id=req_id, t0=time.perf_counter())
    try:
        req = await _read_request(reader)
        if req is None:
            return
        method, path, headers, body = req
        ctx.t1 = time.perf_counter()

        if method == "GET" and path == "/metrics":
            m = _metrics_json().encode()
            head = (f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(m)}\r\nConnection: close\r\n\r\n").encode() + m
            writer.write(head)
            await writer.drain()
            return

        # ---- web lanes (2026-11-11, owner order) -------------------------
        # POST /api/web_search {query, max_results?} -> {lane, results[]}
        # POST/GET /api/web_fetch {url} -> {url, status, text}
        # Mirrored on non-prefixed /web_search and /web_fetch too.
        if path.strip("/") in ("api/web_search", "web_search"):
            try:
                args = jloads(body.decode("utf-8", "replace")) if body else {}
            except Exception:
                args = {}
            query = str(args.get("query") or args.get("q") or "").strip()
            if not query:
                # GET query-string form
                import urllib.parse as _up
                qs = _up.parse_qs(_up.urlparse(path).query)
                query = (qs.get("q") or qs.get("query") or [""])[0].strip()
            if not query:
                out = jdumps({"error": "query required"})
            else:
                try:
                    lane, results = await asyncio.to_thread(
                        web_search_sync, query,
                        max(1, min(int(args.get("max_results", 8)), 25)))
                    out = jdumps({"query": query, "lane": lane, "results": results})
                except Exception as e:
                    out = jdumps({"error": str(e)})
            head = (f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(out)}\r\nConnection: close\r\n\r\n").encode() + out
            writer.write(head)
            await writer.drain()
            return

        if path.strip("/") in ("api/web_fetch", "web_fetch"):
            try:
                args = jloads(body.decode("utf-8", "replace")) if body else {}
            except Exception:
                args = {}
            url = str(args.get("url") or "").strip()
            if not url:
                import urllib.parse as _up
                qs = _up.parse_qs(_up.urlparse(path).query)
                url = (qs.get("url") or [""])[0].strip()
            try:
                payload = await asyncio.to_thread(web_fetch_sync, url)
                out = jdumps(payload)
            except Exception as e:
                out = jdumps({"error": str(e)})
            head = (f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(out)}\r\nConnection: close\r\n\r\n").encode() + out
            writer.write(head)
            await writer.drain()
            return
        # ---- end web lanes -----------------------------------------------

        if method == "POST" and not _is_fast_path(body):
            out_body = _minify_body(body, adapters.detect(path) or "anthropic")
        else:
            out_body = body
        ctx.t2 = time.perf_counter()

        url = upstream.base_url + path
        fwd = _forward_headers(headers, f"{upstream.host}:{upstream.port}", len(out_body))

        tail = bytearray()
        first = True
        try:
            async with client.stream(method, url, content=out_body, headers=fwd,
                                      timeout=httpx.Timeout(600.0, connect=10.0)) as resp:
                out_h = [f"HTTP/1.1 {resp.status_code} {resp.reason_phrase}\r\n"]
                for k, v in resp.headers.items():
                    if k.lower() in ("transfer-encoding", "connection",
                                     "content-length", "content-encoding"):
                        continue
                    out_h.append(f"{k}: {v}\r\n")
                out_h.append("Connection: close\r\n")
                writer.write(("".join(out_h) + "\r\n").encode())
                await writer.drain()

                out_filter = _build_out_filter()
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    if first:
                        ctx.t3 = time.perf_counter()
                        first = False
                    emit = out_filter.feed(chunk) if out_filter is not None else chunk
                    if emit:
                        writer.write(emit)
                        await writer.drain()
                    if out_filter is not None and out_filter._closed:
                        break

                    tail += chunk
                    if len(tail) > 16384:
                        del tail[:-16384]
                if out_filter is not None and not out_filter._closed:
                    tail_emit = out_filter.finish()
                    if tail_emit:
                        writer.write(tail_emit)
                        await writer.drain()
        except httpx.RequestError as e:
            err = b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n'
            writer.write(err)
            await writer.drain()
            print(f"[proxy] upstream error: {e}", file=sys.stderr)
            return

        ctx.t4 = time.perf_counter()
        elapsed = ctx.t4 - ctx.t0
        pt, ct = _extract_usage(bytes(tail))
        ctx.pt, ctx.ct = pt, ct
        if ct or pt:
            _record(pt, ct, elapsed, ctx.lat())
            tok_s = round(ct / (ctx.t4 - ctx.t3), 1) if ctx.t4 > ctx.t3 else 0
            print(f"[proxy] #{req_id} {pt}in->{ct}out ({tok_s} tok/s) "
                  f"ingress={ctx.t1-ctx.t0:.3f}s opt={ctx.t2-ctx.t1:.3f}s "
                  f"ttft={ctx.t3-ctx.t2:.3f}s gen={ctx.t4-ctx.t3:.3f}s",
                  file=sys.stderr)
        else:
            print(f"[proxy] #{req_id} no-usage ingress={ctx.t1-ctx.t0:.3f}s "
                  f"opt={ctx.t2-ctx.t1:.3f}s ttft={(ctx.t3-ctx.t2) if ctx.t3 else 0:.3f}s",
                  file=sys.stderr)
    except Exception as e:
        print(f"[proxy] handle error: {e}", file=sys.stderr)
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass

def _maybe_uvloop():
    try:
        import uvloop  # noqa: F401
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        return True
    except Exception:
        return False

def main(argv=None):
    """Parse optional flags, then bind the loopback listener and serve forever.

    Flags override the SLIMTOKEN_PORT / SLIMTOKEN_UPSTREAM environment values;
    with no flags the environment decides exactly as before.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="slimtoken-serve",
        description="Run the slimtoken optimization proxy in front of a "
                    "local model backend.")
    parser.add_argument("--port", type=int, default=None,
                        help="listen port (default: SLIMTOKEN_PORT/PORT or 8181)")
    parser.add_argument("--upstream", default=None,
                        help="backend base URL (default: SLIMTOKEN_UPSTREAM)")
    args = parser.parse_args(argv)
    if os.environ.get("SLIMTOKEN_UPSTREAM") is None and args.upstream:
        os.environ["SLIMTOKEN_UPSTREAM"] = args.upstream
    port = args.port if args.port is not None else int(
        os.environ.get("SLIMTOKEN_PORT", os.environ.get("PORT", "8181")))
    upstream = Upstream.from_env()
    uv = _maybe_uvloop()

    limits = httpx.Limits(max_keepalive_connections=64, max_connections=512)
    client = httpx.AsyncClient(
        http2=_bool_env("SLIMTOKEN_HTTP2", False),
        limits=limits, timeout=httpx.Timeout(600.0, connect=10.0),
        trust_env=False)

    req_counter = 0

    async def handler(reader, writer):
        """Connection handler: one HTTP request per connection."""
        nonlocal req_counter
        req_counter += 1
        await _handle(reader, writer, client, upstream, req_counter)

    async def serve():
        """Start the listener and serve until interrupted."""
        server = await asyncio.start_server(handler, "127.0.0.1", port, backlog=64)
        bound = server.sockets[0].getsockname()
        print(f"[proxy] slimtoken v{__version__} listening on {bound[0]}:{bound[1]} "
              f"-> {upstream.base_url} (tls={upstream.tls}, uvloop={uv}, http2={_bool_env('SLIMTOKEN_HTTP2', False)})",
              file=sys.stderr)
        print(f"[proxy] minify stages: {sorted(_CFG.enabled_stages) or 'OFF'}", file=sys.stderr)
        try:
            async with server:
                await server.serve_forever()
        finally:
            await client.aclose()

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        print("[proxy] shutting down", file=sys.stderr)

if __name__ == "__main__":
    main()
