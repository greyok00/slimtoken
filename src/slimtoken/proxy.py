"""Local optimization proxy: minifies request bodies bound upstream,
streams responses back unchanged, and exports usage/latency metrics on
GET /metrics.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, Tuple

import httpx

from .pipeline import MinifyConfig, minify_request
from .tls import client_tls_from_env
from .upstream import Upstream
from ._deps import jloads, jdumps
from . import adapters
from . import __version__

_metrics: Dict = {
    "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
    "requests": 0, "total_time_s": 0.0, "started_at": datetime.now().isoformat(),
    "current_tok_s": 0.0, "avg_tok_s": 0.0,
    # True generation speed, separate from end-to-end average.
    "gen_tok_s": 0.0, "generation_time_s": 0.0, "generation_tokens": 0,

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
# Ollama-style web tools ask the model's address for these routes, and not every
# Ollama has them. Answering here gives every client them on the same port.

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
    # Generation speed is
    # completion tokens over time spent generating, not over total time. Total
    # time includes prefill, so a 1.7k-token prompt made a 6.8 tok/s turn read
    # as 0.6 tok/s. avg_tok_s stays as the end-to-end average for the record.
    gen_s = float(lat.get("generation") or 0)
    # An answer that is not streamed arrives in one piece: no speed to measure.
    if gen_s > 0.05 and ct > 1:
        _metrics["current_tok_s"] = round(ct / gen_s, 1)
        _metrics["generation_time_s"] = round(
            _metrics["generation_time_s"] + gen_s, 4)
        _metrics["generation_tokens"] += ct
        _metrics["gen_tok_s"] = round(
            _metrics["generation_tokens"] / _metrics["generation_time_s"], 1)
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

# The stats path is read from env at _record_minify() time,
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

_STATS_LOCK = threading.Lock()

def _record_minify(stats) -> None:
    with _STATS_LOCK:
        _record_minify_locked(stats)

def _record_minify_locked(stats) -> None:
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
        tmp = f"{_MINIFY_STATS_FILE}.{os.getpid()}.tmp"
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

_CFG = MinifyConfig.from_env()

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
            parsed, stats = minify_request(parsed, _CFG)
            print(f"[proxy] minify ({fmt}): {stats.summary()}", file=sys.stderr)
            _record_minify(stats)
            if fmt != "anthropic":
                parsed = adapters.from_canonical(parsed, fmt)
            return jdumps(parsed)
        except Exception as e:
            # parsed may be half-converted here: forward the untouched original.
            print(f"[proxy] minify failed (passthrough): {e}", file=sys.stderr)
    return body

_IN_RE = re.compile(rb'"(?:prompt_tokens|input_tokens|prompt_eval_count)"\s*:\s*(\d+)')
_OUT_RE = re.compile(rb'"(?:completion_tokens|output_tokens|eval_count)"\s*:\s*(\d+)')

def _extract_usage(data: bytes) -> tuple:
    """Token counts of any backend's reply, whole or streamed. Counts only grow
    during a stream, so the largest is the final one. Quotes inside the model's
    own text are escaped and never match."""
    return (max(map(int, _IN_RE.findall(data)), default=0),
            max(map(int, _OUT_RE.findall(data)), default=0))

class BadRequest(Exception):
    """The request did not arrive whole; forwarding it would lose the user's words."""

async def _read_chunked(reader: asyncio.StreamReader) -> bytes:
    out = bytearray()
    while True:
        size = int((await reader.readuntil(b"\r\n")).split(b";")[0].strip(), 16)
        if size:
            out += await reader.readexactly(size)
            await reader.readexactly(2)
            continue
        while (await reader.readuntil(b"\r\n")).strip():
            pass  # trailers
        return bytes(out)

async def _read_request(reader: asyncio.StreamReader, writer=None) -> Optional[tuple]:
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
    if writer is not None and headers.get("expect", "").lower() == "100-continue":
        writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
    try:
        if "chunked" in te:
            body = await _read_chunked(reader)
        elif cl is not None:
            body = await reader.readexactly(int(cl))
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError, ValueError) as e:
        raise BadRequest(f"request body incomplete: {e}") from None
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

async def _reply(writer, status: str, data: bytes = b"") -> None:
    writer.write(f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
                 f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode() + data)
    await writer.drain()

async def _web_lane(name: str, path: str, body: bytes) -> dict:
    """/api/web_search {query, max_results} and /api/web_fetch {url}; both also
    without /api and as GET with a query string."""
    from urllib.parse import parse_qsl, urlsplit
    args = dict(parse_qsl(urlsplit(path).query))
    try:
        posted = jloads(body) if body else {}
        args.update(posted if isinstance(posted, dict) else {})
    except Exception:
        pass
    try:
        if name == "web_fetch":
            return await asyncio.to_thread(web_fetch_sync, str(args.get("url") or "").strip())
        query = str(args.get("query") or args.get("q") or "").strip()
        if not query:
            return {"error": "query required"}
        lane, results = await asyncio.to_thread(
            web_search_sync, query, max(1, min(int(args.get("max_results") or 8), 25)))
        return {"query": query, "lane": lane, "results": results}
    except Exception as e:
        return {"error": str(e)}

async def _relay(writer, client, upstream, ctx, method, path, headers, body) -> None:
    fmt = adapters.detect(path)
    if method == "POST" and fmt:
        # On a thread: a huge conversation must not freeze everyone else's stream.
        body = await asyncio.to_thread(_minify_body, body, fmt)
    ctx.t2 = time.perf_counter()
    fwd = _forward_headers(headers, f"{upstream.host}:{upstream.port}", len(body))
    seen, started = bytearray(), False
    try:
        # No limit on silence: a local model can read a long prompt for many
        # minutes, and a client that gives up ends this at once (see _handle).
        async with client.stream(method, upstream.base_url + path, content=body, headers=fwd,
                                 timeout=httpx.Timeout(None, connect=10.0)) as resp:
            out_h = [f"HTTP/1.1 {resp.status_code} {resp.reason_phrase}\r\n"]
            out_h += [f"{k}: {v}\r\n" for k, v in resp.headers.multi_items()
                      if k.lower() not in ("transfer-encoding", "connection",
                                           "content-length", "content-encoding")]
            started = True
            writer.write(("".join(out_h) + "Connection: close\r\n\r\n").encode())
            await writer.drain()

            async for chunk in resp.aiter_bytes():
                if not chunk:
                    continue
                if not ctx.t3:
                    ctx.t3 = time.perf_counter()
                seen += chunk
                if len(seen) > 24576:  # usage stands at the start or the end
                    del seen[4096:-16384]
                writer.write(chunk)
                await writer.drain()
    except httpx.RequestError as e:
        print(f"[proxy] upstream error: {type(e).__name__}: {e}", file=sys.stderr)
        if not started:
            await _reply(writer, "502 Bad Gateway", jdumps({"error": {
                "type": "upstream_error", "message": f"no answer from {upstream.base_url}: {type(e).__name__}"}}))
        return
    ctx.t4 = time.perf_counter()
    ctx.pt, ctx.ct = _extract_usage(bytes(seen))

async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                   client: httpx.AsyncClient, upstream: Upstream, req_id: int):
    ctx = RequestContext(request_id=req_id, t0=time.perf_counter())
    try:
        try:
            req = await _read_request(reader, writer)
        except BadRequest as e:
            print(f"[proxy] #{req_id} {e}", file=sys.stderr)
            await _reply(writer, "400 Bad Request", jdumps({"error": {"type": "bad_request", "message": str(e)}}))
            return
        if req is None:
            return
        method, path, headers, body = req
        ctx.t1 = time.perf_counter()
        route = path.split("?", 1)[0].strip("/").removeprefix("api/")

        if method == "GET" and route == "metrics":
            await _reply(writer, "200 OK", _metrics_json().encode())
            return
        if route in ("web_search", "web_fetch"):
            await _reply(writer, "200 OK", jdumps(await _web_lane(route, path, body)))
            return

        # Watch the client while the backend works: when it hangs up, stop the
        # backend too, or the model goes on for minutes with nobody listening.
        work = asyncio.ensure_future(_relay(writer, client, upstream, ctx, method, path, headers, body))
        gone = asyncio.ensure_future(reader.read(1))
        await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
        if not work.done() and (gone.exception() is not None or not gone.result()):
            work.cancel()
            print(f"[proxy] #{req_id} client hung up; backend request stopped", file=sys.stderr)
        gone.cancel()
        await asyncio.gather(work, gone, return_exceptions=True)
        if work.cancelled():
            return
        if work.exception() is not None:
            raise work.exception()
        if not ctx.t4:
            return
        elapsed = ctx.t4 - ctx.t0
        if ctx.ct or ctx.pt:
            _record(ctx.pt, ctx.ct, elapsed, ctx.lat())
            tok_s = round(ctx.ct / (ctx.t4 - ctx.t3), 1) if ctx.t3 and ctx.t4 - ctx.t3 > 0.05 else "-"
            print(f"[proxy] #{req_id} {ctx.pt}in->{ctx.ct}out ({tok_s} tok/s) "
                  f"ingress={ctx.t1-ctx.t0:.3f}s opt={ctx.t2-ctx.t1:.3f}s "
                  f"ttft={ctx.t3-ctx.t2:.3f}s gen={ctx.t4-ctx.t3:.3f}s",
                  file=sys.stderr)
        else:
            print(f"[proxy] #{req_id} no-usage ingress={ctx.t1-ctx.t0:.3f}s "
                  f"opt={ctx.t2-ctx.t1:.3f}s ttft={(ctx.t3-ctx.t2) if ctx.t3 else 0:.3f}s",
                  file=sys.stderr)
    except (ConnectionError, asyncio.CancelledError):
        pass
    except Exception as e:
        print(f"[proxy] handle error: {type(e).__name__}: {e}", file=sys.stderr)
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
    if args.upstream:
        os.environ["SLIMTOKEN_UPSTREAM"] = args.upstream
    port = args.port if args.port is not None else int(
        os.environ.get("SLIMTOKEN_PORT", os.environ.get("PORT", "8181")))
    upstream = Upstream.from_env()
    uv = _maybe_uvloop()

    limits = httpx.Limits(max_keepalive_connections=64, max_connections=512)
    client = httpx.AsyncClient(
        http2=_bool_env("SLIMTOKEN_HTTP2", False),
        limits=limits, trust_env=False,
        verify=client_tls_from_env() or True)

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
        print(f"[proxy] token budget {_CFG.token_budget}, newest {_CFG.keep_last} messages untouched", file=sys.stderr)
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
