"""End-to-end tests across the main pipeline stages, adapters, and the CLI."""


import json
import os
import sys
import copy
import socket
import threading
import http.server
import socketserver
import time
import tempfile
import subprocess
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from slimtoken.pipeline import minify_request, MinifyConfig
from slimtoken.message_minify import split_fences, minify_text

PASS = 0
FAIL = 0

def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAIL += 1
        print(f"  ✗ {name} {extra}")
        if "PYTEST_CURRENT_TEST" in os.environ:
            raise AssertionError(f"check failed: {name}")

def _tok(obj) -> int:
    return max(1, len(json.dumps(obj, separators=(",", ":"))) // 4)

def test_fences():
    code = "```python\ndef f(x):\n    return x + 1\n```\n"
    mixed = "prose\n\n\n\n\nmore\n\n" + code + "after\n"
    mm = minify_text(mixed)
    check("code fence byte-identical", "def f(x):\n    return x + 1\n" in mm)
    check("blank lines collapsed outside fences", "\n\n\n\n\n" not in mm)
    seg = split_fences("intro\n```\ncode no close\n  ind\n")
    check("malformed fence over-preserved",
          "code no close\n  ind" in "".join(s for f, s in seg if f))

def test_install_uninstall():
    import importlib
    cli = importlib.import_module("slimtoken.cli")
    with tempfile.TemporaryDirectory() as td:
        rc = Path(td) / ".bashrc"
        rc.write_text("# my shell config\nexport FOO=bar\n")
        os.environ["SLIMTOKEN_STATE_DIR"] = str(Path(td) / "state")
        cli.STATE_DIR = Path(td) / "state"
        cli.PREV_ENV = Path(td) / "state" / "prev_env"
        cli.main(["install", "--rc", str(rc)])
        text = rc.read_text()
        check("marker block added", cli.MARKER_BEGIN in text)
        check("base url set", "ANTHROPIC_BASE_URL=http://127.0.0.1:8181" in text)
        check("existing config preserved", "export FOO=bar" in text)
        cli.main(["install", "--rc", str(rc), "--url", "http://127.0.0.1:8182"])
        text = rc.read_text()
        check("url updated in place", "ANTHROPIC_BASE_URL=http://127.0.0.1:8182" in text)
        check("only one marker block", text.count(cli.MARKER_BEGIN) == 1)
        cli.main(["uninstall", "--rc", str(rc)])
        text = rc.read_text()
        check("marker block removed", cli.MARKER_BEGIN not in text)
        check("existing config still preserved", "export FOO=bar" in text)

def test_proxy_e2e():
    received = {}

    class U(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            b = self.rfile.read(n) if n else b""
            received["body"] = b
            r = json.dumps({"content": [{"type": "text", "text": "ok"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(r)))
            self.end_headers()
            self.wfile.write(r)

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

    class TS(socketserver.ThreadingMixIn, socketserver.TCPServer):
        daemon_threads = True
        allow_reuse_address = True

    us = TS(("127.0.0.1", 9210), U)
    threading.Thread(target=us.serve_forever, daemon=True).start()
    time.sleep(0.3)

    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    env = dict(os.environ)
    env["SLIMTOKEN_PORT"] = "9211"
    env["SLIMTOKEN_UPSTREAM"] = "http://127.0.0.1:9210"
    env["SLIMTOKEN_MINIFY_BUDGET"] = "0"
    env["PYTHONPATH"] = src_dir + ":" + env.get("PYTHONPATH", "")
    p = subprocess.Popen([sys.executable, "-c",
                         "from slimtoken.proxy import main; main()"],
                        env=env, stderr=subprocess.PIPE, cwd=src_dir)
    try:
        ok = False
        for _ in range(40):
            try:
                urllib.request.urlopen("http://127.0.0.1:9211/metrics", timeout=1)
                ok = True
                break
            except Exception:
                time.sleep(0.2)
        check("proxy started", ok)
        if not ok:
            return
        payload = {"model": "t", "grammar": "x",
                   "system": "<cold_memory>\nr\n</cold_memory>\n\n\n\n\nMore.",
                   "tools": [{"name": "Read", "description": "short",
                              "input_schema": {"type": "object", "required": ["f"]}}],
                   "messages": [{"role": "user", "content": "hi\n\n\n\nblank"}]}
        body = json.dumps(payload).encode()
        s = socket.create_connection(("127.0.0.1", 9211), timeout=5)
        s.settimeout(5)
        s.sendall(f"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
        try:
            while True:
                d = s.recv(65536)
                if not d:
                    break
        except socket.timeout:
            pass
        s.close()
        time.sleep(0.3)
        got = json.loads(received["body"])
        check("proxy forwards grammar untouched", got.get("grammar") == payload["grammar"])

        check("proxy tidies blank lines and keeps the words",
              got["system"] == "<cold_memory>\nr\n</cold_memory>\n\nMore.", f'system={got["system"]!r}')
        check("proxy preserves memory tag", "<cold_memory>" in got["system"])
        check("proxy preserves tool name", got["tools"][0]["name"] == "Read")
        check("proxy leaves the tool schema alone",
              got["tools"][0]["input_schema"] == payload["tools"][0]["input_schema"])
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
        us.shutdown()

def test_tokencount_no_whole_serialize():
    import inspect
    from slimtoken import tokencount

    try:
        csrc = inspect.getsource(tokencount.count_obj)
    except (TypeError, OSError):
        csrc = None
    check("tokencount has count_obj", hasattr(tokencount, "count_obj"))
    check("count_obj does not serialize whole body",
          csrc is None or "dumps" not in csrc)
    body = {"system": "x" * 500, "messages": [{"role": "user", "content": "y" * 200}]}
    a = tokencount.count_obj(body)
    check("count_obj returns positive int", isinstance(a, int) and a > 0)

    b = tokencount.count_obj(body)
    check("count_obj stable across calls", a == b)

def test_single_pass_equivalence():
    payload = {"system": "<cold_memory>\n\n\nkeep\n</cold_memory>\n\n\nMore.",
               "tools": [{"name": "Read", "description": "a" * 300,
                          "input_schema": {"type": "object"}}],
               "messages": [
                   {"role": "user", "content": "dupe " * 60},
                   {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"f": "x"}}]},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "Z" * 400}]},
                   {"role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "Read", "input": {"f": "y"}}]},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "Z" * 400}]},
                   {"role": "user", "content": "final " * 80},
               ]}
    cfg = MinifyConfig()
    out1, _ = minify_request(copy.deepcopy(payload), cfg)
    out2, _ = minify_request(copy.deepcopy(payload), cfg)
    check("single-pass deterministic", json.dumps(out1, sort_keys=True) == json.dumps(out2, sort_keys=True))

    from slimtoken.tokencount import count_obj
    check("single-pass reduces tokens", count_obj(out1) < count_obj(payload))

def test_proxy_metrics_and_fastpath():
    received = {}
    class U(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0)); b = self.rfile.read(n) if n else b""
            received["body"] = b
            ev = (b'event: msg\ndata: {"usage":{"prompt_tokens":12,"completion_tokens":7}}\n\n'
                  b'event: stop\ndata: {"type":"message_stop"}\n\n')
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(ev)))
            self.end_headers(); self.wfile.write(ev)
        def do_GET(self):
            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
    class TS(socketserver.ThreadingMixIn, socketserver.TCPServer):
        daemon_threads = True; allow_reuse_address = True
    us = TS(("127.0.0.1", 9310), U)
    threading.Thread(target=us.serve_forever, daemon=True).start(); time.sleep(0.2)

    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    LAUNCH = "from slimtoken.proxy import main; main()"

    env = dict(os.environ); env.update({"SLIMTOKEN_PORT": "9311", "SLIMTOKEN_UPSTREAM": "http://127.0.0.1:9310", "SLIMTOKEN_MINIFY_BUDGET": "0", "PYTHONPATH": src_dir})
    p = subprocess.Popen([sys.executable, "-c", LAUNCH], env=env, stderr=subprocess.PIPE, cwd=src_dir)
    try:
        ok = False
        for _ in range(40):
            try: urllib.request.urlopen("http://127.0.0.1:9311/metrics", timeout=1); ok = True; break
            except Exception: time.sleep(0.2)
        check("proxy started (metrics up)", ok)
        if ok:
            body = json.dumps({"model": "t", "grammar": "x",
                "system": "<cold_memory>\nr\n</cold_memory>\n\n\n\n\nMore.",
                "tools": [{"name": "Read", "description": "short", "input_schema": {"type": "object", "required": ["f"]}}],
                "messages": [{"role": "user", "content": "hi\n\n\n\nblank"}]}).encode()
            s = socket.create_connection(("127.0.0.1", 9311), timeout=5); s.settimeout(5)
            s.sendall(f"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            try:
                while True:
                    d = s.recv(65536)
                    if not d: break
            except socket.timeout: pass
            s.close(); time.sleep(0.3)
            m = json.loads(urllib.request.urlopen("http://127.0.0.1:9311/metrics", timeout=2).read())
            check("metrics has latency buckets",
                  {"proxy_ingress", "optimize", "ttft", "generation", "total"} <= set(m.get("latency", {}).keys()))
            check("metrics recorded a sample", m["latency"]["samples"] >= 1)
            check("metrics extracted completion tokens", m["completion_tokens"] == 7)
    finally:
        p.terminate()
        try: p.wait(timeout=5)
        except Exception: p.kill()
        us.shutdown()

def test_stats_persistence():
    from slimtoken import proxy as _proxy

    with tempfile.TemporaryDirectory() as td:
        stats_file = str(Path(td) / "minify_stats.json")
        os.environ["SLIMTOKEN_STATS_FILE"] = stats_file

        _proxy._MINIFY_STATS_FILE = stats_file
        _proxy._minify_stats = {
            "runs": 0, "tokens_in": 0, "tokens_out": 0, "tokens_saved": 0,
            "ratio_pct": 0.0, "last_run_ts": "", "last_saved_pct": 0.0,
            "history_60s": [],
        }
        try:
            from slimtoken.pipeline import MinifyConfig, minify_request
            body = {"messages": [{"role": "user", "content": "hello world this is a test"}]}
            cfg = MinifyConfig()
            _, stats = minify_request(body, cfg)
            _proxy._record_minify(stats)
            _proxy._record_minify(stats)
            data = json.loads(Path(stats_file).read_text())
            check("stats file written", data["runs"] == 2)
            check("stats tokens tracked", data["tokens_in"] > 0 and data["tokens_out"] > 0)
            check("stats ratio computed", data["ratio_pct"] >= 0)
            check("stats history capped", len(data["history_60s"]) == 2)
        finally:
            os.environ.pop("SLIMTOKEN_STATS_FILE", None)
            _proxy._MINIFY_STATS_FILE = None

def test_adapters():
    from slimtoken import adapters

    check("detect /v1/messages → anthropic",
          adapters.detect("https://api.x.com/v1/messages") == "anthropic")
    check("detect /v1/chat/completions → openai",
          adapters.detect("https://api.x.com/v1/chat/completions") == "openai")
    check("detect /api/chat → ollama",
          adapters.detect("http://localhost:11434/api/chat") == "ollama")
    check("detect /api/generate → ollama",
          adapters.detect("http://localhost:11434/api/generate") == "ollama")
    check("detect unknown → None",
          adapters.detect("https://x.com/other") is None)
    check("detect strips query string",
          adapters.detect("/v1/messages?beta=true") == "anthropic")

    body_anth = {"system": "s", "messages": [{"role": "user", "content": "hi"}]}
    check("anthropic to_canonical identity",
          adapters.to_canonical(body_anth, "anthropic") is body_anth)
    check("anthropic from_canonical identity",
          adapters.from_canonical(body_anth, "anthropic") is body_anth)

    openai_body = {
        "model": "model-x", "max_tokens": 100, "stream": True,
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "list files"},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "ls", "arguments": '{"path":"."}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt\nb.txt"},
        ],
        "tools": [{"type": "function", "function": {
            "name": "ls", "description": "list",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
    }
    canon = adapters.to_canonical(openai_body, "openai")
    check("openai→canon top-level system", canon.get("system") == "You are helpful.")
    check("openai→canon model carried", canon.get("model") == "model-x")
    check("openai→canon max_tokens carried", canon.get("max_tokens") == 100)

    roles = [m["role"] for m in canon["messages"]]
    check("openai→canon roles", roles == ["user", "assistant", "user"],
          f"{roles}")
    asst = [m for m in canon["messages"] if m["role"] == "assistant"][0]
    tu = [b for b in asst["content"] if b.get("type") == "tool_use"]
    check("openai→canon tool_use block", len(tu) == 1 and tu[0]["id"] == "c1"
          and tu[0]["name"] == "ls")
    check("openai→canon tool_use input parsed to dict",
          tu[0]["input"] == {"path": "."}, f"{tu[0]['input']}")
    usr_results = [m for m in canon["messages"] if m["role"] == "user"]
    tr = [b for b in usr_results[-1]["content"] if b.get("type") == "tool_result"]
    check("openai→canon tool_result block", len(tr) == 1 and tr[0]["tool_use_id"] == "c1")
    check("openai→canon tool input_schema",
          canon["tools"][0]["input_schema"]["properties"]["path"]["type"] == "string")

    back = adapters.from_canonical(canon, "openai")
    back_roles = [m["role"] for m in back["messages"]]
    check("canon→openai has system role", back_roles[0] == "system")
    tc_back = [m for m in back["messages"] if m.get("tool_calls")]
    check("canon→openai assistant tool_calls restored", len(tc_back) == 1)
    check("canon→openai tool_call args JSON string",
          isinstance(tc_back[0]["tool_calls"][0]["function"]["arguments"], str))
    tool_back = [m for m in back["messages"] if m["role"] == "tool"]
    check("canon→openai role:tool restored", len(tool_back) == 1
          and tool_back[0]["tool_call_id"] == "c1")
    check("canon→openai tool parameters restored",
          back["tools"][0]["function"]["parameters"]["properties"]["path"]["type"] == "string")

    ollama_body = {"model": "llama3", "messages": [{"role": "user", "content": "hi"}],
                   "options": {"temperature": 0.2}, "keep_alive": "5m", "format": "json"}
    canon_o = adapters.to_canonical(ollama_body, "ollama")
    check("ollama→canon options carried", canon_o.get("options") == {"temperature": 0.2})
    check("ollama→canon keep_alive carried", canon_o.get("keep_alive") == "5m")
    check("ollama→canon format carried", canon_o.get("format") == "json")
    back_o = adapters.from_canonical(canon_o, "ollama")
    check("ollama round-trip options survive", back_o.get("options") == {"temperature": 0.2})
    check("ollama round-trip keep_alive survives", back_o.get("keep_alive") == "5m")

    multi = {"messages": [
        {"role": "user", "content": "do both"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f1", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "f2", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "r1"},
        {"role": "tool", "tool_call_id": "b", "content": "r2"},
    ]}
    cm = adapters.to_canonical(multi, "openai")["messages"]

    asst2 = [m for m in cm if m["role"] == "assistant"][0]
    check("pair-safety: two tool_use in one assistant",
          len([b for b in asst2["content"] if b.get("type") == "tool_use"]) == 2)
    usr2 = [m for m in cm if m["role"] == "user"][-1]
    check("pair-safety: two tool_result merged into one user",
          len([b for b in usr2["content"] if b.get("type") == "tool_result"]) == 2)

    back2 = adapters.from_canonical({"messages": cm}, "openai")
    tool2 = [m for m in back2["messages"] if m["role"] == "tool"]
    check("pair-safety reverse: two role:tool restored", len(tool2) == 2)

def test_openai_multimodal_roundtrip():
    from slimtoken import adapters
    body = {"messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "describe this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            {"type": "input_audio", "input_audio": {"data": "BBB", "format": "wav"}},
        ]},
    ]}
    canon = adapters.to_canonical(body, "openai")
    cj = json.dumps(canon)
    check("audit3 canon keeps image", "image_url" in cj and "data:image/png;base64,AAA" in cj)
    check("audit3 canon keeps audio", "input_audio" in cj and "BBB" in cj)
    check("audit3 canon keeps text", "describe this" in cj)
    back = adapters.from_canonical(canon, "openai")
    bj = json.dumps(back)
    check("audit3 round-trip keeps image", "image_url" in bj and "data:image/png;base64,AAA" in bj)
    check("audit3 round-trip keeps audio", "input_audio" in bj and "BBB" in bj)
    check("audit3 round-trip keeps text", "describe this" in bj)

def test_uninstall_no_duplicate():
    import importlib
    cli = importlib.import_module("slimtoken.cli")
    with tempfile.TemporaryDirectory() as td:
        rc = Path(td) / ".bashrc"
        rc.write_text("export FOO=bar\nexport ANTHROPIC_BASE_URL=http://127.0.0.1:9000\n")
        os.environ["SLIMTOKEN_STATE_DIR"] = str(Path(td) / "state")
        cli.STATE_DIR = Path(td) / "state"
        cli.PREV_ENV = Path(td) / "state" / "prev_env"
        cli.main(["install", "--rc", str(rc)])
        text = rc.read_text()
        check("audit4 install keeps pre-existing BASE_URL",
              "ANTHROPIC_BASE_URL=http://127.0.0.1:9000" in text)
        check("audit4 install added marker", cli.MARKER_BEGIN in text)
        cli.main(["uninstall", "--rc", str(rc)])
        text = rc.read_text()
        check("audit4 uninstall removed marker", cli.MARKER_BEGIN not in text)
        n = text.count("ANTHROPIC_BASE_URL=")
        check("audit4 uninstall no duplicate BASE_URL", n == 1, f"count={n}")
        check("audit4 uninstall keeps original value",
              "ANTHROPIC_BASE_URL=http://127.0.0.1:9000" in text)

