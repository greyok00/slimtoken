"""Tests for the MCP servers: stdio tool server, prompts, and the lazy server."""


import json
import os
import subprocess
import select
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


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

class MCPClient:
    def __init__(self):
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "src")}
        self.p = subprocess.Popen([sys.executable, "-m", "slimtoken.mcp_server"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, env=env)

    def _send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def call(self, obj, tmax=30):
        self._send(obj)
        r, _, _ = select.select([self.p.stdout], [], [], tmax)
        if not r:
            err = self.p.stderr.read()
            raise RuntimeError(f"no response (timeout). stderr: {err[:500]}")
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"EOF before response. stderr: {self.p.stderr.read()[:500]}")
        return json.loads(line)

    def notify(self, obj):
        self._send(obj)

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()

def _big_request():
    big = "line %d: implementation detail here\n" * 80
    msgs = []
    for i in range(8):
        msgs.append({"role": "user", "content": "please read and fix the file"})
        msgs.append({"role": "assistant",
                     "content": [{"type": "tool_use", "id": "tu%d" % i,
                                  "name": "Read", "input": {"path": "/x.py"}}]})
        msgs.append({"role": "user",
                     "content": [{"type": "tool_result", "tool_use_id": "tu%d" % i,
                                  "content": big}]})
    msgs.append({"role": "user", "content": "now finalize"})
    return {"system": "<cold_memory>\n\n\nkeep\n</cold_memory>\n\n\nBe concise.",
            "tools": [{"name": "Read", "description": "Read a file\n\n```bash\nread /x\n```\n\nDetail.      ",
                       "input_schema": {"type": "object", "required": ["path"],
                                        "properties": {"path": {"type": "string"}}}}],
            "messages": msgs}

def test_init_and_list():
    c = MCPClient()
    try:
        r = c.call({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                               "clientInfo": {"name": "t", "version": "0"}}})
        si = r["result"]["serverInfo"]
        check("initialize returns serverInfo", si["name"] == "slimtoken-mcp")
        check("protocol version advertised",
              r["result"]["protocolVersion"] == "2024-11-05")
        c.notify({"jsonrpc": "2.0", "method": "notifications/initialized"})
        r = c.call({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = [t["name"] for t in r["result"]["tools"]]
        check("exactly the three working tools", names == [
            "slimtoken.optimize_messages", "slimtoken.estimate_tokens",
            "slimtoken.inspect_budget"], f"got {names}")

        ok = all("inputSchema" in t and t["inputSchema"]["type"] == "object"
                 for t in r["result"]["tools"])
        check("every tool has object inputSchema", ok)
    finally:
        c.close()

def test_estimate_tokens():
    c = MCPClient()
    try:
        c.call({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "t", "version": "0"}}})
        c.notify({"jsonrpc": "2.0", "method": "notifications/initialized"})
        msgs = [{"role": "user", "content": "hello world " * 50}]
        r = c.call({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "slimtoken.estimate_tokens",
                               "arguments": {"messages": msgs, "model": "llama3.2-3b"}}})
        o = json.loads(r["result"]["content"][0]["text"])
        check("estimate returns positive token count", o["tokens"] > 0)
        check("estimate reports model field", o["model"] == "llama3.2-3b")
        check("estimate has per-message breakdown",
              isinstance(o.get("per_message"), list) and len(o["per_message"]) == 1)
        check("isError false on success", r["result"]["isError"] is False)
    finally:
        c.close()

def test_optimize_messages():
    c = MCPClient()
    try:
        c.call({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "t", "version": "0"}}})
        c.notify({"jsonrpc": "2.0", "method": "notifications/initialized"})
        body = _big_request()
        r = c.call({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "slimtoken.optimize_messages",
                               "arguments": {"messages": body["messages"] + [
                                                 {"role": "assistant", "content": "next %d" % i} for i in range(16)],
                                             "system": body["system"],
                                             "tools": body["tools"]}}})
        o = json.loads(r["result"]["content"][0]["text"])
        check("optimize reports tokens_in > tokens_out",
              o["tokens_in"] > o["tokens_out"])
        check("optimize reduction_pct > 0", o["reduction_pct"] > 0,
              f"{o['reduction_pct']}%")
        check("optimize dedup_count >= 3 (8 duplicates, the newest served whole)",
              o["stats"]["dedup_count"] >= 3)

        out_msgs = o["messages"]
        use_ids = set()
        result_ids = set()
        for m in out_msgs:
            c2 = m.get("content")
            if isinstance(c2, list):
                for blk in c2:
                    if blk.get("type") == "tool_use":
                        use_ids.add(blk.get("id"))
                    if blk.get("type") == "tool_result":
                        result_ids.add(blk.get("tool_use_id"))
        check("pair-safe: all tool_use ids have results",
              use_ids == result_ids, f"use={use_ids} result={result_ids}")
        check("optimize echoes format", o["format"] == "anthropic")
    finally:
        c.close()

def test_inspect_budget():
    c = MCPClient()
    try:
        c.call({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "t", "version": "0"}}})
        c.notify({"jsonrpc": "2.0", "method": "notifications/initialized"})
        msgs = [{"role": "user", "content": "word " * 500}]
        r = c.call({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "slimtoken.inspect_budget",
                               "arguments": {"messages": msgs, "token_budget": 50}}})
        o = json.loads(r["result"]["content"][0]["text"])
        check("inspect total_tokens > 0", o["total_tokens"] > 0)
        check("inspect over_budget True (500 words vs 50 budget)",
              o["over_budget"] is True)
        check("inspect reports headroom", "headroom" in o)
        check("inspect reports would_drop_messages", "would_drop_messages" in o)
    finally:
        c.close()

def test_optimize_openai_format():
    c = MCPClient()
    try:
        c.call({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "t", "version": "0"}}})
        c.notify({"jsonrpc": "2.0", "method": "notifications/initialized"})

        big = "file_a.txt\nfile_b.txt\n" * 200
        body = {"model": "model-x", "messages": [
            {"role": "system", "content": "You are a helpful assistant.   "},
            {"role": "user", "content": "Please list files."},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "ls", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": big},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "call_2", "type": "function",
                             "function": {"name": "ls", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_2", "content": big},
                *({"role": "assistant", "content": "next %d" % i} for i in range(24)),
        ]}
        r = c.call({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "slimtoken.optimize_messages",
                               "arguments": {"messages": body["messages"],
                                             "format": "openai"}}}, tmax=40)
        o = json.loads(r["result"]["content"][0]["text"])
        check("openai format echoed", o["format"] == "openai")
        msgs = o["messages"]
        check("openai round-trip keeps system role",
              any(m.get("role") == "system" for m in msgs))
        check("openai round-trip keeps tool_calls",
              any(m.get("tool_calls") for m in msgs))
        check("openai round-trip keeps role:tool result",
              any(m.get("role") == "tool" for m in msgs))
        tool_contents = [m.get("content") for m in msgs if m.get("role") == "tool"]
        check("openai keeps both tool results", len(tool_contents) == 2)
        newest = tool_contents[-1]
        older = tool_contents[0]
        check("openai first tool result intact", older == big)
        check("openai later tool result points to the first",
              newest.startswith("[identical to an earlier tool_result: the first one of 'ls'"))
        check("openai reduction > 0", o["reduction_pct"] > 0, f"{o['reduction_pct']}")

        ids = [tc.get("id") for m in msgs if m.get("tool_calls")
               for tc in m["tool_calls"]]
        check("tool_call id preserved", "call_1" in ids, f"{ids}")
    finally:
        c.close()

def test_errors():
    c = MCPClient()
    try:
        c.call({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "t", "version": "0"}}})
        c.notify({"jsonrpc": "2.0", "method": "notifications/initialized"})
        r = c.call({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "bogus.tool", "arguments": {}}})
        check("unknown tool → isError True", r["result"]["isError"] is True)

        r = c.call({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "slimtoken.estimate_tokens",
                               "arguments": {"messages": "not-a-list"}}})
        check("bad messages type → isError True", r["result"]["isError"] is True)

        r = c.call({"jsonrpc": "2.0", "id": 3, "method": "no/such/method",
                    "params": {}})
        check("unknown RPC method → error code -32601",
              r.get("error", {}).get("code") == -32601)
    finally:
        c.close()
