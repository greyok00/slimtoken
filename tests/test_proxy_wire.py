"""The proxy on a real socket in front of a stand-in backend."""
import asyncio
import json

import httpx
import pytest

from slimtoken import proxy
from slimtoken.token_budget import enforce_budget
from slimtoken.upstream import Upstream


def _run(backend, client):
    async def go():
        async def on_backend(reader, writer):
            try:
                await backend(await proxy._read_request(reader), reader, writer)
            finally:
                writer.close()

        up = await asyncio.start_server(on_backend, "127.0.0.1", 0)
        upstream = Upstream("http", "127.0.0.1", up.sockets[0].getsockname()[1], False)
        async with httpx.AsyncClient(trust_env=False) as http:
            front = await asyncio.start_server(
                lambda r, w: proxy._handle(r, w, http, upstream, 1), "127.0.0.1", 0)
            try:
                return await asyncio.wait_for(client(front.sockets[0].getsockname()[1]), 20)
            finally:
                front.close()
                up.close()
    return asyncio.run(go())


def test_a_large_chunked_request_arrives_whole():
    got = []

    async def backend(req, reader, writer):
        got.append(json.loads(req[3]))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
        await writer.drain()

    text = "\r\n0\r\n\r\n" + "x" * 300_000  # longer than the reader's limit, with a fake end inside

    async def client(port):
        async def parts():
            data = json.dumps({"messages": [{"role": "user", "content": text}]}).encode()
            for i in range(0, len(data), 90_000):
                yield data[i:i + 90_000]
        async with httpx.AsyncClient(trust_env=False) as c:
            return (await c.post(f"http://127.0.0.1:{port}/v1/embeddings", content=parts())).status_code

    assert _run(backend, client) == 200
    assert got[0]["messages"][0]["content"] == text


def test_a_cut_off_request_is_refused_not_forwarded():
    got = []

    async def backend(req, reader, writer):
        got.append(req)

    async def client(port):
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 500\r\n\r\n{\"half\":")
        w.write_eof()
        return await r.read()

    assert b" 400 " in _run(backend, client).split(b"\r\n")[0]
    assert not got


def test_hanging_up_stops_the_backend():
    stopped = asyncio.Event()

    async def backend(req, reader, writer):
        if not await reader.read(1):
            stopped.set()

    async def client(port):
        _r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")
        await w.drain()
        await asyncio.sleep(0.5)
        w.close()
        await asyncio.wait_for(stopped.wait(), 5)
        return True

    assert _run(backend, client)


def test_a_backend_that_dies_midway_does_not_add_a_second_answer():
    async def backend(req, reader, writer):
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 999\r\n\r\ndata: half")
        await writer.drain()

    async def client(port):
        r, w = await asyncio.open_connection("127.0.0.1", port)
        w.write(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")
        return await r.read()

    said = _run(backend, client)
    assert said.count(b"HTTP/1.1") == 1 and said.endswith(b"half")


@pytest.mark.parametrize("data,want", [
    (b'data: {"usage":{"prompt_tokens":7,"completion_tokens":1}}\n\ndata: {"usage":{"prompt_tokens":7,"completion_tokens":42}}', (7, 42)),
    (b'data: {"type":"message_start","message":{"usage":{"input_tokens":30,"output_tokens":1}}}\n\ndata: {"usage":{"output_tokens":9}}', (30, 9)),
    (b'{"done":true,"prompt_eval_count":11,"eval_count":5}', (11, 5)),
    (b'{"content":"say \\"prompt_tokens\\": 99"}', (0, 0)),
])
def test_usage_of_every_backend(data, want):
    assert proxy._extract_usage(data) == want


def test_the_upstream_path_is_kept(monkeypatch):
    monkeypatch.setenv("SLIMTOKEN_UPSTREAM", "https://host.example/api/")
    assert Upstream.from_env().base_url == "https://host.example:443/api"


def _chat(n):
    return [{"role": "user", "content": "Build me a birdhouse planner"}] + [
        {"role": "assistant" if i % 2 == 0 else "user", "content": f"turn {i} " + "word " * 100} for i in range(n)]


def test_dropping_says_so_keeps_the_task_and_holds_the_cut_still(tmp_path, monkeypatch):
    cuts = []
    for n in range(60, 72):
        out = enforce_budget({"messages": _chat(n)}, 4000, keep_last=4)["messages"]
        assert "did not fit" in out[0]["content"] and "birdhouse" in out[0]["content"]
        assert out[0]["role"] == "user"
        cuts.append(n + 1 - len(out))
    assert len(set(cuts)) <= 5


