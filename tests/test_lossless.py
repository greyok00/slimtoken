"""The proxy must never take from the model something it needs to move on."""
import copy
import json

import pytest

from slimtoken import adapters, proxy
from slimtoken.pipeline import MinifyConfig, minify_request
from slimtoken.system_minify import minify_system
from slimtoken.tool_minify import minify_tool

BIG = "line of output\n" * 40


def _call(i, args='{"command":"echo \u00e9","n":1}'):
    return {"role": "assistant", "content": None, "reasoning_content": f"because {i}",
            "tool_calls": [{"id": f"c{i}", "type": "function",
                            "function": {"name": "bash", "arguments": args}}]}


def _res(i, text=BIG):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": text}


OPENAI = [
    [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}, _call(0),
     {**_res(0), "name": "bash"}, {"role": "assistant", "content": "done", "reasoning": "r"}],
    [{"role": "user", "content": "hi"},
     {"role": "assistant", "content": "", "reasoning_content": "why"}],
    [{"role": "user", "content": "hi"}, {"role": "system", "content": "new rule"},
     {"role": "user", "content": "go"}],
    [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "d"}},
                                  {"type": "text", "text": "what is this"}]}],
    [{"role": "user", "content": "x"}, _call(0),
     {"role": "tool", "tool_call_id": "c0", "content": [
         {"type": "text", "text": "t"}, {"type": "image_url", "image_url": {"url": "d"}}]}],
]
OLLAMA = [
    [{"role": "user", "content": "x", "images": ["b64"]},
     {"role": "assistant", "content": "", "thinking": "why",
      "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]},
     {"role": "tool", "tool_name": "f", "content": "o"}],
]


@pytest.mark.parametrize("fmt,msgs", [("openai", m) for m in OPENAI] + [("ollama", m) for m in OLLAMA])
def test_converter_is_lossless(fmt, msgs):
    tools = [{"type": "function", "function": {
        "name": "f", "description": "d", "strict": True,
        "parameters": {"type": "object", "properties": {}}}}]
    body = {"messages": msgs, "tools": tools, "temperature": 0.6}
    assert adapters.roundtrip(copy.deepcopy(body), fmt) == body


def test_generate_body_untouched():
    body = {"prompt": "p", "system": "s"}
    assert adapters.roundtrip(dict(body), "ollama") == body


def _serve(msgs):
    return json.loads(proxy._minify_body(json.dumps({"messages": msgs}).encode(), "openai"))["messages"]


def test_fresh_repeat_result_is_shown():
    """Running the same command twice must show its output the second time."""
    msgs = [{"role": "user", "content": "go"}]
    for i in range(3):
        msgs += [_call(i), _res(i)]
    out = _serve(msgs)
    assert [m["content"] for m in out if m["role"] == "tool"] == [BIG] * 3
    assert [m.get("reasoning_content") for m in out if m["role"] == "assistant"] == [
        "because 0", "because 1", "because 2"]


def test_old_repeats_are_still_compacted(tmp_path, monkeypatch):
    monkeypatch.setenv("SLIMTOKEN_ARTIFACT_DIR", str(tmp_path))
    msgs = [{"role": "user", "content": "go"}]
    for i in range(10):
        msgs += [{"role": "assistant", "content": [{"type": "tool_use", "id": f"c{i}", "name": "b", "input": {}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"c{i}", "content": BIG}]}]
    out, stats = minify_request({"messages": msgs}, MinifyConfig(keep_last=8))
    res = [m["content"][0]["content"] for m in out["messages"] if m["role"] == "user" and isinstance(m["content"], list)]
    assert res[0] == BIG and res[-4:] == [BIG] * 4
    assert all("identical to an earlier" in r for r in res[1:-4]) and stats.dedup_count == 5


def test_user_words_are_never_edited(monkeypatch):
    monkeypatch.delenv("SLIMTOKEN_LOOPGUARD", raising=False)
    msgs = [{"role": "user", "content": "restart it"}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "restart it"}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "well?"}]
    assert _serve(msgs) == msgs


def test_system_prompt_keeps_its_words():
    s = "Actually run git diff a...b\nkey:\n    nested:  value"
    assert minify_system(s) == s


def test_tool_keeps_instructions_and_parameters():
    desc = "Use this tool to search the web. " + ("More detail. " * 20).strip() + "\n```\na\n```\nor\n```\nb\n```"
    t = {"name": "x", "description": desc, "input_schema": {"title": "X", "properties": {
        "title": {"type": "string", "title": "Title"}}}}
    out = minify_tool(t, set())
    assert out["description"] == desc
    assert out["input_schema"] == t["input_schema"]


def test_failure_forwards_the_original(monkeypatch):
    monkeypatch.setattr(proxy.adapters, "from_canonical", lambda *a: 1 / 0)
    raw = json.dumps({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "x"}]}).encode()
    assert proxy._minify_body(raw, "openai") == raw


def test_dedup_off_switch_is_obeyed(monkeypatch):
    from slimtoken.pipeline import minify_request
    from slimtoken.profiles import build_config
    monkeypatch.setenv("SLIMTOKEN_MODE", "code")
    monkeypatch.setenv("SLIMTOKEN_MINIFY_DEDUP", "0")
    monkeypatch.setenv("SLIMTOKEN_MINIFY_DISTILL", "0")
    big = "same result line\n" * 60
    msgs = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": str(i), "content": big}]} for i in range(30)]
    out, _ = minify_request({"messages": msgs}, build_config())
    assert all("omitted" not in str(m) for m in out["messages"])
