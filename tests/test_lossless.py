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


def test_old_repeats_point_to_the_first_copy():
    msgs = [{"role": "user", "content": "go"}]
    for i in range(12):
        msgs += [{"role": "assistant", "content": [{"type": "tool_use", "id": f"c{i}", "name": "b", "input": {}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"c{i}", "content": BIG}]}]
    out, stats = minify_request({"messages": msgs}, MinifyConfig(keep_last=8))
    res = [m["content"][0]["content"] for m in out["messages"] if m["role"] == "user" and isinstance(m["content"], list)]
    assert res[0] == BIG and res[-5:] == [BIG] * 5
    assert all("identical to an earlier" in r for r in res[1:-5]) and stats.dedup_count == 6


def test_user_words_are_never_edited():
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
    out = minify_tool(t)
    assert out["description"] == desc
    assert out["input_schema"] == t["input_schema"]


def test_failure_forwards_the_original(monkeypatch):
    monkeypatch.setattr(proxy.adapters, "from_canonical", lambda *a: 1 / 0)
    raw = json.dumps({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "x"}]}).encode()
    assert proxy._minify_body(raw, "openai") == raw


def _session(n, text=lambda i: BIG):
    msgs = [{"role": "user", "content": "the task"}]
    for i in range(n):
        msgs += [_call(i), _res(i, text(i))]
    return msgs


def test_nothing_is_written_to_disk(tmp_path, monkeypatch):
    """A session with repeats and a full budget leaves no file behind."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SLIMTOKEN_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(proxy, "_CFG", MinifyConfig(token_budget=3000, keep_last=4))
    out = _serve(_session(80, lambda i: f"{i % 40} " + BIG))
    assert "did not fit" in str(out)
    assert list(tmp_path.rglob("*")) == []


def test_the_caller_keeps_its_own_request():
    body = {"system": "a\n\n\n\nb", "messages": _canonical(_session(16))}
    before = copy.deepcopy(body)
    out, stats = minify_request(body, MinifyConfig())
    assert body == before and stats.dedup_count > 0 and not stats.errors


def _canonical(msgs):
    return adapters.to_canonical({"messages": copy.deepcopy(msgs)}, "openai")["messages"]


def test_the_start_of_the_request_never_changes_as_it_grows():
    """The backend reuses its work on what was sent before: old repeats go in rare steps, nothing else changes."""
    msgs = _canonical(_session(50))
    before, changes = [], 0
    for n in range(2, len(msgs), 2):
        now = minify_request({"messages": msgs[:n]}, MinifyConfig(keep_last=8))[0]["messages"]
        changes += now[:len(before)] != before
        before = now
    assert changes <= len(msgs) // 16


def test_a_pointer_always_has_its_full_copy():
    """Also when the first copies went because the conversation did not fit."""
    msgs = _canonical(_session(60, lambda i: f"result {i % 3}\n" + BIG))
    out, stats = minify_request({"messages": msgs}, MinifyConfig(token_budget=4000, keep_last=4))
    assert stats.budget_dropped and stats.dedup_count and not stats.errors
    full = set()
    for m in out["messages"]:
        for b in m["content"] if isinstance(m["content"], list) else []:
            if b.get("type") == "tool_result":
                text = b["content"] if isinstance(b["content"], str) else b["content"][0]["text"]
                if text.startswith("[identical"):
                    assert any(f"result {i}" in text and i in full for i in range(3))
                else:
                    full.add(int(text.split()[1]))


def test_pictures_are_never_pointed_away_and_are_counted_fairly():
    pic = [{"type": "image", "source": {"type": "base64", "data": "A" * 400_000}}]
    msgs = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": str(i), "content": pic}]}
            for i in range(20)]
    out, stats = minify_request({"messages": msgs}, MinifyConfig())
    assert out["messages"] == msgs
    assert stats.tokens_in < 30_000


@pytest.mark.parametrize("value,want", [("", 131072), ("abc", 131072), ("5000", 5000), ("0", 0)])
def test_budget_setting(monkeypatch, value, want):
    monkeypatch.setenv("SLIMTOKEN_MINIFY_BUDGET", value)
    assert MinifyConfig.from_env().token_budget == want


def test_no_limit_drops_nothing():
    msgs = _canonical(_session(30, lambda i: f"{i} " + BIG))
    assert minify_request({"messages": msgs}, MinifyConfig(token_budget=0))[0]["messages"] == msgs
