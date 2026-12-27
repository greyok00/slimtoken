<div align="center">

<img src="docs/images/slimtoken-banner.png" alt="SlimToken">

# SlimToken

**Makes every request to your model smaller, without hiding anything the model needs.**

It sits between your agent and its model. Repeated tool output becomes a short pointer to the copy that is already in the conversation, needless blank space goes, and a conversation that has grown too long is kept inside a token budget. Every feature is always on, and nothing is saved to your disk.

[![Version](https://img.shields.io/badge/version-1.0.0-2f6f5e)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.13%2B-informational)](pyproject.toml)
[![Protocols](https://img.shields.io/badge/API-Anthropic%20%7C%20OpenAI%20%7C%20Ollama-1a1a2e)](#overview)

[Overview](#overview) · [Screenshots](#screenshots) · [Quick start](#quick-start) · [Usage](#usage) · [Configuration](#configuration) · [License](#license)

</div>

---

## Overview

SlimToken sits between your agent and its model backend. It runs as a proxy, an
MCP server, a CLI or a Python library, and speaks Anthropic, OpenAI and Ollama
HTTP.

**Why use it:**

- **Cloud models:** fewer tokens sent per request means lower API cost and
  lower rate-limit consumption. Nothing else about the interaction changes.
- **Local models:** fewer tokens to process means faster first token and faster
  total response. On a CPU backend, prompt processing is often the majority of
  the wait, so trimming prompt tokens is the cheapest speedup available.
- **Both:** it keeps the conversation below a token budget, so long agent
  sessions do not hit the model's context limit.

Measured with the bundled tokenizer (`cl100k_base`) on made-up agent sessions
that read real source code:

| Session | Before | After |
|---|---:|---:|
| The same file read four times, then more work | 24,047 | 6,320 (-74%) |
| 30 steps, half of them reading something again | 12,115 | 7,682 (-37%) |
| Nothing repeated | 8,804 | 8,804 (unchanged) |
| 300 steps, far over the limit | 250,500 | 119,465 (fits again) |

The work itself takes a few milliseconds per request.

## Screenshots

![SlimToken CLI](docs/images/slimtoken-cli.png)

## Quick start

```bash
git clone https://github.com/greyok00/slimtoken
cd slimtoken
./scripts/install.sh   # pip install -e . + slimtoken install
slimtoken serve        # proxy on port 8181; point your client at it
```

`slimtoken install` rewrites `ANTHROPIC_BASE_URL` to point at the proxy. Any
client that sends Anthropic, OpenAI or Ollama requests through it is optimized
without further setup.

## Usage

### 1. In front of a local model server

If a local backend (llama.cpp's `llama-server`, Ollama, or anything
OpenAI-compatible) answers on port 8080, this is zero-configuration — every
request is trimmed before it reaches the CPU:

```bash
llama-server --port 8080 &          # your model, unchanged
slimtoken serve --upstream http://127.0.0.1:8080
# clients now point at http://127.0.0.1:8181 instead of :8080
```

On CPU, prompt processing dominates long-context requests, so cutting prompt
tokens directly shortens time-to-first-token. The proxy forwards the request's
`grammar` field untouched, so llama-server GBNF constrained decoding keeps
working through it.

### 2. In front of a cloud API or coding agent

The proxy speaks HTTPS to the upstream with system CAs, so pointing it at
`api.anthropic.com` works without certificate setup:

```bash
slimtoken serve --upstream https://api.anthropic.com
ANTHROPIC_BASE_URL=http://127.0.0.1:8181 claude
```

Billing metering reads the same wire format the API does, so the token counts
you stop sending are the token counts you stop paying for.

### 3. As a service, with measured savings

The proxy writes a cumulative stats ledger when `SLIMTOKEN_STATS_FILE` is set
(the ledger creates its parent directory if needed and warns once when it
cannot write, rather than failing the request):

```ini
# /etc/systemd/system/slimtoken.service
[Service]
Environment=SLIMTOKEN_UPSTREAM=https://api.anthropic.com
Environment=SLIMTOKEN_STATS_FILE=/var/lib/slimtoken/stats.json
ExecStart=/usr/local/bin/slimtoken serve
```

```bash
slimtoken savings              # requests minified, tokens in/out/saved, mean %, trend
slimtoken savings --json       # same, for dashboards
slimtoken latency --port 8181  # per-request timings against a running proxy
```

### 4. One-off, without a server

```bash
cat request.json | slimtoken optimize                      # the smaller request
slimtoken optimize -i request.json -f openai --json        # OpenAI format, as JSON
```

From Python:

```python
from slimtoken import minify_request
smaller, stats = minify_request(body)     # body in Anthropic form; not modified
print(stats.summary())
```

### 5. Inside an MCP-aware agent runtime

`slimtoken-mcp` offers three tools: `optimize_messages`, `estimate_tokens` and
`inspect_budget`.

## Web lanes

Every SlimToken proxy answers Ollama-style web routes on its own port, so tools
that expect them work even when the local Ollama daemon lacks the routes:

```bash
curl -X POST http://127.0.0.1:8181/api/web_search \
     -d '{"query": "free ai testing tools", "max_results": 5}'
curl -X POST http://127.0.0.1:8181/api/web_fetch \
     -d '{"url": "https://example.com/article"}'
```

- `web_search`: SearXNG first (`SLIMTOKEN_SEARXNG`, default
  `http://127.0.0.1:8888`), with a keyless DuckDuckGo-lite fallback. Returns
  `{query, lane, results: [{title, url, description}]}`.
- `web_fetch`: polite user agent, redirects followed, HTML stripped to readable
  text with a 200 KB cap. Returns `{url, status, text, content_type}`.
- Both routes also answer at the unprefixed `/web_search` and `/web_fetch`.
- They bypass the minify pipeline, run network I/O off the event loop, and
  degrade with a JSON error rather than a hang when every lane fails.

## What it does to a request

| Step | What it does |
|---|---|
| Repeats | An old tool result that is identical to an earlier one becomes a one-line pointer to that first copy. The first copy stays, and so do the newest `SLIMTOKEN_KEEP_LAST` messages: what the model just asked for is always shown whole. Repeats are replaced a batch at a time, so the prompt cache of the backend stays valid between requests |
| Budget | When the request is over `SLIMTOKEN_MINIFY_BUDGET` tokens, the oldest messages go. A note says so and quotes what the user first asked for. Tool calls are never separated from their results |
| Blank space | Extra blank lines and trailing spaces go from messages, the system prompt and long tool descriptions. Code blocks, indentation and every word stay |

There are no modes and no switches for single steps. What you can rely on:

1. **Nothing is written to disk.** No copies of requests or tool results. The
   only file is the small statistics file, if you ask for one.
2. **The model's answer is passed on exactly as it came.**
3. **Conversion is lossless.** Reasoning, images, tool-call arguments and fields
   SlimToken does not know pass through unchanged. If anything goes wrong while
   shortening, the original request is sent.
4. **Prompt caching keeps working.** The settled start of a conversation does not
   change from one request to the next, and the budget cuts in steps, so
   the backend can reuse what it has already read.

## Configuration

| Variable | What it controls |
|---|---|
| `SLIMTOKEN_UPSTREAM` | Backend URL (default `http://127.0.0.1:8080`); `--upstream` wins |
| `SLIMTOKEN_PORT` | Proxy listen port (default 8181) |
| `SLIMTOKEN_MINIFY_BUDGET` | Most tokens a request may have (default 131072; 0: no limit) |
| `SLIMTOKEN_KEEP_LAST` | Newest messages that stay as they are (default 8) |
| `SLIMTOKEN_STATS_FILE` | Where to keep the savings statistics (default: nowhere) |
| `SLIMTOKEN_SEARXNG` | SearXNG address for `web_search` (default `http://127.0.0.1:8888`) |
| `SLIMTOKEN_HTTP2` | `1` uses HTTP/2 to the backend |
| `SLIMTOKEN_TLS_CA` / `_INSECURE` / `_CLIENT_CERT` / `_CLIENT_KEY` | TLS to the backend |
| `SLIMTOKEN_STATE_DIR` | Where `slimtoken install` remembers your earlier base URL |

```bash
# Local llama.cpp server (default)
export SLIMTOKEN_UPSTREAM="http://127.0.0.1:8080"

# Ollama instead - local :11434 or an Ollama cloud host
export SLIMTOKEN_UPSTREAM="http://127.0.0.1:11600/v1"
```

## Install

Requirements: Python 3.13+ and pip. There are no compiled modules or platform
restrictions. `tiktoken` is the only non-trivial dependency, and its tokenizer
table ships inside the package for offline use.

```bash
git clone https://github.com/greyok00/slimtoken
cd slimtoken && ./scripts/install.sh
# or: pip install .
```

## Verify

```bash
slimtoken latency --port 8181 # per-request timings through a running proxy
slimtoken savings             # what a running proxy has saved
python3 -m pytest tests/      # test suite
```

## How it compares

| Tool | Relationship to SlimToken |
|---|---|
| CLI coding agents | The agent runs the loop and calls the model directly; SlimToken shrinks each call in between |
| Open Interpreter / OpenHands | They host the agent loop in-process; SlimToken is a network sidecar underneath any host |
| aider | Manages git-integrated edits; SlimToken edits nothing — it makes the requests around it cheaper |
| LangChain-style frameworks | Shape requests inside your app; SlimToken applies the same passes externally to every client |

## License

Apache-2.0. See [LICENSE](LICENSE).
