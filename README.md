<div align="center">

<img src="docs/images/slimtoken-banner.png" alt="SlimToken">

# SlimToken

**Stops your coding agent from sending the same file to the model again and again.**

A small program that sits between an AI agent and its model. It shortens repeated tool output, removes needless blank space and keeps long sessions under a token limit that you set.

[![Version](https://img.shields.io/badge/version-1.0.0-2f6f5e)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.13%2B-informational)](pyproject.toml)
[![Protocols](https://img.shields.io/badge/API-Anthropic%20%7C%20OpenAI%20%7C%20Ollama-1a1a2e)](#other-ways-to-use-it)

[What it is](#what-it-is) · [What it saves](#what-it-saves) · [Quick start](#quick-start) · [What it changes](#what-it-changes-in-a-request) · [Settings](#settings) · [Troubleshooting](#troubleshooting)

</div>

---

## What it is

An AI agent sends the whole conversation to the model again with every step. If it read a file four times, all four copies travel each time, and you pay for them or wait for them.

SlimToken runs on your own computer as a proxy, which means that your agent talks to SlimToken and SlimToken talks to the model. On the way it replaces old repeated copies with a one-line pointer to the first copy. The model's answer comes back exactly as it was sent.

It works with programs that use the Anthropic, OpenAI or Ollama web API, for cloud models and for models on your own machine. You can also use it as a command, a Python function or an MCP server, which is a set of tools that an agent can call.

## What it saves

It depends on how much your sessions repeat. These four sample sessions read real source files, and the last column shows what each one saved.

| Sample session | Tokens before | Tokens after | Saved |
|---|---:|---:|---:|
| 15 different files, nothing repeated | 21,801 | 21,801 | 0% |
| 15 files, each read twice | 43,589 | 32,572 | 25% |
| 16 reads, with one large file read four times | 39,226 | 21,502 | 45% |
| 300 reads, far over the token limit | 510,298 | 49,011 | 90% |

A session without repeats saves almost nothing, and neither does a plain chat without tools. The 90% in the last row is not free. SlimToken left out the 465 oldest messages, which brought the request down to 116,711 tokens, and replacing 43 repeats did the rest.

A token is a piece of text, often a short word, and it is the unit that models count and charge by. These counts use the public `cl100k_base` word list, so they are estimates for Claude, Llama, Qwen and other models. If your provider charges less for cached input, the money you save will be less than the tokens you save. In these tests SlimToken added about 3 to 6 milliseconds to a request, up to 25 for the longest session, and up to 200 for the first request after a start.

This is the report for the first three samples sent through the proxy, followed by one of them shortened from the command line:

![SlimToken's savings report and a single request shortened on the command line](docs/images/slimtoken-cli.png)

## Quick start

You need Git and Python 3.13 or newer (check with `python3 --version`). SlimToken is not on PyPI, so install it from this repository:

```bash
git clone https://github.com/greyok00/slimtoken
cd slimtoken
python3 -m venv .venv
.venv/bin/pip install .
```

Start it with the address of your model after `--upstream`. Leave it running and use a second terminal for your agent.

**Claude Code.** The first part of the command keeps a file of what you saved, which you can [read later](#see-what-it-saved).

```bash
SLIMTOKEN_STATS_FILE=stats.json .venv/bin/slimtoken serve --upstream https://api.anthropic.com
```

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8181 claude
```

**A model on your own computer**, such as Ollama. For llama.cpp's `llama-server`, use its address, normally `http://127.0.0.1:8080`. This example is for a model that accepts 32,000 tokens; the first number is the [token limit](#what-it-changes-in-a-request).

```bash
SLIMTOKEN_MINIFY_BUDGET=24000 .venv/bin/slimtoken serve --upstream http://127.0.0.1:11434
```

Then change the server address in your program to `http://127.0.0.1:8181`. If the old address ended in `/v1`, keep that ending in your program, as in `http://127.0.0.1:8181/v1`, but leave it off after `--upstream`.

It works if the first terminal prints a line like this for each request:

```text
[proxy] minify (anthropic): in=39226 out=21502 -17724(45%) repeats=3 dropped=0
```

> [!IMPORTANT]
> **Set the token limit to suit your model.** By default SlimToken leaves out the oldest messages once a request passes 131,072 tokens. If your model accepts more, raise the limit or turn it off with `SLIMTOKEN_MINIFY_BUDGET=0`. If your model accepts less, set the limit to about three quarters of the model's own. That leaves room for the answer and for counts that are estimates.

### Make it permanent for Claude Code

`slimtoken install` adds the `ANTHROPIC_BASE_URL` line to your `~/.zshrc` or `~/.bashrc`, so every new terminal uses the proxy. From then on Claude Code works only while the proxy is running, also after a restart of your computer.

```bash
.venv/bin/slimtoken install
```

On Linux you can [start the proxy with your computer](#start-it-with-your-computer). On a Mac, start it by hand after each restart. `.venv/bin/slimtoken uninstall` undoes the change and puts back an address you had before. Open a new terminal after either command.

## See what it saved

If you started the proxy with `SLIMTOKEN_STATS_FILE=stats.json`, as above, read that file from the `slimtoken` folder whenever you like:

```bash
.venv/bin/slimtoken savings --stats stats.json
```

The numbers start again from zero each time the proxy starts. Add `--json` to use them in another program.

## What it changes in a request

| Step | What happens |
|---|---|
| Repeats | A tool result that is identical to an earlier one becomes a one-line pointer to that first copy. This applies to results of 200 characters or more |
| Token limit | When a request is over the limit, the oldest messages are left out. A note tells the model how many are missing and quotes what you first asked for. A tool call always stays together with its result |
| Blank space | Extra blank lines and spaces at line ends go from written messages, long tool descriptions and the system prompt, which holds the agent's standing instructions. Repeated banner lines in the system prompt go as well. Fenced code blocks keep theirs |

**A file that your agent reads with a tool reaches the model unchanged.** SlimToken never touches the spaces and blank lines in a tool result, so edits that must match a file exactly still work. A file that is pasted into a message outside a code block counts as written text, and its blank space is trimmed.

**The newest eight messages are never left out or replaced by a pointer**, so the model always sees what it just asked for.

**Savings start late.** Repeats are replaced in batches of 16 messages, so a session needs about 24 messages before the first one goes. Replacing them one at a time would change the start of the conversation at every step, and the provider could not reuse what it has already read.

**If shortening fails, the original request is sent.**

**OpenAI and Ollama requests are converted and converted back.** Ordinary messages, images, tool calls and unknown fields survive that. A few details do not: several system messages are joined into one, text parts of a message are joined, `cache_control` marks on text parts are lost, and built-in tools such as `web_search` do not come through correctly. If you depend on one of these, do not send those requests through SlimToken.

## Privacy

The proxy accepts connections from your own computer only. It passes your messages and your API key or sign-in token to the model address that you chose, and saves neither. The provider sees `slimtoken` as the program name instead of your agent's.

The proxy writes one file, the statistics file, and only if you ask for it. That file holds counts and times. If a program uses the [web search](#web-search-for-local-models) that the proxy offers, those search words can go to DuckDuckGo.

## Settings

Set these as environment variables before you start the proxy.

| Variable | Default | What it does |
|---|---|---|
| `SLIMTOKEN_UPSTREAM` | `http://127.0.0.1:8080` | The model's address. `--upstream` overrides it |
| `SLIMTOKEN_PORT` | `8181` | The port that your agent connects to. `--port` overrides it |
| `SLIMTOKEN_MINIFY_BUDGET` | `131072` | The most tokens a request may have. `0` means no limit |
| `SLIMTOKEN_KEEP_LAST` | `8` | How many of the newest messages keep their full content |
| `SLIMTOKEN_STATS_FILE` | None | Where to write the statistics |
| `SLIMTOKEN_SEARXNG` | `http://127.0.0.1:8888` | Your own SearXNG search server, for [web search](#web-search-for-local-models) |
| `SLIMTOKEN_HTTP2` | Off | `1` uses HTTP/2 to reach the model. It also needs `.venv/bin/pip install "httpx[http2]"` |
| `SLIMTOKEN_TLS_CA` | None | A certificate file to trust, for example your company's |
| `SLIMTOKEN_TLS_CLIENT_CERT`, `SLIMTOKEN_TLS_CLIENT_KEY` | None | A client certificate and its key, if the model server asks for one |
| `SLIMTOKEN_TLS_INSECURE` | Off | `1` turns off certificate checks. Use it only for testing |
| `SLIMTOKEN_STATE_DIR` | `~/.slimtoken` | Where `slimtoken install` keeps the address you had before |

## Other ways to use it

**On one request, without a proxy.** The shorter request goes to the output, and the summary goes to the screen. Use `-f openai` or `-f ollama` for those formats.

```bash
.venv/bin/slimtoken optimize -i request.json --json > smaller.json
```

**From Python**, with a request in the Anthropic format. Your original is not changed.

```python
from slimtoken import minify_request

smaller, stats = minify_request(body)
print(stats.summary())
```

**As an MCP server**, so that an agent can count tokens or shorten text itself. It offers `slimtoken.optimize_messages`, `slimtoken.estimate_tokens` and `slimtoken.inspect_budget`. In Claude Code, add it from the `slimtoken` folder:

```bash
claude mcp add slimtoken -- "$PWD/.venv/bin/slimtoken-mcp"
```

### Web search for local models

The proxy also answers two web addresses in the style of Ollama, for tools that expect them:

```bash
curl http://127.0.0.1:8181/api/web_search -d '{"query": "sqlite full text search", "max_results": 5}'
curl http://127.0.0.1:8181/api/web_fetch -d '{"url": "https://example.com/"}'
```

Search asks your SearXNG server first, which is a search engine you run yourself, and uses DuckDuckGo if that gives nothing. Fetch returns the readable text of a page, up to 200,000 characters.

### Start it with your computer

These steps are for Linux with systemd. Save this as `~/.config/systemd/user/slimtoken.service`. It assumes that you cloned the repository into your home folder.

```ini
[Unit]
Description=SlimToken proxy

[Service]
Environment=SLIMTOKEN_UPSTREAM=https://api.anthropic.com
Environment=SLIMTOKEN_STATS_FILE=%h/.slimtoken/stats.json
ExecStart=%h/slimtoken/.venv/bin/slimtoken serve
Restart=on-failure

[Install]
WantedBy=default.target
```

```bash
systemctl --user enable --now slimtoken
```

It then starts when you log in. Read its messages with `journalctl --user -u slimtoken`.

## Troubleshooting

- **Your agent cannot connect.** The proxy is not running, or your agent uses another port. If you ran `slimtoken install`, go to the `slimtoken` folder and run `.venv/bin/slimtoken serve --upstream https://api.anthropic.com`. To stop using the proxy, run `.venv/bin/slimtoken uninstall` there and open a new terminal.
- **Every request fails with error 502.** SlimToken cannot reach the model. Check the address after `--upstream`. Without that option it tries `http://127.0.0.1:8080`.
- **The model forgot the start of the conversation.** The session passed the token limit; `dropped=` in the proxy's output shows how many messages were left out. Raise `SLIMTOKEN_MINIFY_BUDGET`.
- **Nothing is saved.** The session has no large repeated results yet, or fewer than about 24 messages.
- **"no stats file".** Give `savings` the same file that the proxy writes, with `--stats` or `SLIMTOKEN_STATS_FILE`.
- **A certificate error on a company network.** Set `SLIMTOKEN_TLS_CA` to your company's certificate file. SlimToken does not read the system's own list.

To measure the delay with a model on your own computer, run `.venv/bin/slimtoken latency`. It sends one small test request and prints the times added up since the proxy started.

## Updates

**Since the 1.0.0 release:** old repeats are replaced in batches, so the provider's prompt cache stays useful between requests. Installing from this repository includes the change.

## License

[Apache-2.0](LICENSE).
