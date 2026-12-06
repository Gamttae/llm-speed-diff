# llm-speed-diff

**Benchmark what users actually feel.** One prompt, many endpoints: time to
first token, total latency, streaming throughput, tokens, and USD cost — side
by side in your terminal.

```console
$ llm-speed-diff --targets models.json --runs 5

Target        Model            TTFT   Total    TPS  Out tok   Cost/run  OK  Check
------------  -------------  ------  ------  -----  -------  ---------  ---  -----
grok-4        grok-4         412 ms  3.84 s   74.7      256  $0.003954  5/5  PASS
gpt-4.1-mini  gpt-4.1-mini   298 ms  2.91 s   98.0      256  $0.000425  5/5  PASS
llama-local   llama-3.3-70b   88 ms  2.05 s  130.5      256         $0  5/5  FAIL

p50 across 5 run(s) per target · TTFT = request sent → first streamed token · TPS = completion tokens ÷ (total − TTFT)
Check = every successful run contained the expected text. “—” means no --expect/--expect-regex (or expect in models.json) was set.
```

*(Illustrative numbers from a local mock; yours will differ.)*

Provider benchmark pages measure whatever model, prompt and region flatter
them. This tool measures **your prompt, your machine, your network, right
now** — through the streaming path an app actually uses, so TTFT and tokens/sec
reflect the user experience instead of a batch job.

## What it measures

| Metric | Definition |
| --- | --- |
| **TTFT** | Wall time from sending the HTTP request to the first non-empty `content` or reasoning delta arriving on the SSE stream. Includes DNS/TCP/TLS and server queueing. |
| **Total** | Wall time until the stream ends (`[DONE]` or connection close). |
| **TPS** | Completion tokens ÷ (total − TTFT) — the pace after the first token, which is what "feels fast" while reading. |
| **Tokens** | From the stream's `usage` object when the server sends one; otherwise estimated per script — about 4 characters per token for ASCII and whitespace, about 1.5 for Korean, Chinese and Japanese — and marked `~`. |
| **Cost** | Tokens × the price you give (USD per 1M input/output tokens), or a built-in rough list price if the model is recognized. |

Every run is a real streaming `POST /v1/chat/completions`, so anything that
speaks the OpenAI chat-completions format works: OpenAI, xAI, OpenRouter,
Groq, Together, Fireworks, DeepSeek, Anthropic-compatible proxies, Ollama,
llama.cpp server, vLLM, LM Studio, and friends.

## Install

Pure Python 3.9+, **zero runtime dependencies**.

```console
pip install -e .
# or, isolated:
pipx install .
```

## Quick start

Create `models.json`:

```json
{
  "defaults": { "runs": 3, "max_tokens": 256 },
  "models": [
    {
      "name": "grok-4",
      "url": "https://api.x.ai/v1",
      "api_key_env": "XAI_API_KEY",
      "model": "grok-4"
    },
    {
      "name": "gpt-4.1-mini",
      "url": "https://api.openai.com/v1",
      "api_key_env": "OPENAI_API_KEY",
      "model": "gpt-4.1-mini"
    },
    {
      "name": "llama-local",
      "url": "http://localhost:8080/v1",
      "model": "llama-3.3-70b",
      "price_in": 0,
      "price_out": 0
    }
  ]
}
```

```console
export XAI_API_KEY=... OPENAI_API_KEY=...
llm-speed-diff --targets models.json --runs 5
```

URLs may be a base (`https://api.x.ai/v1`), a host (`http://localhost:8080`),
or a full endpoint (`.../v1/chat/completions`) — the tool normalizes them.

### One-off targets

No config file needed:

```console
llm-speed-diff \
  --model "https://api.x.ai/v1,XAI_API_KEY,grok-4" \
  --model "http://localhost:11434/v1,,llama3.2" \
  --prompt "Explain CRDTs to a backend engineer in 3 sentences." \
  --runs 5 --max-tokens 200
```

The format is `URL,API_KEY_ENV,MODEL_ID[,NAME]`. Leave the env name empty for
keyless local servers.

### Machine-readable output

```console
llm-speed-diff --targets models.json --runs 10 --json > bench.json
```

JSON contains every run (TTFT, total, generation time, TPS, tokens, estimated
flag, cost, response text, `passed`) plus mean/p50/min/max per target, the
`expect` rules applied, and a total cost. Exit codes: `0` all targets succeeded
and passed their checks, `1` at least one target failed completely, `2` usage or
configuration error, `3` a target answered but failed its quality check.

### Quality gate: speed is not correctness

A benchmark that only measures speed awards the prize to the model that answers
fastest, including the one that answers wrong. Add what a correct answer must
contain and the table gets a `Check` column:

```console
llm-speed-diff --targets models.json --expect "Paris" --expect-regex '^\s*4\b'
```

- `--expect TEXT` — the answer must contain this substring (repeatable).
- `--expect-regex PATTERN` — the answer must match this regex (repeatable,
  compiled with Python's `re`).
- In `models.json`, a target can carry its own `expect`: a string, an array of
  strings, or `{"contains": [...], "regex": [...]}`. `defaults.expect` applies
  to every target that has none; CLI flags apply to all targets on top of that.

The check runs on each answer's text (reasoning/thinking text is excluded), so
`--runs 5` gives five verdicts; a target is `PASS` only when every successful run
passed, and the table prints the first unmet requirement for a `FAIL`. A request
that never answered gets `—`, not a quality verdict. In JSON every run has
`passed`, and each result has `passed`, `check` (the reason) and `expect` (what
was required). A failing check exits with code 3, so CI can gate on quality as
well as on uptime.

## How it works

- Each run is one streaming request; `--runs N` repeats it and reports
  mean/**p50**/min/max. The table shows p50 by default; `--stat mean|p50|min|max`
  switches it, and JSON always holds all four.
- The request asks for `stream_options: {"include_usage": true}`. Servers that
  ignore it still work: token counts are estimated from the response text and
  flagged `tokens_estimated` / `~`.
- The estimate is script-aware, because one characters-per-token rule cannot
  serve ASCII and CJK at once. ASCII prose and code average about 4 characters
  per token; Korean, Chinese and Japanese average about 1.5, since most
  syllables and ideographs are one token and each is three UTF-8 bytes. A
  Korean answer estimated at `len(text) // 4` would report roughly 2.5x too few
  tokens and therefore too high a TPS. Mixed text is counted class by class:
  `tokens ≈ CJK chars / 1.5 + other chars / 4`. It stays an estimate — a
  tokenizer's real count varies with vocabulary — so pass a server that reports
  `usage` when the TPS number matters.
- The SSE parser is incremental and tolerant: chunks split mid-line or
  mid-UTF-8, CRLF, comments, multi-line `data:`, missing `[DONE]`, and
  keep-alive pings are all handled.
- Targets run **sequentially by default** so parallel traffic does not distort
  latency. `--jobs N` benchmarks N targets concurrently when wall-clock time
  matters more than fairness.
- `--warmup N` sends discarded requests first (useful for cold local models
  that load weights on first use).
- No retries: a failed run is reported, not silently retried, so flaky
  endpoints show up as flaky.

## CLI reference

| Flag | Default | Meaning |
| --- | --- | --- |
| `--targets PATH` | — | JSON config file |
| `--model SPEC` | — | Inline target `URL,KEY_ENV,MODEL_ID[,NAME]` (repeatable) |
| `--prompt TEXT` | built-in prompt | Prompt sent to every target |
| `--prompt-file PATH` | — | Read the prompt from a file |
| `--runs N` | 3 | Measured runs per target |
| `--warmup N` | 0 | Discarded warm-up runs per target |
| `--max-tokens N` | 256 | `max_tokens` for every request |
| `--temperature T` | unset | Sampling temperature; unset means the provider's default (some reasoning models reject an explicit value) |
| `--timeout SEC` | 120 | Per-request socket timeout |
| `--jobs N` | 1 | Targets benchmarked in parallel |
| `--stat {mean,p50,min,max}` | p50 | Statistic shown in the table |
| `--price-in USD` | — | Input price per 1M tokens for targets without their own |
| `--price-out USD` | — | Output price per 1M tokens for targets without their own |
| `--stream-usage` / `--no-stream-usage` | on | Ask the server to report token usage |
| `--expect TEXT` | — | Substring every answer must contain (repeatable) |
| `--expect-regex PATTERN` | — | Regex every answer must match (repeatable) |
| `--json` | off | Emit JSON instead of a table |
| `--quiet` | off | No progress lines on stderr |
| `--version` | — | Print version |

## Config file reference

```json
{
  "defaults": {
    "runs": 5,
    "warmup": 0,
    "max_tokens": 256,
    "temperature": null,
    "timeout": 120,
    "stream_usage": true,
    "prompt": "optional prompt for this comparison",
    "stat": "p50",
    "price_in": 0.5,
    "price_out": 1.5,
    "expect": "Paris"
  },
  "models": [
    {
      "name": "grok-4",
      "url": "https://api.x.ai/v1",
      "api_key_env": "XAI_API_KEY",
      "model": "grok-4",
      "price_in": 3.0,
      "price_out": 15.0,
      "headers": { "X-Custom": "value" },
      "expect": { "contains": ["Paris"], "regex": ["^France"] }
    }
  ]
}
```

- `name` is optional and defaults to the model id; names must be unique.
- `api_key_env` names an environment variable. A literal `api_key` is also
  accepted, but keeping keys out of files is safer.
- `price_in` / `price_out` are USD per 1M tokens. They override the built-in
  table, which is a small, deliberately rough convenience list — **provider
  prices change, so pass your real rates when money matters.**
- `temperature` is optional: leave it out (or set it to `null`) to use the
  provider default, which is the only setting some reasoning models accept.
- `expect` is optional: a required substring, a list of substrings, or an object
  with `contains` and/or `regex` lists. It marks the answer PASS/FAIL; a target's
  own `expect` wins over `defaults.expect`, and CLI flags are added to both.
- CLI flags override `defaults`; a per-target price overrides `--price-in` /
  `--price-out`.
- A bare JSON array of models is also accepted.

## Caveats

Token counts without `usage` are estimates from character counts, not a real
tokenizer; they are closest for prose and furthest off for code, numbers and
long repeated strings. Cost is an estimate, not an invoice: it ignores
cached-input discounts, batch pricing, minimum charges, and provider-specific
reasoning-token accounting. Timing includes your network and the provider's
queue, so compare runs taken close together and prefer p50 over a single sample.
A fast endpoint is not necessarily a good one — read the responses too, or make
the comparison say it: `--expect` / `--expect-regex` fail an answer that does not
contain what you asked for, and `--json` includes the text of every run. The
check is literal string / regex matching on the answer text (reasoning excluded),
not semantic grading: a wrong answer that happens to contain the string passes,
and a correct paraphrase without it fails. With `--runs N` every successful run
is checked; one mismatch marks the target `FAIL` and the table shows the first
unmet requirement. Runs that ended in a network or HTTP error are skipped by the
check instead of counting as a mismatch: a target with `1/3` in `OK` has its
`Check` decided by the one answer that came back, and shows `—` when no run
returned an answer at all (or when no expectation is set). A substring check still only proves the answer contains
something, not that the whole answer is right; for a strict benchmark compare
against a reference or use several `--expect-regex` patterns.

## Development

```console
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

python -m unittest discover -s tests -v   # 87 tests, no API keys needed
ruff check . && ruff format --check .
```

The test suite starts a local HTTP server that streams real SSE chunks with
controlled delays, then verifies TTFT, total time, TPS, usage fallback, cost
math, multi-run aggregation, `expect` parsing and verdicts, error handling, and
the CLI's JSON/table output end to end.

## License

MIT © 2026 Tae-kyung
