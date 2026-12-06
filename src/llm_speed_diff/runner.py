"""Benchmark OpenAI-compatible chat-completion endpoints.

One measurement is one streaming request.  The runner records:

* **TTFT** - wall time from sending the request to the first non-empty
  content (or reasoning) delta arriving;
* **total** - wall time until the stream ends;
* **TPS** - completion tokens divided by the time after the first token;
* **tokens and cost** - taken from the stream's ``usage`` object when the
  server sends one, otherwise estimated from the response text.

Nothing here needs a third-party package: the HTTP client is stdlib
``urllib`` and streaming is read line by line from the socket.
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import statistics
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from . import __version__
from .pricing import Pricing, estimate_cost, lookup_price
from .sse import SSEEvent, SSEParser

USER_AGENT = f"llm-speed-diff/{__version__}"

#: Characters per token when the server omits ``usage``. ASCII prose and code
#: average about four; Hangul, Han and kana tokenizers land near 1.5.
ASCII_CHARS_PER_TOKEN = 4.0
CJK_CHARS_PER_TOKEN = 1.5


class ConfigError(ValueError):
    """The target configuration is invalid."""


# ---------------------------------------------------------------------------
# Targets and configuration
# ---------------------------------------------------------------------------


@dataclass
class ModelTarget:
    """One endpoint to benchmark."""

    name: str
    url: str
    model: str
    api_key_env: str | None = None
    api_key: str | None = None
    price_in: float | None = None
    price_out: float | None = None
    headers: dict[str, str] = field(default_factory=dict)
    #: Substrings the answer must contain, and regexes it must match. A "fast
    #: but wrong" model then shows up as FAIL instead of winning the table.
    expect_contains: tuple[str, ...] = ()
    expect_regex: tuple[str, ...] = ()

    @property
    def has_expectations(self) -> bool:
        return bool(self.expect_contains or self.expect_regex)

    def check(self, text: str) -> tuple[bool | None, str | None]:
        """Judge one answer against the expectations.

        Returns ``(None, None)`` when no expectation is configured, otherwise
        ``(passed, reason)`` with the first unmet requirement as the reason.
        """
        if not self.has_expectations:
            return None, None
        for needle in self.expect_contains:
            if needle not in text:
                return False, f"missing {needle!r}"
        for pattern in self.expect_regex:
            if re.search(pattern, text) is None:
                return False, f"no match for /{pattern}/"
        return True, None

    def resolved_api_key(self) -> str | None:
        """Literal key first, then the environment variable, if configured."""
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            value = os.environ.get(self.api_key_env)
            if value:
                return value
        return None

    def effective_pricing(self) -> Pricing | None:
        """Explicit per-target prices, filled in from the built-in table."""
        known = lookup_price(self.model)
        price_in = self.price_in
        price_out = self.price_out
        if price_in is None and known is not None:
            price_in = known.input_per_mtok
        if price_out is None and known is not None:
            price_out = known.output_per_mtok
        if price_in is None or price_out is None:
            return None
        return Pricing(price_in, price_out)


@dataclass
class BenchmarkConfig:
    """Parameters shared by every request in a benchmark run."""

    prompt: str
    max_tokens: int = 256
    temperature: float | None = None
    runs: int = 3
    timeout: float = 120.0
    stream_usage: bool = True


DEFAULT_PROMPT = (
    "In three short paragraphs, explain why measuring twice and cutting once "
    "matters when benchmarking language models."
)


def normalize_endpoint(url: str) -> str:
    """Accept a base URL or a full chat-completions URL."""
    cleaned = url.strip()
    if not cleaned:
        raise ConfigError("endpoint URL is empty")
    cleaned = cleaned.rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return cleaned + "/chat/completions"
    return cleaned + "/v1/chat/completions"


def parse_model_spec(spec: str) -> ModelTarget:
    """Parse ``URL,API_KEY_ENV,MODEL_ID[,NAME]`` from ``--model``."""
    parts = [part.strip() for part in spec.split(",")]
    if len(parts) not in (3, 4) or not parts[0] or not parts[2]:
        raise ConfigError(
            f"invalid --model value {spec!r}: expected "
            "'URL,API_KEY_ENV,MODEL_ID' (leave the env name empty for keyless servers)"
        )
    url, key_env, model = parts[0], parts[1], parts[2]
    if len(parts) == 4 and not parts[3]:
        raise ConfigError(f"invalid --model value {spec!r}: NAME is empty")
    name = parts[3] if len(parts) == 4 else model
    return ModelTarget(
        name=name,
        url=url,
        model=model,
        api_key_env=key_env or None,
    )


def _require_number(value: Any, field_name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{field_name} must be a number, got {value!r}")
    if not math.isfinite(value) or value < minimum:
        raise ConfigError(f"{field_name} must be >= {minimum}, got {value!r}")
    return float(value)


def _string_list(value: Any, where: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        values = list(value)
    else:
        raise ConfigError(f"{where} must be a string or an array of strings")
    if any(not item for item in values):
        raise ConfigError(f"{where} must not contain an empty string")
    return values


def parse_expect_spec(value: Any, where: str = "expect") -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Parse a JSON ``expect`` spec into ``(substrings, regexes)``.

    Accepted shapes::

        "Paris"                                  # one required substring
        ["Paris", "France"]                     # all of them
        {"contains": [...], "regex": [...]}     # either or both
        [{"regex": "^Paris"}, "France"]         # a mix
    """
    contains: list[str] = []
    regexes: list[str] = []

    def add_regex(pattern: str) -> None:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ConfigError(f"{where} has an invalid regex {pattern!r}: {exc}") from exc
        regexes.append(pattern)

    def add(value: Any, label: str) -> None:
        if isinstance(value, Mapping):
            unknown = set(value) - {"contains", "regex"}
            if unknown:
                raise ConfigError(f"unknown {label} key(s): {', '.join(sorted(unknown))}")
            contains.extend(_string_list(value.get("contains"), f"{label}.contains"))
            for pattern in _string_list(value.get("regex"), f"{label}.regex"):
                add_regex(pattern)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                add(item, f"{label}[{index}]")
        else:
            contains.extend(_string_list(value, label))

    if value is not None:
        add(value, where)
    return tuple(contains), tuple(regexes)


def _target_from_mapping(item: Any, index: int) -> ModelTarget:
    where = f"models[{index}]"
    if not isinstance(item, Mapping):
        raise ConfigError(f"{where} must be a JSON object")
    url = item.get("url") or item.get("base_url") or item.get("endpoint")
    model = item.get("model") or item.get("model_id")
    if not isinstance(url, str) or not url.strip():
        raise ConfigError(f"{where}.url is required")
    if not isinstance(model, str) or not model.strip():
        raise ConfigError(f"{where}.model is required")

    name = item.get("name") or model
    if not isinstance(name, str) or not name.strip():
        raise ConfigError(f"{where}.name must be a non-empty string")

    key_env = item.get("api_key_env")
    if key_env is not None and not isinstance(key_env, str):
        raise ConfigError(f"{where}.api_key_env must be a string")
    api_key = item.get("api_key")
    if api_key is not None and not isinstance(api_key, str):
        raise ConfigError(f"{where}.api_key must be a string")

    prices: dict[str, float | None] = {}
    for key in ("price_in", "price_out"):
        value = item.get(key)
        prices[key] = None if value is None else _require_number(value, f"{where}.{key}")

    headers = item.get("headers") or {}
    if not isinstance(headers, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in headers.items()
    ):
        raise ConfigError(f"{where}.headers must be an object of string values")

    expect = item.get("expect")
    expect_contains, expect_regex = parse_expect_spec(expect, f"{where}.expect")

    return ModelTarget(
        name=name.strip(),
        url=url.strip(),
        model=model.strip(),
        api_key_env=key_env or None,
        api_key=api_key or None,
        price_in=prices["price_in"],
        price_out=prices["price_out"],
        headers=dict(headers),
        expect_contains=expect_contains,
        expect_regex=expect_regex,
    )


DEFAULT_KEYS = {
    "runs",
    "warmup",
    "jobs",
    "stat",
    "max_tokens",
    "temperature",
    "timeout",
    "prompt",
    "stream_usage",
    "price_in",
    "price_out",
    "expect",
}


def load_targets(path: str) -> tuple[list[ModelTarget], dict[str, Any]]:
    """Load ``models.json``; returns (targets, defaults).

    Accepted shapes::

        {"models": [...]}                     # config object
        {"targets": [...], "defaults": {...}} # alias for models
        [...]                                 # bare list of targets
    """
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{path} is not valid JSON: {exc}") from exc

    defaults: dict[str, Any] = {}
    if isinstance(data, list):
        raw_targets = data
    elif isinstance(data, Mapping):
        raw_targets = data.get("models", data.get("targets"))
        raw_defaults = data.get("defaults", {})
        if not isinstance(raw_defaults, Mapping):
            raise ConfigError("'defaults' must be a JSON object")
        unknown = set(raw_defaults) - DEFAULT_KEYS
        if unknown:
            raise ConfigError(f"unknown defaults key(s): {', '.join(sorted(unknown))}")
        defaults = dict(raw_defaults)
    else:
        raise ConfigError(f"{path} must contain a JSON object or array")

    if not isinstance(raw_targets, list) or not raw_targets:
        raise ConfigError(f"{path} must define a non-empty 'models' array")

    targets = [_target_from_mapping(item, index) for index, item in enumerate(raw_targets)]
    names = [target.name for target in targets]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise ConfigError(f"duplicate target name(s): {', '.join(sorted(duplicates))}")
    return targets, defaults


# ---------------------------------------------------------------------------
# Stream handling
# ---------------------------------------------------------------------------


def extract_text_delta(payload: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(content, reasoning)`` text carried by one stream payload.

    Understands OpenAI chat chunks, Anthropic message deltas, and OpenAI
    Responses API events.  Reasoning/thinking text counts for TTFT but is kept
    apart from the answer text.
    """
    content: list[str] = []
    reasoning: list[str] = []

    choices = payload.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            delta = choice.get("delta") or choice.get("message") or {}
            if not isinstance(delta, Mapping):
                continue
            text = delta.get("content")
            if isinstance(text, str):
                content.append(text)
            think = delta.get("reasoning_content")
            if think is None:
                think = delta.get("reasoning")
            if isinstance(think, str):
                reasoning.append(think)

    event_type = payload.get("type")
    if event_type == "content_block_delta":
        delta = payload.get("delta") or {}
        if isinstance(delta, Mapping):
            text = delta.get("text")
            if isinstance(text, str):
                content.append(text)
            think = delta.get("thinking")
            if isinstance(think, str):
                reasoning.append(think)
    elif event_type == "response.output_text.delta":
        text = payload.get("delta")
        if isinstance(text, str):
            content.append(text)
    elif event_type == "response.reasoning_summary_text.delta":
        text = payload.get("delta")
        if isinstance(text, str):
            reasoning.append(text)

    return "".join(content), "".join(reasoning)


def extract_usage(payload: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Return ``(prompt_tokens, completion_tokens)`` from a stream payload."""
    usage: Any = payload.get("usage")
    if not isinstance(usage, Mapping):
        message = payload.get("message")
        if isinstance(message, Mapping):
            usage = message.get("usage")
    if not isinstance(usage, Mapping):
        response = payload.get("response")
        if isinstance(response, Mapping):
            usage = response.get("usage")
    if not isinstance(usage, Mapping):
        return None, None

    prompt = usage.get("prompt_tokens")
    if prompt is None:
        prompt = usage.get("input_tokens")
    completion = usage.get("completion_tokens")
    if completion is None:
        completion = usage.get("output_tokens")
    return (
        prompt if isinstance(prompt, int) and prompt >= 0 else None,
        completion if isinstance(completion, int) and completion >= 0 else None,
    )


@dataclass
class Measurement:
    """One streaming request and its measured timings."""

    target: str
    model: str
    index: int = 0
    ok: bool = True
    error: str | None = None
    ttft_s: float | None = None
    total_s: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_estimated: bool = False
    cost_usd: float | None = None
    text: str = ""
    events: int = 0
    finish_reason: str | None = None
    #: Whether the answer met the target's ``expect`` rules; ``None`` when the
    #: target has no expectations (or the request failed before an answer).
    passed: bool | None = None
    check_reason: str | None = None

    @property
    def generation_s(self) -> float | None:
        if self.ttft_s is None:
            return None
        elapsed = self.total_s - self.ttft_s
        return elapsed if elapsed > 0 else None

    @property
    def tps(self) -> float | None:
        if self.completion_tokens is None or self.completion_tokens <= 0:
            return None
        generation = self.generation_s
        if not generation:
            return None
        return self.completion_tokens / generation

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "ok": self.ok,
            "error": self.error,
            "ttft_ms": None if self.ttft_s is None else round(self.ttft_s * 1000, 1),
            "total_s": round(self.total_s, 3),
            "generation_s": None if self.generation_s is None else round(self.generation_s, 3),
            "tps": None if self.tps is None else round(self.tps, 1),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens_estimated": self.tokens_estimated,
            "cost_usd": None if self.cost_usd is None else round(self.cost_usd, 8),
            "text": self.text,
            "passed": self.passed,
            "check": self.check_reason,
        }


def _read_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read(8192)
    except Exception:  # pragma: no cover - body may already be consumed
        return ""
    text = raw.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text.strip()[:300]
    if isinstance(data, Mapping):
        error = data.get("error")
        if isinstance(error, Mapping):
            message = error.get("message") or error.get("type")
            if isinstance(message, str):
                return message[:300]
        elif isinstance(error, str):
            return error[:300]
        message = data.get("message")
        if isinstance(message, str):
            return message[:300]
    return text.strip()[:300]


def _is_cjk(char: str) -> bool:
    """True for scripts that tokenizers usually split per character or per pair.

    Covers Hangul (jamo and syllables), kana, Han ideographs and their
    compatibility blocks, CJK punctuation, and full-width forms. Those are the
    characters where a 4-characters-per-token rule underestimates tokens by
    roughly 2.5x.
    """
    point = ord(char)
    return (
        0x1100 <= point <= 0x11FF  # Hangul Jamo
        or 0x2E80 <= point <= 0x2FDF  # CJK radicals, Kangxi radicals
        or 0x3000 <= point <= 0x303F  # CJK symbols and punctuation
        or 0x3040 <= point <= 0x30FF  # Hiragana, Katakana
        or 0x3130 <= point <= 0x318F  # Hangul compatibility Jamo
        or 0x31F0 <= point <= 0x31FF  # Katakana phonetic extensions
        or 0x3400 <= point <= 0x4DBF  # CJK unified ideographs extension A
        or 0x4E00 <= point <= 0x9FFF  # CJK unified ideographs
        or 0xA960 <= point <= 0xA97F  # Hangul Jamo extended-A
        or 0xAC00 <= point <= 0xD7A3  # Hangul syllables
        or 0xF900 <= point <= 0xFAFF  # CJK compatibility ideographs
        or 0xFF00 <= point <= 0xFFEF  # half-width and full-width forms
        or 0x20000 <= point <= 0x2FA1F  # CJK extensions B-F and supplement
    )


def _estimate_tokens(text: str) -> int:
    """Estimate tokens for servers that do not report ``usage``.

    A single characters-per-token rule cannot serve both scripts: English and
    source code average about 4 characters per token, while Korean, Chinese and
    Japanese come out near 1.5 because most syllables and ideographs are one
    token and are written in three UTF-8 bytes each. Estimating CJK text at
    ``len // 4`` undercounts its tokens (and so overstates tokens/sec) by
    roughly 2.5x. Count the two classes separately and add them up.
    """
    if not text:
        return 1
    cjk_chars = sum(1 for char in text if _is_cjk(char))
    other_chars = len(text) - cjk_chars
    tokens = cjk_chars / CJK_CHARS_PER_TOKEN + other_chars / ASCII_CHARS_PER_TOKEN
    return max(1, round(tokens))


def stream_chat(
    target: ModelTarget,
    prompt: str,
    *,
    max_tokens: int = 256,
    temperature: float | None = None,
    timeout: float = 120.0,
    stream_usage: bool = True,
    index: int = 0,
) -> Measurement:
    """Send one streaming chat request and measure it."""
    measurement = Measurement(target=target.name, model=target.model, index=index)
    endpoint = normalize_endpoint(target.url)

    payload: dict[str, Any] = {
        "model": target.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if stream_usage:
        payload["stream_options"] = {"include_usage": True}

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "User-Agent": USER_AGENT,
    }
    api_key = target.resolved_api_key()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    headers.update(target.headers)

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    parser = SSEParser()
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    ttft: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    stream_error: str | None = None
    events = 0
    done = False
    started = time.perf_counter()

    def handle(event: SSEEvent, arrived_at: float) -> bool:
        nonlocal ttft, prompt_tokens, completion_tokens
        nonlocal finish_reason, stream_error, events
        data = event.data.strip()
        if not data:
            return False
        if data == "[DONE]":
            return True
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            return False
        if not isinstance(obj, Mapping):
            return False
        events += 1

        content, reasoning = extract_text_delta(obj)
        if content:
            content_parts.append(content)
        if reasoning:
            reasoning_parts.append(reasoning)
        if ttft is None and (content or reasoning):
            ttft = arrived_at - started

        prompt_count, completion_count = extract_usage(obj)
        if prompt_count is not None:
            prompt_tokens = prompt_count
        if completion_count is not None:
            completion_tokens = completion_count

        error = obj.get("error")
        if error:
            if isinstance(error, Mapping):
                message = error.get("message") or error.get("type") or error
                stream_error = str(message)[:300]
            else:
                stream_error = str(error)[:300]

        choices = obj.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if isinstance(choice, Mapping) and choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
        return False

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            while not done:
                line = response.readline()
                if not line:
                    break
                now = time.perf_counter()
                for event in parser.feed(line):
                    if handle(event, now):
                        done = True
                        break
            if not done:
                for event in parser.flush():
                    if handle(event, time.perf_counter()):
                        break
    except urllib.error.HTTPError as exc:
        measurement.ok = False
        detail = _read_error_body(exc)
        measurement.error = f"HTTP {exc.code}" + (f": {detail}" if detail else "")
    except (TimeoutError, socket.timeout):
        measurement.ok = False
        measurement.error = f"timed out after {timeout:g}s"
    except urllib.error.URLError as exc:
        measurement.ok = False
        measurement.error = f"connection error: {exc.reason}"
    except OSError as exc:
        measurement.ok = False
        measurement.error = f"connection error: {exc}"

    measurement.total_s = time.perf_counter() - started
    measurement.ttft_s = ttft
    measurement.events = events
    measurement.finish_reason = finish_reason
    measurement.text = "".join(content_parts)

    if measurement.ok and stream_error:
        measurement.ok = False
        measurement.error = stream_error

    if measurement.ok:
        if completion_tokens is None:
            all_text = measurement.text + "".join(reasoning_parts)
            if not all_text:
                measurement.ok = False
                measurement.error = "stream ended without content"
            else:
                completion_tokens = _estimate_tokens(all_text)
                measurement.tokens_estimated = True
        if prompt_tokens is None:
            prompt_tokens = _estimate_tokens(prompt)
            measurement.tokens_estimated = True
        measurement.prompt_tokens = prompt_tokens
        measurement.completion_tokens = completion_tokens

        if measurement.ok:
            measurement.passed, measurement.check_reason = target.check(measurement.text)

        pricing = target.effective_pricing()
        if pricing is not None:
            measurement.cost_usd = estimate_cost(
                prompt_tokens,
                completion_tokens,
                pricing.input_per_mtok,
                pricing.output_per_mtok,
            )

    if not measurement.ok and measurement.ttft_s is None:
        measurement.text = ""

    return measurement


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


@dataclass
class Stats:
    """mean / p50 / min / max over successful runs."""

    n: int
    mean: float
    p50: float
    min: float
    max: float

    @classmethod
    def from_values(cls, values: Sequence[float]) -> Stats | None:
        if not values:
            return None
        ordered = sorted(values)
        return cls(
            n=len(values),
            mean=statistics.fmean(values),
            p50=statistics.median(ordered),
            min=ordered[0],
            max=ordered[-1],
        )

    def to_dict(self, *, digits: int = 3) -> dict[str, Any]:
        return {
            "n": self.n,
            "mean": round(self.mean, digits),
            "p50": round(self.p50, digits),
            "min": round(self.min, digits),
            "max": round(self.max, digits),
        }


@dataclass
class TargetReport:
    """All runs for one target."""

    target: ModelTarget
    runs: list[Measurement] = field(default_factory=list)

    @property
    def successes(self) -> list[Measurement]:
        return [run for run in self.runs if run.ok]

    @property
    def failures(self) -> list[Measurement]:
        return [run for run in self.runs if not run.ok]

    @property
    def ok(self) -> bool:
        return bool(self.successes)

    def stat(self, name: str) -> Stats | None:
        values: list[float] = []
        for run in self.successes:
            value = getattr(run, name)
            if value is not None:
                values.append(float(value))
        return Stats.from_values(values)

    @property
    def ttft_ms(self) -> Stats | None:
        return Stats.from_values([run.ttft_s * 1000 for run in self.successes if run.ttft_s])

    @property
    def total_s(self) -> Stats | None:
        return self.stat("total_s")

    @property
    def tps(self) -> Stats | None:
        return Stats.from_values([run.tps for run in self.successes if run.tps is not None])

    @property
    def cost(self) -> Stats | None:
        return Stats.from_values(
            [run.cost_usd for run in self.successes if run.cost_usd is not None]
        )

    @property
    def cost_total(self) -> float | None:
        costs = [run.cost_usd for run in self.successes if run.cost_usd is not None]
        return sum(costs) if costs else None

    @property
    def passed(self) -> bool | None:
        """All successful runs met the expectations; ``None`` when untested."""
        checks = [run.passed for run in self.successes if run.passed is not None]
        if not checks:
            return None
        return all(checks)

    @property
    def check_reason(self) -> str | None:
        for run in self.successes:
            if run.passed is False:
                return run.check_reason
        return None

    def to_dict(self) -> dict[str, Any]:
        estimated = any(run.tokens_estimated for run in self.successes)
        return {
            "name": self.target.name,
            "model": self.target.model,
            "endpoint": normalize_endpoint(self.target.url),
            "ok": self.ok,
            "successes": len(self.successes),
            "failures": len(self.failures),
            "passed": self.passed,
            "check": self.check_reason,
            "expect": {
                "contains": list(self.target.expect_contains),
                "regex": list(self.target.expect_regex),
            },
            "errors": [run.error for run in self.failures if run.error],
            "stats": {
                "ttft_ms": self.ttft_ms.to_dict(digits=1) if self.ttft_ms else None,
                "total_s": self.total_s.to_dict(digits=3) if self.total_s else None,
                "tps": self.tps.to_dict(digits=1) if self.tps else None,
                "cost_usd": self.cost.to_dict(digits=8) if self.cost else None,
            },
            "cost_total_usd": None if self.cost_total is None else round(self.cost_total, 8),
            "tokens": {
                "prompt": self.successes[0].prompt_tokens if self.successes else None,
                "completion": self.successes[0].completion_tokens if self.successes else None,
                "estimated": estimated,
            },
            "runs": [run.to_dict() for run in self.runs],
        }


@dataclass
class Report:
    """A full benchmark session."""

    prompt: str
    config: BenchmarkConfig
    results: list[TargetReport]
    started_at: str
    duration_s: float
    warmup: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": "llm-speed-diff",
            "version": __version__,
            "generated_at": self.started_at,
            "duration_s": round(self.duration_s, 2),
            "prompt": {
                "text": self.prompt,
                "chars": len(self.prompt),
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "runs": self.config.runs,
                "warmup": self.warmup,
            },
            "results": [result.to_dict() for result in self.results],
        }


ProgressCallback = Callable[[ModelTarget, int, Measurement], None]


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def run_benchmark(
    targets: Sequence[ModelTarget],
    config: BenchmarkConfig,
    *,
    warmup: int = 0,
    jobs: int = 1,
    progress: ProgressCallback | None = None,
) -> Report:
    """Run every target ``config.runs`` times (plus warm-ups) and summarize."""
    if not targets:
        raise ConfigError("no targets to benchmark")
    if config.runs < 1:
        raise ConfigError("runs must be at least 1")
    if warmup < 0:
        raise ConfigError("warmup cannot be negative")
    if jobs < 1:
        raise ConfigError("jobs must be at least 1")

    started_at = now_iso()
    started = time.perf_counter()

    def measure_target(target: ModelTarget) -> list[Measurement]:
        for warm_index in range(warmup):
            stream_chat(
                target,
                config.prompt,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
                timeout=config.timeout,
                stream_usage=config.stream_usage,
                index=-(warm_index + 1),
            )
        runs: list[Measurement] = []
        for run_index in range(1, config.runs + 1):
            measurement = stream_chat(
                target,
                config.prompt,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
                timeout=config.timeout,
                stream_usage=config.stream_usage,
                index=run_index,
            )
            runs.append(measurement)
            if progress is not None:
                progress(target, run_index, measurement)
        return runs

    ordered: list[list[Measurement]] = [[] for _ in targets]
    if jobs > 1 and len(targets) > 1:
        with ThreadPoolExecutor(max_workers=min(jobs, len(targets))) as executor:
            futures = [executor.submit(measure_target, target) for target in targets]
            for position, future in enumerate(futures):
                ordered[position] = future.result()
    else:
        for position, target in enumerate(targets):
            ordered[position] = measure_target(target)

    results = [TargetReport(target=target, runs=runs) for target, runs in zip(targets, ordered)]
    return Report(
        prompt=config.prompt,
        config=config,
        results=results,
        started_at=started_at,
        duration_s=time.perf_counter() - started,
        warmup=warmup,
    )
