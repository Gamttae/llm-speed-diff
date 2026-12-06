"""A tiny OpenAI-compatible streaming server for the test suite.

It streams real SSE chunks over a local socket with controlled delays, so the
whole client pipeline (HTTP, SSE parsing, TTFT, TPS, usage, cost) is exercised
without any API key or internet access.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DEFAULT_TOKENS = [
    "Hello",
    " world",
    " from",
    " the",
    " mock",
    " LLM",
    " server",
    ".",
    " Done",
    "!",
]


class MockConfig:
    def __init__(
        self,
        *,
        first_token_delay: float = 0.15,
        token_delay: float = 0.02,
        tokens: list[str] | None = None,
        include_usage: bool = True,
        prompt_tokens: int = 7,
        completion_tokens: int | None = None,
        status: int = 200,
        error_message: str = "mock failure",
        split_writes: bool = False,
        no_done: bool = False,
        model: str = "mock-model",
    ) -> None:
        self.first_token_delay = first_token_delay
        self.token_delay = token_delay
        self.tokens = list(tokens) if tokens is not None else list(DEFAULT_TOKENS)
        self.include_usage = include_usage
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.status = status
        self.error_message = error_message
        self.split_writes = split_writes
        self.no_done = no_done
        self.model = model


class _MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    @property
    def config(self) -> MockConfig:
        return self.server.config  # type: ignore[attr-defined]

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"_raw": raw.decode("utf-8", errors="replace")}
        self.server.record(self.path, dict(self.headers), body)  # type: ignore[attr-defined]

        config = self.config
        if config.status != 200:
            payload = json.dumps(
                {"error": {"message": config.error_message, "type": "mock_error"}}
            ).encode("utf-8")
            self.send_response(config.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self._stream(config)

    def _stream(self, config: MockConfig) -> None:
        self._send(
            {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
        )
        if config.first_token_delay:
            time.sleep(config.first_token_delay)
        for position, token in enumerate(config.tokens):
            self._send(
                {"choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}]}
            )
            if config.token_delay and position < len(config.tokens) - 1:
                time.sleep(config.token_delay)
        self._send({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})

        if config.include_usage:
            completion = (
                config.completion_tokens
                if config.completion_tokens is not None
                else len(config.tokens)
            )
            self._send(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": config.prompt_tokens,
                        "completion_tokens": completion,
                        "total_tokens": config.prompt_tokens + completion,
                    },
                }
            )
        if not config.no_done:
            self._write(b"data: [DONE]\n\n")

    def _send(self, payload: dict[str, Any]) -> None:
        self._write(("data: " + json.dumps(payload) + "\n\n").encode("utf-8"))

    def _write(self, data: bytes) -> None:
        if self.config.split_writes and len(data) > 2:
            middle = len(data) // 2
            for piece in (data[:middle], data[middle:]):
                self.wfile.write(piece)
                self.wfile.flush()
                time.sleep(0.001)
        else:
            self.wfile.write(data)
            self.wfile.flush()


class MockLLMServer:
    """Context-managed local SSE server."""

    def __init__(self, **options: Any) -> None:
        self.config = MockConfig(**options)
        self.requests: list[dict[str, Any]] = []
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        self._httpd.daemon_threads = True
        self._httpd.block_on_close = False
        self._httpd.config = self.config  # type: ignore[attr-defined]
        self._httpd.record = self._record  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def _record(self, path: str, headers: dict[str, str], body: dict[str, Any]) -> None:
        self.requests.append({"path": path, "headers": headers, "body": body})

    def start(self) -> MockLLMServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> MockLLMServer:
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.stop()

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"
