"""Minimal, dependency-free Server-Sent Events (SSE) parsing.

The parser is incremental: bytes can arrive split at any point (mid-line,
mid-UTF-8-sequence) and complete events come out exactly once.  It follows the
WHATWG event-stream rules closely enough for LLM chat-completions streams:

* lines are separated by ``\\n``, ``\\r\\n`` or ``\\r``;
* ``field: value`` lines accumulate until a blank line dispatches the event;
* multiple ``data:`` lines are joined with ``\\n``;
* comment lines (``: keep-alive``) are ignored.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass


@dataclass(frozen=True)
class SSEEvent:
    """A single dispatched server-sent event."""

    data: str
    event: str | None = None
    event_id: str | None = None
    retry: int | None = None


class SSEParser:
    """Incremental SSE parser.

    Feed raw bytes with :meth:`feed` and call :meth:`flush` at end of stream to
    dispatch an event that was not terminated by a blank line.
    """

    def __init__(self) -> None:
        self._buffer = b""
        self._data: list[str] = []
        self._event: str | None = None
        self._event_id: str | None = None
        self._retry: int | None = None

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        """Add *chunk* to the parser and return every event it completes."""
        if not chunk:
            return []
        self._buffer += chunk
        *lines, remainder = self._buffer.split(b"\n")
        self._buffer = remainder
        events: list[SSEEvent] = []
        for raw_line in lines:
            event = self._process_line(raw_line)
            if event is not None:
                events.append(event)
        return events

    def flush(self) -> list[SSEEvent]:
        """Process a trailing partial line and dispatch any pending event."""
        events: list[SSEEvent] = []
        if self._buffer:
            leftover, self._buffer = self._buffer, b""
            event = self._process_line(leftover)
            if event is not None:
                events.append(event)
        event = self._dispatch()
        if event is not None:
            events.append(event)
        return events

    def _process_line(self, raw_line: bytes) -> SSEEvent | None:
        line = raw_line
        if line.endswith(b"\r"):
            line = line[:-1]
        text = line.decode("utf-8", errors="replace")

        if not text:
            return self._dispatch()
        if text.startswith(":"):
            return None

        field, sep, value = text.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]

        if field == "data":
            self._data.append(value)
        elif field == "event":
            self._event = value
        elif field == "id":
            self._event_id = value
        elif field == "retry":
            with contextlib.suppress(ValueError):
                self._retry = int(value)
        return None

    def _dispatch(self) -> SSEEvent | None:
        if not self._data:
            self._event = None
            self._event_id = None
            self._retry = None
            return None
        event = SSEEvent(
            data="\n".join(self._data),
            event=self._event,
            event_id=self._event_id,
            retry=self._retry,
        )
        self._data = []
        self._event = None
        self._event_id = None
        self._retry = None
        return event


def parse_sse_chunk(chunk: bytes) -> list[SSEEvent]:
    """Parse a self-contained SSE chunk (no state kept between calls).

    Handy for tests and for sources that already deliver whole events.  For a
    network stream use :class:`SSEParser` so events split across reads survive.
    """
    parser = SSEParser()
    return parser.feed(chunk) + parser.flush()
