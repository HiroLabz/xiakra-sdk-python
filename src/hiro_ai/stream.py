"""SSE to an iterator, so a caller writes ``for`` rather than callbacks.

The server names its events (``event: token``), separates frames with CRLF, and
interleaves ``: ping`` comments to hold the connection open. Line endings are
normalised and comments dropped per the SSE spec, and the buffer survives chunk
boundaries — a JSON payload cut in half is the most common way a naive reader breaks.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Generator, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

from hiro_ai.constants import (
    HTTP_POST,
    SSE_CARRIAGE_RETURN,
    SSE_COMMENT_PREFIX,
    SSE_CONTENT_TYPE,
    SSE_DATA_FIELD,
    SSE_DEFAULT_EVENT,
    SSE_EVENT_DELIMITER,
    SSE_EVENT_FIELD,
    SSE_LINE_DELIMITER,
)
from hiro_ai.errors import HiroError, error_from_response
from hiro_ai.http import ClientConfig, RequestSpec, request_url, spec_headers
from hiro_ai.types import JsonObject

CRLF = "\r\n"


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """One named SSE frame from ``domain/stream.StreamFrame``.

    ``event`` is one of ``status``, ``token``, ``thinking``, ``tool``, ``needs_input``,
    ``result``, ``error`` or ``done``, or ``reasoning`` / ``suggestions`` for the callers
    that get them; ``data`` is that frame's JSON payload.
    """

    event: str
    data: JsonObject


def _after_field(line: str, name: str) -> str:
    value = line[len(name) :]
    return value[1:] if value.startswith(" ") else value


def _parse_frame(raw: str) -> StreamEvent | None:
    name = SSE_DEFAULT_EVENT
    payload: list[str] = []
    for line in raw.split(SSE_LINE_DELIMITER):
        if line == "" or line.startswith(SSE_COMMENT_PREFIX):
            continue
        if line.startswith(SSE_EVENT_FIELD):
            name = _after_field(line, SSE_EVENT_FIELD)
        elif line.startswith(SSE_DATA_FIELD):
            payload.append(_after_field(line, SSE_DATA_FIELD))
    if not payload:
        return None
    return StreamEvent(event=name, data=json.loads(SSE_LINE_DELIMITER.join(payload)))


def _drain(buffer: str) -> list[StreamEvent]:
    frames = (_parse_frame(raw) for raw in buffer.split(SSE_EVENT_DELIMITER))
    return [frame for frame in frames if frame is not None]


@dataclass(slots=True)
class SseDecoder:
    """Accumulates raw stream text and releases whole frames.

    A chunk may end mid-frame, mid-JSON, or between the CR and LF of a frame
    separator; each case is held back rather than yielding a broken event.
    """

    _buffer: str = field(default="")

    def feed(self, chunk: str) -> list[StreamEvent]:
        """The frames completed by this chunk, if any."""
        self._buffer += chunk
        if self._buffer.endswith(SSE_CARRIAGE_RETURN):
            return []
        self._buffer = self._buffer.replace(CRLF, SSE_LINE_DELIMITER).replace(
            SSE_CARRIAGE_RETURN, SSE_LINE_DELIMITER
        )
        boundary = self._buffer.rfind(SSE_EVENT_DELIMITER)
        if boundary == -1:
            return []
        complete = self._buffer[:boundary]
        self._buffer = self._buffer[boundary + len(SSE_EVENT_DELIMITER) :]
        return _drain(complete)

    def flush(self) -> list[StreamEvent]:
        """Whatever a stream that ended without a final blank line still holds."""
        remainder, self._buffer = self._buffer, ""
        return _drain(remainder) if remainder.strip() else []


def _stream_spec(
    path: str, body: Any, config: ClientConfig, headers: Mapping[str, str] | None
) -> tuple[str, dict[str, str]]:
    spec = RequestSpec(path, method=HTTP_POST, json=body, headers=headers)
    return request_url(config, path), spec_headers(spec, config, accept=SSE_CONTENT_TYPE)


def _pre_stream_error(response: httpx.Response, text: str) -> HiroError:
    try:
        parsed: Any = json.loads(text)
    except ValueError:
        parsed = text
    return error_from_response(response.status_code, parsed, response.headers)


def stream_events(
    path: str, body: Any, config: ClientConfig, headers: Mapping[str, str] | None = None
) -> Generator[StreamEvent, None, None]:
    """Post a run and yield its frames as they arrive.

    Streams over the same pooled connection as every other call, so a long run does not
    open a socket the client cannot later close. ``headers`` are sent as given (the
    caller's ``Idempotency-Key``); a stream is one attempt and is never retried or
    stamped with a key of its own.
    """
    url, headers = _stream_spec(path, body, config, headers)
    decoder = SseDecoder()
    client = config.pool.client(config.timeout_s)
    with client.stream(HTTP_POST, url, json=body, headers=headers) as response:
        if not response.is_success:
            raise _pre_stream_error(response, response.read().decode())
        for chunk in response.iter_text():
            yield from decoder.feed(chunk)
        yield from decoder.flush()


async def astream_events(
    path: str, body: Any, config: ClientConfig, headers: Mapping[str, str] | None = None
) -> AsyncGenerator[StreamEvent, None]:
    """The awaitable twin of :func:`stream_events`."""
    url, headers = _stream_spec(path, body, config, headers)
    decoder = SseDecoder()
    client = config.pool.async_client(config.timeout_s)
    async with client.stream(HTTP_POST, url, json=body, headers=headers) as response:
        if not response.is_success:
            raise _pre_stream_error(response, (await response.aread()).decode())
        async for chunk in response.aiter_text():
            for event in decoder.feed(chunk):
                yield event
        for event in decoder.flush():
            yield event
