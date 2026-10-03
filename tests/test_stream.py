"""The SSE reader: named events, CRLF frames, ping comments and split chunks.

The server writes ``event: token\\r\\ndata: {...}\\r\\n\\r\\n`` and interleaves
``: ping`` comments. A reader that splits on ``\\n\\n`` and expects a ``type`` field
in the payload yields nothing at all, so every one of those details is pinned here.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from hiro_ai.http import ClientConfig
from hiro_ai.stream import SseDecoder, astream_events, stream_events

CONFIG = ClientConfig(api_key="k", base_url="https://api.test", retry_delay_s=0)
STREAM_URL = "https://api.test/v1/agent/stream"


def test_reads_a_crlf_framed_named_event() -> None:
    events = SseDecoder().feed('event: token\r\ndata: {"text":"He"}\r\n\r\n')
    assert [(event.event, event.data) for event in events] == [("token", {"text": "He"})]


def test_reads_bare_lf_frames_too() -> None:
    events = SseDecoder().feed('event: token\ndata: {"text":"llo"}\n\n')
    assert events[0].data == {"text": "llo"}


def test_drops_ping_comments_without_yielding_a_frame() -> None:
    decoder = SseDecoder()
    assert decoder.feed(": ping - 2026-07-31\r\n\r\n") == []
    assert decoder.feed('event: done\r\ndata: {}\r\n\r\n')[0].event == "done"


def test_buffers_a_payload_split_across_chunks() -> None:
    decoder = SseDecoder()
    assert decoder.feed('event: token\r\ndata: {"te') == []
    events = decoder.feed('xt":"He"}\r\n\r\n')
    assert events[0].data == {"text": "He"}


def test_buffers_a_crlf_split_across_chunks() -> None:
    decoder = SseDecoder()
    assert decoder.feed('event: token\r\ndata: {"text":"He"}\r\n\r') == []
    assert decoder.feed("\n")[0].data == {"text": "He"}


def test_joins_a_multi_line_data_field() -> None:
    events = SseDecoder().feed('event: result\r\ndata: {"status":\r\ndata: "ok"}\r\n\r\n')
    assert events[0].data == {"status": "ok"}


def test_flushes_a_trailing_unterminated_frame() -> None:
    decoder = SseDecoder()
    assert decoder.feed('event: done\r\ndata: {}') == []
    assert decoder.flush()[0].event == "done"


def test_defaults_the_event_name_when_the_server_omits_it() -> None:
    assert SseDecoder().feed('data: {"text":"hi"}\r\n\r\n')[0].event == "message"


def test_yields_every_frame_in_one_chunk() -> None:
    raw = 'event: status\r\ndata: {}\r\n\r\nevent: token\r\ndata: {"text":"a"}\r\n\r\n'
    assert [event.event for event in SseDecoder().feed(raw)] == ["status", "token"]


TWO_FRAMES = b'event: token\r\ndata: {"text":"hi"}\r\n\r\nevent: done\r\ndata: {}\r\n\r\n'


@respx.mock
def test_streams_named_frames_off_the_wire() -> None:
    route = respx.post(STREAM_URL).mock(return_value=httpx.Response(200, content=TWO_FRAMES))
    events = list(stream_events("/v1/agent/stream", {"message": "hi"}, CONFIG))
    assert [event.event for event in events] == ["token", "done"]
    assert route.calls[0].request.headers["accept"] == "text/event-stream"


@respx.mock
def test_a_failure_before_the_stream_opens_surfaces_as_a_typed_error() -> None:
    respx.post(STREAM_URL).mock(
        return_value=httpx.Response(
            402, json={"error": {"code": "budget_exhausted", "message": "Top up."}}
        )
    )
    from hiro_ai.errors import PaymentRequiredError

    with pytest.raises(PaymentRequiredError) as caught:
        list(stream_events("/v1/agent/stream", {}, CONFIG))
    assert caught.value.message == "Top up."


@respx.mock
async def test_the_async_stream_yields_the_same_frames() -> None:
    respx.post(STREAM_URL).mock(
        return_value=httpx.Response(200, content=b'event: done\r\ndata: {}\r\n\r\n')
    )
    seen = [event.event async for event in astream_events("/v1/agent/stream", {}, CONFIG)]
    assert seen == ["done"]
