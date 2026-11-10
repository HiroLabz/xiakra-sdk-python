"""A streamed turn as an object: iterate it for frames, and stop it by its run id.

``agent.stream(...)`` returns one of these. ``for frame in agent.stream(...)`` reads it
exactly as it read the bare iterator it replaced; what the object adds is the run id the
server announces on the opening ``status`` frame, and :meth:`AgentStream.stop` to end the
run while staying connected. A stopped stream still finishes normally: its last
``result`` frame carries ``status: "stopped"`` and the partial answer, then ``done``.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import TracebackType
from typing import Any, cast

from hiro_ai.constants import HTTP_POST, STEER_PATH, STREAM_PATH
from hiro_ai.errors import StreamNotStartedError
from hiro_ai.http import ClientConfig, RequestSpec, arequest, request
from hiro_ai.resources.base import segment
from hiro_ai.stream import StreamEvent, astream_events, stream_events
from hiro_ai.types import Principal, RunResult, StopResult

STATUS_EVENT = "status"
RESULT_EVENT = "result"
RUN_ID_FIELD = "run_id"
STOP_SUFFIX = "/stop"
NOT_STARTED_MESSAGE = (
    "This stream has no run id yet. Read at least its first event (the status frame) "
    "before calling stop()."
)


def stop_spec(run_id: str) -> RequestSpec:
    """``POST /v1/agent/stream/{run_id}/stop`` — 202 while running, 404 once it is not."""
    return RequestSpec(f"{STREAM_PATH}/{segment(run_id)}{STOP_SUFFIX}", method=HTTP_POST)


def steer_spec(conversation_id: str, message: str, principal: Principal | None) -> RequestSpec:
    """``POST /v1/agent/steer`` — add a message to the conversation's running reply."""
    body: dict[str, Any] = {"conversation_id": conversation_id, "message": message}
    if principal is not None:
        body["principal"] = principal
    return RequestSpec(STEER_PATH, method=HTTP_POST, json=body)


class _Tracker:
    """What both stream objects remember from the frames that pass through them."""

    def __init__(self) -> None:
        self.run_id: str | None = None
        """The run this stream drives, known once the ``status`` frame has been read."""
        self.result: RunResult | None = None
        """The ``result`` frame's payload once it has arrived; ``status`` is ``stopped``
        after a stop, with the partial answer as ``message``."""

    def _note(self, event: StreamEvent) -> StreamEvent:
        if event.event == STATUS_EVENT and self.run_id is None:
            run_id = event.data.get(RUN_ID_FIELD)
            if isinstance(run_id, str) and run_id:
                self.run_id = run_id
        elif event.event == RESULT_EVENT:
            self.result = cast(RunResult, event.data)
        return event

    def _stop_spec(self) -> RequestSpec:
        if self.run_id is None:
            raise StreamNotStartedError(NOT_STARTED_MESSAGE)
        return stop_spec(self.run_id)


class AgentStream(_Tracker):
    """One streamed turn: an iterator of :class:`StreamEvent` that can be stopped."""

    def __init__(
        self,
        path: str,
        body: Any,
        config: ClientConfig,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._events = stream_events(path, body, config, headers)
        self._config = config

    def __iter__(self) -> AgentStream:
        return self

    def __next__(self) -> StreamEvent:
        return self._note(next(self._events))

    def stop(self) -> StopResult:
        """Ask the server to stop this run, and keep reading for its final frames.

        Raises :class:`~hiro_ai.errors.StreamNotStartedError` before the ``status`` frame
        has been read, and :class:`~hiro_ai.errors.NotFoundError` once the run has ended.
        """
        return cast(StopResult, request(self._stop_spec(), self._config))

    def close(self) -> None:
        """Drop the connection; the server stores whatever was streamed so far."""
        self._events.close()

    def __enter__(self) -> AgentStream:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()


class AsyncAgentStream(_Tracker):
    """The awaitable twin of :class:`AgentStream`, read with ``async for``."""

    def __init__(
        self,
        path: str,
        body: Any,
        config: ClientConfig,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._events = astream_events(path, body, config, headers)
        self._config = config

    def __aiter__(self) -> AsyncAgentStream:
        return self

    async def __anext__(self) -> StreamEvent:
        return self._note(await anext(self._events))

    async def stop(self) -> StopResult:
        """The awaitable twin of :meth:`AgentStream.stop`."""
        return cast(StopResult, await arequest(self._stop_spec(), self._config))

    async def aclose(self) -> None:
        """Drop the connection; the server stores whatever was streamed so far."""
        await self._events.aclose()

    async def __aenter__(self) -> AsyncAgentStream:
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        await self.aclose()
