"""``serve_playground``: answer the console Playground's messages with your own function."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import time
from collections.abc import Callable, Mapping
from typing import Any

from hiro_ai.client import Client
from hiro_ai.constants import API_KEY_ENV
from hiro_ai.observe._propagation import continue_trace
from hiro_ai.test_cli.playground import MAX_ERROR_CHARS, POLL_SECONDS, Loop, serve

LOGGER = logging.getLogger("hiro_ai.observe")
AGENT_ENV = "HIRO_AGENT_ID"
TRACEPARENT = "traceparent"
MISSING_AGENT = f"Pass agent_id= or set {AGENT_ENV}."
KNOWN_ARGUMENTS = ("messages", "conversation_id", "turn")

type Handler = Callable[..., Any]


def _arguments(handler: Handler, turn: Mapping[str, Any]) -> dict[str, Any]:
    accepted = inspect.signature(handler).parameters
    anything = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in accepted.values())
    return {
        name: turn[name]
        for name in KNOWN_ARGUMENTS
        if name in turn and (anything or name in accepted)
    }


def _call(handler: Handler, turn: Mapping[str, Any]) -> Any:
    result = handler(str(turn["message"]), **_arguments(handler, turn))
    return asyncio.run(result) if inspect.iscoroutine(result) else result


def _reply(result: Any) -> dict[str, Any]:
    if isinstance(result, str):
        return {"reply": result}
    if isinstance(result, Mapping):
        return dict(result)
    return {"error": f"The handler returned {type(result).__name__}, not text."}


def _answerer(handler: Handler) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    def answer(turn: Mapping[str, Any]) -> dict[str, Any]:
        headers = {TRACEPARENT: str(turn.get(TRACEPARENT) or "")}
        try:
            with continue_trace(headers):
                return _reply(_call(handler, turn))
        except Exception as exc:
            LOGGER.warning("The Playground handler failed: %s", exc)
            return {"error": f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]}

    return answer


def serve_playground(
    handler: Handler,
    *,
    agent_id: str | None = None,
    client: Client | None = None,
    max_turns: int | None = None,
    seconds: float | None = None,
    poll_seconds: float = POLL_SECONDS,
) -> int:
    """Answer messages typed into the Playground for this connected agent, until stopped.

    ``handler(message)`` returns the reply text, or a dict with ``reply`` and optionally
    ``tokens``, ``cost_usd`` and ``tool_calls``. It may also take ``messages`` (the chat so
    far), ``conversation_id`` and ``turn``. It runs under the turn's ``traceparent``, so the
    steps you trace with :mod:`hiro_ai.observe` land on the run the Playground links to. A
    handler that raises answers with that error instead of crashing the loop.

    Needs ``HIRO_API_KEY`` (or ``client=``) and the agent's id (``agent_id=`` or
    ``HIRO_AGENT_ID``). Stop it with Ctrl-C; it returns how many messages it answered.
    """
    chosen = agent_id or os.environ.get(AGENT_ENV, "").strip()
    if not chosen:
        raise ValueError(MISSING_AGENT)
    if client is None and not os.environ.get(API_KEY_ENV):
        raise RuntimeError(f"Set {API_KEY_ENV} or pass client=.")
    owned = client or Client()
    try:
        return serve(
            owned.agent(chosen).playground,
            _answerer(handler),
            Loop(time.sleep, time.time, LOGGER.info),
            max_turns=max_turns,
            seconds=seconds,
            poll_seconds=poll_seconds,
        )
    finally:
        if client is None:
            owned.close()
