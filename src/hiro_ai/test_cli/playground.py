"""The Playground loop: poll for the message the console queued, answer it, repeat.

A connected agent runs in your own code, so the console cannot call it. It queues the message
instead (``GET .../playground-runs/next``) and the agent's side answers
(``POST .../playground-runs/{turn_id}/answer``). :func:`serve` is that loop, shared by
``hiro test run --playground`` (a driver sends each message to your agent) and
:func:`hiro_ai.observe.serve_playground` (your Python function answers it).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from hiro_ai.errors import HiroError
from hiro_ai.resources.playground import Playground

POLL_SECONDS = 1.0
MAX_ERROR_CHARS = 2_000
SETTLED_CODE = "playground_turn_settled"

type Reply = Mapping[str, Any]
type Answerer = Callable[[Mapping[str, Any]], Reply]


class Loop(NamedTuple):
    """The clock and the log a serving loop uses, so a test can run it without waiting."""

    sleep: Callable[[float], None]
    now: Callable[[], float]
    log: Callable[[str], None]


def _tool_count(calls: Any) -> int | None:
    return len(calls) if isinstance(calls, list) else None


def _post_answer(
    playground: Playground[Any], turn: Mapping[str, Any], reply: Reply, latency_ms: int
) -> None:
    error = reply.get("error")
    text = reply.get("reply")
    outcome: dict[str, Any] = (
        {"error": str(error)[:MAX_ERROR_CHARS]}
        if error or not isinstance(text, str)
        else {"reply": text}
    )
    if not outcome.get("error") and "reply" not in outcome:
        outcome = {"error": "The agent returned no text."}
    tokens = reply.get("tokens")
    playground.answer(
        str(turn["turn_id"]),
        latency_ms=latency_ms,
        total_tokens=tokens if isinstance(tokens, int) and tokens >= 0 else None,
        cost_usd=reply.get("cost_usd"),
        tool_calls=_tool_count(reply.get("tool_calls")),
        **outcome,
    )


def serve(
    playground: Playground[Any],
    answerer: Answerer,
    loop: Loop,
    *,
    max_turns: int | None = None,
    seconds: float | None = None,
    poll_seconds: float = POLL_SECONDS,
) -> int:
    """Answer waiting messages until ``max_turns`` are done or ``seconds`` pass; returns how many.

    With neither limit it runs until interrupted (Ctrl-C), which ends it cleanly. A message
    that was answered or expired before this loop replied is skipped, not an error.
    """
    deadline = None if seconds is None else loop.now() + seconds
    answered = 0
    try:
        while max_turns is None or answered < max_turns:
            if deadline is not None and loop.now() >= deadline:
                break
            turn = playground.next()
            if turn is None:
                loop.sleep(poll_seconds)
                continue
            started = loop.now()
            reply = answerer(turn)
            elapsed = max(0, int((loop.now() - started) * 1000))
            try:
                _post_answer(playground, turn, reply, elapsed)
            except HiroError as exc:
                if exc.code != SETTLED_CODE:
                    raise
                loop.log("A message expired before the agent replied; skipped it.")
                continue
            answered += 1
            loop.log(f"Answered message {answered}.")
    except KeyboardInterrupt:
        loop.log("Stopped.")
    return answered
