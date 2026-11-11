"""Playground turns for an agent that runs in your own code (a connected agent).

The console queues a message for a connected agent; the agent's own code polls :meth:`next`,
runs the message, and posts its reply with :meth:`answer`. ``hiro test run --playground`` and
``hiro.observe.serve_playground()`` are this loop, already written.
"""

from __future__ import annotations

from hiro_ai.resources.base import Call, Namespace, segment
from hiro_ai.types import JsonObject

TURNS_PATH = "/playground-runs"


class Playground[R](Namespace[R]):
    """The turns the console's Playground sends to this agent."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}{TURNS_PATH}", call)

    def next(self) -> R:
        """Claim the oldest waiting message, or ``None`` when nothing is waiting.

        The turn carries ``turn_id``, ``message``, ``messages`` (the conversation so far),
        ``conversation_id``, ``trace_id``, ``traceparent`` and ``answer_by``. Poll about once a
        second, run the agent under ``traceparent``, then call :meth:`answer`.
        """
        return self._get("/next")

    def answer(
        self,
        turn_id: str,
        *,
        reply: str | None = None,
        error: str | None = None,
        trace_id: str | None = None,
        run_id: str | None = None,
        latency_ms: int | None = None,
        total_tokens: int | None = None,
        cost_usd: float | None = None,
        tool_calls: int | None = None,
    ) -> R:
        """Answer a claimed turn with exactly one of ``reply`` or ``error``.

        A turn already answered or expired is refused with ``409 playground_turn_settled``.
        """
        given: JsonObject = {
            "reply": reply,
            "error": error,
            "trace_id": trace_id,
            "run_id": run_id,
            "latency_ms": latency_ms,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
            "tool_calls": tool_calls,
        }
        body = {key: value for key, value in given.items() if value is not None}
        return self._post(f"/{segment(turn_id)}/answer", body)
