"""Drivers: how ``hiro test run`` sends one turn to an agent that runs outside Hiro.

Hiro hands the CLI each turn (``next``: the message, the whole chat as ``messages``, a
``conversation_id``) and the driver answers it with what the agent said, in the shape the
``/turns`` route takes. ``tool_calls`` stays ``None`` unless the agent showed its calls,
so Hiro skips the test's tool checks rather than passing them.

Every driver marks the turn as a test: ``traceparent`` and ``OATP-Test-Run`` headers for
the HTTP drivers, ``HIRO_TEST_RUN`` and ``HIRO_TEST_CONVERSATION`` for a command. The
header never makes a call safe by itself; point the drivers at a test deployment.
"""

from __future__ import annotations

import json
import secrets
import shlex
from collections.abc import Mapping
from typing import Any, Protocol

from hiro_ai.test_cli.args import (
    DEFAULT_REPLY_FIELD,
    DEFAULT_TURN_TIMEOUT_S,
    DRIVER_COMMAND,
    DRIVER_HTTP,
    DRIVER_OPENAI,
    TestArgs,
)
from hiro_ai.test_cli.protocol import TestIo

TEST_RUN_HEADER = "OATP-Test-Run"
TRACEPARENT = "traceparent"
TEST_RUN_ENV = "HIRO_TEST_RUN"
CONVERSATION_ENV = "HIRO_TEST_CONVERSATION"
CHAT_COMPLETIONS = "/chat/completions"
EXCERPT_CHARS = 300
OK_STATUSES = range(200, 300)


class Driver(Protocol):
    def answer(self, turn: Mapping[str, Any], run_id: str) -> dict[str, Any]:
        """The ``/turns`` body (without trial/attempt/turn) for one turn."""
        ...


def _traceparent() -> str:
    return f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"


def _excerpt(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    return text[:EXCERPT_CHARS]


def _field(body: Any, path: str) -> Any:
    """``body`` at a dotted path (``data.reply``, ``choices.0.text``); ``None`` if absent."""
    value = body
    for part in path.split("."):
        if isinstance(value, Mapping):
            value = value.get(part)
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return None
    return value


def _arguments(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        return dict(parsed) if isinstance(parsed, Mapping) else None
    return None


def _tool_calls(raw: Any) -> list[dict[str, Any]] | None:
    """``[{name, arguments}]`` from a list in either OpenAI or plain shape, else ``None``."""
    if not isinstance(raw, list):
        return None
    calls = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        nested = item.get("function")
        function: Mapping[str, Any] = nested if isinstance(nested, Mapping) else item
        name = function.get("name")
        if isinstance(name, str) and name:
            calls.append({"name": name, "arguments": _arguments(function.get("arguments"))})
    return calls


def _text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text") for p in content if isinstance(p, Mapping)]
        return "".join(p for p in parts if isinstance(p, str))
    return None


def _failure(status: int, body: Any) -> dict[str, Any]:
    return {"error": f"The agent answered HTTP {status}: {_excerpt(body)}"}


class _HttpBase:
    def __init__(self, args: TestArgs, io: TestIo) -> None:
        self.io = io
        self.url = args.options["--url"]
        self.timeout = args.seconds("--turn-timeout", DEFAULT_TURN_TIMEOUT_S)
        self.headers = {
            name.strip(): value.strip()
            for name, value in (header.split(":", 1) for header in args.headers)
        }
        key_env = args.options.get("--api-key-env")
        if key_env:
            key = io.environ().get(key_env, "")
            if not key:
                raise ValueError(f"{key_env} is not set; it should hold the agent's API key.")
            self.headers["Authorization"] = f"Bearer {key}"

    def _post(
        self, url: str, body: Any, run_id: str, traceparent: Any = None
    ) -> tuple[int, Any] | dict[str, Any]:
        carried = traceparent if isinstance(traceparent, str) and traceparent else _traceparent()
        headers = {**self.headers, TRACEPARENT: carried, TEST_RUN_HEADER: run_id}
        try:
            reply = self.io.post_json(url, headers, body, self.timeout)
        except OSError as exc:
            return {"error": f"Could not reach the agent at {url}: {exc}"}
        if reply.status not in OK_STATUSES:
            return _failure(reply.status, reply.body)
        return reply.status, reply.body


class OpenAiDriver(_HttpBase):
    """An OpenAI-compatible chat endpoint: the whole chat in, ``choices[0]`` out."""

    def __init__(self, args: TestArgs, io: TestIo) -> None:
        super().__init__(args, io)
        base = self.url.rstrip("/")
        self.endpoint = base if base.endswith(CHAT_COMPLETIONS) else base + CHAT_COMPLETIONS
        self.model = args.options.get("--model")

    def answer(self, turn: Mapping[str, Any], run_id: str) -> dict[str, Any]:
        body: dict[str, Any] = {"messages": list(turn["messages"])}
        if self.model:
            body["model"] = self.model
        posted = self._post(self.endpoint, body, run_id, turn.get(TRACEPARENT))
        if isinstance(posted, dict):
            return posted
        message = _field(posted[1], "choices.0.message")
        if not isinstance(message, Mapping):
            return {"error": f"The agent's answer had no choices[0].message: {_excerpt(posted[1])}"}
        usage = _field(posted[1], "usage.total_tokens")
        return {
            "reply": _text(message.get("content")) or "",
            "tool_calls": _tool_calls(message.get("tool_calls")),
            "tokens": usage if isinstance(usage, int) and usage >= 0 else 0,
        }


def _plain_body(turn: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    return {
        "message": turn["message"],
        "messages": list(turn["messages"]),
        "conversation_id": turn["conversation_id"],
        "test_run": run_id,
    }


def _plain_answer(body: Any, reply_field: str, calls_field: str | None) -> dict[str, Any]:
    reply = body if isinstance(body, str) else _field(body, reply_field)
    if not isinstance(reply, str):
        return {"error": f"The agent's answer had no text at {reply_field!r}: {_excerpt(body)}"}
    calls = _tool_calls(_field(body, calls_field)) if calls_field else None
    tokens = _field(body, "tokens") if isinstance(body, Mapping) else None
    return {
        "reply": reply,
        "tool_calls": calls,
        "tokens": tokens if isinstance(tokens, int) and tokens >= 0 else 0,
    }


class HttpDriver(_HttpBase):
    """Any JSON endpoint: ``{message, messages, conversation_id, test_run}`` in."""

    def __init__(self, args: TestArgs, io: TestIo) -> None:
        super().__init__(args, io)
        self.reply_field = args.options.get("--reply-field", DEFAULT_REPLY_FIELD)
        self.calls_field = args.options.get("--tool-calls-field")

    def answer(self, turn: Mapping[str, Any], run_id: str) -> dict[str, Any]:
        posted = self._post(self.url, _plain_body(turn, run_id), run_id, turn.get(TRACEPARENT))
        if isinstance(posted, dict):
            return posted
        return _plain_answer(posted[1], self.reply_field, self.calls_field)


class CommandDriver:
    """A program run once per turn: the turn as JSON on stdin, the answer on stdout.

    The answer is JSON (``{"reply": ..., "tool_calls": [...]}``) or, failing that, the
    plain text of stdout. A non-zero exit is the agent failing to answer."""

    def __init__(self, args: TestArgs, io: TestIo) -> None:
        self.io = io
        self.argv = shlex.split(args.options["--command"])
        self.timeout = args.seconds("--turn-timeout", DEFAULT_TURN_TIMEOUT_S)
        self.reply_field = args.options.get("--reply-field", DEFAULT_REPLY_FIELD)
        self.calls_field = args.options.get("--tool-calls-field", "tool_calls")

    def answer(self, turn: Mapping[str, Any], run_id: str) -> dict[str, Any]:
        env = {TEST_RUN_ENV: run_id, CONVERSATION_ENV: str(turn["conversation_id"])}
        try:
            result = self.io.run_command(
                self.argv, json.dumps(_plain_body(turn, run_id)), env, self.timeout
            )
        except OSError as exc:
            return {"error": f"Could not run {self.argv[0]!r}: {exc}"}
        if result.code != 0:
            return {"error": f"The agent exited with {result.code}: {_excerpt(result.stderr)}"}
        try:
            body: Any = json.loads(result.stdout)
        except ValueError:
            body = result.stdout.strip()
        return _plain_answer(body, self.reply_field, self.calls_field)


def build_driver(args: TestArgs, io: TestIo) -> Driver:
    """The driver ``--driver`` names; ``ValueError`` when its settings are unusable."""
    if args.driver == DRIVER_OPENAI:
        return OpenAiDriver(args, io)
    if args.driver == DRIVER_HTTP:
        return HttpDriver(args, io)
    if args.driver == DRIVER_COMMAND:
        return CommandDriver(args, io)
    raise ValueError(f"{args.driver!r} is not a driver for an agent outside Hiro.")
