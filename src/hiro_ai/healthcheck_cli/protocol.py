"""What ``hiro healthcheck`` touches outside itself."""

from __future__ import annotations

from typing import Any, NamedTuple, Protocol

from hiro_ai.test_cli.protocol import HttpReply


class SmokeResult(NamedTuple):
    """The outcome of sending one real span."""

    ok: bool
    detail: str


class HealthIo(Protocol):
    def environ(self) -> dict[str, str]: ...

    def log(self, message: str) -> None: ...

    def cwd(self) -> str: ...

    def post_json(self, url: str, headers: dict[str, str], body: Any, timeout: float) -> HttpReply:
        """POST ``body`` as JSON; a network failure raises ``OSError``."""
        ...

    def smoke_span(self, api_key: str, base_url: str) -> SmokeResult:
        """Trace one run with one step, flush, and say whether the server took it."""
        ...
