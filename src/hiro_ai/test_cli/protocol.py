"""What ``hiro test`` touches outside itself, besides the Hiro API."""

from __future__ import annotations

from typing import Any, NamedTuple, Protocol


class HttpReply(NamedTuple):
    """An agent endpoint's answer: its status and body (JSON when it parsed, else text)."""

    status: int
    body: Any


class CommandResult(NamedTuple):
    code: int
    stdout: str
    stderr: str


class TestIo(Protocol):
    def environ(self) -> dict[str, str]: ...

    def log(self, message: str) -> None: ...

    def read(self, path: str) -> str: ...

    def write(self, path: str, source: str) -> None: ...

    def is_dir(self, path: str) -> bool: ...

    def list_files(self, root: str) -> list[str]: ...

    def post_json(self, url: str, headers: dict[str, str], body: Any, timeout: float) -> HttpReply:
        """POST ``body`` as JSON; a network failure raises ``OSError``."""
        ...

    def run_command(
        self, argv: list[str], stdin: str, env: dict[str, str], timeout: float
    ) -> CommandResult:
        """Run ``argv`` once; a missing program or a timeout raises ``OSError``."""
        ...

    def sleep(self, seconds: float) -> None: ...

    def now(self) -> float: ...
