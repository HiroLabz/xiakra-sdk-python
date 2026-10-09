"""What the ``hiro agents`` commands touch outside themselves, besides the API."""

from __future__ import annotations

from typing import Protocol


class AgentsIo(Protocol):
    def environ(self) -> dict[str, str]: ...

    def log(self, message: str) -> None: ...

    def read(self, path: str) -> str: ...

    def write(self, path: str, source: str) -> None: ...
