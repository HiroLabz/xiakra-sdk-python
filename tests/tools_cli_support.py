"""A fake filesystem and API fixtures for the ``hiro tools`` command tests."""

from __future__ import annotations

import posixpath
from typing import Any

import httpx

from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV
from hiro_ai.tools_cli.state import STATE_FILE, ProjectState, content_sha256

API = "https://api.test"
BASE = f"{API}/v1/dev-space"
PID = "11111111-0000-4000-8000-000000000001"
MAIN = "from hiro_ai.tools import tool\n"
HELPER = "X = 1\n"
ENV = {API_KEY_ENV: "hiro_sk_test", API_BASE_ENV: API, "HIRO_CONSOLE_URL": "http://console.test"}


class FakeIo:
    """A filesystem in a dict (keys normalised), the console, and a canned local runner."""

    def __init__(self, files: dict[str, str] | None = None, env: dict[str, str] | None = None):
        self.files = {posixpath.normpath(k): v for k, v in (files or {}).items()}
        self.env = dict(ENV if env is None else env)
        self.lines: list[str] = []
        self.runs: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        self.run_result: dict[str, Any] = {"ok": True, "result": "hi", "logs": [], "calls": []}

    def environ(self) -> dict[str, str]:
        return dict(self.env)

    def log(self, message: str) -> None:
        self.lines.append(message)

    def read(self, path: str) -> str:
        key = posixpath.normpath(path)
        if key not in self.files:
            raise FileNotFoundError(path)
        return self.files[key]

    def write(self, path: str, source: str) -> None:
        self.files[posixpath.normpath(path)] = source

    def exists(self, path: str) -> bool:
        return posixpath.normpath(path) in self.files

    def remove(self, path: str) -> None:
        self.files.pop(posixpath.normpath(path), None)

    def list_files(self, root: str) -> list[str]:
        prefix = "" if posixpath.normpath(root) == "." else f"{posixpath.normpath(root)}/"
        return sorted(k[len(prefix) :] for k in self.files if k.startswith(prefix))

    def run_local(
        self, project_dir: str, arguments: dict[str, Any], secrets: dict[str, str]
    ) -> dict[str, Any]:
        self.runs.append((project_dir, arguments, secrets))
        return self.run_result

    @property
    def output(self) -> str:
        return "\n".join(self.lines)


def file_entry(path: str, content: str, revision: int) -> dict[str, Any]:
    sha = content_sha256(content)
    return {"path": path, "content": content, "revision": revision, "sha256": sha}


def synced(files: dict[str, str], revision: int = 4) -> FakeIo:
    state = ProjectState(PID, API, revision)
    for path, content in files.items():
        state.record(path, 2, content_sha256(content))
    return FakeIo({STATE_FILE: state.to_json(), **files})


def state_of(io: FakeIo) -> ProjectState:
    return ProjectState.from_json(io.files[STATE_FILE])


def error_response(status: int, code: str, message: str, details: Any = None) -> httpx.Response:
    envelope = {"error": {"code": code, "message": message, "details": details}}
    return httpx.Response(status, json=envelope)


def project_detail(issues: list[dict[str, Any]] | None = None) -> httpx.Response:
    return httpx.Response(200, json={"id": PID, "tool_name": "echo", "issues": issues or []})
