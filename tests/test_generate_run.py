"""``hiro generate`` without the process: argv in, exit code out."""

from __future__ import annotations

from typing import Any

import pytest

from conftest import agent, manifest
from hiro_ai.constants import GENERATED_CLIENT_PATH
from hiro_ai.generate.emit_client import emit_client
from hiro_ai.generate.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, parse_args, run_generate
from hiro_ai.types import Manifest


class FakeIo:
    """The filesystem, the network and the console, all in memory."""

    def __init__(self, files: dict[str, str] | None = None, source: Manifest | None = None) -> None:
        self.files = files or {}
        self.manifest: Manifest = source or manifest()
        self.logs: list[str] = []

    def fetch_manifest(self) -> Manifest:
        return self.manifest

    def read(self, path: str) -> str:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    def write(self, path: str, source: str) -> None:
        self.files[path] = source

    def log(self, message: str) -> None:
        self.logs.append(message)


def test_defaults_the_output_path_and_reads_the_flags() -> None:
    assert parse_args(["generate"]) == ("generate", GENERATED_CLIENT_PATH, False)
    assert parse_args(["generate", "--check", "--out", "a.py"]) == ("generate", "a.py", True)


def test_an_out_flag_without_a_path_is_a_usage_error() -> None:
    io = FakeIo()
    assert run_generate(["generate", "--out"], io) == EXIT_USAGE
    assert "--out" in io.logs[0]


def test_an_unknown_command_prints_the_usage_line() -> None:
    io = FakeIo()
    assert run_generate(["explode"], io) == EXIT_USAGE
    assert "hiro generate" in io.logs[0]


def test_writes_the_generated_module() -> None:
    io = FakeIo()
    assert run_generate(["generate", "--out", "out.py"], io) == EXIT_OK
    assert "support_bot" in io.files["out.py"]
    assert io.logs == ["Wrote out.py"]


def test_check_passes_when_the_committed_client_matches() -> None:
    io = FakeIo(files={"out.py": emit_client(manifest())})
    assert run_generate(["generate", "--check", "--out", "out.py"], io) == EXIT_OK
    assert "up to date" in io.logs[0]


def test_check_fails_when_the_committed_client_is_stale() -> None:
    io = FakeIo(files={"out.py": "# stale\n"})
    assert run_generate(["generate", "--check", "--out", "out.py"], io) == EXIT_FAILED
    assert "out of date" in io.logs[0]


def test_check_fails_when_there_is_no_committed_client_at_all() -> None:
    assert run_generate(["generate", "--check", "--out", "missing.py"], FakeIo()) == EXIT_FAILED


def test_a_collision_fails_the_command_with_the_message_that_names_both() -> None:
    io = FakeIo(source=manifest(agent(slug="my-bot", id="a"), agent(slug="my_bot", id="b")))
    assert run_generate(["generate"], io) == EXIT_FAILED
    assert "my-bot" in io.logs[0]


def test_an_api_failure_fails_the_command_rather_than_writing_a_broken_client() -> None:
    from hiro_ai.errors import AuthError

    class Failing(FakeIo):
        def fetch_manifest(self) -> Any:
            raise AuthError(401, "unauthorized", "That key is not valid.")

    io = Failing()
    assert run_generate(["generate"], io) == EXIT_FAILED
    assert io.logs[0].startswith("That key is not valid.")
    assert "code=unauthorized" in io.logs[0]
    assert io.files == {}


@pytest.mark.parametrize("argv", [["generate"], ["generate", "--check"]])
def test_never_touches_the_network_twice(argv: list[str]) -> None:
    io = FakeIo(files={GENERATED_CLIENT_PATH: emit_client(manifest())})
    run_generate(argv, io)
    assert len(io.logs) == 1
