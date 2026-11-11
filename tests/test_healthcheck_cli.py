"""``hiro healthcheck``: each check, with the network and the smoke span faked."""

from __future__ import annotations

from typing import Any

import pytest

from hiro_ai.healthcheck_cli.protocol import SmokeResult
from hiro_ai.healthcheck_cli.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, run_healthcheck
from hiro_ai.test_cli.protocol import HttpReply

KEY = "hiro_sk_observe_secret"
BASE = "https://api.test"


class HealthFake:
    def __init__(
        self, env: dict[str, str] | None = None, status: int = 200, cwd: str = "."
    ) -> None:
        self.env = {"HIRO_OBSERVE_KEY": KEY, "HIRO_API_BASE": BASE} if env is None else env
        self.status = status
        self.folder = cwd
        self.lines: list[str] = []
        self.posts: list[tuple[str, dict[str, str], Any]] = []
        self.smoked: list[tuple[str, str]] = []
        self.smoke = SmokeResult(True, "1 span(s) accepted.")
        self.unreachable = False

    def environ(self) -> dict[str, str]:
        return dict(self.env)

    def log(self, message: str) -> None:
        self.lines.append(message)

    def cwd(self) -> str:
        return self.folder

    def post_json(self, url: str, headers: dict[str, str], body: Any, timeout: float) -> HttpReply:
        self.posts.append((url, headers, body))
        if self.unreachable:
            raise OSError("connection refused")
        return HttpReply(self.status, {})

    def smoke_span(self, api_key: str, base_url: str) -> SmokeResult:
        self.smoked.append((api_key, base_url))
        return self.smoke

    @property
    def output(self) -> str:
        return "\n".join(self.lines)


def test_a_healthy_setup_passes_every_check_and_never_prints_the_key() -> None:
    io = HealthFake()

    assert run_healthcheck(["healthcheck"], io) == EXIT_OK, io.output
    for topic in ("Key", "Base URL", "Trace endpoint", "Capture", "Smoke span"):
        assert f"{topic}:" in io.output
    assert KEY not in io.output
    assert io.posts[0][0] == f"{BASE}/v1/otlp/v1/traces"
    assert io.smoked == [(KEY, BASE)]


def test_a_missing_key_says_where_to_put_it(tmp_path) -> None:
    io = HealthFake(env={"HIRO_API_BASE": BASE}, cwd=str(tmp_path))

    assert run_healthcheck(["healthcheck"], io) == EXIT_FAILED
    assert "FAIL Key" in io.output and "HIRO_OBSERVE_KEY" in io.output
    assert io.posts == [] and io.smoked == []


def test_the_key_can_come_from_the_env_file(tmp_path) -> None:
    (tmp_path / ".env").write_text(f"HIRO_OBSERVE_KEY={KEY}\nHIRO_API_BASE={BASE}\n")
    io = HealthFake(env={}, cwd=str(tmp_path))

    assert run_healthcheck(["healthcheck", "--no-smoke"], io) == EXIT_OK, io.output
    assert ".env" in io.output and io.smoked == []


def test_a_missing_base_url_and_a_bad_one_fail_before_any_request(tmp_path) -> None:
    missing = HealthFake(env={"HIRO_OBSERVE_KEY": KEY}, cwd=str(tmp_path))
    assert run_healthcheck(["healthcheck"], missing) == EXIT_FAILED
    assert "FAIL Base URL" in missing.output
    bad = HealthFake(env={"HIRO_OBSERVE_KEY": KEY, "HIRO_API_BASE": "ftp://x"}, cwd=str(tmp_path))
    assert run_healthcheck(["healthcheck"], bad) == EXIT_FAILED
    assert "http(s)" in bad.output and bad.posts == []


@pytest.mark.parametrize(("status", "words"), [(401, "refused the key"), (500, "HTTP 500")])
def test_an_endpoint_that_refuses_fails_and_skips_the_smoke_span(status: int, words: str) -> None:
    io = HealthFake(status=status)

    assert run_healthcheck(["healthcheck"], io) == EXIT_FAILED
    assert words in io.output and "skipped" in io.output and io.smoked == []


def test_an_unreachable_endpoint_is_reported() -> None:
    io = HealthFake()
    io.unreachable = True
    assert run_healthcheck(["healthcheck"], io) == EXIT_FAILED
    assert "could not reach" in io.output


def test_a_failed_smoke_span_fails_the_check() -> None:
    io = HealthFake()
    io.smoke = SmokeResult(False, "the server rejected the span: bad")
    assert run_healthcheck(["healthcheck"], io) == EXIT_FAILED
    assert "FAIL Smoke span: the server rejected" in io.output


def test_disabled_tracing_warns_and_skips_the_smoke_span() -> None:
    io = HealthFake(
        env={"HIRO_OBSERVE_KEY": KEY, "HIRO_API_BASE": BASE, "HIRO_OBSERVE_DISABLED": "1"}
    )
    assert run_healthcheck(["healthcheck"], io) == EXIT_OK
    assert "warn Capture" in io.output and io.smoked == []


@pytest.mark.parametrize("argv", [["healthcheck", "--loud"], ["healthcheck", "--timeout", "x"]])
def test_bad_arguments_print_usage(argv: list[str]) -> None:
    io = HealthFake()
    assert run_healthcheck(argv, io) == EXIT_USAGE
    assert "usage: hiro healthcheck" in io.output
