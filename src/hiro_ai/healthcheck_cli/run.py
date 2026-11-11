"""``hiro healthcheck``: is this machine ready to send traces, and does one arrive?

Five checks, each on its own line, none of which prints the key: the key and where it came
from, the base URL, whether the trace endpoint accepts it, whether prompts and replies are
sent or kept local, and (unless ``--no-smoke``) one real run with one step through the same
path your app uses. The first line that fails says what to change. Exit 0 when nothing
failed, 1 when something did, 2 for a bad command line.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from hiro_ai.agents_cli.codes import EXIT_FAILED, EXIT_OK, EXIT_USAGE
from hiro_ai.base_url import MissingBaseUrlError
from hiro_ai.healthcheck_cli.protocol import HealthIo
from hiro_ai.observe._config import (
    ENV_FILE_NAME,
    OBSERVE_DISABLED_ENV,
    OBSERVE_KEY_ENV,
    OTLP_TRACES_PATH,
    ObserveSettings,
    UnsupportedBaseURLError,
    disabled_by_environment,
    read_env_file,
    resolve_settings,
)

HEALTHCHECK = "healthcheck"
USAGE = (
    "usage: hiro healthcheck [--no-smoke] [--timeout SECONDS]\n"
    "  Checks the trace key, the base URL, the trace endpoint and content capture, then sends\n"
    "  one smoke run. Reads HIRO_OBSERVE_KEY and HIRO_API_BASE from the environment or .env."
)
NO_SMOKE = "--no-smoke"
TIMEOUT = "--timeout"
DEFAULT_TIMEOUT_S = 10.0
OK, WARN, FAIL = "ok  ", "warn", "FAIL"
EMPTY_EXPORT: dict[str, list[object]] = {"resourceSpans": []}
UNAUTHORIZED = (401, 403)

__all__ = ["EXIT_FAILED", "EXIT_OK", "EXIT_USAGE", "HEALTHCHECK", "USAGE", "run_healthcheck"]


class Finding(NamedTuple):
    level: str
    topic: str
    detail: str


def _key_source(io: HealthIo, folder: Path) -> str:
    if io.environ().get(OBSERVE_KEY_ENV, "").strip():
        return f"the {OBSERVE_KEY_ENV} variable"
    if read_env_file(folder / ENV_FILE_NAME).get(OBSERVE_KEY_ENV):
        return f"{ENV_FILE_NAME} in {folder}"
    return ""


def _settings(io: HealthIo) -> tuple[ObserveSettings | None, list[Finding]]:
    folder = Path(io.cwd())
    try:
        settings = resolve_settings(
            io.environ(),
            api_key=None,
            base_url=None,
            service_name=None,
            capture_content=True,
            env_file=folder / ENV_FILE_NAME,
        )
    except MissingBaseUrlError as exc:
        return None, [Finding(FAIL, "Base URL", str(exc))]
    except UnsupportedBaseURLError:
        return None, [
            Finding(FAIL, "Base URL", "HIRO_API_BASE must be an http(s) URL with a host.")
        ]
    if settings is None:
        hint = (
            f"Set {OBSERVE_KEY_ENV} in the environment or in {ENV_FILE_NAME} "
            f"in {folder} (the connected agent's page shows the key)."
        )
        return None, [Finding(FAIL, "Key", hint)]
    source = _key_source(io, folder)
    return settings, [
        Finding(OK, "Key", f"found in {source}"),
        Finding(OK, "Base URL", settings.endpoint.removesuffix(OTLP_TRACES_PATH)),
    ]


def _endpoint(io: HealthIo, settings: ObserveSettings, timeout: float) -> Finding:
    try:
        reply = io.post_json(settings.endpoint, settings.headers, EMPTY_EXPORT, timeout)
    except OSError as exc:
        return Finding(FAIL, "Trace endpoint", f"could not reach {settings.endpoint}: {exc}")
    if reply.status in UNAUTHORIZED:
        return Finding(FAIL, "Trace endpoint", "reached, but it refused the key. Copy it again.")
    if reply.status >= 300:
        return Finding(FAIL, "Trace endpoint", f"answered HTTP {reply.status}.")
    return Finding(OK, "Trace endpoint", "accepts your key")


def _capture(io: HealthIo, settings: ObserveSettings) -> Finding:
    if disabled_by_environment(io.environ()):
        return Finding(WARN, "Capture", f"{OBSERVE_DISABLED_ENV} is set, so nothing is sent.")
    if settings.capture_content:
        return Finding(
            OK,
            "Capture",
            "prompts, replies and tool payloads are sent. "
            "Call init(capture_content=False) to keep them local.",
        )
    return Finding(OK, "Capture", "prompts and replies stay in your process")


def _parse(argv: list[str]) -> tuple[bool, float]:
    smoke, timeout, index = True, DEFAULT_TIMEOUT_S, 1
    while index < len(argv):
        token = argv[index]
        if token == NO_SMOKE:
            smoke = False
        elif token == TIMEOUT and index + 1 < len(argv):
            index += 1
            try:
                timeout = float(argv[index])
            except ValueError:
                raise ValueError(f"--timeout must be a number of seconds.\n{USAGE}") from None
            if timeout <= 0:
                raise ValueError(f"--timeout must be a number of seconds.\n{USAGE}")
        else:
            raise ValueError(f"hiro healthcheck does not take {token}.\n{USAGE}")
        index += 1
    return smoke, timeout


def run_healthcheck(argv: list[str], io: HealthIo) -> int:
    """Run ``hiro healthcheck``; returns the exit code."""
    try:
        smoke, timeout = _parse(argv)
    except ValueError as exc:
        io.log(str(exc))
        return EXIT_USAGE
    settings, findings = _settings(io)
    if settings is not None:
        findings.append(_endpoint(io, settings, timeout))
        findings.append(_capture(io, settings))
        reachable = findings[-2].level == OK
        if smoke and reachable and not disabled_by_environment(io.environ()):
            base = settings.endpoint.removesuffix(OTLP_TRACES_PATH)
            result = io.smoke_span(settings.api_key, base)
            findings.append(Finding(OK if result.ok else FAIL, "Smoke span", result.detail))
        elif smoke:
            findings.append(Finding(WARN, "Smoke span", "skipped"))
    for finding in findings:
        io.log(f"{finding.level} {finding.topic}: {finding.detail}")
    return EXIT_FAILED if any(finding.level == FAIL for finding in findings) else EXIT_OK
