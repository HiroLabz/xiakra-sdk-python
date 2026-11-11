"""The smoke span: one run with one step, sent through the same code path an app uses."""

from __future__ import annotations

import importlib.util

from hiro_ai.healthcheck_cli.protocol import SmokeResult

NEEDS_EXTRA = 'Install the observe extra to send a smoke span: pip install "hiro-ai[observe]".'
NOT_STARTED = "tracing did not start; see the warning above."
SMOKE_TAGS = ("healthcheck",)
RUN_NAME = "hiro healthcheck"
STEP_NAME = "smoke"
FLUSH_MS = 10_000


def send_smoke_span(api_key: str, base_url: str) -> SmokeResult:
    """Trace one run, flush, and report what the server took."""
    if importlib.util.find_spec("opentelemetry") is None:
        return SmokeResult(False, NEEDS_EXTRA)
    from hiro_ai import observe

    if not observe.init(api_key=api_key, base_url=base_url, service_name="hiro-healthcheck"):
        return SmokeResult(False, NOT_STARTED)
    with observe.trace(RUN_NAME), observe.step(STEP_NAME, kind="tool", tags=SMOKE_TAGS):
        pass
    report = observe.flush(FLUSH_MS)
    if report.ok and report.exported:
        return SmokeResult(True, f"{report.exported} span(s) accepted. Look for the run in Logs.")
    if report.rejection:
        return SmokeResult(False, f"the server rejected the span: {report.rejection}")
    return SmokeResult(False, f"{report.dropped} dropped, timed out: {report.timed_out}")
