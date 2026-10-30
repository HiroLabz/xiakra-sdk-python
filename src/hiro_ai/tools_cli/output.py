"""How ``hiro tools`` prints a run, a refusal and the console link.

A local run and a server test run return the same shape (``DevTestRunOut``), so one
renderer serves both and the developer reads the same layout wherever the code ran.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from hiro_ai.errors import HiroError
from hiro_ai.tools_cli.sync import conflict_lines

CONSOLE_ENV = "HIRO_CONSOLE_URL"
DEFAULT_CONSOLE_URL = "https://console.hiro.ai"
API_HOST_PREFIX = "api."
CONSOLE_HOST_PREFIX = "console."
DEV_SPACE_CONSOLE_PATH = "/dev-space"
ISSUES_KEY = "issues"
FINDINGS_KEY = "findings"


def console_url(environ: Mapping[str, str], base_url: str) -> str:
    """The console origin: ``HIRO_CONSOLE_URL``, else ``api.<domain>`` as ``console.<domain>``."""
    configured = environ.get(CONSOLE_ENV, "").strip()
    if configured:
        return configured.rstrip("/")
    parts = urlsplit(base_url)
    host = parts.hostname or ""
    if host.startswith(API_HOST_PREFIX):
        netloc = CONSOLE_HOST_PREFIX + parts.netloc.removeprefix(API_HOST_PREFIX)
        return urlunsplit((parts.scheme, netloc, "", "", ""))
    return DEFAULT_CONSOLE_URL


def console_link(environ: Mapping[str, str], base_url: str, project_id: str) -> str:
    return f"{console_url(environ, base_url)}{DEV_SPACE_CONSOLE_PATH}/{project_id}"


def issue_lines(issues: Any) -> list[str]:
    """``path:line:column: message`` for each manifest or argument issue."""
    lines = []
    for issue in issues or []:
        if not isinstance(issue, Mapping):
            continue
        where = str(issue.get("path") or "")
        for key in ("line", "column"):
            if issue.get(key) is not None:
                where = f"{where}:{issue[key]}"
        lines.append(f"  {where}: {issue.get('message')}")
    return lines


def finding_lines(findings: Any) -> list[str]:
    """``path: reason`` for each field a refused spec got wrong."""
    return [
        f"{finding.get('path')}: {finding.get('reason')}"
        for finding in findings or []
        if isinstance(finding, Mapping)
    ]


def error_lines(error: HiroError) -> list[str]:
    """The server's own message, then whatever its details say about where and why."""
    details = error.details if isinstance(error.details, Mapping) else {}
    lines = [error.message]
    lines += issue_lines(details.get(ISSUES_KEY))
    lines += finding_lines(details.get(FINDINGS_KEY))
    if error.status == 409:
        lines += conflict_lines(details)
    return lines


def _call_line(call: Mapping[str, Any]) -> str:
    outcome = call.get("error_code") or call.get("status")
    extra = " (response cut short)" if call.get("truncated") else ""
    duration = call.get("duration_ms", 0)
    head = f"  {call.get('seq')}. {call.get('method')} {call.get('url')}"
    return f"{head} -> {outcome} in {duration} ms{extra}"


def run_lines(result: Mapping[str, Any]) -> list[str]:
    """A run result: the value or the error, then logs, web requests and timing."""
    lines: list[str] = []
    if result.get("ok"):
        lines.append("Result:")
        lines.append(json.dumps(result.get("result"), indent=2, ensure_ascii=False))
    else:
        error = result.get("error") or {}
        lines.append(f"Failed ({error.get('kind', 'error')}): {error.get('message', '')}")
        if error.get("traceback"):
            lines.append(str(error["traceback"]).rstrip())
    logs = result.get("logs") or []
    if logs:
        lines.append("Logs:")
        lines += [f"  [{line.get('level')}] {line.get('message')}" for line in logs]
    calls = result.get("calls") or []
    if calls:
        lines.append("Web requests:")
        lines += [_call_line(call) for call in calls]
    if result.get("timed_out"):
        lines.append("The run hit the time limit.")
    lines.append(f"Finished in {result.get('duration_ms', 0)} ms.")
    return lines


__all__ = [
    "CONSOLE_ENV",
    "console_link",
    "console_url",
    "error_lines",
    "issue_lines",
    "run_lines",
]
