"""What ``hiro test run`` reports: console lines, JUnit XML and CTRF JSON.

A test is one JUnit testcase and one CTRF test. ``flaky`` passes (it reached ``must_pass``,
as the console's status rule says) and is marked flaky in CTRF; ``fail`` is a failure;
``error`` (the run could not finish) is a JUnit error and a CTRF ``other``.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

PASSING = {"pass", "flaky"}
SYMBOL = {"pass": "PASS ", "flaky": "FLAKY", "fail": "FAIL ", "error": "ERROR"}
CTRF_STATUS = {"pass": "passed", "flaky": "passed", "fail": "failed", "error": "other"}
TOOL_NAME = "hiro test"
REPORT_FORMAT = "CTRF"
SPEC_VERSION = "0.0.0"
SUITE_NAME = "hiro agent tests"
MS = 1000


@dataclass(frozen=True)
class Outcome:
    """One test file's result: the finished run, or why it never ran."""

    name: str
    path: str
    run: Mapping[str, Any] | None = None
    problem: str | None = None

    @property
    def status(self) -> str:
        if self.run is None:
            return "error"
        return str(self.run.get("status") or "error")

    @property
    def passed(self) -> bool:
        return self.status in PASSING

    @property
    def duration_ms(self) -> int:
        return int((self.run or {}).get("duration_ms") or 0)


def _trial_lines(run: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    for trial in run.get("trials") or []:
        if trial.get("status") == "pass":
            continue
        lines.append(f"    run {trial['n']}: {trial['status']}")
        if trial.get("error"):
            lines.append(f"      {trial['error']}")
        for check in trial.get("checks") or []:
            if check.get("status") == "fail":
                lines.append(f"      x {check['kind']}: {check['reason']}")
    return lines


def _skipped_lines(run: Mapping[str, Any]) -> list[str]:
    """Each check that was not judged, once, so a pass never hides what went unchecked."""
    seen: dict[tuple[str, str], None] = {}
    for trial in run.get("trials") or []:
        for check in trial.get("checks") or []:
            if check.get("status") == "skip":
                seen[(str(check["kind"]), str(check["reason"]))] = None
    return [f"    - {kind} not checked: {reason}" for kind, reason in seen]


def console_lines(outcomes: Sequence[Outcome], run_url: str | None = None) -> list[str]:
    lines: list[str] = []
    for outcome in outcomes:
        run = outcome.run or {}
        tally = f"{run.get('passed', 0)}/{run.get('total', 0)} runs passed" if run else ""
        lines.append(f"{SYMBOL.get(outcome.status, 'ERROR')} {outcome.name}  {tally}".rstrip())
        if outcome.problem or run.get("error"):
            lines.append(f"    {outcome.problem or run.get('error')}")
        lines += _trial_lines(run)
        lines += _skipped_lines(run)
    passed = sum(outcome.passed for outcome in outcomes)
    lines.append(f"{passed} of {len(outcomes)} tests passed.")
    if run_url:
        lines.append(f"See every run in the console: {run_url}")
    return lines


def _detail(outcome: Outcome) -> str:
    return "\n".join([outcome.problem or "", *_trial_lines(outcome.run or {})]).strip()


def junit_xml(outcomes: Sequence[Outcome]) -> str:
    failures = sum(o.status == "fail" for o in outcomes)
    errors = sum(o.status == "error" for o in outcomes)
    suite = ET.Element(
        "testsuite",
        name=SUITE_NAME,
        tests=str(len(outcomes)),
        failures=str(failures),
        errors=str(errors),
        time=f"{sum(o.duration_ms for o in outcomes) / MS:.3f}",
    )
    for outcome in outcomes:
        case = ET.SubElement(
            suite,
            "testcase",
            classname=outcome.path,
            name=outcome.name,
            time=f"{outcome.duration_ms / MS:.3f}",
        )
        if outcome.status == "fail":
            ET.SubElement(case, "failure", message="The test failed.").text = _detail(outcome)
        elif outcome.status == "error":
            message = outcome.problem or str((outcome.run or {}).get("error") or "Run error.")
            ET.SubElement(case, "error", message=message).text = _detail(outcome)
        elif outcome.status == "flaky":
            ET.SubElement(case, "system-out").text = "Flaky: " + _detail(outcome)
    return str(ET.tostring(suite, encoding="unicode", xml_declaration=True))


def ctrf_json(outcomes: Sequence[Outcome], started_ms: int, stopped_ms: int) -> str:
    statuses = [CTRF_STATUS.get(o.status, "other") for o in outcomes]
    tests = [
        {
            "name": outcome.name,
            "status": status,
            "duration": outcome.duration_ms,
            "filePath": outcome.path,
            "flaky": outcome.status == "flaky",
            "retries": max(0, int((outcome.run or {}).get("total") or 1) - 1),
            "message": _detail(outcome) or None,
            "extra": {"run_id": (outcome.run or {}).get("id")},
        }
        for outcome, status in zip(outcomes, statuses, strict=True)
    ]
    summary = {
        "tests": len(outcomes),
        "passed": statuses.count("passed"),
        "failed": statuses.count("failed"),
        "pending": 0,
        "skipped": 0,
        "other": statuses.count("other"),
        "start": started_ms,
        "stop": stopped_ms,
    }
    report = {
        "reportFormat": REPORT_FORMAT,
        "specVersion": SPEC_VERSION,
        "results": {"tool": {"name": TOOL_NAME}, "summary": summary, "tests": tests},
    }
    return json.dumps(report, indent=2)
