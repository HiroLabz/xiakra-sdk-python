"""``hiro trace export | import`` against a fake filesystem and a mocked API."""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import respx

from hiro_ai.trace_cli.run import EXIT_FAILED, EXIT_OK, EXIT_USAGE, run_trace
from tools_cli_support import API, FakeIo

AGENT = "11111111-0000-4000-8000-000000000001"
OTHER = "22222222-0000-4000-8000-000000000002"
EXPORT = f"{API}/v1/observability/runs/export"
IMPORT = f"{API}/v1/observability/runs:import"


def _runs(count: int, agent: str = AGENT) -> dict[str, object]:
    return {"runs": [{"id": f"r{i}", "agent_id": agent, "spans": []} for i in range(count)]}


@respx.mock
def test_export_writes_the_document_with_the_filter_and_steps() -> None:
    document = {**_runs(2), "truncated": False}
    respx.get(EXPORT).mock(return_value=httpx.Response(200, json=document))
    io = FakeIo()

    code = run_trace(
        ["trace", "export", "--agent", AGENT, "--filter", "status~is~error", "--steps"]
        + ["--run-id", "a", "--run-id", "b", "--out", "runs.json"],
        io,
    )

    assert code == EXIT_OK, io.output
    assert json.loads(io.files["runs.json"]) == document
    assert "Wrote 2 run(s) to runs.json." in io.output
    query = parse_qs(urlsplit(str(respx.calls[0].request.url)).query)
    assert json.loads(query["filter"][0]) == [{"field": "status", "op": "is", "value": "error"}]
    assert query["include"] == ["steps"] and query["run_ids"] == ["a,b"]


@respx.mock
def test_export_prints_to_the_screen_and_warns_when_truncated() -> None:
    respx.get(EXPORT).mock(return_value=httpx.Response(200, json={**_runs(1), "truncated": True}))
    io = FakeIo(env={**FakeIo().env, "HIRO_AGENT_ID": AGENT})

    assert run_trace(["trace", "export"], io) == EXIT_OK
    assert '"runs"' in io.output and "row limit" in io.output


@respx.mock
def test_import_batches_and_totals_the_answers() -> None:
    route = respx.post(IMPORT).mock(
        side_effect=lambda request: httpx.Response(
            200,
            json={
                "imported": [r["id"] for r in json.loads(request.content)["runs"]][:-1],
                "skipped": [json.loads(request.content)["runs"][-1]["id"]],
                "failed": [],
            },
        )
    )
    io = FakeIo({"a.json": json.dumps(_runs(201))})

    code = run_trace(["trace", "import", "a.json"], io)

    assert code == EXIT_OK, io.output
    assert [len(json.loads(c.request.content)["runs"]) for c in route.calls] == [200, 1]
    assert "Imported 199 run(s), skipped 2 already stored, 0 failed." in io.output


@respx.mock
def test_import_with_agent_moves_every_run_and_failures_exit_nonzero() -> None:
    route = respx.post(IMPORT).mock(
        return_value=httpx.Response(
            200, json={"imported": [], "skipped": [], "failed": [{"run_id": "r0", "reason": "bad"}]}
        )
    )
    io = FakeIo({"a.json": json.dumps(_runs(1, agent=OTHER))})

    code = run_trace(["trace", "import", "a.json", "--agent", AGENT], io)

    assert code == EXIT_FAILED
    assert json.loads(route.calls[0].request.content)["runs"][0]["agent_id"] == AGENT
    assert "r0: bad" in io.output


@respx.mock
def test_an_api_refusal_prints_the_error_and_exits_nonzero() -> None:
    respx.post(IMPORT).mock(
        return_value=httpx.Response(404, json={"error": {"code": "not_found", "message": "No."}})
    )
    io = FakeIo({"a.json": json.dumps(_runs(1))})
    assert run_trace(["trace", "import", "a.json"], io) == EXIT_FAILED
    assert "No." in io.output


@pytest.mark.parametrize(
    "argv",
    [
        ["trace"],
        ["trace", "sideways"],
        ["trace", "import"],
        ["trace", "export", "file.json"],
        ["trace", "export", "--format", "xml"],
        ["trace", "export", "--nope", "x"],
        ["trace", "export", "--agent"],
    ],
)
def test_bad_command_lines_print_usage(argv: list[str]) -> None:
    io = FakeIo()
    assert run_trace(argv, io) == EXIT_USAGE
    assert "hiro trace" in io.output


def test_a_file_that_is_not_an_export_and_a_missing_agent_are_usage_errors() -> None:
    assert run_trace(["trace", "import", "a.json"], FakeIo({"a.json": "[1]"})) == EXIT_USAGE
    assert run_trace(["trace", "import", "nope.json"], FakeIo()) == EXIT_USAGE
    assert run_trace(["trace", "export"], FakeIo()) == EXIT_USAGE
    assert (
        run_trace(["trace", "export", "--agent", AGENT, "--filter", "bad"], FakeIo()) == EXIT_USAGE
    )
    no_key = FakeIo(env={})
    assert run_trace(["trace", "export", "--agent", AGENT], no_key) == EXIT_USAGE
