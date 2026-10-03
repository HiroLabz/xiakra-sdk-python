"""The generated module must be real Python, not a string with the right substrings.

String assertions cannot see the failures that matter: a module that will not import,
an annotation naming a class the emitter never emitted, or a handle typed as something
the runtime never returns. So this writes the emitted source to a temp directory and
then (a) imports it and calls into it against a mocked API, and (b) runs mypy over it
in strict mode against the real SDK.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import httpx
import pytest
import respx

from conftest import (
    AGENT_ID,
    BASE_URL,
    MODULE_NAME,
    SECOND_AGENT_ID,
    agent,
    field,
    import_module,
    manifest,
    run_mypy,
    skip_without_mypy,
    write_module,
)
from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV, PRODUCT_ENV
from hiro_ai.errors import IsolationError
from hiro_ai.generate.emit_client import emit_client
from hiro_ai.types import Manifest

TABLE = {
    "id": "tbl_1",
    "name": "tickets",
    "columns": [
        {"name": "subject", "type": "string", "required": True},
        {"name": "meta", "type": "json", "required": False},
    ],
}

SCHEMA = {
    "name": "reply",
    "fields": [
        field("answer"),
        field("urgency", "enum", required=False, enum_values=["low", "high"]),
        field("tags", repeated=True),
        field("meta", "object", required=False, fields=[field("locale")]),
    ],
}

WORKSPACE: Manifest = manifest(
    agent(id=AGENT_ID, output_schemas=[SCHEMA], default_output_schema="reply", tables=[TABLE]),
    agent(
        id=SECOND_AGENT_ID,
        slug="invoice_reader",
        name="Invoice Reader",
        description=None,
        output_schemas=[],
        default_output_schema=None,
    ),
)


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_KEY_ENV, "hiro_sk_test")
    monkeypatch.setenv(API_BASE_ENV, BASE_URL)
    monkeypatch.setenv(PRODUCT_ENV, "hiro-console")


def _generated() -> Iterator[ModuleType]:
    for path in write_module(emit_client(WORKSPACE)):
        yield import_module(path)


@pytest.fixture
def generated() -> Iterator[ModuleType]:
    yield from _generated()


def test_the_generated_module_imports_and_builds_every_handle(generated: ModuleType) -> None:
    assert generated.support_bot.id == AGENT_ID
    assert generated.support_bot.slug == "support-bot"
    assert generated.invoice_reader.id == SECOND_AGENT_ID
    assert generated.aio.support_bot.id == AGENT_ID


@respx.mock
def test_a_generated_handle_actually_calls_the_api_with_its_own_id(
    generated: ModuleType,
) -> None:
    route = respx.post(f"{BASE_URL}/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"status": "completed", "output": {"answer": "yes"}})
    )
    assert generated.support_bot.ask("hi") == {"answer": "yes"}
    body = json.loads(route.calls[0].request.content.decode())
    assert body["agent_id"] == AGENT_ID
    assert body["product"] == "acme-app"
    assert body["output_schema"] == "reply"
    assert "support-bot" not in route.calls[0].request.content.decode()


@respx.mock
def test_a_generated_handle_reaches_its_own_tables(generated: ModuleType) -> None:
    route = respx.post(f"{BASE_URL}/v1/agents/{AGENT_ID}/tables/tbl_1/rows").mock(
        return_value=httpx.Response(200, json={"id": "row_1"})
    )
    generated.support_bot.tables.rows("tbl_1").insert({"subject": "Damaged"})
    assert route.called


def test_the_generated_module_declares_the_types_its_annotations_name(
    generated: ModuleType,
) -> None:
    for name in ("SupportBotReply", "SupportBotReplyMeta", "SupportBotTicketsRow"):
        assert hasattr(generated, name), name
    assert set(generated.SupportBotReply.__required_keys__) == {"answer", "tags"}
    assert set(generated.SupportBotReply.__optional_keys__) == {"urgency", "meta"}


@respx.mock
async def test_the_generated_async_handle_awaits(generated: ModuleType) -> None:
    respx.post(f"{BASE_URL}/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"status": "completed", "output": {"answer": "yes"}})
    )
    assert await generated.aio.support_bot.ask("hi") == {"answer": "yes"}


@pytest.mark.parametrize("source_manifest", [WORKSPACE, {**WORKSPACE, "agents": []}])
def test_the_generated_module_type_checks_in_strict_mode(source_manifest: Manifest) -> None:
    skip_without_mypy()
    for path in write_module(emit_client(source_manifest)):
        result = run_mypy(path.parent, path)
        assert result.returncode == 0, result.stdout + result.stderr


CALL_SITE = f'''
from {MODULE_NAME} import support_bot

answer = support_bot.ask("hi")
assert answer is not None
reveal_type(answer["answer"])
support_bot.tables.rows("tbl_1").insert({{"subject": "x"}})
'''

PAUSED_RUN = f'''
from {MODULE_NAME} import support_bot

answer = support_bot.ask("hi")
print(answer["answer"])
'''


def test_the_output_type_flows_into_a_call_site() -> None:
    """The point of generating: ``ask()`` is typed by that agent's own schema."""
    skip_without_mypy()
    for path in write_module(emit_client(WORKSPACE)):
        call_site = path.parent / "call_site.py"
        call_site.write_text(CALL_SITE, encoding="utf-8")
        result = run_mypy(path.parent, path, call_site)
        revealed = [line for line in result.stdout.splitlines() if "Revealed type" in line]
        assert revealed and revealed[0].endswith(('"str"', '"builtins.str"')), result.stdout


def test_reading_the_output_of_a_paused_run_is_a_type_error() -> None:
    """I10: ``output`` is null for ``needs_input`` and ``blocked``, both normal outcomes."""
    skip_without_mypy()
    for path in write_module(emit_client(WORKSPACE)):
        call_site = path.parent / "paused.py"
        call_site.write_text(PAUSED_RUN, encoding="utf-8")
        result = run_mypy(path.parent, path, call_site)
        assert result.returncode != 0
        assert "None" in result.stdout


BAD_KEY = f'''
from {MODULE_NAME} import support_bot

answer = support_bot.ask("hi")
assert answer is not None
print(answer["typo"])
'''


def test_a_key_the_schema_does_not_declare_is_a_type_error() -> None:
    """The guarantee that makes the generated client worth committing."""
    skip_without_mypy()
    for path in write_module(emit_client(WORKSPACE)):
        call_site = path.parent / "bad_key.py"
        call_site.write_text(BAD_KEY, encoding="utf-8")
        result = run_mypy(path.parent, path, call_site)
        assert result.returncode != 0
        assert "typo" in result.stdout


def test_the_emitted_source_carries_the_id_and_never_resolves_by_slug() -> None:
    source = emit_client(WORKSPACE)
    assert f'id="{AGENT_ID}"' in source
    handle = "support_bot: Agent[SupportBotReply] = Agent(SUPPORT_BOT_IDENTITY, client.config)"
    assert handle in source


def test_the_generator_is_deterministic() -> None:
    assert emit_client(WORKSPACE) == emit_client(WORKSPACE)


def test_a_hostile_slug_still_produces_importable_python() -> None:
    hostile = manifest(
        agent(id=AGENT_ID, slug="2fa-helper", name="2FA Helper"),
        agent(id=SECOND_AGENT_ID, slug="class", name="Class Agent"),
    )
    for path in write_module(emit_client(hostile)):
        module = import_module(path)
        assert module.agent_2fa_helper.id == AGENT_ID
        assert module.class_agent.id == SECOND_AGENT_ID


ISOLATED_SLUG = "per-customer"
ISOLATED_NAME = "per_customer"


def _workspace(**overrides: Any) -> Manifest:
    return manifest(
        agent(
            id=AGENT_ID,
            slug=ISOLATED_SLUG,
            name="Per Customer",
            description=None,
            output_schemas=[],
            default_output_schema=None,
            **overrides,
        )
    )


ISOLATED_WORKSPACE = _workspace(isolation_mode="isolated")
SHARED_WORKSPACE = _workspace(isolation_mode="shared")
LEGACY_WORKSPACE = _workspace()
"""An older API served no ``isolation_mode`` at all; those agents are shared."""


def _call_site(options: str) -> str:
    """One sync and one async call, so both emitted handles are type-checked."""
    return (
        f"from {MODULE_NAME} import aio, {ISOLATED_NAME}\n\n"
        f'{ISOLATED_NAME}.ask("hi"{options})\n\n\n'
        "async def main() -> None:\n"
        f'    await aio.{ISOLATED_NAME}.ask("hi"{options})\n'
    )


def _typecheck(source: Manifest, options: str) -> subprocess.CompletedProcess[str]:
    for path in write_module(emit_client(source)):
        call_site = path.parent / "call_site.py"
        call_site.write_text(_call_site(options), encoding="utf-8")
        return run_mypy(path.parent, path, call_site)
    raise AssertionError("the emitter produced nothing to check")


def test_an_isolated_handle_does_not_type_check_without_the_end_user() -> None:
    """The guarantee: forgetting one argument cannot silently pool a developer's customers."""
    skip_without_mypy()
    result = _typecheck(ISOLATED_WORKSPACE, "")
    assert result.returncode != 0, result.stdout
    assert "user" in result.stdout


def test_an_isolated_handle_type_checks_once_the_end_user_is_named() -> None:
    skip_without_mypy()
    result = _typecheck(ISOLATED_WORKSPACE, ', user="cust_1"')
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("source", [SHARED_WORKSPACE, LEGACY_WORKSPACE])
def test_a_shared_handle_still_type_checks_without_an_end_user(source: Manifest) -> None:
    """No regression for the company-chatbot shape, which has no end user to name."""
    skip_without_mypy()
    result = _typecheck(source, "")
    assert result.returncode == 0, result.stdout + result.stderr


@respx.mock
def test_a_generated_isolated_handle_refuses_the_call_before_it_reaches_the_wire() -> None:
    """Belt and braces: an untyped call site must not pool data either."""
    route = respx.post(f"{BASE_URL}/v1/agent/invoke").mock(
        return_value=httpx.Response(200, json={"status": "completed", "output": {}})
    )
    for path in write_module(emit_client(ISOLATED_WORKSPACE)):
        module = import_module(path)

        with pytest.raises(IsolationError) as caught:
            module.per_customer.ask("hi")

        assert ISOLATED_SLUG in str(caught.value)
        assert "user" in str(caught.value)
        assert not route.called
        module.per_customer.ask("hi", user="cust_1")
        assert route.called


def test_the_cli_writes_a_module_that_imports(tmp_path: pathlib.Path) -> None:
    from hiro_ai.cli import main

    out = tmp_path / "hiro_generated.py"
    with respx.mock(base_url=BASE_URL) as mock:
        mock.get("/v1/sdk/manifest").mock(
            return_value=httpx.Response(200, json=dict(WORKSPACE))
        )
        assert main(["generate", "--out", str(out)]) == 0
        assert main(["generate", "--check", "--out", str(out)]) == 0
    module: Any = import_module(out)
    assert module.support_bot.id == AGENT_ID
