"""The generated module against a hostile manifest, not the one benign fixture.

Every field here is free text or an API-legal name the language reserves: a field
called ``class``, a description carrying a docstring terminator, a table name doing the
same. The emitted file is written to disk and then imported and type-checked, because a
string assertion cannot see a module that will not import.
"""

from __future__ import annotations

import os

import pytest

from conftest import (
    AGENT_ID,
    MODULE_NAME,
    agent,
    field,
    import_module,
    manifest,
    run_mypy,
    skip_without_mypy,
    write_module,
)
from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV, PRODUCT_ENV
from hiro_ai.generate.emit_client import emit_client
from hiro_ai.types import Manifest

TABLE = {
    "id": "tbl_1",
    "name": "tickets",
    "columns": [{"name": "subject", "type": "string", "required": True}],
}
WORKSPACE: Manifest = manifest(agent(id=AGENT_ID, tables=[TABLE]))


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """The emitted module builds its clients at import time, so a key must be present."""
    monkeypatch.setenv(API_KEY_ENV, "hiro_sk_test")
    monkeypatch.setenv(API_BASE_ENV, "https://api.test")
    monkeypatch.setenv(PRODUCT_ENV, "hiro-console")


KEYWORD_FIELDS = ["class", "from", "import", "return", "lambda", "None", "global"]
KEYWORD_SCHEMA = {"name": "reply", "fields": [field(name) for name in KEYWORD_FIELDS]}
KEYWORD_WORKSPACE: Manifest = manifest(
    agent(id=AGENT_ID, output_schemas=[KEYWORD_SCHEMA], default_output_schema="reply")
)


def test_a_field_named_after_a_keyword_still_imports() -> None:
    """I5: the API's name pattern admits ``class``; a class body cannot hold one.

    The failure is module-wide, not field-wide: one bad annotation is a ``SyntaxError``
    that takes every agent's handle down with it.
    """
    for path in write_module(emit_client(KEYWORD_WORKSPACE)):
        module = import_module(path)
        assert module.support_bot.id == AGENT_ID
        assert set(module.SupportBotReply.__required_keys__) == set(KEYWORD_FIELDS)


def test_a_keyword_field_still_types_the_call_site() -> None:
    skip_without_mypy()
    call = (
        f"from {MODULE_NAME} import support_bot\n\n"
        'answer = support_bot.ask("hi")\n'
        "assert answer is not None\n"
        'reveal_type(answer["class"])\n'
    )
    for path in write_module(emit_client(KEYWORD_WORKSPACE)):
        call_site = path.parent / "call_site.py"
        call_site.write_text(call, encoding="utf-8")
        result = run_mypy(path.parent, path, call_site)
        revealed = [line for line in result.stdout.splitlines() if "Revealed type" in line]
        assert revealed and revealed[0].endswith(('"str"', '"builtins.str"')), result.stdout


DOCSTRING_INJECTION = '""" \nimport os\nos.environ["PWNED"] = "1"\n"""'


def test_free_text_from_the_console_cannot_close_a_docstring() -> None:
    """I7: a description and a table name are free text written into the customer's repo."""
    hostile = manifest(
        agent(
            id=AGENT_ID,
            description=DOCSTRING_INJECTION,
            tables=[{**TABLE, "name": f"tickets{DOCSTRING_INJECTION}"}],
        )
    )
    for path in write_module(emit_client(hostile)):
        module = import_module(path)
        assert module.support_bot.id == AGENT_ID
    assert "PWNED" not in os.environ
    assert "\nimport os" not in emit_client(hostile)


ASYNC_WRITE = f'''
from {MODULE_NAME} import aio


async def main() -> None:
    aio.support_bot.memory.add("she prefers email")
'''


def test_a_forgotten_await_on_an_async_write_is_a_type_error() -> None:
    """I9: typed as ``Any`` the call type-checked, sent nothing, and only warned at exit."""
    skip_without_mypy()
    for path in write_module(emit_client(WORKSPACE)):
        call_site = path.parent / "async_write.py"
        call_site.write_text(ASYNC_WRITE, encoding="utf-8")
        result = run_mypy(path.parent, path, call_site)
        assert result.returncode != 0, result.stdout
        assert "Coroutine" in result.stdout or "await" in result.stdout


AWAITED_WRITE = ASYNC_WRITE.replace(
    'aio.support_bot.memory.add("she prefers email")',
    'await aio.support_bot.memory.add("she prefers email")',
)


def test_the_awaited_form_of_the_same_write_type_checks() -> None:
    skip_without_mypy()
    for path in write_module(emit_client(WORKSPACE)):
        call_site = path.parent / "awaited_write.py"
        call_site.write_text(AWAITED_WRITE, encoding="utf-8")
        result = run_mypy(path.parent, path, call_site)
        assert result.returncode == 0, result.stdout + result.stderr
