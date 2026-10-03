"""Two agents must never end up sharing one generated type.

Pascal-casing throws away the boundary between a slug and a schema name, so ``support``
with ``bot-reply`` and ``support-bot`` with ``reply`` both ask to be called
``SupportBotReply``. The module that comes out still imports and still lints, and mypy
says only ``no-redef`` — which understates it. The damage is that one agent's handle is
annotated with the other agent's shape: a call site reads a response against a schema
that agent never returns, and the field is missing at runtime with nothing failing where
the mistake was made.

So these tests check the emitted artifact the way the other round-trip tests do — mypy
in strict mode over the real file, and the real module imported — and assert the two
agents come out with *different* types, not merely that the module parses.
"""

from __future__ import annotations

import subprocess
from typing import Any

import pytest

from conftest import (
    AGENT_ID,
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
from hiro_ai.generate.emit_client import emit_client
from hiro_ai.types import Manifest

FIRST_SLUG = "support"
SECOND_SLUG = "support-bot"
FIRST_KEY = "answer"
SECOND_KEY = "ticket_id"

COLLIDING: Manifest = manifest(
    agent(
        id=AGENT_ID,
        slug=FIRST_SLUG,
        name="Support",
        output_schemas=[{"name": "bot-reply", "fields": [field(FIRST_KEY)]}],
        default_output_schema="bot-reply",
    ),
    agent(
        id=SECOND_AGENT_ID,
        slug=SECOND_SLUG,
        name="Support Bot",
        output_schemas=[{"name": "reply", "fields": [field(SECOND_KEY)]}],
        default_output_schema="reply",
    ),
)


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """The emitted module builds its clients at import time, so a key must be present."""
    monkeypatch.setenv(API_KEY_ENV, "hiro_sk_test")
    monkeypatch.setenv(API_BASE_ENV, "https://api.test")
    monkeypatch.setenv(PRODUCT_ENV, "hiro-console")


def _typecheck(source: Manifest, call_site: str) -> subprocess.CompletedProcess[str]:
    for path in write_module(emit_client(source)):
        extra = path.parent / "call_site.py"
        extra.write_text(call_site, encoding="utf-8")
        return run_mypy(path.parent, path, extra)
    raise AssertionError("the emitter produced nothing to check")


def _call_site(first_key: str, second_key: str) -> str:
    """One read against each handle, so both annotations are exercised."""
    return (
        f"from {MODULE_NAME} import support, support_bot\n\n"
        f'first = support.ask("hi")\n'
        f"assert first is not None\n"
        f'print(first["{first_key}"])\n\n'
        f'second = support_bot.ask("hi")\n'
        f"assert second is not None\n"
        f'print(second["{second_key}"])\n'
    )


def test_two_agents_that_pascal_case_alike_do_not_share_one_class() -> None:
    """The emitted names, before any checker gets a say."""
    source = emit_client(COLLIDING)
    handles = ("support:", "support_bot:")
    annotations = [line for line in source.splitlines() if line.startswith(handles)]
    assert len(annotations) == 2, source
    assert annotations[0].split("[")[1] != annotations[1].split("[")[1], annotations


def test_each_agent_is_typed_by_its_own_schema() -> None:
    """The failure this exists to catch: reading a key the *other* agent declares.

    Against an emitter that lets the two names collide this reports ``no-redef`` and a
    missing key, because both handles resolve to whichever class mypy bound first.
    """
    skip_without_mypy()
    result = _typecheck(COLLIDING, _call_site(FIRST_KEY, SECOND_KEY))
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("first_key", "second_key", "foreign"),
    [(SECOND_KEY, SECOND_KEY, SECOND_KEY), (FIRST_KEY, FIRST_KEY, FIRST_KEY)],
    ids=["first agent read as the second", "second agent read as the first"],
)
def test_neither_agent_can_be_read_with_the_others_schema(
    first_key: str, second_key: str, foreign: str
) -> None:
    """The other half, and the one a shared class silently allows.

    The rejection has to name the foreign key: an emitter that collides the two classes
    also fails here, but only on ``no-redef``, while the wrong read goes through.
    """
    skip_without_mypy()
    result = _typecheck(COLLIDING, _call_site(first_key, second_key))
    assert result.returncode != 0, result.stdout
    assert foreign in result.stdout, result.stdout


def test_the_imported_module_binds_two_distinct_shapes() -> None:
    """Runtime agrees with the checker: the later class does not overwrite the earlier."""
    for path in write_module(emit_client(COLLIDING)):
        module: Any = import_module(path)
        first = module.__annotations__[FIRST_SLUG].__args__[0]
        second = module.__annotations__["support_bot"].__args__[0]
        assert first is not second
        assert set(first.__annotations__) == {FIRST_KEY}
        assert set(second.__annotations__) == {SECOND_KEY}


def _classes(source: str) -> list[str]:
    return [
        line.removeprefix("class ").split("(")[0]
        for line in source.splitlines()
        if line.startswith("class ") and line.endswith("(TypedDict):")
    ]


def _table(name: str, column: str, table_id: str = "tbl_1") -> dict[str, Any]:
    return {
        "id": table_id,
        "name": name,
        "columns": [{"name": column, "type": "string", "required": True}],
    }


NESTED = field("meta", "object", fields=[field("locale")])

SHAPES: dict[str, Manifest] = {
    "two tables of one agent that pascal-case alike": manifest(
        agent(
            id=AGENT_ID,
            slug="s",
            output_schemas=[],
            default_output_schema=None,
            tables=[_table("foo-bar", "a"), _table("foo_bar", "b", "tbl_2")],
        )
    ),
    "a row type against a schema named for the same row": manifest(
        agent(
            id=AGENT_ID,
            slug="s",
            output_schemas=[{"name": "tickets-row", "fields": [field("x")]}],
            default_output_schema="tickets-row",
            tables=[_table("tickets", "a")],
        )
    ),
    "a nested object against another agent's whole schema": manifest(
        agent(
            id=AGENT_ID,
            slug="s",
            output_schemas=[{"name": "reply", "fields": [NESTED]}],
            default_output_schema="reply",
        ),
        agent(
            id=SECOND_AGENT_ID,
            slug="s-reply",
            output_schemas=[{"name": "meta", "fields": [field("other")]}],
            default_output_schema="meta",
        ),
    ),
    "a nested object against a deeper nest of its own sibling": manifest(
        agent(
            id=AGENT_ID,
            slug="s",
            output_schemas=[
                {
                    "name": "r",
                    "fields": [
                        field("meta", "object", fields=[field("x", "object", fields=[field("q")])]),
                        field("meta-x", "object", fields=[field("z")]),
                    ],
                }
            ],
            default_output_schema="r",
        )
    ),
}


@pytest.mark.parametrize("source", SHAPES.values(), ids=list(SHAPES))
def test_no_two_generated_types_anywhere_share_a_name(source: Manifest) -> None:
    """Every other place two manifest inputs collapse to one identifier, not just schemas."""
    emitted = _classes(emit_client(source))
    assert len(emitted) == len(set(emitted)), emitted


@pytest.mark.parametrize("source", SHAPES.values(), ids=list(SHAPES))
def test_every_shape_still_type_checks_in_strict_mode(source: Manifest) -> None:
    """A renamed class is worthless if the annotation naming it was not renamed too."""
    skip_without_mypy()
    for path in write_module(emit_client(source)):
        result = run_mypy(path.parent, path)
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("source", [COLLIDING, *SHAPES.values()])
def test_disambiguating_a_name_stays_deterministic(source: Manifest) -> None:
    """``hiro generate --check`` compares bytes, so the same manifest must emit the same file."""
    assert emit_client(source) == emit_client(source)


@pytest.mark.parametrize("source", SHAPES.values(), ids=list(SHAPES))
def test_the_module_still_imports_when_a_name_had_to_be_disambiguated(source: Manifest) -> None:
    for path in write_module(emit_client(source)):
        assert import_module(path) is not None
