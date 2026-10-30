"""The generator: slugs to identifiers, schemas to types, no silent collisions."""

from __future__ import annotations

from typing import Any

import pytest

from conftest import AGENT_ID, SECOND_AGENT_ID, agent, field, manifest
from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV
from hiro_ai.generate.emit_client import DuplicateIdentifierError, emit_client
from hiro_ai.generate.emit_types import (
    TypeNames,
    emit_output_schema,
    emit_table_row,
    pascal_case,
    py_identifier,
)

TYPED_DICT_IMPORT = "from typing import Any, Literal, NotRequired, TypedDict"


def schema_source(name: str, schema: Any) -> str:
    """One schema on its own, against a registry no other type has drawn from."""
    names = TypeNames()
    return emit_output_schema(names.take(name), schema, names)


def test_snake_cases_a_slug() -> None:
    assert py_identifier("support-bot") == "support_bot"
    assert py_identifier("invoiceReader") == "invoicereader"
    assert py_identifier("Invoice Reader") == "invoice_reader"


def test_suffixes_a_keyword_and_prefixes_a_leading_digit() -> None:
    assert py_identifier("class") == "class_agent"
    assert py_identifier("2fa-helper") == "agent_2fa_helper"


def test_suffixes_a_name_the_generated_module_already_uses() -> None:
    assert py_identifier("client") == "client_agent"
    assert py_identifier("agents") == "agents_agent"


def test_refuses_a_slug_that_cannot_name_anything() -> None:
    with pytest.raises(ValueError, match="---"):
        py_identifier("---")


def test_pascal_case_builds_a_legal_class_prefix() -> None:
    assert pascal_case("support-bot") == "SupportBot"
    assert pascal_case("2fa-helper") == "Agent2faHelper"


def test_a_type_name_is_handed_to_one_owner_and_the_next_asker_gets_a_new_one() -> None:
    names = TypeNames()
    assert [names.take("SupportBotReply") for _ in range(3)] == [
        "SupportBotReply",
        "SupportBotReply2",
        "SupportBotReply3",
    ]
    assert names.take("SupportBotReply2") == "SupportBotReply22"


def test_maps_field_types_and_optionality() -> None:
    source = schema_source(
        "Reply",
        {
            "name": "reply",
            "fields": [
                field("answer"),
                field("score", "integer", required=False),
                field("ratio", "number"),
                field("done", "boolean"),
                field("tags", repeated=True),
                field("urgency", "enum", enum_values=["low", "high"]),
            ],
        },
    )
    assert "class Reply(TypedDict):" in source
    assert "answer: str" in source
    assert "score: NotRequired[int]" in source
    assert "ratio: float" in source
    assert "done: bool" in source
    assert "tags: list[str]" in source
    assert 'urgency: Literal["low", "high"]' in source


def test_an_enum_with_no_values_degrades_to_str() -> None:
    schema = {"name": "reply", "fields": [field("urgency", "enum")]}
    assert "urgency: str" in schema_source("Reply", schema)


def test_an_object_field_becomes_its_own_typed_dict() -> None:
    nested = field("meta", "object", fields=[field("locale"), field("region", required=False)])
    source = schema_source("Reply", {"name": "reply", "fields": [nested]})
    assert "class ReplyMeta(TypedDict):" in source
    assert source.index("class ReplyMeta") < source.index("class Reply(TypedDict)")
    assert "meta: ReplyMeta" in source


def test_an_object_field_without_children_falls_back_to_a_plain_dict() -> None:
    source = schema_source("Reply", {"name": "reply", "fields": [field("meta", "object")]})
    assert "meta: dict[str, Any]" in source


def test_a_schema_with_no_fields_still_emits_a_valid_class() -> None:
    assert schema_source("Reply", {"name": "reply", "fields": []}).endswith("pass\n")


def test_maps_column_types_to_a_row_type() -> None:
    source = emit_table_row(
        "TicketsRow",
        {
            "id": "tbl_1",
            "name": "tickets",
            "columns": [
                {"name": "subject", "type": "string", "required": True},
                {"name": "meta", "type": "json", "required": False},
                {"name": "opened_at", "type": "date", "required": True},
            ],
        },
    )
    assert "class TicketsRow(TypedDict):" in source
    assert "subject: str" in source
    assert "meta: NotRequired[Any]" in source
    assert "opened_at: str" in source


def test_embeds_the_id_and_names_the_handle_after_the_slug() -> None:
    source = emit_client(manifest())
    assert f'id="{AGENT_ID}"' in source
    assert "support_bot: Agent[SupportBotReply] = Agent(" in source


def test_carries_the_default_output_schema_so_ask_returns_something() -> None:
    assert 'default_output_schema="reply"' in emit_client(manifest())


def test_emits_an_awaitable_handle_for_every_agent() -> None:
    source = emit_client(manifest())
    assert "support_bot: AsyncAgent[SupportBotReply]" in source
    assert "aio = _Aio(" in source


def test_falls_back_to_a_plain_dict_when_an_agent_has_no_schema() -> None:
    source = emit_client(manifest(agent(output_schemas=[], default_output_schema=None)))
    assert "support_bot: Agent[dict[str, Any]] = Agent(" in source


def test_emits_a_row_type_per_table_carrying_the_table_id() -> None:
    table = {
        "id": "tbl_1",
        "name": "tickets",
        "columns": [{"name": "subject", "type": "string", "required": True}],
    }
    source = emit_client(manifest(agent(tables=[table])))
    assert "class SupportBotTicketsRow(TypedDict):" in source
    assert "tbl_1" in source


def test_refuses_to_guess_when_two_slugs_collide() -> None:
    colliding = manifest(
        agent(slug="my-bot", id=AGENT_ID), agent(slug="my.bot", id=SECOND_AGENT_ID)
    )
    with pytest.raises(DuplicateIdentifierError) as caught:
        emit_client(colliding)
    message = str(caught.value)
    assert "my-bot" in message
    assert "my.bot" in message
    assert "my_bot" in message


def test_refuses_a_manifest_where_two_agents_share_an_id() -> None:
    with pytest.raises(DuplicateIdentifierError, match=AGENT_ID):
        emit_client(manifest(agent(slug="one"), agent(slug="two")))


def test_a_workspace_with_no_agents_still_emits_a_module() -> None:
    source = emit_client({**manifest(), "agents": []})
    assert 'client = Client(product="acme-app")' in source
    assert "Agent(" not in source


def test_a_display_name_with_quotes_survives_as_a_literal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(API_KEY_ENV, "hiro_sk_test")
    monkeypatch.setenv(API_BASE_ENV, "https://api.test")
    hostile = 'The "Support" Agent \\ bot'
    source = emit_client(manifest(agent(name=hostile)))
    namespace: dict[str, Any] = {}
    exec(compile(source, "generated", "exec"), namespace)
    assert namespace["SUPPORT_BOT_IDENTITY"].name == hostile


def test_imports_only_what_the_module_uses() -> None:
    bare = emit_client({**manifest(), "agents": []})
    assert "Literal" not in bare
    assert "from hiro_ai import AsyncClient, Client" in bare


def test_bakes_the_workspace_product_into_the_generated_clients() -> None:
    """Every run request must declare ``product``; without it a generated ask() 403s."""
    source = emit_client(manifest())
    assert 'client = Client(product="acme-app")' in source
    assert 'async_client = AsyncClient(product="acme-app")' in source


def test_falls_back_to_the_clients_own_product_when_the_manifest_omits_one() -> None:
    workspace = manifest()
    workspace["product"] = ""
    source = emit_client(workspace)
    assert "client = Client()" in source


def test_a_field_named_after_a_keyword_uses_the_functional_typed_dict_form() -> None:
    """I5: ``class Reply(TypedDict): class: str`` is a SyntaxError, not a bad annotation."""
    source = schema_source(
        "Reply",
        {"name": "reply", "fields": [field("class"), field("from", required=False)]},
    )
    namespace: dict[str, Any] = {}
    exec(compile(f"{TYPED_DICT_IMPORT}\n{source}", "generated", "exec"), namespace)
    assert set(namespace["Reply"].__required_keys__) == {"class"}
    assert set(namespace["Reply"].__optional_keys__) == {"from"}


def test_a_nested_object_with_a_keyword_field_survives_too() -> None:
    source = schema_source(
        "Reply",
        {
            "name": "reply",
            "fields": [field("meta", "object", fields=[field("import")])],
        },
    )
    namespace: dict[str, Any] = {}
    exec(compile(f"{TYPED_DICT_IMPORT}\n{source}", "generated", "exec"), namespace)
    assert set(namespace["ReplyMeta"].__required_keys__) == {"import"}


def test_a_column_named_after_a_keyword_survives_as_well() -> None:
    source = emit_table_row(
        "TicketsRow",
        {
            "id": "tbl_1",
            "name": "tickets",
            "columns": [{"name": "lambda", "type": "string", "required": True}],
        },
    )
    namespace: dict[str, Any] = {}
    exec(compile(f"{TYPED_DICT_IMPORT}\n{source}", "generated", "exec"), namespace)
    assert set(namespace["TicketsRow"].__required_keys__) == {"lambda"}


def test_a_table_name_cannot_close_the_docstring_it_lands_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """I7: a table name is free text written into the customer's repository."""
    monkeypatch.setenv(API_KEY_ENV, "hiro_sk_test")
    monkeypatch.setenv(API_BASE_ENV, "https://api.test")
    hostile = {
        "id": "tbl_1",
        "name": 'tickets"""\nimport os\n"""',
        "columns": [{"name": "subject", "type": "string", "required": True}],
    }
    source = emit_client(manifest(agent(tables=[hostile])))
    namespace: dict[str, Any] = {}
    exec(compile(source, "generated", "exec"), namespace)
    assert "\nimport os" not in source
