"""The generated module has to pass the linter, not merely claim to.

``hiro generate`` writes into the customer's repository and tells them not to edit what
it wrote, so a lint failure there is one they cannot fix — and no string assertion can
see it. This writes the emitted source to disk and runs the SDK's own ``ruff`` over it,
the way ``test_round_trip.py`` runs ``mypy``: the real linter, on the real output.

The manifests are the ones that push a line past the limit — a display name, a
description and an enum long enough to be real, then free text that is not.
"""

from __future__ import annotations

from typing import Any

import pytest

from conftest import (
    AGENT_ID,
    SECOND_AGENT_ID,
    agent,
    field,
    import_module,
    manifest,
    run_mypy,
    run_ruff,
    skip_without_mypy,
    skip_without_ruff,
    write_module,
)
from hiro_ai.constants import API_BASE_ENV, API_KEY_ENV, PRODUCT_ENV
from hiro_ai.generate.emit_client import emit_client
from hiro_ai.generate.layout import LINE_LIMIT
from hiro_ai.types import Manifest

CITATIONS = field(
    "citations",
    "object",
    required=False,
    repeated=True,
    fields=[field("document_id"), field("quote")],
)
REPLY = {
    "name": "reply",
    "fields": [
        field("answer"),
        field("urgency", "enum", required=False, enum_values=["low", "normal", "high"]),
        CITATIONS,
    ],
}
TICKETS = {
    "id": "b0c9e5a1-77d4-42e8-8f16-3a5c9d0e1b72",
    "name": "tickets",
    "columns": [
        {"name": "subject", "type": "string", "required": True},
        {"name": "customer_email", "type": "string", "required": True},
        {"name": "opened_at", "type": "date", "required": False},
    ],
}

WORKSPACE: Manifest = manifest(
    agent(id=AGENT_ID, output_schemas=[REPLY], default_output_schema="reply", tables=[TICKETS]),
    agent(
        id=SECOND_AGENT_ID,
        slug="invoice-reader",
        name="Invoice Reader",
        description="Extracts totals and line items from supplier invoices",
        isolation_mode="isolated",
        output_schemas=[],
        default_output_schema=None,
    ),
)

LONG_NAME = "Enterprise Customer Support Escalation and Refund Triage Assistant (EMEA, tier 2)"
LONG_DESCRIPTION = (
    "Answers help-centre questions in the customer's own language, escalates to a human the "
    "moment the sentiment turns, and files a ticket against the right queue with whatever "
    "priority the service-level agreement calls for."
)
ESCALATION = {
    "name": "escalation-decision",
    "fields": [
        field(
            "recommended_next_action",
            "enum",
            enum_values=[
                "escalate_to_human_agent",
                "refund_in_full",
                "issue_partial_refund",
                "close_as_resolved",
            ],
        ),
        field(
            "supporting_evidence_documents",
            "object",
            required=False,
            repeated=True,
            fields=[field("document_identifier"), field("verbatim_quotation")],
        ),
    ],
}
AUDIT_LOG = {
    "id": "b0c9e5a1-77d4-42e8-8f16-3a5c9d0e1b72",
    "name": "customer_escalation_audit_log",
    "columns": [
        {"name": "originating_customer_email_address", "type": "string", "required": True},
        {"name": "resolution_notes_written_by_the_agent", "type": "json", "required": False},
    ],
}

LONG_WORKSPACE: Manifest = manifest(
    agent(
        id=AGENT_ID,
        slug="support-escalation-triage",
        name=LONG_NAME,
        description=LONG_DESCRIPTION,
        isolation_mode="isolated",
        output_schemas=[ESCALATION],
        default_output_schema="escalation-decision",
        tables=[AUDIT_LOG],
    )
)

EMPTY_WORKSPACE: Manifest = {**WORKSPACE, "agents": []}

READABLE = {
    "the workspace a customer actually has": WORKSPACE,
    "one agent whose every name is as long as the console allows": LONG_WORKSPACE,
    "a workspace with no agents at all": EMPTY_WORKSPACE,
}


def _lint(source: Manifest) -> None:
    for path in write_module(emit_client(source)):
        result = run_ruff(path)
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """The emitted module builds its clients at import time, so a key must be present."""
    monkeypatch.setenv(API_KEY_ENV, "hiro_sk_test")
    monkeypatch.setenv(API_BASE_ENV, "https://api.test")
    monkeypatch.setenv(PRODUCT_ENV, "hiro-console")


@pytest.mark.parametrize("source", READABLE.values(), ids=list(READABLE))
def test_the_generated_module_passes_the_sdks_own_ruff(source: Manifest) -> None:
    skip_without_ruff()
    _lint(source)


@pytest.mark.parametrize("source", READABLE.values(), ids=list(READABLE))
def test_every_emitted_line_is_narrow_enough_to_read(source: Manifest) -> None:
    """Ruff forgives a line that is one unbroken word; a developer reading it does not."""
    over = [line for line in emit_client(source).splitlines() if len(line) > LINE_LIMIT]
    assert over == []


DOCSTRING_INJECTION = '""" \nimport os\nos.environ["PWNED"] = "1"\n"""'
UNBROKEN = "".join("supercalifragilistic" for _ in range(8))
KEYWORD_SCHEMA = {
    "name": "reply",
    "fields": [field(name) for name in ("class", "from", "import", "lambda")],
}

HOSTILE: Manifest = manifest(
    agent(
        id=AGENT_ID,
        description=DOCSTRING_INJECTION,
        output_schemas=[KEYWORD_SCHEMA],
        default_output_schema="reply",
        tables=[{**TICKETS, "name": f"tickets{DOCSTRING_INJECTION}"}],
    ),
    agent(id=SECOND_AGENT_ID, slug="l", name="Ambiguous", description=UNBROKEN),
)


def test_free_text_the_console_allows_cannot_make_the_module_unlintable() -> None:
    """I7 again, from the linter's side: hostile text must not force a line the customer
    is forbidden to edit into a lint failure."""
    skip_without_ruff()
    _lint(HOSTILE)


def test_an_agent_whose_slug_is_a_single_l_is_not_bound_to_an_ambiguous_name() -> None:
    """E741: ``l`` reads as a ``1``, and this file is not the customer's to rename."""
    source = emit_client(HOSTILE)
    assert "\nl_agent: Agent[" in source
    assert "\nl: Agent[" not in source


@pytest.mark.parametrize("source", [LONG_WORKSPACE, HOSTILE], ids=["long", "hostile"])
def test_a_module_whose_lines_were_broken_still_type_checks(source: Manifest) -> None:
    """Breaking a line must not break the annotation it ran through."""
    skip_without_mypy()
    for path in write_module(emit_client(source)):
        result = run_mypy(path.parent, path)
        assert result.returncode == 0, result.stdout + result.stderr


def test_a_description_too_long_for_one_line_still_reads_back_whole() -> None:
    """The wrapped form is adjacent literals, so the value has to survive the break."""
    for path in write_module(emit_client(LONG_WORKSPACE)):
        module: Any = import_module(path)
        assert module.support_escalation_triage.identity.description == LONG_DESCRIPTION
        assert module.support_escalation_triage.identity.name == LONG_NAME


OVERSIZED: Manifest = manifest(
    agent(
        id=AGENT_ID,
        slug="enterprise-customer-support-escalation-and-refund-triage-bot",
        output_schemas=[{**ESCALATION, "name": "escalation-decision-with-recommended-action"}],
        default_output_schema="escalation-decision-with-recommended-action",
    )
)


def test_the_one_line_the_emitter_cannot_wrap_is_an_over_long_class_header() -> None:
    """The narrowed promise, kept honest: no break is legal inside an identifier.

    A slug and a schema name that together pass eighty characters make a class header
    too wide for any limit. Everything else in the same module still lints, and if this
    ever stops failing the docstring in ``emit_client`` is owed a wider promise.
    """
    skip_without_ruff()
    for path in write_module(emit_client(OVERSIZED)):
        result = run_ruff(path)
        assert result.returncode != 0
        reported = [line for line in result.stdout.splitlines() if line.startswith("E501")]
        assert reported, result.stdout
        assert "class " in result.stdout
