"""``schema=``, ``tools=`` and ``knowledge=`` on a run: what reaches the wire, what comes back.

Pydantic is not a dependency of this package, so the model-class form is exercised with a
stand-in that has the two methods a Pydantic v2 model has. That is exactly how the SDK
recognises one, so the stand-in is the contract rather than an approximation of it.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from hiro_ai.agent import Agent, AgentIdentity, AsyncAgent, ResumeTarget
from hiro_ai.http import ClientConfig

AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"
BASE_URL = "https://api.test"
CONFIG = ClientConfig(api_key="k", base_url=BASE_URL, product="hiro-console", retry_delay_s=0)
IDENTITY = AgentIdentity(id=AGENT_ID, slug="support-bot", name="Support Agent")
DEFAULTED = AgentIdentity(
    id=AGENT_ID, slug="support-bot", name="Support Agent", default_output_schema="ticket"
)
INVOKE_URL = f"{BASE_URL}/v1/agent/invoke"
RESUME_URL = f"{BASE_URL}/v1/agent/resume"
STREAM_URL = f"{BASE_URL}/v1/agent/stream"
INVOICE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"number": {"type": "string"}, "status": {"type": "string"}},
    "required": ["number"],
}


class Invoice:
    """A stand-in for a Pydantic v2 model class."""

    def __init__(self, number: str, status: str = "open") -> None:
        self.number = number
        self.status = status

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return INVOICE_SCHEMA

    @classmethod
    def model_validate(cls, obj: Any) -> Invoice:
        if not isinstance(obj, dict) or not isinstance(obj.get("number"), str):
            raise ValueError("number is required")
        status = obj.get("status", "open")
        if not isinstance(status, str):
            raise ValueError("status must be a string")
        return cls(obj["number"], status)


def agent(identity: AgentIdentity = IDENTITY) -> Agent[Any]:
    return Agent(identity, CONFIG)


def answered(url: str, output: Any = None) -> respx.Route:
    payload = {"status": "completed", "module": "assistant", "output": output}
    return respx.post(url).mock(return_value=httpx.Response(200, json=payload))


def body_of(route: respx.Route) -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(route.calls[0].request.content.decode())
    return payload


@respx.mock
def test_a_name_is_sent_as_the_registry_field() -> None:
    route = answered(INVOKE_URL, {"a": 1})
    assert agent().ask("hi", schema="invoice") == {"a": 1}
    body = body_of(route)
    assert body["output_schema"] == "invoice"
    assert "output_schema_inline" not in body


@respx.mock
def test_a_dict_is_sent_inline_and_the_default_name_is_not() -> None:
    route = answered(INVOKE_URL, {"number": "INV-1"})
    assert agent(DEFAULTED).ask("hi", schema=INVOICE_SCHEMA) == {"number": "INV-1"}
    body = body_of(route)
    assert body["output_schema_inline"] == INVOICE_SCHEMA
    assert "output_schema" not in body


@respx.mock
def test_the_generated_default_name_still_applies_when_no_schema_is_given() -> None:
    route = answered(INVOKE_URL)
    agent(DEFAULTED).run("hi")
    assert body_of(route)["output_schema"] == "ticket"


@respx.mock
def test_a_model_class_is_sent_as_its_json_schema_and_comes_back_an_instance() -> None:
    route = answered(INVOKE_URL, {"number": "INV-7", "status": "paid"})
    invoice = agent().ask("hi", schema=Invoice)
    assert isinstance(invoice, Invoice)
    assert (invoice.number, invoice.status) == ("INV-7", "paid")
    assert body_of(route)["output_schema_inline"] == INVOICE_SCHEMA


@respx.mock
def test_a_null_optional_field_falls_back_to_the_models_default() -> None:
    answered(INVOKE_URL, {"number": "INV-8", "status": None})
    invoice = agent().ask("hi", schema=Invoice)
    assert isinstance(invoice, Invoice)
    assert invoice.status == "open"


@respx.mock
def test_a_paused_run_still_returns_none_for_a_model_class() -> None:
    answered(INVOKE_URL, None)
    assert agent().ask("hi", schema=Invoice) is None


@respx.mock
def test_run_returns_the_raw_envelope_whatever_the_schema_form() -> None:
    answered(INVOKE_URL, {"number": "INV-9"})
    result = agent().run("hi", schema=Invoice)
    assert result["output"] == {"number": "INV-9"}


def test_an_unsupported_schema_form_is_refused_before_any_request() -> None:
    with pytest.raises(TypeError):
        agent().run("hi", schema=42)  # type: ignore[arg-type]


@respx.mock
def test_tools_narrow_the_run_through_the_capabilities_field() -> None:
    route = answered(INVOKE_URL)
    agent().run("hi", tools=["document_search", "web_search"])
    assert body_of(route)["capabilities"] == ["document_search", "web_search"]


@respx.mock
def test_no_tools_option_sends_no_selection() -> None:
    route = answered(INVOKE_URL)
    agent().run("hi")
    body = body_of(route)
    assert "capabilities" not in body
    assert "knowledge" not in body


@respx.mock
def test_knowledge_choices_reach_the_request() -> None:
    route = answered(INVOKE_URL)
    agent().run("hi", knowledge={"top_k": 10, "document_ids": ["d1"]})
    assert body_of(route)["knowledge"] == {"top_k": 10, "document_ids": ["d1"]}


@respx.mock
def test_a_stream_carries_the_same_options() -> None:
    route = respx.post(STREAM_URL).mock(
        return_value=httpx.Response(200, content=b"event: done\r\ndata: {}\r\n\r\n")
    )
    list(agent().stream("hi", schema=INVOICE_SCHEMA, tools=["web_search"]))
    body = body_of(route)
    assert body["output_schema_inline"] == INVOICE_SCHEMA
    assert body["capabilities"] == ["web_search"]


@respx.mock
def test_a_resume_carries_the_same_options() -> None:
    route = answered(RESUME_URL)
    target = ResumeTarget(conversation="c1", thread="t1")
    agent().resume(target, "yes", schema=Invoice, tools=["web_search"])
    body = body_of(route)
    assert body["output_schema_inline"] == INVOICE_SCHEMA
    assert body["capabilities"] == ["web_search"]


@respx.mock
async def test_the_async_ask_parses_a_model_class_too() -> None:
    route = answered(INVOKE_URL, {"number": "INV-2"})
    handle: AsyncAgent[Any] = AsyncAgent(IDENTITY, CONFIG)
    invoice = await handle.ask("hi", schema=Invoice, tools=["web_search"])
    assert isinstance(invoice, Invoice)
    assert body_of(route)["capabilities"] == ["web_search"]
