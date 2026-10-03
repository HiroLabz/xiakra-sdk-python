"""The multipart routes, pinned against what the live API actually parses.

Every assertion here comes from a real 422 or a real failed ingest: the three
document routes are declared with ``UploadFile``/``Form(...)``, so a JSON body
reaches them as no fields at all, and an upload with no declared mime is stored as
``application/octet-stream`` and refused by the parser.
"""

from __future__ import annotations

from email.parser import BytesParser
from email.policy import HTTP
from typing import Any
from urllib.parse import parse_qs

import httpx
import respx

from hiro_ai.client import Client
from hiro_ai.constants import (
    CONTENT_TYPE_HEADER,
    DEFAULT_UPLOAD_FILENAME,
    DEFAULT_UPLOAD_MIME,
    END_USER_FIELD,
    FILE_FIELD,
    INSTRUCTIONS_FIELD,
    JSON_CONTENT_TYPE,
    OUTPUT_SCHEMA_FIELD,
    UPLOAD_URL_FIELD,
)

BASE_URL = "https://api.test"
AGENT_ID = "3f1a6c22-0000-4000-8000-000000000001"
TEXT = "Penguins are flightless birds."
FILENAME = "penguins.txt"
URLENCODED_CONTENT_TYPE = "application/x-www-form-urlencoded"
DOCUMENTS_URL = f"{BASE_URL}/v1/documents"
EXTRACT_URL = f"{DOCUMENTS_URL}/extract"
AGENT_DOCUMENTS_URL = f"{BASE_URL}/v1/agents/{AGENT_ID}/documents"


def _client() -> Client:
    return Client(api_key="k", base_url=BASE_URL, product="hiro-console")


def _parts(request: httpx.Request) -> dict[str, Any]:
    """The multipart body decoded back into ``{field: part}``.

    Parsed rather than string-matched so the assertions below are about the wire
    form the server sees — filename and content type included — not about how the
    SDK happened to concatenate it.
    """
    raw = b"".join(
        [b"Content-Type: ", request.headers["content-type"].encode(), b"\r\n\r\n", request.content]
    )
    message = BytesParser(policy=HTTP).parsebytes(raw)
    found: dict[str, Any] = {}
    for part in message.iter_parts():  # type: ignore[attr-defined]
        disposition = part.get("content-disposition", "")
        name = disposition.split('name="', 1)[1].split('"', 1)[0]
        found[name] = part
    return found


@respx.mock
def test_upload_posts_multipart_not_json() -> None:
    """A JSON body is a 422 on every one of these routes."""
    route = respx.post(DOCUMENTS_URL).mock(return_value=httpx.Response(201, json={}))

    _client().documents.add(file=TEXT, filename=FILENAME)

    assert route.calls[0].request.headers["content-type"].startswith("multipart/form-data")


@respx.mock
def test_upload_drops_the_json_content_type_so_httpx_writes_the_boundary() -> None:
    route = respx.post(DOCUMENTS_URL).mock(return_value=httpx.Response(201, json={}))

    _client().documents.add(file=TEXT)

    assert JSON_CONTENT_TYPE not in route.calls[0].request.headers[CONTENT_TYPE_HEADER]


@respx.mock
def test_an_ordinary_body_still_sends_the_json_content_type() -> None:
    route = respx.post(f"{DOCUMENTS_URL}/search").mock(return_value=httpx.Response(200, json={}))

    _client().documents.search("penguins")

    assert route.calls[0].request.headers[CONTENT_TYPE_HEADER] == JSON_CONTENT_TYPE


@respx.mock
def test_text_is_declared_as_text_or_the_parser_refuses_it() -> None:
    route = respx.post(DOCUMENTS_URL).mock(return_value=httpx.Response(201, json={}))

    _client().documents.add(file=TEXT, filename=FILENAME)

    part = _parts(route.calls[0].request)[FILE_FIELD]
    assert part.get_content_type() == DEFAULT_UPLOAD_MIME
    assert part.get_filename() == FILENAME
    assert TEXT.encode() in route.calls[0].request.content


@respx.mock
def test_a_missing_filename_falls_back_rather_than_sending_none() -> None:
    route = respx.post(DOCUMENTS_URL).mock(return_value=httpx.Response(201, json={}))

    _client().documents.add(file=TEXT)

    assert _parts(route.calls[0].request)[FILE_FIELD].get_filename() == DEFAULT_UPLOAD_FILENAME


@respx.mock
def test_an_explicit_mime_type_is_honoured() -> None:
    route = respx.post(DOCUMENTS_URL).mock(return_value=httpx.Response(201, json={}))

    _client().documents.add(file=TEXT, mime_type="text/markdown")

    assert _parts(route.calls[0].request)[FILE_FIELD].get_content_type() == "text/markdown"


@respx.mock
def test_bytes_are_sent_unchanged() -> None:
    route = respx.post(DOCUMENTS_URL).mock(return_value=httpx.Response(201, json={}))

    _client().documents.add(file=b"\x00binary", filename="a.bin", mime_type="application/pdf")

    assert b"\x00binary" in route.calls[0].request.content


@respx.mock
def test_a_url_is_a_form_field_with_no_file_part() -> None:
    """No file means httpx form-encodes the fields, which ``Form(...)`` reads the same.

    Verified against the live API: an urlencoded ``url`` reaches the SSRF guard, so
    the field is genuinely parsed rather than dropped for want of a multipart body.
    """
    route = respx.post(DOCUMENTS_URL).mock(return_value=httpx.Response(201, json={}))

    _client().documents.add(url="https://example.com/a.pdf")

    request = route.calls[0].request
    assert request.headers[CONTENT_TYPE_HEADER] == URLENCODED_CONTENT_TYPE
    assert parse_qs(request.content.decode()) == {UPLOAD_URL_FIELD: ["https://example.com/a.pdf"]}


@respx.mock
def test_the_end_user_is_sent_as_end_user() -> None:
    """That field is what makes the document private to one customer."""
    route = respx.post(DOCUMENTS_URL).mock(return_value=httpx.Response(201, json={}))

    _client().documents.add(file=TEXT, user="alice")

    assert _parts(route.calls[0].request)[END_USER_FIELD].get_content().strip() == "alice"


@respx.mock
def test_knowledge_uploads_into_the_agents_own_corpus() -> None:
    route = respx.post(AGENT_DOCUMENTS_URL).mock(return_value=httpx.Response(201, json={}))

    _client().agent(AGENT_ID).knowledge.add(file=TEXT, filename=FILENAME)

    assert route.calls[0].request.headers["content-type"].startswith("multipart/form-data")


@respx.mock
def test_extract_sends_the_schema_name_beside_the_file() -> None:
    route = respx.post(EXTRACT_URL).mock(return_value=httpx.Response(200, json={}))

    _client().documents.extract(TEXT, "invoice")

    parts = _parts(route.calls[0].request)
    assert parts[OUTPUT_SCHEMA_FIELD].get_content().strip() == "invoice"
    assert parts[FILE_FIELD].get_content_type() == DEFAULT_UPLOAD_MIME


@respx.mock
def test_extract_omits_instructions_rather_than_sending_an_empty_field() -> None:
    route = respx.post(EXTRACT_URL).mock(return_value=httpx.Response(200, json={}))

    _client().documents.extract(TEXT, "invoice")

    assert INSTRUCTIONS_FIELD not in _parts(route.calls[0].request)


@respx.mock
def test_extract_passes_instructions_through() -> None:
    route = respx.post(EXTRACT_URL).mock(return_value=httpx.Response(200, json={}))

    _client().documents.extract(TEXT, "invoice", instructions="totals only")

    parts = _parts(route.calls[0].request)
    assert parts[INSTRUCTIONS_FIELD].get_content().strip() == "totals only"
