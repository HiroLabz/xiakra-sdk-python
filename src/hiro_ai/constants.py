"""Every literal the SDK depends on, in one place.

Paths are grouped by plane: the control plane addresses an agent by id in the URL,
the run plane posts to fixed endpoints. Both are exported so the emitter and the
runtime cannot drift apart.
"""

from __future__ import annotations

import re
from typing import Final

API_KEY_ENV = "HIRO_API_KEY"
API_BASE_ENV = "HIRO_API_BASE"
PRODUCT_ENV = "HIRO_PRODUCT"
DEFAULT_PRODUCT = "hiro-console"

REQUEST_TIMEOUT_S = 60.0
MAX_RETRIES = 3
RETRY_BASE_DELAY_S = 0.25
MAX_RETRY_DELAY_S = 20.0
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

AUTH_HEADER = "Authorization"
AUTH_SCHEME = "Bearer"
CONTENT_TYPE_HEADER = "Content-Type"
ACCEPT_HEADER = "Accept"
IDEMPOTENCY_HEADER = "Idempotency-Key"
RETRY_AFTER_HEADER = "retry-after"
JSON_CONTENT_TYPE = "application/json"
SSE_CONTENT_TYPE = "text/event-stream"

AGENT_SELECTOR_HEADER = "X-Hiro-Agent-Id"
"""Which agent a request runs as, for the paths whose body cannot say so.

``api/deps.AGENT_SELECTOR_HEADER``, honoured on the run plane plus ``/v1/wand/generate``
and ``/v1/documents/extract`` — the two charged single-call surfaces that used to run,
configure and bill the API key's DEFAULT agent whatever handle the caller held. It takes
the agent's id, is authorization-checked against the key exactly as the body selector is,
and is ignored off that allowlist, so an agent handle may stamp it on every call it makes.
"""

USER_AGENT_HEADER = "User-Agent"
LANGUAGE_HEADER = "X-Hiro-Lang"
PACKAGE_VERSION_HEADER = "X-Hiro-Package-Version"
RUNTIME_HEADER = "X-Hiro-Runtime"
RUNTIME_VERSION_HEADER = "X-Hiro-Runtime-Version"
USER_AGENT_PRODUCT = "xiakra-sdk-python"
SDK_LANGUAGE = "python"
"""What every request says about the client sending it.

``X-Hiro-*`` mirrors the ``X-Stainless-*`` convention the peer SDKs use: support can
tell a stale wheel from a stale runtime without asking the customer to reproduce.
"""

REQUEST_ID_HEADERS = ("x-request-id", "request-id")
"""Where a response's own id is read from, in order.

An API version that predates the header sends neither, so the id is ``None`` rather
than an exception — the SDK must keep working against a server it is newer than.
"""

ERROR_FIELD = "error"
CODE_FIELD = "code"
MESSAGE_FIELD = "message"
DETAILS_FIELD = "details"
RETRY_AFTER_DETAIL = "retry_after_seconds"
"""``core/errors.ErrorBody``, verbatim; ``details`` carries the 422 issue list."""

HTTP_GET = "GET"
HTTP_POST = "POST"
HTTP_PATCH = "PATCH"
HTTP_PUT = "PUT"
HTTP_DELETE = "DELETE"
IDEMPOTENT_METHODS = frozenset({HTTP_GET, "HEAD"})

NO_CONTENT_STATUS = 204
HTTP_CONFLICT = 409
TRANSPORT_ERROR_CODE = "transport_error"
IN_FLIGHT_CODE = "idempotency_key_in_flight"
"""The code of the 409 the API answers while a run with the same key is still executing."""
NO_STATUS = 0
"""The status of a failure that never reached the server, so it has none of its own."""

WEBHOOK_TOLERANCE_S = 300
SIGNATURE_PREFIX = "sha256="
SIGNATURE_ALGORITHM = "sha256"
SIGNATURE_HEADER = "x-hiro-signature"
TIMESTAMP_HEADER = "x-hiro-timestamp"
SIGNED_PAYLOAD_SEPARATOR = "."

INVOKE_PATH = "/v1/agent/invoke"
STREAM_PATH = "/v1/agent/stream"
RESUME_PATH = "/v1/agent/resume"
STEER_PATH = "/v1/agent/steer"
WAND_PATH = "/v1/wand/generate"
AGENTS_PATH = "/v1/agents"
MANIFEST_PATH = "/v1/sdk/manifest"
EXTRACT_PATH = "/v1/documents/extract"

SKILLS_PATH = "/v1/skills"
TOOLS_PATH = "/v1/tools"
ALERTS_PATH = "/v1/alerts"
APPROVALS_PATH = "/v1/approvals"
INSTANCES_PATH = "/v1/instances"
DOCUMENTS_PATH = "/v1/documents"
CONVERSATIONS_PATH = "/v1/conversations"
FEEDBACK_PATH = "/v1/feedback"
MEMORY_SEARCH_PATH = "/v1/memory/search"
INGEST_PATH = "/v1/ingest"
"""Workspace-level collections: addressed on their own, not under an agent id."""

TENANT_PATH = "/v1/tenant"
"""Workspace-scoped configuration, and the root the two capability catalogs hang off."""

ALL_TOOLS_KEY: Final = "*"
"""``ai_core/tools.ALL_TOOLS_KEY`` — an explicit grant of every tool in the catalog.

Distinct from an empty ``enabled_tools``, which also resolves to every tool but says so
by omission; only the explicit form survives a catalog the agent has not seen yet.
"""

NO_TOOLS_KEY: Final = "__hiro_no_tools__"
"""``services/agent_capability_keys.NO_TOOLS_KEY`` — grant this agent no tools at all.

Valid ONLY as the sole entry: mixed with a real key it is refused with a 422, because
"no tools, plus this one" is not a coherent allow-list. It exists because an empty list
already means "every tool", leaving no other way to say "explicitly zero".
"""

ABILITY_KEY_PREFIX: Final = "ability:"
"""``schemas/workflow_tools`` — the prefix that names a workflow ability family."""

ENABLED_MODULES_FIELD: Final = "enabled_modules"
ENABLED_TOOLS_FIELD: Final = "enabled_tools"
"""The two capability fields on an agent record, which must never be crossed.

``enabled_modules`` holds MODULE keys and governs stage-1 routing; ``enabled_tools``
holds TOOL names and governs stage-2 assembly. They were one column until the
2026-07-21 split, and the overlap silently stripped every built-in tool from any agent
pinned to a module.
"""

APPROVE_DECISION: Final = "approve"
DENY_DECISION: Final = "deny"
"""``schemas/approval.ApprovalSubmission.decision``, verbatim.

The API's negative decision is ``deny``; ``reject`` is only the internal LangGraph
mapping and is refused at the edge with a 422.
"""

IDEMPOTENT_PATHS = frozenset({INVOKE_PATH, RESUME_PATH, EXTRACT_PATH})
WORKFLOW_EXECUTE_PATTERN = re.compile(r"^/v1/agents/[^/]+/workflow/execute$")
"""The non-streaming routes the SDK stamps with an ``Idempotency-Key`` and retries.

Each answers a repeat of the same key and body with the stored result and answers 409
while the first request is still running, so re-sending after a failure in transit
cannot run or bill twice. These are ``/v1/agent/invoke``, ``/v1/agent/resume``,
``/v1/documents/extract`` and ``POST /v1/agents/{id}/workflow/execute`` (the last is
matched by :data:`WORKFLOW_EXECUTE_PATTERN` because the agent id is in the path).

The API reads the header on two more routes the SDK never stamps or retries:
``/v1/agent/stream`` (a repeat streams back only the stored ``status``, terminal and
``done`` frames, and a stream is a single attempt here, so the SDK forwards a key the
caller passes and nothing more) and ``/v1/chat/completions`` (no SDK method; the SDK
does not wrap it). Everywhere else the header is discarded, so treating a stamped key as
licence to replay any other write would re-run it — a row insert or a wand call the API
never deduplicated.
"""

STORE_FIELD = "store"
"""The run body field that, set to ``false``, asks the API to keep nothing.

The API refuses an ``Idempotency-Key`` beside it (422): its replay store would keep the
reply, which is the one thing such a run asked not to keep.
"""

QUERY_SEPARATOR = "?"
LIMIT_PARAM = "limit"
OFFSET_PARAM = "offset"

SSE_EVENT_DELIMITER = "\n\n"
SSE_LINE_DELIMITER = "\n"
SSE_CARRIAGE_RETURN = "\r"
SSE_EVENT_FIELD = "event:"
SSE_DATA_FIELD = "data:"
SSE_COMMENT_PREFIX = ":"
SSE_DEFAULT_EVENT = "message"

ISOLATED_MODE: Final = "isolated"
"""``domain/isolation.IsolationMode.ISOLATED`` — the agent partitions data per end user."""

DEFAULT_PRINCIPAL_KIND: Final = "user"
DEFAULT_MEMORY_KIND: Final = "fact"
DEFAULT_SEARCH_LIMIT = 10

FILE_FIELD = "file"
UPLOAD_URL_FIELD = "url"
END_USER_FIELD = "end_user"
OUTPUT_SCHEMA_FIELD = "output_schema"
INSTRUCTIONS_FIELD = "instructions"
"""Form-field names on the three multipart routes.

``/v1/documents``, ``/v1/agents/{id}/documents`` and ``/v1/documents/extract`` declare
``UploadFile``/``Form(...)`` parameters rather than a request model, so these are the
only names the API reads there — a JSON body reaches them as no fields at all.
"""

DEFAULT_UPLOAD_FILENAME = "upload.txt"
DEFAULT_UPLOAD_MIME = "text/plain"
"""What an upload is called and declared as when the caller says nothing."""

GENERATED_CLIENT_PATH = "hiro_generated.py"
SDK_DIST_NAME = "hiro-ai"
FALLBACK_SDK_VERSION = "0.0.0"
"""What the version headers say when the package is run from a source tree, uninstalled."""

SDK_PACKAGE_NAME = "hiro_ai"
"""The import package, which differs from the ``hiro-ai`` distribution and the ``hiro``
console script: PyPI already serves an unrelated project that installs top-level
``hiro``, and two distributions owning one package silently overwrite each other."""
