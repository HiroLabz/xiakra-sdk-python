"""The headers a request carries, and the rule that decides if it may be replayed.

Retrying is only safe when re-sending cannot duplicate a side effect: a GET, or a write
to one of the routes that replay a stored result for a repeated ``Idempotency-Key``
(invoke, resume, extract and workflow execute). Retrying a bare write to any other
route would run — and bill — it twice, so a write outside that allowlist is never
replayed, whatever failed.
"""

from __future__ import annotations

import platform
import uuid
from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from importlib.metadata import PackageNotFoundError, version

from hiro_ai.config import ClientConfig, RequestSpec
from hiro_ai.constants import (
    ACCEPT_HEADER,
    AGENT_SELECTOR_HEADER,
    AUTH_HEADER,
    AUTH_SCHEME,
    CONTENT_TYPE_HEADER,
    FALLBACK_SDK_VERSION,
    IDEMPOTENCY_HEADER,
    IDEMPOTENT_METHODS,
    IDEMPOTENT_PATHS,
    JSON_CONTENT_TYPE,
    LANGUAGE_HEADER,
    PACKAGE_VERSION_HEADER,
    QUERY_SEPARATOR,
    RETRY_AFTER_HEADER,
    RUNTIME_HEADER,
    RUNTIME_VERSION_HEADER,
    SDK_DIST_NAME,
    SDK_LANGUAGE,
    STORE_FIELD,
    USER_AGENT_HEADER,
    USER_AGENT_PRODUCT,
    WORKFLOW_EXECUTE_PATTERN,
)

_CANONICAL_HEADERS = {
    name.lower(): name
    for name in (
        AGENT_SELECTOR_HEADER,
        AUTH_HEADER,
        CONTENT_TYPE_HEADER,
        ACCEPT_HEADER,
        IDEMPOTENCY_HEADER,
        RETRY_AFTER_HEADER,
        USER_AGENT_HEADER,
        LANGUAGE_HEADER,
        PACKAGE_VERSION_HEADER,
        RUNTIME_HEADER,
        RUNTIME_VERSION_HEADER,
    )
}


@cache
def sdk_version() -> str:
    """The installed distribution's version, so the wire and the wheel cannot drift."""
    try:
        return version(SDK_DIST_NAME)
    except PackageNotFoundError:
        return FALLBACK_SDK_VERSION


@cache
def version_headers() -> Mapping[str, str]:
    """What this client is, for a support engineer reading one request's headers."""
    return {
        USER_AGENT_HEADER: f"{USER_AGENT_PRODUCT}/{sdk_version()}",
        LANGUAGE_HEADER: SDK_LANGUAGE,
        PACKAGE_VERSION_HEADER: sdk_version(),
        RUNTIME_HEADER: platform.python_implementation(),
        RUNTIME_VERSION_HEADER: platform.python_version(),
    }


def merge_headers(*sources: Mapping[str, str] | None) -> dict[str, str]:
    """One header name per logical header, whatever casing each source used.

    ``httpx`` sends a dict verbatim, so a caller passing ``idempotency-key`` beside the
    SDK's ``Idempotency-Key`` would put both on the wire and the server would read the
    joined value — a key that matches nothing on replay.
    """
    merged: dict[str, tuple[str, str]] = {}
    for source in sources:
        for name, value in (source or {}).items():
            lower = name.lower()
            canonical = _CANONICAL_HEADERS.get(lower) or merged.get(lower, (name, ""))[0]
            merged[lower] = (canonical, value)
    return dict(merged.values())


def agent_config(config: ClientConfig, agent_id: str) -> ClientConfig:
    """The same config, naming ``agent_id`` on every request made through it.

    Stamped on the config rather than on the handful of specs that need it because the
    routes that read it are not the routes a caller thinks of as "runs": a multipart
    ``/v1/documents/extract`` has no JSON body to carry a selector, and ``fill`` posts a
    body the API never looks for one in. Off the API's allowlist the header is ignored,
    so carrying it everywhere costs nothing and forgetting it costs the wrong agent's
    config and the wrong agent's bill. The pool is shared with the client's own config,
    not copied, so a handle still opens no connection of its own.
    """
    return replace(config, headers=merge_headers(config.headers, {AGENT_SELECTOR_HEADER: agent_id}))


def auth_headers(config: ClientConfig, accept: str) -> dict[str, str]:
    """The headers every request carries, whatever the transport."""
    return merge_headers(
        version_headers(),
        {
            CONTENT_TYPE_HEADER: JSON_CONTENT_TYPE,
            ACCEPT_HEADER: accept,
            AUTH_HEADER: f"{AUTH_SCHEME} {config.api_key}",
        },
        config.headers,
    )


def spec_headers(
    spec: RequestSpec, config: ClientConfig, accept: str = JSON_CONTENT_TYPE
) -> dict[str, str]:
    """Auth headers plus whatever this particular request adds."""
    return merge_headers(auth_headers(config, accept), spec.headers)


def route_of(path: str) -> str:
    """A path without its query string, which is what the allowlist is keyed by."""
    return path.split(QUERY_SEPARATOR, 1)[0]


def honours_idempotency(path: str) -> bool:
    """Whether the SDK may stamp and replay writes to this route on ``Idempotency-Key``."""
    route = route_of(path)
    return route in IDEMPOTENT_PATHS or WORKFLOW_EXECUTE_PATTERN.match(route) is not None


def is_replayable(method: str, path: str, headers: Mapping[str, str]) -> bool:
    """Whether re-sending this request cannot duplicate a side effect."""
    if method.upper() in IDEMPOTENT_METHODS:
        return True
    return honours_idempotency(path) and bool(headers.get(IDEMPOTENCY_HEADER))


def keeps_nothing(spec: RequestSpec) -> bool:
    """Whether the body asks the API to store nothing, so a replay key would be refused."""
    return isinstance(spec.json, Mapping) and spec.json.get(STORE_FIELD) is False


def call_headers(
    spec: RequestSpec, config: ClientConfig, accept: str = JSON_CONTENT_TYPE
) -> dict[str, str]:
    """The headers one logical call sends, including its idempotency key.

    Generated once here rather than inside the retry loop: a fresh key per attempt
    would make every retry a new logical request, which is exactly what the header
    exists to prevent. Only the routes that honour the header are stamped: elsewhere
    it is discarded, and pretending otherwise is what makes a write look replayable.
    A ``store: false`` run gets no automatic key, because the API refuses one there; it
    is then not replayed, which loses nothing since the run kept nothing. A key the
    caller passes is still sent, so that mistake fails loudly.
    """
    headers = spec_headers(spec, config, accept)
    if spec.is_multipart:
        headers.pop(CONTENT_TYPE_HEADER, None)
    stampable = (
        spec.method.upper() not in IDEMPOTENT_METHODS
        and honours_idempotency(spec.path)
        and not keeps_nothing(spec)
    )
    if stampable and not headers.get(IDEMPOTENCY_HEADER):
        headers[IDEMPOTENCY_HEADER] = str(uuid.uuid4())
    return headers
