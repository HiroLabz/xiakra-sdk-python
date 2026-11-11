"""Where observe sends spans and with which key.

Each value comes from the explicit argument, then the environment, then a ``.env`` file in
the process working directory. Only the two names below are read from that file, and
nothing read from it is ever written back into ``os.environ``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

from hiro_ai.base_url import require_base_url
from hiro_ai.constants import API_BASE_ENV, AUTH_HEADER, AUTH_SCHEME

OBSERVE_KEY_ENV: Final[str] = "HIRO_OBSERVE_KEY"
OBSERVE_DISABLED_ENV: Final[str] = "HIRO_OBSERVE_DISABLED"
OTLP_TRACES_PATH: Final[str] = "/v1/otlp/v1/traces"
OTLP_ATTACHMENTS_PATH: Final[str] = "/v1/otlp/v1/attachments"
SCOPE_NAME: Final[str] = "hiro_ai.observe"
DEFAULT_TRACE_NAME: Final[str] = "hiro.trace"
DEFAULT_STEP_NAME: Final[str] = "step"
HIRO_TRACE_ATTR: Final[str] = "hiro.trace"
CAPTURE_CONTENT_ATTR: Final[str] = "hiro.capture_content"
ATTR_TAGS: Final[str] = "hiro.tags"
ATTR_METADATA: Final[str] = "hiro.metadata"
ATTR_ENVIRONMENT: Final[str] = "hiro.environment"
ATTR_FLOW: Final[str] = "hiro.flow"
ATTR_COST_USD: Final[str] = "hiro.cost_usd"
ATTR_SPAN_KIND: Final[str] = "openinference.span.kind"
ATTR_INPUT: Final[str] = "input.value"
ATTR_OUTPUT: Final[str] = "output.value"
ATTR_SESSION_ID: Final[str] = "session.id"
ATTR_USER_ID: Final[str] = "user.id"
TRUE_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
ENV_FILE_NAME: Final[str] = ".env"
ENV_FILE_NAMES: Final[frozenset[str]] = frozenset({OBSERVE_KEY_ENV, API_BASE_ENV})
EXPORT_PREFIX: Final[str] = "export "
COMMENT_PREFIX: Final[str] = "#"
INLINE_COMMENT: Final[str] = " #"
QUOTES: Final[tuple[str, ...]] = ('"', "'")
MISSING_KEY_WARNING: Final[str] = (
    f"hiro_ai.observe is off: {OBSERVE_KEY_ENV} is not set in the environment or in "
    f"{ENV_FILE_NAME} in %s. Run `hiro-wizard` or set it from the connected agent's "
    "API & keys page."
)


SECURE_SCHEME: Final[str] = "https"
PLAIN_SCHEME: Final[str] = "http"
LOCAL_HOSTS: Final[frozenset[str]] = frozenset({"localhost", "127.0.0.1", "::1"})
PLAIN_HTTP_WARNING: Final[str] = (
    "hiro_ai.observe is sending traces to %s over plain http, so the key would be sent "
    "unencrypted. Use an https:// API base."
)
UNSUPPORTED_BASE_WARNING: Final[str] = (
    "hiro_ai.observe is off: the API base is not an http:// or https:// URL with a host. "
    f"Check {API_BASE_ENV} or the base_url argument."
)
LOGGER = logging.getLogger(SCOPE_NAME)


class UnsupportedBaseURLError(ValueError):
    """The API base has no host or a scheme other than http or https."""


type AnonymizerHook = Callable[[str, Any], Any]
"""Called with an attribute's key and value; returns the value to send, ``None`` to drop it."""


@dataclass(frozen=True)
class AnonymizerRules:
    """What leaves the process scrubbed: named fields, then a hook over every attribute."""

    fields: frozenset[str] = frozenset()
    hook: AnonymizerHook | None = None

    def __bool__(self) -> bool:
        return bool(self.fields) or self.hook is not None


@dataclass(frozen=True)
class ObserveSettings:
    api_key: str = field(repr=False)
    endpoint: str
    service_name: str | None
    capture_content: bool

    @property
    def headers(self) -> dict[str, str]:
        return {AUTH_HEADER: f"{AUTH_SCHEME} {self.api_key}"}

    @property
    def attachments_endpoint(self) -> str:
        return f"{self.endpoint.removesuffix(OTLP_TRACES_PATH)}{OTLP_ATTACHMENTS_PATH}"


def disabled_by_environment(environ: Mapping[str, str]) -> bool:
    """Whether ``HIRO_OBSERVE_DISABLED`` holds a true value."""
    return environ.get(OBSERVE_DISABLED_ENV, "").strip().lower() in TRUE_VALUES


def _unquote(value: str) -> str:
    for quote in QUOTES:
        if value.startswith(quote):
            end = value.find(quote, 1)
            return value[1:end] if end > 0 else value[1:]
    comment = value.find(INLINE_COMMENT)
    return (value[:comment] if comment >= 0 else value).strip()


def read_env_file(path: Path) -> dict[str, str]:
    """``HIRO_OBSERVE_KEY`` and ``HIRO_API_BASE`` from a dotenv file; ``{}`` if unreadable."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    found: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(COMMENT_PREFIX):
            continue
        if line.startswith(EXPORT_PREFIX):
            line = line[len(EXPORT_PREFIX) :].lstrip()
        name, separator, value = line.partition("=")
        name = name.strip()
        if separator and name in ENV_FILE_NAMES:
            found[name] = _unquote(value.strip())
    return found


def _first(*candidates: str | None) -> str:
    for candidate in candidates:
        if candidate and candidate.strip():
            return candidate.strip()
    return ""


def check_base_url(base: str) -> None:
    """Raise for a base that is not http(s) with a host; warn for plain http to a remote host."""
    try:
        parts = urlsplit(base)
        host = parts.hostname
    except ValueError as error:
        raise UnsupportedBaseURLError from error
    scheme = parts.scheme.lower()
    if scheme not in (SECURE_SCHEME, PLAIN_SCHEME) or not host:
        raise UnsupportedBaseURLError
    if scheme == PLAIN_SCHEME and host not in LOCAL_HOSTS:
        LOGGER.warning(PLAIN_HTTP_WARNING, host)


def resolve_settings(
    environ: Mapping[str, str],
    *,
    api_key: str | None,
    base_url: str | None,
    service_name: str | None,
    capture_content: bool,
    env_file: Path,
) -> ObserveSettings | None:
    from_file: dict[str, str] | None = None

    def file_value(name: str) -> str | None:
        nonlocal from_file
        if from_file is None:
            from_file = read_env_file(env_file)
        return from_file.get(name)

    key = _first(api_key, environ.get(OBSERVE_KEY_ENV)) or _first(file_value(OBSERVE_KEY_ENV))
    if not key:
        return None
    base = require_base_url(base_url, environ.get(API_BASE_ENV), file_value(API_BASE_ENV))
    check_base_url(base)
    return ObserveSettings(
        api_key=key,
        endpoint=f"{base.rstrip('/')}{OTLP_TRACES_PATH}",
        service_name=service_name,
        capture_content=capture_content,
    )
