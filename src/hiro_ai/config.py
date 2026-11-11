"""What a request is made of, and what every request is made with.

Split from :mod:`hiro_ai.http` so the header, retry and pool modules can describe a
request without importing the module that performs one.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from hiro_ai.constants import (
    DEFAULT_PRODUCT,
    HTTP_GET,
    MAX_RETRIES,
    REQUEST_TIMEOUT_S,
    RETRY_BASE_DELAY_S,
)
from hiro_ai.retry import Jitter, full_jitter
from hiro_ai.transport import ConnectionPool


class _MaskedKey(str):
    """A ``str`` that prints as ``'***'``, so a printed ``vars(config)`` never shows the key.

    It is still the key for every other use: it compares equal to it, formats as it and is
    sent as it, so the ``Authorization`` header and the public ``api_key: str`` type do not
    change.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "'***'"


@dataclass(frozen=True)
class ClientConfig:
    """Everything a request needs, resolved once.

    ``pool`` carries the connections rather than the client object because every handle
    the SDK hands out — an agent, a namespace, the generated module — is given a config
    and nothing else, so this is the only place they can all share one pool from.

    ``api_key`` is left out of the repr, as ``pool`` is, and is held as a masked ``str``, so
    the key never reaches a log line, a traceback or a ``repr(vars(client))``.
    """

    api_key: str = field(repr=False)
    base_url: str
    product: str = DEFAULT_PRODUCT
    timeout_s: float = REQUEST_TIMEOUT_S
    retry_delay_s: float = RETRY_BASE_DELAY_S
    max_retries: int = MAX_RETRIES
    headers: Mapping[str, str] = field(default_factory=dict)
    jitter: Jitter = field(default=full_jitter)
    pool: ConnectionPool = field(default_factory=ConnectionPool, compare=False, repr=False)

    def __post_init__(self) -> None:
        """Wrap the key so that printing the config's ``__dict__`` masks it too."""
        if not isinstance(self.api_key, _MaskedKey):
            object.__setattr__(self, "api_key", _MaskedKey(self.api_key))


@dataclass(frozen=True)
class RequestSpec:
    """One request, described without performing it.

    ``files``/``data`` carry the three multipart routes; they are mutually exclusive
    with ``json``, and their presence is what drops the SDK's ``application/json``
    content type so httpx can write the boundary the server needs to parse the parts.
    """

    path: str
    method: str = HTTP_GET
    json: Any | None = None
    headers: Mapping[str, str] | None = None
    files: Mapping[str, tuple[str, bytes, str]] | None = None
    data: Mapping[str, str] | None = None

    @property
    def is_multipart(self) -> bool:
        """Whether this request sends form parts rather than a JSON body."""
        return self.files is not None or self.data is not None


def request_url(config: ClientConfig, path: str) -> str:
    """The absolute URL for a path, tolerating a base URL with a trailing slash."""
    return f"{config.base_url.rstrip('/')}{path}"
