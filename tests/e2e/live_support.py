"""Shared vocabulary for the live suite: the env gate, and the workspace it needs.

The whole directory skips unless ``HIRO_E2E_BASE_URL`` names a running API, mirroring
``apps/api/tests/e2e/``. Provisioning is idempotent — the two agents are addressed by a
fixed slug and reused when they already exist — so the suite is re-runnable against the
same workspace rather than leaking a new agent per run::

    HIRO_E2E_BASE_URL=http://localhost:8010 HIRO_API_KEY=hiro_sk_live_… \\
        uv run --with respx --with pytest-asyncio pytest tests/e2e -q
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any, NamedTuple

from hiro_ai.client import Client
from hiro_ai.constants import ISOLATED_MODE
from hiro_ai.errors import HiroError

BASE_URL_ENV = "HIRO_E2E_BASE_URL"
API_KEY_ENV = "HIRO_API_KEY"

SHARED_SLUG = "sdk-e2e-shared"
ISOLATED_SLUG = "sdk-e2e-isolated"
SHARED_BINDING = "sdk_e2e_shared"
ISOLATED_BINDING = "sdk_e2e_isolated"

ALICE = "sdk-e2e-alice"
BOB = "sdk-e2e-bob"

OUTPUT_SCHEMA_NAME = "e2e_answer"
_OUTPUT_SCHEMA = {
    "name": OUTPUT_SCHEMA_NAME,
    "fields": [{"name": "answer", "type": "string", "required": True}],
}
_SYSTEM_PROMPT = "You are a terse test agent. Answer in one short sentence."
_SHARED_MODE = "shared"

_AGENT_SPECS = (
    {"slug": SHARED_SLUG, "name": "SDK E2E Shared", "isolation_mode": _SHARED_MODE},
    {"slug": ISOLATED_SLUG, "name": "SDK E2E Isolated", "isolation_mode": ISOLATED_MODE},
)

BASE_URL = (os.environ.get(BASE_URL_ENV) or "").rstrip("/")
API_KEY = os.environ.get(API_KEY_ENV) or ""

LIVE = bool(BASE_URL) and bool(API_KEY)
SKIP_REASON = f"{BASE_URL_ENV} / {API_KEY_ENV} not set; live stack unavailable"


def unique(prefix: str) -> str:
    """A value no earlier run of this suite can have used."""
    return f"{prefix}_{int(time.time() * 1000):x}"


class Workspace(NamedTuple):
    """What every live test needs: a configured client and the two agents' ids."""

    client: Client
    manifest: dict[str, Any]
    product: str
    shared_id: str
    isolated_id: str


def _client(product: str | None = None) -> Client:
    """A client for this workspace, carrying the product the API key is issued for.

    Without it every run path answers 403 — which is exactly why ``hiro generate``
    bakes the manifest's slug into the emitted client. A hand-built ``Client()`` falls
    back to the package default instead, so the suite reads the real slug the same way
    the generator does.
    """
    if product is None:
        return Client(api_key=API_KEY, base_url=BASE_URL)
    return Client(api_key=API_KEY, base_url=BASE_URL, product=product)


def _ensure_agent(client: Client, spec: dict[str, str]) -> None:
    """Create the agent, or correct one that drifted.

    The isolation mode is re-asserted on every run because getting it wrong is the
    failure this suite exists to catch: a shared agent standing in for the isolated one
    would make the cross-user assertions pass while proving nothing.
    """
    desired = {
        "isolation_mode": spec["isolation_mode"],
        "system_prompt": _SYSTEM_PROMPT,
        "output_schemas": [_OUTPUT_SCHEMA],
        "default_output_schema": None,
    }
    existing = next((a for a in client.agents.list() if a["slug"] == spec["slug"]), None)
    if existing is None:
        client.agents.create({**spec, **desired})
        return
    client.agent(existing["id"]).configure(desired)


def _agent_id(manifest: dict[str, Any], slug: str) -> str:
    agent = next((a for a in manifest["agents"] if a["slug"] == slug), None)
    assert agent is not None, f"The manifest does not name {slug!r}."
    return str(agent["id"])


def provision() -> Workspace:
    """Provision (or adopt) the two agents and read the workspace back."""
    bootstrap = _client()
    for spec in _AGENT_SPECS:
        _ensure_agent(bootstrap, dict(spec))
    manifest: dict[str, Any] = bootstrap.manifest()
    product = str(manifest["product"])
    return Workspace(
        client=_client(product),
        manifest=manifest,
        product=product,
        shared_id=_agent_id(manifest, SHARED_SLUG),
        isolated_id=_agent_id(manifest, ISOLATED_SLUG),
    )


def error_from(call: Callable[[], Any]) -> HiroError | None:
    """The typed error a call raised, or ``None`` when it unexpectedly succeeded."""
    try:
        call()
    except HiroError as error:
        return error
    return None
