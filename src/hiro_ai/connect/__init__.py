"""``hiro_ai.connect()``: pull a connected agent's instructions from Xiakra Studio.

Keep your agent code; edit and publish its instructions in Studio::

    import hiro_ai

    agent = hiro_ai.connect(fallback_instructions="You are a helpful support agent.")
    system_prompt = agent.instructions   # the version published for this environment

The key and agent come from ``HIRO_OBSERVE_KEY`` and ``HIRO_AGENT_ID`` (or the arguments);
keys made on the connect page carry the scopes ``connected:config``, ``connected:tools`` and
``connected:gates``. When ``observe.init()`` is running, new spans carry
``xiakra.config_version``.

Tools and gates::

    agent.register_tools(tools)                     # show your code's tools in Studio
    tools = [agent.gate(t) for t in tools]          # hold calls a rule says need approval
    verdict = agent.check_input(user_message)       # guardrails, when Studio turns them on
    reply = agent.tool("slack_get_message")(channel="C1", timestamp="1.2")  # managed tool
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

import httpx

from hiro_ai.base_url import require_base_url
from hiro_ai.connect._agent import ConnectedAgent
from hiro_ai.connect._gates import GuardResult, ToolCallRefused, ToolDecision
from hiro_ai.connect._managed import ManagedTool
from hiro_ai.constants import API_BASE_ENV
from hiro_ai.observe._config import ENV_FILE_NAME, OBSERVE_KEY_ENV, read_env_file

AGENT_ENV: Final[str] = "HIRO_AGENT_ID"
DEFAULT_POLL_SECONDS: Final[float] = 30.0
DEFAULT_CACHE_DIR: Final[str] = ".xiakra/cache"
CONFIG_VERSION_ATTR: Final[str] = "xiakra.config_version"
MISSING_KEY: Final[str] = f"Pass api_key= or set {OBSERVE_KEY_ENV}."
MISSING_AGENT: Final[str] = f"Pass agent_id= or set {AGENT_ENV}."


def _setting(explicit: str | None, name: str, from_file: dict[str, str]) -> str:
    for candidate in (explicit, os.environ.get(name), from_file.get(name)):
        if candidate and candidate.strip():
            return candidate.strip()
    return ""


def _stamp_spans(agent: ConnectedAgent) -> None:
    """Tag new spans with the config version when an OpenTelemetry SDK provider is active."""
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
    except ImportError:
        return
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        return

    class _ConfigVersion(SpanProcessor):
        def on_start(self, span, parent_context=None):  # type: ignore[no-untyped-def]
            version = agent.version
            if version is not None:
                span.set_attribute(CONFIG_VERSION_ATTR, version)

    provider.add_span_processor(_ConfigVersion())


def connect(
    agent_id: str | None = None,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    fallback_instructions: str = "",
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    cache_dir: str | os.PathLike[str] = DEFAULT_CACHE_DIR,
    transport: httpx.BaseTransport | None = None,
    capture_content: bool | None = None,
) -> ConnectedAgent:
    """Start serving this environment's published instructions. Never raises on network errors."""
    from_file = read_env_file(Path.cwd() / ENV_FILE_NAME)
    key = _setting(api_key, OBSERVE_KEY_ENV, from_file)
    agent = _setting(agent_id, AGENT_ENV, from_file)
    if not key:
        raise ValueError(MISSING_KEY)
    if not agent:
        raise ValueError(MISSING_AGENT)
    base = require_base_url(base_url, os.environ.get(API_BASE_ENV), from_file.get(API_BASE_ENV))
    connected = ConnectedAgent(
        agent_id=agent,
        api_key=key,
        base_url=base,
        fallback_instructions=fallback_instructions,
        poll_seconds=poll_seconds,
        cache_dir=Path(cache_dir),
        transport=transport,
        capture_content=capture_content,
    )
    _stamp_spans(connected)
    return connected


__all__ = [
    "AGENT_ENV",
    "CONFIG_VERSION_ATTR",
    "ConnectedAgent",
    "GuardResult",
    "ManagedTool",
    "ToolCallRefused",
    "ToolDecision",
    "connect",
]
