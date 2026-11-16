"""The last good config on disk, so a restart while Xiakra is unreachable keeps working."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("hiro_ai.connect")
DEFAULT_TIMEOUT = 600


@dataclass(frozen=True)
class CachedConfig:
    agent_id: str
    version: int
    etag: str
    instructions: str
    variables: dict[str, str]
    fetched_at: str
    tools: list[dict[str, Any]] = field(default_factory=list)
    """Xiakra-managed tools: ``key``, ``name``, ``description``, ``input_schema``."""
    guardrails: dict[str, Any] | None = None
    """``None`` when no guardrail checks are configured for this environment."""
    approval_rules: list[dict[str, str]] = field(default_factory=list)
    """Tool patterns whose calls are checked with Xiakra before they run."""
    fail_modes: dict[str, str] = field(
        default_factory=lambda: {"guardrails": "open", "approvals": "closed"}
    )
    approval_timeout_seconds: int = 600


def cache_path(cache_dir: str | os.PathLike[str], agent_id: str) -> Path:
    """Where ``agent_id``'s config is cached."""
    return Path(cache_dir) / f"{agent_id}.json"


def _parse(raw: Any, agent_id: str) -> CachedConfig | None:
    if not isinstance(raw, dict) or raw.get("agent_id") != agent_id:
        return None
    variables = raw.get("variables")
    if not isinstance(variables, dict):
        return None
    try:
        return CachedConfig(
            agent_id=agent_id,
            version=int(raw["version"]),
            etag=str(raw["etag"]),
            instructions=str(raw["instructions"]),
            variables={str(k): str(v) for k, v in variables.items()},
            fetched_at=str(raw.get("fetched_at", "")),
            **gate_fields(raw),
        )
    except (KeyError, TypeError, ValueError):
        return None


def gate_fields(raw: dict[str, Any]) -> dict[str, Any]:
    """The tool and gate fields of a config body or cache file, tolerating older shapes."""
    tools = raw.get("tools")
    rules = raw.get("approval_rules")
    modes = raw.get("fail_modes")
    guardrails = raw.get("guardrails")
    timeout = raw.get("approval_timeout_seconds")
    return {
        "tools": _dicts(tools),
        "guardrails": guardrails if isinstance(guardrails, dict) else None,
        "approval_rules": [
            {
                "tool_pattern": str(rule.get("tool_pattern", "")),
                "outcome": str(rule.get("outcome", "")),
            }
            for rule in _dicts(rules)
            if rule.get("tool_pattern")
        ],
        "fail_modes": {
            "guardrails": str((modes if isinstance(modes, dict) else {}).get("guardrails", "open")),
            "approvals": str((modes if isinstance(modes, dict) else {}).get("approvals", "closed")),
        },
        "approval_timeout_seconds": (
            int(timeout) if isinstance(timeout, int) and timeout > 0 else DEFAULT_TIMEOUT
        ),
    }


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def read_cache(path: Path, agent_id: str) -> CachedConfig | None:
    """The cached config for ``agent_id``, or ``None`` when missing, corrupt or someone else's."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        LOGGER.warning("Ignoring an unreadable Xiakra config cache at %s.", path)
        return None
    cached = _parse(raw, agent_id)
    if cached is None:
        LOGGER.warning("Ignoring a Xiakra config cache at %s that is not for this agent.", path)
    return cached


def write_cache(path: Path, cached: CachedConfig) -> None:
    """Write ``cached`` atomically (temp file, then rename). Never raises."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temp = tempfile.mkstemp(dir=path.parent, prefix=".xiakra-", suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(asdict(cached), stream)
        os.replace(temp, path)
    except OSError:
        LOGGER.warning("Could not write the Xiakra config cache at %s.", path)
