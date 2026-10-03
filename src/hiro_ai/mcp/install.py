"""Register the Hiro MCP server with each detected coding agent.

The filesystem arrives as a :class:`ConfigIo`, so the whole installer — detection,
merging, the "already up to date" case and every failure path — is testable without
writing to a real home directory. That matters more here than in most commands: the
files being edited are the developer's own editor config, and a test that exercised the
real writer would have to point at a real ``~/.claude.json`` to be meaningful.

A target that is not detected is *skipped*, not failed. Nobody has all six of these
installed, so treating an absent tool as an error would make a successful run look
broken.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any, Protocol

from hiro_ai.mcp.config_io import (
    ConfigParseError,
    dump_json,
    dump_toml,
    merge_entry,
    parse_json,
    parse_toml,
)
from hiro_ai.mcp.spec import McpServerSpec
from hiro_ai.mcp.targets import FORMAT_TOML, HOST_TARGETS, HostTarget

OUTCOME_ADDED = "added"
OUTCOME_UPDATED = "updated"
OUTCOME_UNCHANGED = "unchanged"
OUTCOME_SKIPPED = "skipped"
OUTCOME_FAILED = "failed"


@dataclasses.dataclass(frozen=True)
class InstallResult:
    """What happened for one host target."""

    target_key: str
    display_name: str
    outcome: str
    detail: str
    path: str | None = None
    embeds_secret: bool = True
    needs_env_var: str | None = None

    @property
    def changed(self) -> bool:
        """Whether this result wrote the file at all."""
        return self.outcome in {OUTCOME_ADDED, OUTCOME_UPDATED}

    @property
    def wrote_secret(self) -> bool:
        """Whether this result put the API key ON DISK.

        False for a host whose entry only names an environment variable (Codex): warning that
        a file holds a secret when it does not teaches the developer to ignore the warning.
        """
        return self.changed and self.embeds_secret


class ConfigIo(Protocol):
    """Everything the installer touches outside itself."""

    def exists(self, path: pathlib.Path) -> bool: ...

    def read(self, path: pathlib.Path) -> str: ...

    def write(self, path: pathlib.Path, text: str) -> None: ...


def _result(
    target: HostTarget, outcome: str, detail: str, path: pathlib.Path | None = None
) -> InstallResult:
    """One result, carrying the target's auth style so the caller reports it correctly."""
    return InstallResult(
        target_key=target.key,
        display_name=target.display_name,
        outcome=outcome,
        detail=detail,
        path=str(path) if path is not None else None,
        embeds_secret=target.embeds_secret,
        needs_env_var=target.needs_env_var,
    )


def _load(target: HostTarget, path: pathlib.Path, io: ConfigIo) -> dict[str, Any]:
    """Parse the target's existing config, or start empty when the file is absent."""
    if not io.exists(path):
        return {}
    parse = parse_toml if target.file_format == FORMAT_TOML else parse_json
    return parse(io.read(path), str(path))


def install_target(target: HostTarget, spec: McpServerSpec, io: ConfigIo) -> InstallResult:
    """Register the server with one host, or explain why nothing was written."""
    if not target.is_detected():
        return _result(target, OUTCOME_SKIPPED, "not installed")

    path = target.config_path()
    try:
        document = _load(target, path, io)
    except ConfigParseError as exc:
        return _result(target, OUTCOME_FAILED, str(exc), path)

    entry = target.entry(spec)
    existing = document.get(target.container_key)
    if isinstance(existing, dict) and existing.get(spec.name) == entry:
        return _result(target, OUTCOME_UNCHANGED, "already registered", path)

    merged, replaced = merge_entry(document, target.container_key, spec.name, entry)
    try:
        serialised = (
            dump_toml(merged, str(path)) if target.file_format == FORMAT_TOML else dump_json(merged)
        )
    except ConfigParseError as exc:
        # We parsed the file but cannot re-emit it without changing something else in it.
        # Writing anyway would corrupt config we were only asked to add one entry to.
        return _result(target, OUTCOME_FAILED, str(exc), path)
    try:
        io.write(path, serialised)
    except OSError as exc:
        return _result(target, OUTCOME_FAILED, str(exc), path)

    outcome = OUTCOME_UPDATED if replaced else OUTCOME_ADDED
    note = "replaced the existing entry" if replaced else "registered"
    if target.file_format == FORMAT_TOML:
        note = f"{note}; TOML comments were not preserved"
    if target.needs_env_var is not None:
        note = f"{note}; reads the token from ${target.needs_env_var}"
    return _result(target, outcome, note, path)


def install_all(
    spec: McpServerSpec, io: ConfigIo, targets: tuple[HostTarget, ...] = HOST_TARGETS
) -> list[InstallResult]:
    """Register with every detected target, in a stable order."""
    return [install_target(target, spec, io) for target in targets]


__all__ = [
    "OUTCOME_ADDED",
    "OUTCOME_FAILED",
    "OUTCOME_SKIPPED",
    "OUTCOME_UNCHANGED",
    "OUTCOME_UPDATED",
    "ConfigIo",
    "InstallResult",
    "install_all",
    "install_target",
]
