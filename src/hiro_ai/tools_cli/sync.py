"""What ``push`` sends and what ``pull`` may write, decided without touching anything.

Pure functions over the local files, the state file and the server's answers, so the
rules that protect a developer's edits are tested directly: a file is pushed only when its
SHA-256 differs from the state's, always with the revision it was based on, and ``pull``
never overwrites a file edited since the last sync unless told to.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from hiro_ai.tools_cli.state import ProjectState, content_sha256
from hiro_ai.types import JsonObject

ALLOWED_EXTENSIONS = (".py", ".md", ".txt", ".json")
"""The file types the server stores; anything else stays on this machine."""

IGNORED_DIRS = frozenset({"__pycache__", "venv", "env", "node_modules", "site-packages"})
MAX_PATH_LENGTH = 200
MAX_PATH_DEPTH = 4
SEGMENT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")

SECRET_ENV_PREFIX = "HIRO_TOOL_SECRET_"
"""Matches ``hiro_ai.tools._local``: a secret NAME is read from ``HIRO_TOOL_SECRET_NAME``."""

DOTENV_FILE = ".env"
DOTENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
EXPORT_PREFIX = "export "


def is_ignored(path: str) -> bool:
    """Hidden files (``.env``, ``.hiro/``) and tool folders never leave this machine."""
    return any(part.startswith(".") or part in IGNORED_DIRS for part in path.split("/"))


def is_project_path(path: str) -> bool:
    """Whether the server would accept this path, checked the same way it checks."""
    parts = path.split("/")
    return (
        not is_ignored(path)
        and len(path) <= MAX_PATH_LENGTH
        and len(parts) <= MAX_PATH_DEPTH
        and all(SEGMENT_RE.match(part) for part in parts)
        and path.endswith(ALLOWED_EXTENSIONS)
    )


def split_paths(paths: list[str]) -> tuple[list[str], list[str]]:
    """Project files to sync, and visible files that will stay local (to mention once)."""
    kept = sorted(path for path in paths if is_project_path(path))
    skipped = sorted(path for path in paths if not is_ignored(path) and not is_project_path(path))
    return kept, skipped


@dataclass(frozen=True)
class PushPlan:
    """The body of one push: changed or new files, and files removed locally."""

    files: list[JsonObject] = field(default_factory=list)
    delete: list[JsonObject] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.files and not self.delete


def plan_push(local: Mapping[str, str], state: ProjectState) -> PushPlan:
    """Every file whose content differs from the last sync, each with its base revision."""
    files: list[JsonObject] = []
    for path, content in sorted(local.items()):
        known = state.files.get(path)
        if known is not None and known.sha256 == content_sha256(content):
            continue
        base = known.revision if known is not None else None
        files.append({"path": path, "content": content, "base_revision": base})
    delete: list[JsonObject] = [
        {"path": path, "base_revision": entry.revision}
        for path, entry in sorted(state.files.items())
        if path not in local
    ]
    return PushPlan(files, delete)


def apply_push(state: ProjectState, answer: Mapping[str, Any]) -> None:
    """Record what a push changed.

    The project revision only advances when this push was the sole write since the last
    sync (a push bumps it by exactly one). Otherwise someone else wrote in between, and
    keeping the old revision makes the next ``pull`` fetch their changes.
    """
    for change in answer.get("changed") or []:
        state.apply_change(change)
    revision = int(answer["revision"])
    if revision == state.revision + 1:
        state.revision = revision


@dataclass
class PullPlan:
    """What a pull writes and deletes, and which local edits stand in its way."""

    writes: dict[str, str] = field(default_factory=dict)
    deletes: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)


def _edited(path: str, content: str, state: ProjectState) -> bool:
    known = state.files.get(path)
    return known is None or known.sha256 != content_sha256(content)


def plan_pull(
    changes: list[dict[str, Any]],
    local: Mapping[str, str | None],
    state: ProjectState,
    *,
    force: bool = False,
) -> PullPlan:
    """Sort the server's changes into writes, deletes and files a pull must not touch.

    ``local`` maps each changed path to its content on disk, or ``None`` when absent. A
    local file blocks only when it was edited since the last sync and still differs from
    what the server now has, so pulling your own pushed change is never a conflict.
    ``force`` takes the server's version of every file.
    """
    plan = PullPlan()
    for change in changes:
        path = str(change["path"])
        current = local.get(path)
        incoming = change.get("content")
        deleted = change.get("change") == "deleted" or incoming is None
        if not force and current is not None and _edited(path, current, state):
            same = not deleted and current == incoming
            if not same:
                plan.blocked.append(path)
                continue
        if deleted:
            if current is not None:
                plan.deletes.append(path)
        else:
            plan.writes[path] = str(incoming)
    return plan


def conflict_lines(details: Mapping[str, Any] | None) -> list[str]:
    """One line per path in a ``dev_push_conflict`` or ``dev_file_conflict`` answer."""
    details = details or {}
    entries = details.get("conflicts") or ([details] if details.get("path") else [])
    lines = []
    for entry in entries:
        revision = entry.get("current_revision")
        where = (
            "was deleted on the server"
            if revision is None
            else f"changed on the server (now at revision {revision})"
        )
        lines.append(f"  {entry.get('path')}: {where}")
    return lines


def parse_dotenv(text: str) -> dict[str, str]:
    """``KEY=value`` lines; ``#`` comments, blank lines and ``export`` prefixes allowed."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix(EXPORT_PREFIX).split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if DOTENV_KEY_RE.match(key):
            values[key] = value
    return values


def local_secrets(environ: Mapping[str, str], dotenv: Mapping[str, str]) -> dict[str, str]:
    """Secret values for a local run, by the name the code passes to ``ctx.secret``.

    The project's ``.env`` may name a secret plainly (``WEATHER_KEY=...``) or with the
    prefix; the environment only counts with the prefix (so an unrelated variable is never
    picked up) and wins over the file.
    """
    secrets = {key.removeprefix(SECRET_ENV_PREFIX): value for key, value in dotenv.items()}
    for key, value in environ.items():
        if key.startswith(SECRET_ENV_PREFIX) and len(key) > len(SECRET_ENV_PREFIX):
            secrets[key.removeprefix(SECRET_ENV_PREFIX)] = value
    return secrets


__all__ = [
    "ALLOWED_EXTENSIONS",
    "DOTENV_FILE",
    "SECRET_ENV_PREFIX",
    "PullPlan",
    "PushPlan",
    "apply_push",
    "conflict_lines",
    "is_ignored",
    "is_project_path",
    "local_secrets",
    "parse_dotenv",
    "plan_pull",
    "plan_push",
    "split_paths",
]
