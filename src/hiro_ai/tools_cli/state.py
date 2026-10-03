"""``.hiro/project.json``: which Dev space project a folder is, and what it last saw.

The state records the project revision the folder last synced to and, per file, the
revision and SHA-256 it had then. That is what lets ``push`` send each file's base
revision and lets ``pull`` tell a file the developer edited from one only the server
changed. The folder holds no secret: the API key comes from the environment.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

STATE_DIR = ".hiro"
STATE_FILE = f"{STATE_DIR}/project.json"
STATE_GITIGNORE = f"{STATE_DIR}/.gitignore"
STATE_GITIGNORE_TEXT = "*\n"
ENCODING = "utf-8"

BAD_STATE_MESSAGE = (
    f"{STATE_FILE} is unreadable. Run hiro tools init --project <id> in a fresh folder "
    "to attach this project again."
)


class StateError(ValueError):
    """The state file is missing a field or is not the shape this CLI writes."""


def content_sha256(content: str) -> str:
    """Hex SHA-256 of the UTF-8 content, the same digest the server stores."""
    return hashlib.sha256(content.encode(ENCODING)).hexdigest()


@dataclass(frozen=True)
class FileState:
    """One file as it was at the last sync."""

    revision: int
    sha256: str


@dataclass
class ProjectState:
    """The contents of ``.hiro/project.json``."""

    project_id: str
    base_url: str
    revision: int
    files: dict[str, FileState] = field(default_factory=dict)

    def to_json(self) -> str:
        payload = {
            "project_id": self.project_id,
            "base_url": self.base_url,
            "revision": self.revision,
            "files": {
                path: {"revision": entry.revision, "sha256": entry.sha256}
                for path, entry in sorted(self.files.items())
            },
        }
        return f"{json.dumps(payload, indent=2)}\n"

    @classmethod
    def from_json(cls, text: str) -> ProjectState:
        try:
            data = json.loads(text)
            files = {
                str(path): FileState(int(entry["revision"]), str(entry["sha256"]))
                for path, entry in dict(data.get("files") or {}).items()
            }
            return cls(
                project_id=str(data["project_id"]),
                base_url=str(data["base_url"]),
                revision=int(data["revision"]),
                files=files,
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise StateError(BAD_STATE_MESSAGE) from exc

    def record(self, path: str, revision: int, sha256: str) -> None:
        self.files[path] = FileState(revision, sha256)

    def forget(self, path: str) -> None:
        self.files.pop(path, None)

    def apply_change(self, change: dict[str, Any]) -> None:
        """Fold one ``DevChangeOut`` from the server into the recorded files."""
        path = str(change["path"])
        if change.get("change") == "deleted" or change.get("sha256") is None:
            self.forget(path)
            return
        self.record(path, int(change["revision"]), str(change["sha256"]))


__all__ = [
    "BAD_STATE_MESSAGE",
    "STATE_DIR",
    "STATE_FILE",
    "STATE_GITIGNORE",
    "STATE_GITIGNORE_TEXT",
    "FileState",
    "ProjectState",
    "StateError",
    "content_sha256",
]
