"""``hiro.agents.json``: which spec file in this repository is which agent, and what it last saw.

A spec document carries no agent id — it is portable between workspaces — so the link from
a file to the agent it mirrors lives here instead. ``export --out`` and ``deploy`` record it,
``sync`` reads it. Unlike ``.hiro/`` this file is meant to be committed, so a teammate or CI
can sync the same files. It holds no secret.

Per file it keeps the agent id, the spec ``content_hash`` the server reported, and the
SHA-256 of the text as it was written or deployed. The last one is what lets ``sync`` tell a
file someone edited by hand from one only the agent changed.
"""

from __future__ import annotations

import json
import posixpath
from dataclasses import dataclass, field

from hiro_ai.agents_cli.args import AgentsArgs
from hiro_ai.agents_cli.protocol import AgentsIo
from hiro_ai.tools_cli.state import content_sha256

MANIFEST_FILE = "hiro.agents.json"
JSON_SUFFIX = ".json"

BAD_MANIFEST_MESSAGE = (
    "{path} is unreadable. Fix it, or delete it and run hiro agents export <agent-id> "
    "--out <file> for each agent again."
)


class ManifestError(ValueError):
    """The manifest is not the shape this CLI writes."""


def tracked_path(path: str) -> str:
    """One spelling per file, so ``./a.json`` and ``a.json`` are the same entry."""
    return posixpath.normpath(path.replace("\\", "/"))


def spec_format(path: str) -> str:
    """The export format a tracked file is kept in, read from its extension."""
    return "json" if path.lower().endswith(JSON_SUFFIX) else "yaml"


@dataclass(frozen=True)
class TrackedAgent:
    """One spec file as it was at the last export, deploy or sync."""

    agent: str
    content_hash: str
    sha256: str


@dataclass
class AgentsManifest:
    """The contents of ``hiro.agents.json``."""

    agents: dict[str, TrackedAgent] = field(default_factory=dict)

    def to_json(self) -> str:
        payload = {
            "agents": {
                path: {
                    "agent": entry.agent,
                    "content_hash": entry.content_hash,
                    "sha256": entry.sha256,
                }
                for path, entry in sorted(self.agents.items())
            }
        }
        return f"{json.dumps(payload, indent=2)}\n"

    @classmethod
    def from_json(cls, text: str, path: str = MANIFEST_FILE) -> AgentsManifest:
        try:
            data = json.loads(text)
            agents = {
                str(file): TrackedAgent(
                    str(entry["agent"]), str(entry.get("content_hash") or ""), str(entry["sha256"])
                )
                for file, entry in dict(data["agents"]).items()
            }
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ManifestError(BAD_MANIFEST_MESSAGE.format(path=path)) from exc
        return cls(agents)

    def record(self, path: str, agent: str, content_hash: str, text: str) -> None:
        self.agents[tracked_path(path)] = TrackedAgent(agent, content_hash, content_sha256(text))

    def get(self, path: str) -> TrackedAgent | None:
        return self.agents.get(tracked_path(path))


def manifest_path(args: AgentsArgs) -> str:
    return args.options.get("--manifest") or MANIFEST_FILE


def load_manifest(io: AgentsIo, path: str) -> AgentsManifest:
    """The manifest at ``path``, or an empty one when the file does not exist yet."""
    try:
        text = io.read(path)
    except FileNotFoundError:
        return AgentsManifest()
    return AgentsManifest.from_json(text, path)


def save_manifest(io: AgentsIo, path: str, manifest: AgentsManifest) -> None:
    io.write(path, manifest.to_json())


__all__ = [
    "BAD_MANIFEST_MESSAGE",
    "MANIFEST_FILE",
    "AgentsManifest",
    "ManifestError",
    "TrackedAgent",
    "content_sha256",
    "load_manifest",
    "manifest_path",
    "save_manifest",
    "spec_format",
    "tracked_path",
]
