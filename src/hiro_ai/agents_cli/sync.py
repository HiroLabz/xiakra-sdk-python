"""``hiro agents sync``: bring every tracked spec file up to its agent's published version.

Each file in ``hiro.agents.json`` is exported again (``live`` unless ``--source draft``) in the
format its extension names, and written only when the text differs. A file whose SHA-256 no
longer matches the one recorded was edited by hand since the last export, deploy or sync;
writing over it would lose that edit, so it is skipped unless ``--force``. ``--check`` writes
nothing and fails when any file is behind, which is the drift check for CI.

One agent failing (deleted, never published, sealed) is reported against its file and does
not stop the rest. Exit codes: 0 every file is current, 1 any file failed or, with
``--check``, is behind.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hiro_ai.agents_cli.args import AgentsArgs
from hiro_ai.agents_cli.codes import EXIT_FAILED, EXIT_OK
from hiro_ai.agents_cli.manifest import (
    TrackedAgent,
    content_sha256,
    load_manifest,
    manifest_path,
    save_manifest,
    spec_format,
)
from hiro_ai.agents_cli.protocol import AgentsIo
from hiro_ai.client import Client
from hiro_ai.constants import TRANSPORT_ERROR_CODE
from hiro_ai.errors import HiroError
from hiro_ai.tools_cli.output import error_lines

DEFAULT_SOURCE = "live"
NOTHING_TRACKED = (
    "{path} tracks no agents yet. Run hiro agents export <agent-id> --out <file> "
    "(or hiro agents deploy <file>) to start tracking one."
)


def _label(exported: Mapping[str, Any]) -> str:
    """``v3`` when the server names the version; a ``live`` export does not, so say what it is."""
    version = exported.get("version")
    if version:
        return f"v{version}"
    return "the draft" if exported.get("source") == "draft" else "the published version"


def _read(io: AgentsIo, path: str) -> str | None:
    try:
        return io.read(path)
    except FileNotFoundError:
        return None


def _sync_one(
    path: str, entry: TrackedAgent, args: AgentsArgs, io: AgentsIo, client: Client
) -> Mapping[str, Any] | None:
    """The export this file now matches, or ``None`` when it failed or is behind."""
    try:
        exported: Mapping[str, Any] = client.agent(entry.agent).spec.get(
            format=spec_format(path), source=args.options.get("--source", DEFAULT_SOURCE)
        )
    except HiroError as error:
        if error.code == TRANSPORT_ERROR_CODE:
            raise
        for line in error_lines(error):
            io.log(f"{path}: {line}")
        return None
    for warning in exported.get("warnings") or []:
        io.log(f"{path}: {warning}")
    document = str(exported["document"])
    label = _label(exported)
    local = _read(io, path)
    if local == document:
        io.log(f"{path} is up to date ({label}).")
        return exported
    if local is not None and content_sha256(local) != entry.sha256 and not args.force:
        io.log(
            f"{path} was edited since the last sync. Deploy it with hiro agents deploy {path}, "
            f"or pass --force to replace it with {label}."
        )
        return None
    if args.check:
        io.log(f"{path} is behind {label}. Run hiro agents sync to update it.")
        return None
    io.write(path, document)
    io.log(f"Updated {path} from {label}.")
    return exported


def sync_agents(args: AgentsArgs, io: AgentsIo, client: Client) -> int:
    path = manifest_path(args)
    manifest = load_manifest(io, path)
    if not manifest.agents:
        io.log(NOTHING_TRACKED.format(path=path))
        return EXIT_FAILED
    failed = False
    for file, entry in sorted(manifest.agents.items()):
        exported = _sync_one(file, entry, args, io, client)
        if exported is None:
            failed = True
            continue
        manifest.record(
            file, entry.agent, str(exported.get("content_hash") or ""), str(exported["document"])
        )
    if not args.check:
        save_manifest(io, path, manifest)
    return EXIT_FAILED if failed else EXIT_OK


HANDLERS = {"sync": sync_agents}
