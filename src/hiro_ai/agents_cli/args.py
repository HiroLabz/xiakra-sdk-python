"""The ``hiro agents`` command line, parsed: which command, which argument, which flags."""

from __future__ import annotations

from typing import NamedTuple

AGENTS = "agents"
EXPORT, IMPORT, VALIDATE = "export", "import", "validate"
PUBLISH, DEPLOY, SYNC = "publish", "deploy", "sync"
ACTIVATE, ENABLE_TOOL = "activate", "enable-tool"
USAGE = (
    "usage: hiro agents export <agent-id> [--format yaml|json] [--source draft|live] "
    "[--out PATH] [--manifest PATH]\n"
    "       hiro agents import <file> [--no-sample-documents]\n"
    "       hiro agents validate <file>\n"
    "       hiro agents publish <agent-id> [--override-reason TEXT]\n"
    "       hiro agents deploy <file> [--agent ID] [--tools FILE] [--publish] [--activate] "
    "[--override-reason TEXT] [--no-sample-documents] [--manifest PATH]\n"
    "       hiro agents activate <agent-id>\n"
    "       hiro agents enable-tool <tool-key> [--args JSON] [--secret-env NAME]\n"
    "       hiro agents sync [--check] [--force] [--source live|draft] [--manifest PATH]"
)
VALUE_FLAGS = {
    "--format",
    "--source",
    "--out",
    "--override-reason",
    "--agent",
    "--manifest",
    "--tools",
    "--args",
    "--secret-env",
}
FLAGS_BY_COMMAND = {
    EXPORT: {"--format", "--source", "--out", "--manifest"},
    IMPORT: {"--no-sample-documents"},
    VALIDATE: set(),
    PUBLISH: {"--override-reason"},
    DEPLOY: {
        "--agent",
        "--tools",
        "--publish",
        "--activate",
        "--override-reason",
        "--no-sample-documents",
        "--manifest",
    },
    ACTIVATE: set(),
    ENABLE_TOOL: {"--args", "--secret-env"},
    SYNC: {"--check", "--force", "--source", "--manifest"},
}
NO_TARGET = {SYNC}
FORMATS = {"yaml", "json"}
SOURCES = {"draft", "live"}


class AgentsArgs(NamedTuple):
    """One parsed command line."""

    command: str
    target: str
    options: dict[str, str]
    no_sample_documents: bool
    publish: bool = False
    check: bool = False
    force: bool = False
    activate: bool = False


def parse_args(argv: list[str]) -> AgentsArgs:
    """Read ``agents <command> <target> [flags]``; ``ValueError`` names what is wrong."""
    if len(argv) < 2 or argv[0] != AGENTS or argv[1] not in FLAGS_BY_COMMAND:
        raise ValueError(USAGE)
    command, rest = argv[1], argv[2:]
    options: dict[str, str] = {}
    switches: set[str] = set()
    targets: list[str] = []
    index = 0
    while index < len(rest):
        token = rest[index]
        if token.startswith("--"):
            if token not in FLAGS_BY_COMMAND[command]:
                raise ValueError(f"hiro agents {command} does not take {token}.\n{USAGE}")
            if token in VALUE_FLAGS:
                if index + 1 >= len(rest):
                    raise ValueError(f"{token} needs a value.\n{USAGE}")
                options[token] = rest[index + 1]
                index += 2
                continue
            switches.add(token)
        else:
            targets.append(token)
        index += 1
    if command in NO_TARGET:
        if targets:
            raise ValueError(f"hiro agents {command} takes no argument.\n{USAGE}")
        targets.append("")
    elif len(targets) != 1:
        raise ValueError(f"hiro agents {command} needs exactly one argument.\n{USAGE}")
    if options.get("--format", "yaml") not in FORMATS:
        raise ValueError(f"--format must be yaml or json.\n{USAGE}")
    if options.get("--source", "draft") not in SOURCES:
        raise ValueError(f"--source must be draft or live.\n{USAGE}")
    if "--activate" in switches and "--publish" not in switches:
        raise ValueError(f"--activate needs --publish: only a published agent can run.\n{USAGE}")
    if "--override-reason" in options and not options["--override-reason"].strip():
        raise ValueError(f"--override-reason needs a reason.\n{USAGE}")
    return AgentsArgs(
        command,
        targets[0],
        options,
        "--no-sample-documents" in switches,
        "--publish" in switches,
        "--check" in switches,
        "--force" in switches,
        "--activate" in switches,
    )
