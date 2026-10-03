"""The ``hiro tools`` command line, parsed: which command, which name, which flags."""

from __future__ import annotations

from typing import NamedTuple

TOOLS = "tools"
INIT, PULL, RUN, PUSH = "init", "pull", "run", "push"
USAGE = (
    "usage: hiro tools init <name> [--template blank|web_api|calculator] [--dir PATH]\n"
    "       hiro tools init --project <id> [--dir PATH]\n"
    "       hiro tools pull [--force] [--dir PATH]\n"
    "       hiro tools run [--args JSON | --args-file PATH] [--remote] [--dir PATH]\n"
    "       hiro tools push [--force] [--dir PATH]"
)

VALUE_FLAGS = {"--template", "--dir", "--project", "--args", "--args-file"}
FLAGS_BY_COMMAND = {
    INIT: {"--template", "--dir", "--project"},
    PULL: {"--force", "--dir"},
    RUN: {"--args", "--args-file", "--remote", "--dir"},
    PUSH: {"--force", "--dir"},
}


class ToolsArgs(NamedTuple):
    """One parsed command line."""

    command: str
    name: str | None
    options: dict[str, str]
    force: bool
    remote: bool

    @property
    def directory(self) -> str | None:
        return self.options.get("--dir")


def parse_args(argv: list[str]) -> ToolsArgs:
    """Read ``tools <command> [name] [flags]``; ``ValueError`` names what is wrong."""
    if len(argv) < 2 or argv[0] != TOOLS or argv[1] not in FLAGS_BY_COMMAND:
        raise ValueError(USAGE)
    command, rest = argv[1], argv[2:]
    options: dict[str, str] = {}
    switches: set[str] = set()
    names: list[str] = []
    index = 0
    while index < len(rest):
        token = rest[index]
        if token.startswith("--"):
            if token not in FLAGS_BY_COMMAND[command]:
                raise ValueError(f"hiro tools {command} does not take {token}.\n{USAGE}")
            if token in VALUE_FLAGS:
                if index + 1 >= len(rest):
                    raise ValueError(f"{token} needs a value.\n{USAGE}")
                options[token] = rest[index + 1]
                index += 2
                continue
            switches.add(token)
        else:
            names.append(token)
        index += 1
    if len(names) > (1 if command == INIT else 0):
        raise ValueError(f"Unexpected argument: {names[-1]}.\n{USAGE}")
    if "--args" in options and "--args-file" in options:
        raise ValueError("Pass --args or --args-file, not both.")
    name = names[0] if names else None
    if command == INIT and (name is None) == ("--project" not in options):
        raise ValueError(f"hiro tools init needs a project name, or --project <id>.\n{USAGE}")
    return ToolsArgs(command, name, options, "--force" in switches, "--remote" in switches)
