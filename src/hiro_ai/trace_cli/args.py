"""The ``hiro trace`` command line, parsed."""

from __future__ import annotations

from dataclasses import dataclass, field

TRACE = "trace"
EXPORT, IMPORT = "export", "import"
FORMATS = ("json", "csv")
USAGE = (
    "usage: hiro trace export [--agent ID] [--filter TEXT] [--run-id ID]... [--steps]"
    " [--payloads]\n"
    "         [--format json|csv] [--out FILE]\n"
    "       hiro trace import <file>... [--agent ID]\n"
    "  export writes this agent's matching runs (--agent falls back to HIRO_AGENT_ID).\n"
    "  --filter takes the console's text form, for example 'status~is~error;cost_usd~gt~0.02'.\n"
    "  --steps adds each run's steps and --payloads their input and output.\n"
    "  import reads a JSON export and stores its runs; runs already there are skipped.\n"
    "  --agent on import moves every run to that agent, which is how a file travels to another\n"
    "  workspace."
)
VALUE_FLAGS = {
    EXPORT: {"--agent", "--filter", "--format", "--out"},
    IMPORT: {"--agent"},
}
REPEATED_FLAGS = {EXPORT: {"--run-id"}, IMPORT: set()}
SWITCHES = {EXPORT: {"--steps", "--payloads"}, IMPORT: set()}


@dataclass(frozen=True)
class TraceArgs:
    """One parsed ``hiro trace`` command line."""

    command: str
    paths: list[str]
    options: dict[str, str] = field(default_factory=dict)
    run_ids: list[str] = field(default_factory=list)
    switches: frozenset[str] = frozenset()


def parse_args(argv: list[str]) -> TraceArgs:
    """Read ``trace <command> [paths] [flags]``; ``ValueError`` names what is wrong."""
    if len(argv) < 2 or argv[0] != TRACE or argv[1] not in VALUE_FLAGS:
        raise ValueError(USAGE)
    command, rest = argv[1], argv[2:]
    options: dict[str, str] = {}
    run_ids: list[str] = []
    paths: list[str] = []
    switches: set[str] = set()
    index = 0
    while index < len(rest):
        token = rest[index]
        index += 1
        if not token.startswith("--"):
            paths.append(token)
        elif token in SWITCHES[command]:
            switches.add(token)
        elif token in VALUE_FLAGS[command] | REPEATED_FLAGS[command]:
            if index >= len(rest):
                raise ValueError(f"{token} needs a value.\n{USAGE}")
            if token in REPEATED_FLAGS[command]:
                run_ids.append(rest[index])
            else:
                options[token] = rest[index]
            index += 1
        else:
            raise ValueError(f"hiro trace {command} does not take {token}.\n{USAGE}")
    if command == IMPORT and not paths:
        raise ValueError(f"hiro trace import needs at least one file.\n{USAGE}")
    if command == EXPORT and paths:
        raise ValueError(f"hiro trace export takes no files; use --out FILE.\n{USAGE}")
    if options.get("--format", FORMATS[0]) not in FORMATS:
        raise ValueError(f"--format must be one of {', '.join(FORMATS)}.\n{USAGE}")
    return TraceArgs(command, paths, options, run_ids, frozenset(switches))
