"""The ``hiro test`` command line, parsed."""

from __future__ import annotations

from dataclasses import dataclass, field

TEST = "test"
RUN, VALIDATE = "run", "validate"
DRIVER_HIRO, DRIVER_OPENAI, DRIVER_HTTP, DRIVER_COMMAND = "hiro", "openai", "http", "command"
DRIVERS = (DRIVER_HIRO, DRIVER_OPENAI, DRIVER_HTTP, DRIVER_COMMAND)
DEFAULT_TIMEOUT_S = 900.0
DEFAULT_TURN_TIMEOUT_S = 120.0
DEFAULT_REPLY_FIELD = "reply"
USAGE = (
    "usage: hiro test run <file-or-dir>... [--agent ID] [--driver hiro|openai|http|command]\n"
    "         [--url URL] [--model NAME] [--header 'Name: value']... [--api-key-env NAME]\n"
    "         [--reply-field PATH] [--tool-calls-field PATH] [--command 'CMD']\n"
    "         [--tag TAG] [--junit FILE] [--ctrf FILE] [--timeout SECONDS]"
    " [--turn-timeout SECONDS]\n"
    "       hiro test run --playground --driver openai|http|command [--agent ID] [--url URL]...\n"
    "         [--max-turns N] [--timeout SECONDS]\n"
    "       hiro test validate <file-or-dir>... [--agent ID]\n"
    "  Test files end in .agenttest.yaml or .agenttest.yml. --agent falls back to HIRO_AGENT_ID.\n"
    "  --driver hiro (the default) runs a hosted agent on Hiro; openai, http and command drive\n"
    "  an agent that runs elsewhere from this machine, and Hiro judges its replies.\n"
    "  --playground answers the messages typed into the console's Playground for a connected\n"
    "  agent: it takes no test files and runs until stopped, --max-turns or --timeout."
)
VALUE_FLAGS = {
    "--agent",
    "--driver",
    "--url",
    "--model",
    "--api-key-env",
    "--reply-field",
    "--tool-calls-field",
    "--command",
    "--tag",
    "--junit",
    "--ctrf",
    "--timeout",
    "--turn-timeout",
    "--max-turns",
}
PLAYGROUND = "--playground"
REPEATED_FLAGS = {"--header"}
FLAGS_BY_COMMAND = {RUN: VALUE_FLAGS | REPEATED_FLAGS, VALIDATE: {"--agent"}}
NEEDS_URL = {DRIVER_OPENAI, DRIVER_HTTP}


@dataclass(frozen=True)
class TestArgs:
    """One parsed ``hiro test`` command line."""

    command: str
    paths: list[str]
    options: dict[str, str] = field(default_factory=dict)
    headers: list[str] = field(default_factory=list)

    @property
    def playground(self) -> bool:
        return PLAYGROUND in self.options

    @property
    def driver(self) -> str:
        return self.options.get("--driver", DRIVER_HIRO)

    def seconds(self, flag: str, default: float) -> float:
        return float(self.options.get(flag, default))


def _number(options: dict[str, str], flag: str) -> None:
    if flag not in options:
        return
    try:
        if float(options[flag]) <= 0:
            raise ValueError
    except ValueError:
        raise ValueError(f"{flag} must be a positive number of seconds.\n{USAGE}") from None


def _check(args: TestArgs) -> TestArgs:
    if args.driver not in DRIVERS:
        raise ValueError(f"--driver must be one of {', '.join(DRIVERS)}.\n{USAGE}")
    if args.driver in NEEDS_URL and not args.options.get("--url"):
        raise ValueError(f"--driver {args.driver} needs --url.\n{USAGE}")
    if args.driver == DRIVER_COMMAND and not args.options.get("--command"):
        raise ValueError(f"--driver command needs --command.\n{USAGE}")
    for header in args.headers:
        if ":" not in header or not header.split(":", 1)[0].strip():
            raise ValueError(f"--header must look like 'Name: value', not {header!r}.\n{USAGE}")
    _number(args.options, "--timeout")
    _number(args.options, "--turn-timeout")
    _number(args.options, "--max-turns")
    if args.playground and args.driver == DRIVER_HIRO:
        raise ValueError(f"--playground needs --driver openai, http or command.\n{USAGE}")
    return args


def parse_args(argv: list[str]) -> TestArgs:
    """Read ``test <command> <paths> [flags]``; ``ValueError`` names what is wrong."""
    if len(argv) < 2 or argv[0] != TEST or argv[1] not in FLAGS_BY_COMMAND:
        raise ValueError(USAGE)
    command, rest = argv[1], argv[2:]
    allowed = FLAGS_BY_COMMAND[command]
    options: dict[str, str] = {}
    headers: list[str] = []
    paths: list[str] = []
    index = 0
    while index < len(rest):
        token = rest[index]
        if not token.startswith("--"):
            paths.append(token)
            index += 1
            continue
        if token not in allowed and not (token == PLAYGROUND and command == RUN):
            raise ValueError(f"hiro test {command} does not take {token}.\n{USAGE}")
        if token == PLAYGROUND:
            options[token] = "true"
            index += 1
            continue
        if index + 1 >= len(rest):
            raise ValueError(f"{token} needs a value.\n{USAGE}")
        if token in REPEATED_FLAGS:
            headers.append(rest[index + 1])
        else:
            options[token] = rest[index + 1]
        index += 2
    if not paths and PLAYGROUND not in options:
        raise ValueError(f"hiro test {command} needs at least one file or folder.\n{USAGE}")
    return _check(TestArgs(command, paths, options, headers))
