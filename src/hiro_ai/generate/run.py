"""``hiro generate`` without the process: argv in, exit code out.

The filesystem, the network and the console arrive as a :class:`GenerateIo`, so the
whole command — including the ``--check`` comparison CI depends on — is testable
without touching any of them.
"""

from __future__ import annotations

from typing import NamedTuple, Protocol

from hiro_ai.constants import GENERATED_CLIENT_PATH
from hiro_ai.errors import HiroError
from hiro_ai.generate.emit_client import DuplicateIdentifierError, emit_client
from hiro_ai.types import Manifest

USAGE = "usage: hiro generate [--check] [--out <path>]"

GENERATE = "generate"
OUT_FLAG = "--out"
CHECK_FLAG = "--check"

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


class GenerateArgs(NamedTuple):
    """One parsed command line."""

    command: str
    out: str
    check: bool


class GenerateIo(Protocol):
    """Everything the command touches outside itself."""

    def fetch_manifest(self) -> Manifest: ...

    def read(self, path: str) -> str: ...

    def write(self, path: str, source: str) -> None: ...

    def log(self, message: str) -> None: ...


def parse_args(argv: list[str]) -> GenerateArgs:
    """Read the command, the output path and the ``--check`` flag."""
    out = GENERATED_CLIENT_PATH
    if OUT_FLAG in argv:
        index = argv.index(OUT_FLAG)
        if index + 1 >= len(argv):
            raise ValueError(f"{OUT_FLAG} needs a path. {USAGE}")
        out = argv[index + 1]
    return GenerateArgs(command=argv[0] if argv else "", out=out, check=CHECK_FLAG in argv)


def run_generate(argv: list[str], io: GenerateIo) -> int:
    """Write or verify the generated client; the return value is the exit code."""
    try:
        args = parse_args(argv)
    except ValueError as error:
        io.log(str(error))
        return EXIT_USAGE
    if args.command != GENERATE:
        io.log(USAGE)
        return EXIT_USAGE

    try:
        source = emit_client(io.fetch_manifest())
    except (DuplicateIdentifierError, HiroError, ValueError) as error:
        io.log(str(error))
        return EXIT_FAILED

    if args.check:
        try:
            existing = io.read(args.out)
        except OSError:
            existing = ""
        if existing != source:
            io.log(f"{args.out} is out of date. Run: hiro {GENERATE}")
            return EXIT_FAILED
        io.log(f"{args.out} is up to date.")
        return EXIT_OK

    io.write(args.out, source)
    io.log(f"Wrote {args.out}")
    return EXIT_OK
