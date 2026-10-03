"""Reading and rewriting a host's config file without destroying what is already in it.

These files belong to the developer, not to us. ``~/.claude.json`` in particular holds a
great deal besides MCP servers, so every write here is a **merge**: parse what is there,
replace only our own entry under the host's container key, and write the rest back
untouched. A whole-file overwrite would silently delete another tool's registration, or
the user's own settings, and they would not find out until that tool stopped working.

Two deliberate limits, both chosen so a failure is visible rather than destructive:

* **A file that does not parse is never overwritten.** It is reported as a failure the
  developer must resolve, because the alternative is discarding hand-written config we
  could not read.
* **TOML is written, not round-tripped.** The standard library reads TOML and does not
  write it, and adding a dependency for one host is not worth it. So a TOML rewrite
  re-emits the tables it parsed, which drops comments. The writer says so in the result
  rather than pretending the file survived unchanged.
"""

from __future__ import annotations

import json
import tomllib
from typing import Any, Final

ENCODING: Final[str] = "utf-8"
JSON_INDENT: Final[int] = 2


class ConfigParseError(RuntimeError):
    """The existing config file could not be parsed, so it must not be rewritten."""


def parse_json(text: str, label: str) -> dict[str, Any]:
    """Parse a JSON config's text, naming ``label`` in any failure.

    ``label`` is the file path. It is passed in rather than read from a path object so
    the caller can supply text it read through its own injected reader and still get an
    error message that names the file the developer has to go fix.
    """
    stripped = text.strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ConfigParseError(
            f"{label} is not valid JSON ({exc.msg} at line {exc.lineno})."
        ) from exc
    if not isinstance(parsed, dict):
        raise ConfigParseError(f"{label} does not contain a JSON object.")
    return parsed


def parse_toml(text: str, label: str) -> dict[str, Any]:
    """Parse a TOML config's text, naming ``label`` in any failure."""
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigParseError(f"{label} is not valid TOML ({exc}).") from exc


def merge_entry(
    document: dict[str, Any], container_key: str, name: str, entry: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Put ``entry`` under ``container_key`` → ``name``, leaving everything else alone.

    Returns the document and whether an entry of that name was already present, so the
    caller can report "Added" or "Updated" rather than guessing.
    """
    container = document.get(container_key)
    if not isinstance(container, dict):
        container = {}
    replaced = name in container
    document[container_key] = {**container, name: entry}
    return document, replaced


def _toml_value(value: Any, label: str, key_path: str) -> str:
    """One TOML right-hand side, or a refusal when we cannot re-emit it faithfully.

    Arrays of scalars are emitted inline. An array of TABLES is refused rather than
    guessed at: it needs ``[[section]]`` syntax, and the first version of this writer
    stringified any list — which would have turned a real ``notify = ["say", "done"]`` in
    someone's Codex config into the *string* ``"['say', 'done']"``. Corrupting a config we
    were asked to add one entry to is far worse than declining to write it.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        if any(isinstance(item, (dict, list)) for item in value):
            raise ConfigParseError(
                f"{label} contains a nested array at {key_path!r} that this writer cannot "
                "reproduce without altering it. Add the Hiro MCP server to that file by "
                "hand, then re-run to verify."
            )
        return "[" + ", ".join(_toml_value(item, label, key_path) for item in value) + "]"
    raise ConfigParseError(
        f"{label} contains a {type(value).__name__} at {key_path!r} that this writer "
        "cannot reproduce. Add the Hiro MCP server to that file by hand."
    )


def _toml_table(path: str, table: dict[str, Any], label: str) -> list[str]:
    """One TOML table, with nested tables emitted as their own dotted sections."""
    scalars = {key: value for key, value in table.items() if not isinstance(value, dict)}
    nested = {key: value for key, value in table.items() if isinstance(value, dict)}
    lines = [f"[{path}]"]
    lines += [
        f"{key} = {_toml_value(value, label, f'{path}.{key}')}" for key, value in scalars.items()
    ]
    lines.append("")
    for key, value in nested.items():
        lines += _toml_table(f"{path}.{key}", value, label)
    return lines


def dump_toml(document: dict[str, Any], label: str = "the TOML config") -> str:
    """Re-emit a parsed TOML document.

    Comments do not survive — see the module docstring. Anything this writer cannot
    reproduce exactly raises :class:`ConfigParseError`, which the installer reports as a
    failure that wrote nothing.
    """
    scalars = {key: value for key, value in document.items() if not isinstance(value, dict)}
    tables = {key: value for key, value in document.items() if isinstance(value, dict)}
    lines = [f"{key} = {_toml_value(value, label, key)}" for key, value in scalars.items()]
    if lines:
        lines.append("")
    for key, value in tables.items():
        lines += _toml_table(key, value, label)
    return "\n".join(lines).rstrip() + "\n"


def dump_json(document: dict[str, Any]) -> str:
    """Serialise a JSON config with a trailing newline, as an editor would leave it."""
    return json.dumps(document, indent=JSON_INDENT, ensure_ascii=False) + "\n"


__all__ = [
    "ConfigParseError",
    "ENCODING",
    "dump_json",
    "dump_toml",
    "merge_entry",
    "parse_json",
    "parse_toml",
]
