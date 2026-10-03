"""Manifest shapes to Python source.

The identifier rules are the load-bearing part: a slug that produces an illegal or
colliding name must fail loudly at generation time rather than emit a module that
addresses the wrong agent, or one that will not import.

Output schemas and table rows become ``TypedDict``s rather than dataclasses because
the runtime hands back parsed JSON. A dataclass annotation would be a claim the values
never satisfy; a ``TypedDict`` describes exactly what arrives.
"""

from __future__ import annotations

import json
import keyword
import re
import unicodedata

from hiro_ai.generate.layout import (
    INDENT,
    ITEM_SEPARATOR,
    LINE_LIMIT,
    docstring,
    wrap_expression,
)
from hiro_ai.types import ManifestColumn, ManifestField, ManifestSchema, ManifestTable

FIELD_TYPES = {
    "string": "str",
    "number": "float",
    "integer": "int",
    "boolean": "bool",
}

COLUMN_TYPES = {
    "string": "str",
    "number": "float",
    "boolean": "bool",
    "date": "str",
    "json": "Any",
}

MODULE_NAMES = frozenset(
    {
        "agent",
        "agents",
        "aio",
        "annotations",
        "async_client",
        "client",
        "config",
        "hiro",
        "raw",
    }
)

AMBIGUOUS_NAMES = frozenset({"l"})
"""``l`` reads as a ``1``, so binding it is E741 — in a file the customer must not edit."""

RESERVED_NAMES = MODULE_NAMES | AMBIGUOUS_NAMES

type Member = tuple[str, str]
"""One ``TypedDict`` entry: the wire key exactly as the API spells it, and its type."""

ANY_TYPE = "Any"
OBJECT_FALLBACK = "dict[str, Any]"
STRING_TYPE = "str"
RESERVED_SUFFIX = "_agent"
DIGIT_PREFIX = "agent_"
UNIQUE_SUFFIX_START = 2
EMPTY_BODY = f"{INDENT}pass"

_SPLIT = re.compile(r"[^a-zA-Z0-9]+")
_COMBINING = re.compile("[\u0300-\u036f]")
_AFTER_SPACE = re.compile("(?<= )")


def _parts(slug: str) -> list[str]:
    ascii_slug = _COMBINING.sub("", unicodedata.normalize("NFD", slug))
    return [part for part in _SPLIT.split(ascii_slug) if part]


def py_identifier(slug: str) -> str:
    """A legal, non-colliding module-level name for one agent."""
    parts = _parts(slug)
    if not parts:
        raise ValueError(
            f"The slug {slug!r} cannot be turned into a Python identifier. "
            "Rename the agent in the console, then regenerate."
        )
    snake = "_".join(part.lower() for part in parts)
    if keyword.iskeyword(snake) or keyword.issoftkeyword(snake) or snake in RESERVED_NAMES:
        return f"{snake}{RESERVED_SUFFIX}"
    if snake[0].isdigit():
        return f"{DIGIT_PREFIX}{snake}"
    return snake


def pascal_case(slug: str) -> str:
    """The class-name prefix derived from a slug, always a legal identifier."""
    return "".join(part.capitalize() for part in py_identifier(slug).split("_"))


class TypeNames:
    """Every type name one generated module binds, handed out to one owner each.

    Pascal-casing throws away the boundary between a slug and a schema name, so
    ``support`` with ``bot-reply`` and ``support-bot`` with ``reply`` both ask for
    ``SupportBotReply``. Defining that class twice still imports and still lints, and
    nothing fails where the mistake is: one agent's handle is annotated with the other
    agent's shape, so a call site reads a response against a schema that agent never
    returns. Tables, nested objects and row types collapse the same way.
    """

    def __init__(self) -> None:
        self._taken: set[str] = set()

    def take(self, candidate: str) -> str:
        """``candidate`` while it is free, then the next unused numbered form of it."""
        name = candidate
        ordinal = UNIQUE_SUFFIX_START
        while name in self._taken:
            name = f"{candidate}{ordinal}"
            ordinal += 1
        self._taken.add(name)
        return name


def _enum_type(field: ManifestField) -> str:
    values = ", ".join(literal(value) for value in field["enum_values"])
    return f"Literal[{values}]" if values else STRING_TYPE


def _wrap(inner: str, field: ManifestField) -> str:
    annotated = f"list[{inner}]" if field["repeated"] else inner
    return annotated if field["required"] else f"NotRequired[{annotated}]"


def _member(field: ManifestField, child: str) -> Member:
    """One entry, annotated with ``child`` when the field is an object that got a class."""
    if field["type"] == "enum":
        inner = _enum_type(field)
    elif field["type"] == "object":
        inner = child or OBJECT_FALLBACK
    else:
        inner = FIELD_TYPES.get(field["type"], ANY_TYPE)
    return (field["name"], _wrap(inner, field))


def literal(value: str) -> str:
    """A string as a double-quoted Python literal, escaped the way Python reads it."""
    return json.dumps(value, ensure_ascii=False)


def literal_lines(value: str, indent: str) -> list[str]:
    """One long value as adjacent literals, each short enough for the column limit.

    The split is at spaces and each piece is escaped on its own, so the value the module
    reads back is the one the manifest carried however the text was broken.
    """
    budget = LINE_LIMIT - len(indent)
    chunks: list[str] = []
    current = ""
    for part in _AFTER_SPACE.split(value):
        if current and len(literal(current + part)) > budget:
            chunks.append(current)
            current = part
        else:
            current += part
    chunks.append(current)
    return [literal(chunk) for chunk in chunks]


def doc_text(value: str) -> str:
    """Free text made safe to sit inside a ``\"\"\"`` docstring.

    Descriptions and table names are tenant-authored with no pattern, and
    ``hiro generate`` writes its output into the customer's repository — so a quote,
    a backslash or a newline in one would end the docstring and turn whatever follows
    into source. ``json.dumps`` escapes all three; the quotes it adds are stripped.
    """
    return literal(value)[1:-1]


def _is_emittable(name: str) -> bool:
    """Whether ``name: T`` is legal in a class body, or needs the functional form."""
    return name.isidentifier() and not keyword.iskeyword(name)


def _class_form(name: str, members: list[Member], doc: str) -> str:
    lines = [docstring(doc_text(doc), INDENT), ""] if doc else []
    annotated = [
        wrap_expression(f"{INDENT}{key}: ", annotation, INDENT) for key, annotation in members
    ]
    lines.extend(annotated or [EMPTY_BODY])
    return f"class {name}(TypedDict):\n" + "\n".join(lines) + "\n"


def _functional_form(name: str, members: list[Member]) -> str:
    """The ``Name = TypedDict("Name", {...})`` spelling, for keys that are not identifiers.

    The API's field-name pattern admits ``class``, ``from`` and ``import``, and a
    generated ``class Reply(TypedDict): class: str`` is a ``SyntaxError`` that takes
    the whole module — every agent, not just the one — down with it.
    """
    inner = INDENT * 2
    body = (
        f"\n{wrap_expression(f'{inner}{literal(key)}: ', annotation, inner, ITEM_SEPARATOR)}"
        for key, annotation in members
    )
    entries = "".join(body)
    return f"{name} = TypedDict(\n{INDENT}{literal(name)},\n{INDENT}{{{entries}\n{INDENT}}},\n)\n"


def _typed_dict(name: str, members: list[Member], doc: str = "") -> str:
    if all(_is_emittable(key) for key, _ in members):
        return _class_form(name, members, doc)
    return _functional_form(name, members)


def _shape(
    fields: list[ManifestField], owner: str, names: TypeNames
) -> tuple[list[str], list[Member]]:
    """The nested classes one object needs, and the members that name them.

    The classes are minted here rather than recomputed per member, so the annotation a
    member carries is the name the class was actually emitted under.
    """
    blocks: list[str] = []
    members: list[Member] = []
    for field in fields:
        child = ""
        if field["type"] == "object" and field["fields"]:
            child = names.take(f"{owner}{pascal_case(field['name'])}")
            nested, inner = _shape(field["fields"], child, names)
            blocks.extend(nested)
            blocks.append(_typed_dict(child, inner))
        members.append(_member(field, child))
    return blocks, members


def emit_output_schema(name: str, schema: ManifestSchema, names: TypeNames) -> str:
    """One output schema as a ``TypedDict``, preceded by any nested shapes it needs.

    ``name`` is expected to have come from ``names`` already; the registry is passed in
    so the nested shapes are unique against the whole module rather than this schema.
    """
    blocks, members = _shape(schema.get("fields") or [], name, names)
    return "\n\n".join([*blocks, _typed_dict(name, members)])


def _column(column: ManifestColumn) -> Member:
    inner = COLUMN_TYPES.get(column["type"], ANY_TYPE)
    return (column["name"], inner if column["required"] else f"NotRequired[{inner}]")


def emit_table_row(name: str, table: ManifestTable, doc: str = "") -> str:
    """One table's row shape as a ``TypedDict``."""
    columns = [_column(column) for column in table.get("columns") or []]
    return _typed_dict(name, columns, doc)
