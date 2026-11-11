"""Run filters: the JSON conditions run search takes, and the compact ``field~op~value`` text.

The grammar belongs to the API (``domain/log_filters.py``): a condition is
``{"field": ..., "op": ..., "value": ...}`` with ``op`` one of ``is``, ``is_not``, ``contains``,
``gt``, ``lt``, ``between`` (a two-item list) or ``is_empty`` (no value). The API checks every
condition and answers 422 for one it does not know, so this module only builds, spells and reads
them. The text form is the one the console keeps in its address bar; ``hiro trace export
--filter`` takes it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote, unquote

type Condition = dict[str, Any]
type Filters = Sequence[Condition] | str

FIELD_SEPARATOR = "~"
FILTER_SEPARATOR = ";"
LIST_SEPARATOR = ","
URL_SAFE = "!*'()"
IS_EMPTY = "is_empty"
BETWEEN = "between"


class FilterError(ValueError):
    """A filter that cannot be spelled or read."""


def where(field: str, op: str, value: Any = None) -> Condition:
    """One condition, for example ``where("status", "is", "error")``."""
    condition: Condition = {"field": field, "op": op}
    if op != IS_EMPTY:
        condition["value"] = value
    return condition


def _component(value: str) -> str:
    return quote(value, safe=URL_SAFE).replace("~", "%7E")


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def encode(conditions: Sequence[Condition]) -> str:
    """The compact text form of ``conditions``."""
    parts: list[str] = []
    for item in conditions:
        value = item.get("value")
        if isinstance(value, list | tuple):
            spelled = LIST_SEPARATOR.join(_component(_text(part)) for part in value)
        else:
            spelled = _component(_text(value))
        parts.append(FIELD_SEPARATOR.join((_component(str(item["field"])), item["op"], spelled)))
    return FILTER_SEPARATOR.join(parts)


def decode(text: str) -> list[Condition]:
    """The conditions a compact text names. Values stay text; the API types them."""
    if not text.strip():
        return []
    conditions: list[Condition] = []
    for part in text.split(FILTER_SEPARATOR):
        pieces = part.split(FIELD_SEPARATOR, 2)
        if len(pieces) != 3:
            raise FilterError(f"Malformed filter {part!r}. Write field~op~value.")
        field, op, raw = unquote(pieces[0]), pieces[1], pieces[2]
        if op == IS_EMPTY:
            conditions.append(where(field, op))
        elif op == BETWEEN:
            conditions.append(where(field, op, [unquote(piece) for piece in raw.split(",")]))
        else:
            conditions.append(where(field, op, unquote(raw)))
    return conditions


def as_param(filters: Filters | None) -> str | None:
    """The JSON ``filter`` query value for conditions, or for text already in compact form."""
    if filters is None:
        return None
    if isinstance(filters, str) and filters.lstrip().startswith("["):
        return filters
    conditions = decode(filters) if isinstance(filters, str) else list(filters)
    return json.dumps(conditions, separators=(",", ":")) if conditions else None


__all__ = ["Condition", "FilterError", "Filters", "as_param", "decode", "encode", "where"]
