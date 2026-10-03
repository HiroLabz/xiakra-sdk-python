"""The three forms ``schema=`` takes, and turning a run's ``output`` back into what was asked.

A run can be held to a schema three ways: by the NAME of one saved on the agent, by a
JSON Schema ``dict`` sent with the call, or by a Pydantic model CLASS, whose JSON Schema
is sent the same way. The API receives a name as ``output_schema`` and a schema as
``output_schema_inline``; inline schemas need a secret API key or a console session.

Pydantic is not a dependency of this package. A model class is recognised by the two
methods every Pydantic v2 model has, ``model_json_schema`` and ``model_validate``, so a
project that uses Pydantic gets instances back and one that does not pays nothing.
"""

from __future__ import annotations

from typing import Any, Final, Protocol, runtime_checkable

from hiro_ai.types import JsonObject

NAMED_FIELD: Final[str] = "output_schema"
INLINE_BODY_FIELD: Final[str] = "output_schema_inline"


@runtime_checkable
class ModelClass(Protocol):
    """What a Pydantic v2 model class offers; matched structurally, never imported."""

    def model_json_schema(self) -> JsonObject: ...

    def model_validate(self, obj: Any) -> Any: ...


SchemaOption = str | JsonObject | type[Any]
"""A saved schema's name, a JSON Schema object, or a Pydantic model class."""


def is_model_class(schema: object) -> bool:
    """Whether ``schema`` is a model class (a type offering the Pydantic v2 methods)."""
    return isinstance(schema, type) and isinstance(schema, ModelClass)


def schema_fields(schema: SchemaOption | None) -> JsonObject:
    """The request fields for ``schema``: a name, an inline JSON Schema, or nothing."""
    if schema is None:
        return {}
    if isinstance(schema, str):
        return {NAMED_FIELD: schema}
    if isinstance(schema, dict):
        return {INLINE_BODY_FIELD: schema}
    if is_model_class(schema):
        return {INLINE_BODY_FIELD: schema.model_json_schema()}
    raise TypeError(
        "schema= takes a saved schema name, a JSON Schema dict or a Pydantic model class."
    )


def _without_nulls(output: JsonObject) -> JsonObject:
    return {key: value for key, value in output.items() if value is not None}


def parse_output(output: Any, schema: SchemaOption | None) -> Any:
    """``output`` as the caller asked for it: a model instance for a model class.

    The API always sends every property and spells a missing optional one as ``null``, so
    a model field with a non-null default is retried with the nulls dropped and its
    default applied.
    """
    if output is None or not is_model_class(schema):
        return output
    model: Any = schema
    try:
        return model.model_validate(output)
    except ValueError:
        if not isinstance(output, dict):
            raise
        return model.model_validate(_without_nulls(output))
