"""The agent's own tables, and the rows inside them."""

from __future__ import annotations

from hiro_ai.resources.base import Call, Namespace, page, segment
from hiro_ai.types import JsonObject


class Rows[R](Namespace[R]):
    """Row operations on one of this agent's tables."""

    def list(self, *, limit: int | None = None, offset: int | None = None) -> R:
        return self._get(page(limit, offset))

    def insert(self, row: JsonObject) -> R:
        return self._post(body={"data": row})

    def query(self, spec: JsonObject | None = None) -> R:
        return self._post("/query", spec or {})

    def update(self, row_id: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(row_id)}", {"data": changes})

    def delete(self, row_id: str) -> R:
        return self._delete(f"/{segment(row_id)}")


class Tables[R](Namespace[R]):
    """The agent's tables.

    ``alter`` replaces a table's whole column list while ``alter_column`` edits one in
    place — different routes because replacing the list is how you drop a column, and
    that is not something to do by accident.
    """

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/tables", call)

    def list(self) -> R:
        return self._get()

    def get(self, table_id: str) -> R:
        return self._get(f"/{segment(table_id)}")

    def create(self, spec: JsonObject) -> R:
        return self._post(body=spec)

    def alter(self, table_id: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(table_id)}", changes)

    def alter_column(self, table_id: str, column_name: str, changes: JsonObject) -> R:
        return self._patch(f"/{segment(table_id)}/columns/{segment(column_name)}", changes)

    def delete(self, table_id: str) -> R:
        return self._delete(f"/{segment(table_id)}")

    def rows(self, table_id: str) -> Rows[R]:
        return Rows(f"{self._base}/{segment(table_id)}/rows", self._call)
