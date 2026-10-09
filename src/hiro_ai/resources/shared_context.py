"""The workspace's shared business context: knowledge, facts and tables every agent reads.

``client.workspace`` holds the three shared stores; ``agent.shared_context`` answers what
one agent receives from them, who it may ask, and moves its own documents or tables into
the workspace. Kept apart from :mod:`hiro_ai.resources.workspace` because ``client.memory``
there is the older cross-agent search, not the shared fact store.
"""

from __future__ import annotations

from typing import Literal

from hiro_ai.constants import DEFAULT_SEARCH_LIMIT, HTTP_POST
from hiro_ai.http import RequestSpec
from hiro_ai.resources.base import Call, Namespace, page, query, segment
from hiro_ai.resources.tables import Tables
from hiro_ai.upload import FileContent, upload_parts

WORKSPACE_PATH = "/v1/workspace"
KNOWLEDGE_PATH = f"{WORKSPACE_PATH}/knowledge"
FACTS_PATH = f"{WORKSPACE_PATH}/memory"
SHARED_TABLES_BASE = WORKSPACE_PATH

type FactStatus = Literal["approved", "pending"]


class WorkspaceKnowledge[R](Namespace[R]):
    """Documents every agent that uses shared context reads and cites as ``Workspace:``."""

    def list(self, *, limit: int | None = None, offset: int | None = None) -> R:
        return self._get(f"/documents{page(limit, offset)}")

    def get(self, document_id: str) -> R:
        return self._get(f"/documents/{segment(document_id)}")

    def add(
        self,
        *,
        file: FileContent | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
        url: str | None = None,
    ) -> R:
        """Upload one document, or hand the API a URL to fetch. Multipart, never JSON."""
        files, fields = upload_parts(file=file, filename=filename, mime_type=mime_type, url=url)
        return self._call(
            RequestSpec(f"{self._base}/documents", method=HTTP_POST, files=files, data=fields)
        )

    def delete(self, document_id: str) -> R:
        return self._delete(f"/documents/{segment(document_id)}")

    def refresh(self, document_id: str) -> R:
        """Re-fetch a URL-sourced shared document and re-index it."""
        return self._post(f"/documents/{segment(document_id)}/refresh")

    def chunks(self, document_id: str) -> R:
        return self._get(f"/documents/{segment(document_id)}/chunks")

    def search(self, text: str, *, limit: int = DEFAULT_SEARCH_LIMIT) -> R:
        return self._post("/search", {"query": text, "limit": limit})


class WorkspaceFacts[R](Namespace[R]):
    """Short facts about the business; proposed ones wait for a person to approve them."""

    def list(
        self,
        *,
        status: FactStatus | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> R:
        return self._get(query({"status": status, "limit": limit, "offset": offset}))

    def add(self, content: str) -> R:
        return self._post(body={"content": content})

    def approve(self, fact_id: str) -> R:
        return self._post(f"/{segment(fact_id)}/approve")

    def delete(self, fact_id: str) -> R:
        return self._delete(f"/{segment(fact_id)}")


class SharedWorkspace[R]:
    """The workspace's shared stores: knowledge, facts and tables."""

    def __init__(self, call: Call[R]) -> None:
        self.knowledge: WorkspaceKnowledge[R] = WorkspaceKnowledge(KNOWLEDGE_PATH, call)
        self.memory: WorkspaceFacts[R] = WorkspaceFacts(FACTS_PATH, call)
        self.tables: Tables[R] = Tables(SHARED_TABLES_BASE, call)


class AgentSharedContext[R](Namespace[R]):
    """What one agent takes from the shared context, and who it may ask."""

    def preview(self) -> R:
        """The exact business context block this agent receives, with counts."""
        return self._get("/shared-context")

    def handoff_targets(self) -> R:
        """The agents this agent may ask through ``ask_agent``, and who may ask it."""
        return self._get("/handoff-targets")

    def share_document(self, document_id: str) -> R:
        """Move one of this agent's documents into the workspace knowledge base."""
        return self._post(f"/documents/{segment(document_id)}/share")

    def share_table(self, table_id: str) -> R:
        """Move one of this agent's tables into the workspace's shared tables."""
        return self._post(f"/tables/{segment(table_id)}/share")
