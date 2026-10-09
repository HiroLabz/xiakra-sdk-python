"""What the agent can read: its documents, and the providers that index them."""

from __future__ import annotations

from hiro_ai.constants import DEFAULT_SEARCH_LIMIT, EXTRACT_PATH, HTTP_POST
from hiro_ai.http import RequestSpec
from hiro_ai.resources.base import Call, Namespace, ProviderConfig, page, segment
from hiro_ai.upload import FileContent, extract_parts, upload_parts

VECTOR_PATH = "/vector"
OCR_PATH = "/ocr"
RERANK_PATH = "/rerank"
WEB_SEARCH_PATH = "/web-search"


class Knowledge[R](Namespace[R]):
    """Documents this agent can read and cite, and the providers behind them."""

    def __init__(self, base: str, call: Call[R]) -> None:
        super().__init__(f"{base}/documents", call)
        self.vector: ProviderConfig[R] = ProviderConfig(f"{base}{VECTOR_PATH}", call)
        self.ocr: ProviderConfig[R] = ProviderConfig(f"{base}{OCR_PATH}", call)
        self.rerank: ProviderConfig[R] = ProviderConfig(f"{base}{RERANK_PATH}", call)
        self.web_search: ProviderConfig[R] = ProviderConfig(f"{base}{WEB_SEARCH_PATH}", call)

    def list(self, *, limit: int | None = None, offset: int | None = None) -> R:
        return self._get(page(limit, offset))

    def get(self, document_id: str) -> R:
        return self._get(f"/{segment(document_id)}")

    def refresh(self, document_id: str) -> R:
        """Re-fetch a URL-sourced document and re-index it."""
        return self._post(f"/{segment(document_id)}/refresh")

    def add(
        self,
        *,
        file: FileContent | None = None,
        filename: str | None = None,
        mime_type: str | None = None,
        url: str | None = None,
        user: str | None = None,
    ) -> R:
        """Upload one document, or hand the API a URL to fetch. Multipart, never JSON."""
        files, fields = upload_parts(
            file=file, filename=filename, mime_type=mime_type, url=url, user=user
        )
        return self._call(RequestSpec(self._base, method=HTTP_POST, files=files, data=fields))

    def search(self, text: str, *, user: str | None = None, limit: int = DEFAULT_SEARCH_LIMIT) -> R:
        return self._post("/search", {"query": text, "limit": limit, "end_user": user})

    def extract(
        self,
        file: FileContent,
        schema: str,
        *,
        filename: str | None = None,
        mime_type: str | None = None,
        instructions: str | None = None,
    ) -> R:
        """Pull named fields out of one file, against *this* agent's schema registry.

        The same route as ``client.documents.extract``, reached through a handle: the
        workspace twin names no agent, so it resolves ``schema``, picks a model and
        bills the call on the API key's default agent whichever sibling the caller meant.
        """
        files, fields = extract_parts(
            file, schema, filename=filename, mime_type=mime_type, instructions=instructions
        )
        return self._call(RequestSpec(EXTRACT_PATH, method=HTTP_POST, files=files, data=fields))

    def chunks(self, document_id: str, *, limit: int | None = None) -> R:
        return self._get(f"/{segment(document_id)}/chunks{page(limit)}")

    def delete(self, document_id: str) -> R:
        return self._delete(f"/{segment(document_id)}")
