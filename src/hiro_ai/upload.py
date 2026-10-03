"""The routes that take a file, not JSON.

``POST /v1/documents``, ``POST /v1/agents/{id}/documents`` and
``POST /v1/documents/extract`` are declared with ``UploadFile`` + ``Form(...)``
parameters, so a JSON body reaches them as no fields at all and the API answers 422
(``Provide exactly one of 'file' or 'url'.``) every single time. Building the
multipart parts here keeps that shape in one place, and off the caller.
"""

from __future__ import annotations

from hiro_ai.constants import (
    DEFAULT_UPLOAD_FILENAME,
    DEFAULT_UPLOAD_MIME,
    END_USER_FIELD,
    FILE_FIELD,
    INSTRUCTIONS_FIELD,
    OUTPUT_SCHEMA_FIELD,
    UPLOAD_URL_FIELD,
)

type FileContent = bytes | str
"""The bytes to send. A ``str`` is encoded as UTF-8 before it goes on the wire."""

type FileParts = dict[str, tuple[str, bytes, str]]
type FormFields = dict[str, str]


def _file_part(file: FileContent, filename: str | None, mime_type: str | None) -> FileParts:
    """One multipart file part, always declaring its own content type.

    The API refuses a document whose mime it does not recognise, and an undeclared
    part arrives as ``application/octet-stream`` — which fails every ingest with
    "Unsupported document mime type". So text is declared as text unless told otherwise.
    """
    data = file.encode("utf-8") if isinstance(file, str) else file
    return {
        FILE_FIELD: (filename or DEFAULT_UPLOAD_FILENAME, data, mime_type or DEFAULT_UPLOAD_MIME)
    }


def upload_parts(
    *,
    file: FileContent | None = None,
    filename: str | None = None,
    mime_type: str | None = None,
    url: str | None = None,
    user: str | None = None,
) -> tuple[FileParts, FormFields]:
    """The ``(files, data)`` pair for a document ingest.

    Exactly one of ``file`` and ``url`` — naming both, or neither, is a 400 at the
    edge. ``user`` is the caller's own id for the end user the document is private to.
    """
    files = _file_part(file, filename, mime_type) if file is not None else {}
    fields: FormFields = {}
    if url is not None:
        fields[UPLOAD_URL_FIELD] = url
    if user is not None:
        fields[END_USER_FIELD] = user
    return files, fields


def extract_parts(
    file: FileContent,
    schema: str,
    *,
    filename: str | None = None,
    mime_type: str | None = None,
    instructions: str | None = None,
) -> tuple[FileParts, FormFields]:
    """The ``(files, data)`` pair for a synchronous extraction.

    ``schema`` names an entry in the agent's ``output_schemas`` registry, which is
    what makes the extracted shape tenant-authored and versioned.
    """
    fields: FormFields = {OUTPUT_SCHEMA_FIELD: schema}
    if instructions is not None:
        fields[INSTRUCTIONS_FIELD] = instructions
    return _file_part(file, filename, mime_type), fields
