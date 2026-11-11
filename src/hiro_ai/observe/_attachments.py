"""Upload a file against one step: ``POST /v1/otlp/v1/attachments`` (P04, decision 10).

Uploads run on a small worker pool so ``attach()`` never blocks the app on the network, and
``flush()`` waits for them. A failed upload logs one warning and is never raised. The body
is multipart, keyed by the step's OTLP trace and span ids, so it does not matter whether
the upload or the span reaches the server first.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Final

import httpx

from hiro_ai.observe._config import SCOPE_NAME, ObserveSettings

LOGGER = logging.getLogger(SCOPE_NAME)

MAX_ATTACHMENT_BYTES: Final[int] = 5_000_000
UPLOAD_TIMEOUT_SECONDS: Final[float] = 30.0
UPLOAD_WORKERS: Final[int] = 2
DEFAULT_NAME: Final[str] = "attachment"
DEFAULT_MIME: Final[str] = "application/octet-stream"
TEXT_MIME: Final[str] = "text/plain"
UNREADABLE_WARNING: Final[str] = "hiro_ai.observe could not read the attachment (%s)."
TOO_LARGE_WARNING: Final[str] = "hiro_ai.observe skipped an attachment over %d bytes."
EMPTY_WARNING: Final[str] = "hiro_ai.observe skipped an empty attachment."
UPLOAD_FAILED_WARNING: Final[str] = "hiro_ai.observe could not upload an attachment (%s)."

type AttachmentData = bytes | bytearray | str | Path | os.PathLike[str]


class _Uploads:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.pool: ThreadPoolExecutor | None = None
        self.pending: set[Future[None]] = set()


_uploads = _Uploads()


def _read(data: AttachmentData) -> tuple[bytes, str | None] | None:
    """The bytes to send and the file name they came from, or ``None`` when unreadable."""
    if isinstance(data, bytes | bytearray):
        return bytes(data), None
    if isinstance(data, str):
        return data.encode("utf-8"), None
    path = Path(data)
    try:
        with path.open("rb") as handle:
            return handle.read(MAX_ATTACHMENT_BYTES + 1), path.name
    except OSError as error:
        LOGGER.warning(UNREADABLE_WARNING, type(error).__name__)
        return None


def _media_type(data: AttachmentData, name: str, mime: str | None) -> str:
    if mime:
        return mime
    guessed, _encoding = mimetypes.guess_type(name)
    if guessed:
        return guessed
    return TEXT_MIME if isinstance(data, str) else DEFAULT_MIME


def _upload(
    settings: ObserveSettings, form: dict[str, str], name: str, body: bytes, mime: str
) -> None:
    try:
        response = httpx.post(
            settings.attachments_endpoint,
            headers=settings.headers,
            data=form,
            files={"file": (name, body, mime)},
            timeout=UPLOAD_TIMEOUT_SECONDS,
        )
    except Exception as error:
        LOGGER.warning(UPLOAD_FAILED_WARNING, type(error).__name__)
        return
    if response.is_error:
        LOGGER.warning(UPLOAD_FAILED_WARNING, response.status_code)


def enqueue(
    settings: ObserveSettings,
    *,
    trace_id: str,
    span_id: str,
    data: AttachmentData,
    name: str | None,
    mime: str | None,
    agent_id: str | None,
) -> bool:
    """Queue one upload. ``False`` when the data could not be sent at all."""
    read = _read(data)
    if read is None:
        return False
    body, file_name = read
    if not body:
        LOGGER.warning(EMPTY_WARNING)
        return False
    if len(body) > MAX_ATTACHMENT_BYTES:
        LOGGER.warning(TOO_LARGE_WARNING, MAX_ATTACHMENT_BYTES)
        return False
    label = name or file_name or DEFAULT_NAME
    form = {"trace_id": trace_id, "span_id": span_id, "name": label}
    if agent_id:
        form["agent_id"] = agent_id
    media_type = _media_type(data, label, mime)
    with _uploads.lock:
        if _uploads.pool is None:
            _uploads.pool = ThreadPoolExecutor(
                max_workers=UPLOAD_WORKERS, thread_name_prefix="hiro-observe-upload"
            )
        future = _uploads.pool.submit(_upload, settings, form, label, body, media_type)
        _uploads.pending.add(future)
    future.add_done_callback(_finished)
    return True


def _finished(future: Future[None]) -> None:
    with _uploads.lock:
        _uploads.pending.discard(future)


def drain(timeout_seconds: float) -> bool:
    """Wait for queued uploads. ``False`` when some were still running at the timeout."""
    deadline = time.monotonic() + timeout_seconds
    with _uploads.lock:
        waiting = list(_uploads.pending)
    for future in waiting:
        remaining = deadline - time.monotonic()
        if remaining <= 0 and not future.done():
            return False
        try:
            future.result(timeout=max(remaining, 0))
        except TimeoutError:
            return False
    return True


def reset() -> None:
    with _uploads.lock:
        pool, _uploads.pool = _uploads.pool, None
        _uploads.pending.clear()
    if pool is not None:
        pool.shutdown(wait=True)
