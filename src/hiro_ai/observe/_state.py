"""What one process knows about observe: the running pipeline, the toggle, the flush counts.

Importable without the ``observe`` extra, so ``flush()``, ``disable()`` and the rest stay
harmless no-ops in an app that never installed OpenTelemetry.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any

from hiro_ai.observe._config import ObserveSettings, disabled_by_environment


@dataclass(frozen=True)
class FlushReport:
    """What happened to the spans since the previous flush.

    ``dropped`` counts spans a failed export lost, spans the server refused through OTLP's
    ``partialSuccess`` and spans that never reached the exporter. Truthy when nothing was
    dropped and the flush finished inside its timeout.
    """

    exported: int = 0
    dropped: int = 0
    timed_out: bool = False
    rejection: str | None = None

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.dropped == 0

    def __bool__(self) -> bool:
        return self.ok


class ExportCounts:
    """Thread-safe tally between flushes; the exporter's worker thread writes to it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handed = 0
        self._sent = 0
        self._failed = 0
        self._rejected = 0
        self._rejection: str | None = None

    def handed_off(self) -> None:
        with self._lock:
            self._handed += 1

    def settled(self, count: int, *, ok: bool) -> None:
        with self._lock:
            if ok:
                self._sent += count
            else:
                self._failed += count

    def rejected(self, count: int, message: str | None) -> None:
        with self._lock:
            self._rejected += count
            self._rejection = message or self._rejection

    def pending(self) -> int:
        """Spans handed off so far; read before a flush so later spans do not count as lost."""
        with self._lock:
            return self._handed

    def report(self, *, handed_before_flush: int, timed_out: bool) -> FlushReport:
        with self._lock:
            settled = self._sent + self._failed
            lost = 0 if timed_out else max(handed_before_flush - settled, 0)
            report = FlushReport(
                exported=max(self._sent - self._rejected, 0),
                dropped=self._failed + self._rejected + lost,
                timed_out=timed_out,
                rejection=self._rejection,
            )
            self._handed = max(self._handed - settled - lost, 0)
            self._sent = self._failed = self._rejected = 0
            self._rejection = None
            return report


class Runtime:
    """The pipeline ``init()`` started, shared by every module of the package."""

    def __init__(self) -> None:
        self.processor: Any = None
        self.provider: Any = None
        self.settings: ObserveSettings | None = None
        self.environment: str | None = None
        self.forced_enabled: bool | None = None
        self.counts = ExportCounts()

    def reset(self) -> None:
        self.processor = None
        self.provider = None
        self.settings = None
        self.environment = None
        self.forced_enabled = None
        self.counts = ExportCounts()


runtime = Runtime()


def is_enabled() -> bool:
    """A runtime ``disable()`` or ``enable()`` first, then ``HIRO_OBSERVE_DISABLED``."""
    if runtime.forced_enabled is not None:
        return runtime.forced_enabled
    return not disabled_by_environment(os.environ)
