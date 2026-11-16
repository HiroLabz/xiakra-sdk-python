"""``ConnectedAgent``: an agent in your code, managed in Xiakra Studio (ADR-0046).

The agent pulls ``GET /v1/connected/{agent_id}/config`` once at start, then every
``poll_seconds`` on a daemon thread with the last ETag. That covers the instructions, the
managed tools, the guardrail config and the approval rules. When Xiakra is unreachable, the
agent keeps the version it has, then the disk cache, then the instructions passed in code
(``source`` says which).

Gates run in this process. ``check_input``/``check_output`` ask Xiakra to judge text, and
``guard_tool_call`` / ``gate(tool)`` hold a call a rule says needs approval. When Xiakra cannot
answer, the environment's fail mode decides: guardrails fail open by default, approvals fail
closed. The SDK reports which gates this process actually applies, so Studio never shows a
gate as enforced when it is not.
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import random
import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Final, Literal

import httpx

from hiro_ai.connect._cache import (
    CachedConfig,
    cache_path,
    gate_fields,
    read_cache,
    write_cache,
)
from hiro_ai.connect._gates import GuardResult, OnRefuse, ToolDecision, gate_tool
from hiro_ai.connect._managed import ManagedTool
from hiro_ai.connect._tools import describe_all

LOGGER = logging.getLogger("hiro_ai.connect")
CONFIG_PATH: Final[str] = "/v1/connected/{agent_id}/config"
CODE_TOOLS_PATH: Final[str] = "/v1/connected/{agent_id}/code-tools"
INSTANCE_PATH: Final[str] = "/v1/connected/{agent_id}/instance"
GUARDRAILS_PATH: Final[str] = "/v1/connected/{agent_id}/guardrails/check"
TOOL_CALL_PATH: Final[str] = "/v1/connected/{agent_id}/tool-calls/check"
APPROVAL_PATH: Final[str] = "/v1/connected/{agent_id}/approvals/{approval_id}"
INVOKE_PATH: Final[str] = "/v1/connected/{agent_id}/tools/{key}/invoke"
APPROVAL_POLL_SECONDS: Final[float] = 2.0
NOT_SERVED_REFUSAL: Final[str] = "Tool call refused: {key} is not served to this environment."
MAX_BACKOFF_SECONDS: Final[float] = 300.0
REQUEST_TIMEOUT_SECONDS: Final[float] = 10.0
NO_PUBLISHED_CONFIG: Final[str] = "no_published_config"
FALLBACK_WARNING: Final[str] = (
    "Xiakra has no published instructions for this environment yet; using the "
    "fallback instructions passed to connect()."
)

Source = Literal["live", "cache", "fallback"]


class ConnectedAgent:
    """The instructions this environment is served, kept current in the background."""

    def __init__(
        self,
        *,
        agent_id: str,
        api_key: str,
        base_url: str,
        fallback_instructions: str,
        poll_seconds: float,
        cache_dir: str | Path,
        transport: httpx.BaseTransport | None = None,
        on_change: Callable[[ConnectedAgent], None] | None = None,
        start_polling: bool = True,
        capture_content: bool | None = None,
    ) -> None:
        self.agent_id = agent_id
        self._capture_content = capture_content
        self._enforcing: set[str] = set()
        self._frameworks: set[str] = set()
        self._reported: tuple[frozenset[str], frozenset[str]] | None = None
        self._sleep: Callable[[float], None] = time.sleep
        self._report_lock = threading.Lock()
        self._fallback = fallback_instructions
        self._poll_seconds = max(1.0, poll_seconds)
        self._cache_file = cache_path(cache_dir, agent_id)
        self._on_change = on_change
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._warned_fallback = False
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=REQUEST_TIMEOUT_SECONDS,
            transport=transport,
            follow_redirects=False,
        )
        self._current: CachedConfig | None = None
        self._source: Source = "fallback"
        cached = read_cache(self._cache_file, agent_id)
        if cached is not None:
            self._current, self._source = cached, "cache"
        self._safe_refresh()
        if self._source == "fallback":
            self._warn_fallback()
        self._thread: threading.Thread | None = None
        self._reports = start_polling
        if start_polling:
            self._thread = threading.Thread(
                target=self._poll, name="xiakra-config-poll", daemon=True
            )
            self._thread.start()
            self._report_soon()

    @property
    def instructions(self) -> str:
        """The served instructions, or the fallback passed in code."""
        with self._lock:
            return self._current.instructions if self._current else self._fallback

    @property
    def variables(self) -> dict[str, str]:
        with self._lock:
            return dict(self._current.variables) if self._current else {}

    @property
    def version(self) -> int | None:
        """The published version in use, or ``None`` on the fallback."""
        with self._lock:
            return self._current.version if self._current else None

    @property
    def source(self) -> Source:
        """``live`` (from Xiakra), ``cache`` (from disk) or ``fallback`` (from code)."""
        with self._lock:
            return self._source

    def refresh(self) -> bool:
        """Pull now. True when the served version changed. Raises on network errors."""
        etag = self._current.etag if self._current else None
        response = self._client.get(
            CONFIG_PATH.format(agent_id=self.agent_id),
            headers={"If-None-Match": etag} if etag else None,
        )
        if response.status_code == httpx.codes.NOT_MODIFIED:
            with self._lock:
                self._source = "live"
            return False
        if response.status_code == httpx.codes.NOT_FOUND and _error_code(response) == (
            NO_PUBLISHED_CONFIG
        ):
            return False
        response.raise_for_status()
        body = response.json()
        fresh = CachedConfig(
            agent_id=self.agent_id,
            version=int(body["version"]),
            etag=response.headers.get("etag", ""),
            instructions=str(body["instructions"]),
            variables={str(k): str(v) for k, v in (body.get("variables") or {}).items()},
            fetched_at=datetime.now(UTC).isoformat(),
            **gate_fields(body),
        )
        with self._lock:
            changed = self._current is None or self._current.version != fresh.version
            self._current, self._source = fresh, "live"
        write_cache(self._cache_file, fresh)
        if changed:
            LOGGER.info("Xiakra instructions version %s is now in use.", fresh.version)
            if self._on_change is not None:
                self._on_change(self)
        return changed

    def _safe_refresh(self) -> bool:
        try:
            return self.refresh()
        except Exception as error:  # noqa: BLE001 - polling must never take the app down
            LOGGER.warning("Could not reach Xiakra for instructions: %s", type(error).__name__)
            return False

    def _warn_fallback(self) -> None:
        if not self._warned_fallback:
            self._warned_fallback = True
            LOGGER.warning(FALLBACK_WARNING)

    def _poll(self) -> None:
        delay = self._poll_seconds
        while not self._stop.wait(delay):
            try:
                self.refresh()
                delay = self._poll_seconds
            except Exception as error:  # noqa: BLE001 - keep polling with backoff
                LOGGER.debug("Xiakra config poll failed: %s", type(error).__name__)
                delay = min(MAX_BACKOFF_SECONDS, delay * 2) * random.uniform(0.8, 1.2)  # noqa: S311

    # --- tools and gates (phases 2 and 3) -------------------------------------------------

    @property
    def capture_content(self) -> bool:
        """Whether text and arguments may reach Xiakra: ``connect()``'s setting, else observe's."""
        if self._capture_content is not None:
            return self._capture_content
        try:
            from hiro_ai.observe._state import runtime
        except ImportError:  # pragma: no cover - observe ships with the package
            return True
        settings = runtime.settings
        return True if settings is None else bool(settings.capture_content)

    @property
    def tools(self) -> list[ManagedTool]:
        """The Xiakra-managed tools this environment is served, callable from code."""
        with self._lock:
            entries = list(self._current.tools) if self._current else []
        return [ManagedTool(self, entry) for entry in entries]

    def tool(self, key: str) -> ManagedTool:
        """One served managed tool; ``KeyError`` when this environment is not served it."""
        for managed in self.tools:
            if key in (managed.key, managed.name):
                return managed
        raise KeyError(key)

    @property
    def guardrails_configured(self) -> bool:
        with self._lock:
            return bool(self._current and self._current.guardrails is not None)

    @property
    def approval_rules(self) -> list[dict[str, str]]:
        with self._lock:
            return list(self._current.approval_rules) if self._current else []

    def _fail_mode(self, gate: str) -> str:
        with self._lock:
            modes = self._current.fail_modes if self._current else {}
        return modes.get(gate, "closed" if gate == "approvals" else "open")

    def register_tools(self, tools: Iterable[Any], *, framework: str | None = None) -> int:
        """Report the tools your code defines, so Studio shows them. Schemas only.

        Returns how many were reported; 0 when Xiakra could not be reached (never raises).
        """
        specs = describe_all(tools, framework=framework)
        with self._lock:
            self._frameworks.update(spec.framework for spec in specs if spec.framework)
        try:
            response = self._client.put(
                CODE_TOOLS_PATH.format(agent_id=self.agent_id),
                json={"tools": [spec.payload() for spec in specs]},
            )
            response.raise_for_status()
        except Exception as error:  # noqa: BLE001 - reporting must never stop the app
            LOGGER.warning("Could not report tools to Xiakra: %s", _describe(error))
            return 0
        self._report_soon()
        return len(specs)

    def _enforce(self, gate: str) -> None:
        with self._lock:
            new = gate not in self._enforcing
            self._enforcing.add(gate)
        if new:
            self._report_soon()

    def _check(self, stage: str, text: str) -> GuardResult:
        self._enforce("guardrails")
        if not self.guardrails_configured:
            return GuardResult("allow", [])
        try:
            response = self._client.post(
                GUARDRAILS_PATH.format(agent_id=self.agent_id),
                json={"stage": stage, "text": text, "capture_content": self.capture_content},
            )
            response.raise_for_status()
            body = response.json()
        except Exception as error:  # noqa: BLE001 - the fail mode decides
            closed = self._fail_mode("guardrails") == "closed"
            LOGGER.warning("Xiakra guardrail check failed: %s", _describe(error))
            reason = "Xiakra could not check this text."
            return GuardResult("block" if closed else "allow", [reason], skipped=True)
        return GuardResult(
            decision=body.get("decision", "allow"),
            reasons=list(body.get("reasons") or []),
            redacted_text=body.get("redacted_text"),
        )

    def check_input(self, text: str) -> GuardResult:
        """Judge a user message before the model sees it."""
        return self._check("input", text)

    def check_output(self, text: str) -> GuardResult:
        """Judge the model's reply before your user sees it."""
        return self._check("output", text)

    def check_tool_result(self, text: str) -> GuardResult:
        """Judge a tool's output before it goes back to the model."""
        return self._check("tool_result", text)

    async def acheck_input(self, text: str) -> GuardResult:
        return await asyncio.to_thread(self.check_input, text)

    async def acheck_output(self, text: str) -> GuardResult:
        return await asyncio.to_thread(self.check_output, text)

    def _needs_check(self, name: str) -> bool:
        return any(fnmatch.fnmatchcase(name, rule["tool_pattern"]) for rule in self.approval_rules)

    def guard_tool_call(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> ToolDecision:
        """Whether one call may run. Blocks while a person decides, up to the timeout.

        A call no rule names is allowed without a network call. A held call is denied when
        the approval is rejected, expires or the wait times out (Studio's approval timeout,
        or ``timeout``).
        """
        self._enforce("approvals")
        if not self._needs_check(name):
            return ToolDecision(True, "allow")
        try:
            response = self._client.post(
                TOOL_CALL_PATH.format(agent_id=self.agent_id),
                json={
                    "tool_name": name,
                    "arguments": arguments or {},
                    "capture_content": self.capture_content,
                },
            )
            response.raise_for_status()
            body = response.json()
        except Exception as error:  # noqa: BLE001 - the fail mode decides
            LOGGER.warning("Xiakra tool-call check failed: %s", _describe(error))
            if self._fail_mode("approvals") == "open":
                return ToolDecision(True, "skipped", "Xiakra could not be reached.")
            return ToolDecision(False, "deny", "Xiakra could not be reached to approve it.")
        if body.get("decision") == "allow":
            return ToolDecision(True, "allow")
        if body.get("decision") == "deny":
            return ToolDecision(False, "deny", body.get("reason") or "A policy rule blocks it.")
        return self._wait_for(str(body.get("approval_id")), timeout)

    def _wait_for(self, approval_id: str, timeout: float | None) -> ToolDecision:
        with self._lock:
            limit = self._current.approval_timeout_seconds if self._current else 600
        deadline = time.monotonic() + (timeout if timeout is not None else limit)
        url = APPROVAL_PATH.format(agent_id=self.agent_id, approval_id=approval_id)
        while True:
            try:
                response = self._client.get(url)
                response.raise_for_status()
                status = response.json().get("status")
            except Exception as error:  # noqa: BLE001 - keep waiting until the deadline
                LOGGER.debug("Approval status check failed: %s", _describe(error))
                status = "pending"
            if status == "approved":
                return ToolDecision(True, "approved", approval_id=approval_id)
            if status == "denied":
                return ToolDecision(False, "rejected", "A person rejected it.", approval_id)
            if status == "expired":
                return ToolDecision(False, "expired", "The approval expired.", approval_id)
            if time.monotonic() >= deadline:
                return ToolDecision(False, "timeout", "No one approved it in time.", approval_id)
            self._sleep(APPROVAL_POLL_SECONDS)

    async def aguard_tool_call(
        self, name: str, arguments: dict[str, Any] | None = None, *, timeout: float | None = None
    ) -> ToolDecision:
        return await asyncio.to_thread(self.guard_tool_call, name, arguments, timeout=timeout)

    def gate(self, tool: Any, *, on_refuse: OnRefuse = "return") -> Any:
        """``tool`` with approvals in front of every call (functions, LangChain, OpenAI Agents)."""
        gated = gate_tool(tool, lambda name, args: self.guard_tool_call(name, args), on_refuse)
        self._enforce("approvals")
        return gated

    def _invoke_managed(self, key: str, arguments: dict[str, Any]) -> str:
        if key not in {tool.key for tool in self.tools}:
            return NOT_SERVED_REFUSAL.format(key=key)
        decision = self.guard_tool_call(key, arguments)
        if not decision.allowed:
            return decision.refusal
        try:
            response = self._client.post(
                INVOKE_PATH.format(agent_id=self.agent_id, key=key),
                json={"arguments": arguments, "approval_id": decision.approval_id},
            )
        except Exception as error:  # noqa: BLE001 - the model reads the failure
            return f"Tool call failed: {_describe(error)}"
        if response.status_code >= 400:
            message = _error_message(response) or f"HTTP {response.status_code}"
            return f"Tool call failed: {message}"
        return str(response.json().get("output", ""))

    def report_instance(self) -> bool:
        """Tell Xiakra which gates and frameworks this process applies. Never raises.

        Reports are sent one at a time, each with the state at send time, so an older
        report can never land after a newer one.
        """
        with self._report_lock:
            return self._send_report()

    def _send_report(self) -> bool:
        with self._lock:
            state = (frozenset(self._enforcing), frozenset(self._frameworks))
        try:
            response = self._client.put(
                INSTANCE_PATH.format(agent_id=self.agent_id),
                json={
                    "sdk_language": "python",
                    "sdk_version": _sdk_version(),
                    "frameworks": sorted(state[1]),
                    "enforced_gates": sorted(state[0]),
                },
            )
            response.raise_for_status()
        except Exception as error:  # noqa: BLE001
            LOGGER.debug("Could not report this instance to Xiakra: %s", _describe(error))
            return False
        with self._lock:
            self._reported = state
        return True

    def _report_soon(self) -> None:
        """Send the instance report off the caller's thread, when it changed."""
        if not self._reports:
            return
        with self._lock:
            state = (frozenset(self._enforcing), frozenset(self._frameworks))
            if state == self._reported:
                return
        threading.Thread(target=self.report_instance, name="xiakra-report", daemon=True).start()

    def close(self) -> None:
        """Stop polling and close the HTTP client."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=REQUEST_TIMEOUT_SECONDS)
        self._client.close()

    def __enter__(self) -> ConnectedAgent:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _sdk_version() -> str:
    try:
        return metadata.version("hiro-ai")[:32]
    except metadata.PackageNotFoundError:
        return "0.0.0"


def _describe(error: BaseException) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        return _error_message(error.response) or f"HTTP {error.response.status_code}"
    return type(error).__name__


def _error_message(response: httpx.Response) -> str | None:
    try:
        error = response.json().get("error")
    except ValueError:
        return None
    return str(error.get("message")) if isinstance(error, dict) else None


def _error_code(response: httpx.Response) -> str | None:
    try:
        error = response.json().get("error")
    except ValueError:
        return None
    return error.get("code") if isinstance(error, dict) else None
