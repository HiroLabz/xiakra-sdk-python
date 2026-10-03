"""The Hiro Python tool runtime: the authoring API and the sandbox side of the protocol.

One stdlib-only file. It ships inside the SDK as ``hiro_ai.tools._runtime`` and, byte for
byte, inside the Hiro API, which sends its text into the sandbox with every run. It never
imports ``httpx`` or any other ``hiro_ai`` module, because in the sandbox it is all there is.
"""

import asyncio
import contextlib
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import io
import json
import os
import sys
import traceback
import types
import urllib.parse
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

RUNTIME_VERSION = "1"
PROTOCOL_VERSION = 1
SECRET_PLACEHOLDER = "{{secret:%s}}"  # noqa: S105
ENTRY_FILE = "main.py"
SPEC_ATTRIBUTE = "__hiro_tool__"
LOG_LEVELS = ("debug", "info", "warning", "error", "print")
MAX_LOG_MESSAGE_CHARS = 2000
DEFAULT_MAX_LOG_LINES = 200
PUBLIC_NAMES = ("Context", "Http", "HttpError", "EgressError", "Response", "ToolError", "tool")
Message = dict[str, Any]


class ToolError(Exception):
    """A failure the agent sees as "Tool call failed: <message>"."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class EgressError(ToolError):
    """Hiro refused or could not complete a web request; ``code`` says why."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class HttpError(ToolError):
    """Raised by :meth:`Response.raise_for_status` for a status of 400 or above."""

    def __init__(self, status: int) -> None:
        super().__init__(f"The web request failed with status {status}.")
        self.status = status


class ToolSpec(NamedTuple):
    """What ``@tool`` recorded. The server reads the source instead; local runs use this."""

    name: str
    description: str
    hosts: tuple[str, ...]
    secrets: dict[str, tuple[str, ...]]


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    hosts: list[str] | tuple[str, ...] = (),
    secrets: list[str] | tuple[str, ...] | dict[str, list[str]] = (),
) -> Any:
    """Mark the project's tool function. Returns the function unchanged."""

    def mark(func: Callable[..., Any]) -> Callable[..., Any]:
        pairs = secrets.items() if isinstance(secrets, dict) else ((k, ()) for k in secrets)
        secret_map = {k: tuple(h.lower() for h in v) for k, v in pairs}
        doc = (inspect.getdoc(func) or "").split("\n\n")[0].strip()
        hosts_lower = tuple(h.lower() for h in hosts)
        spec = ToolSpec(name or func.__name__, description or doc, hosts_lower, secret_map)
        setattr(func, SPEC_ATTRIBUTE, spec)
        return func

    return mark(fn) if fn is not None else mark


class Response:
    """One web response as the tool code sees it."""

    def __init__(self, status: int, headers: dict[str, str], text: str, truncated: bool) -> None:
        self.status, self.text, self.truncated = status, text, truncated
        self.headers = {k.lower(): v for k, v in headers.items()}

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise HttpError(self.status)


def _verb(method: str) -> Callable[..., "Response"]:
    def call(self: "Http", url: str, **kwargs: Any) -> Response:
        return self.request(method, url, **kwargs)

    return call


class Http:
    """Synchronous web requests. Every request goes through Hiro, one at a time."""

    def __init__(self, send: Callable[[Message], Response]) -> None:
        self._send = send

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: Any = None,
        data: dict[str, Any] | str | None = None,
        timeout: float | None = None,
    ) -> Response:
        out = {str(k): str(v) for k, v in (headers or {}).items()}
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params, doseq=True)
        body, kind, content_type = None, "none", None
        if json is not None:
            body, kind, content_type = _json_dumps(json), "json", "application/json"
        elif isinstance(data, dict):
            body, kind = urllib.parse.urlencode(data, doseq=True), "form"
            content_type = "application/x-www-form-urlencoded"
        elif isinstance(data, str):
            body, kind = data, "text"
        if content_type and not any(k.lower() == "content-type" for k in out):
            out["Content-Type"] = content_type
        return self._send(
            {"method": method.upper(), "url": url, "headers": out, "body": body}
            | {"body_kind": kind, "timeout": timeout}
        )

    get, post, put = _verb("GET"), _verb("POST"), _verb("PUT")
    patch, delete, head = _verb("PATCH"), _verb("DELETE"), _verb("HEAD")


class Context:
    """The first argument of every tool function."""

    def __init__(
        self, http: Http, livemode: bool, tool_name: str, secret_names: tuple[str, ...], log: Any
    ) -> None:
        self.http, self.livemode, self.tool_name = http, livemode, tool_name
        self._secret_names, self._log = secret_names, log

    def secret(self, name: str) -> str:
        """A placeholder Hiro swaps for the real value on the way out."""
        if name not in self._secret_names:
            raise ToolError(f"The secret {name} isn't declared in @tool(secrets=...).")
        return SECRET_PLACEHOLDER % name

    def log(self, message: str, level: str = "info") -> None:
        self._log(str(message), level if level in LOG_LEVELS else "info")


def _json_dumps(value: Any) -> str:
    return json.dumps(value, allow_nan=False, ensure_ascii=False)


class _Logs:
    """Sends log lines, stopping one past the cap so Hiro can say lines were dropped."""

    def __init__(self, emit: Callable[[Message], None], max_lines: int) -> None:
        self._emit, self._max, self.count = emit, max_lines, 0

    def __call__(self, message: str, level: str) -> None:
        self.count += 1
        if self.count <= self._max + 1:
            self._emit({"t": "log", "level": level, "message": message[:MAX_LOG_MESSAGE_CHARS]})


class _PrintWriter(io.TextIOBase):
    """Stands in for ``sys.stdout``: each printed line becomes a ``print`` log line."""

    def __init__(self, log: _Logs) -> None:
        self._log, self._buffer = log, ""

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        *lines, self._buffer = (self._buffer + text).split("\n")
        for line in lines:
            self._log(line, "print")
        return len(text)

    def flush(self) -> None:
        if self._buffer:
            self._log(self._buffer, "print")
            self._buffer = ""


class _ProjectFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves the project's ``.py`` files as modules; folders become packages."""

    def __init__(self, files: dict[str, str]) -> None:
        self.sources: dict[str, tuple[str, str, bool]] = {}
        for path, text in files.items():
            parts = path[:-3].split("/") if path.endswith(".py") else []
            is_package = bool(parts) and parts[-1] == "__init__"
            parts = parts[:-1] if is_package else parts
            for depth in range(1, len(parts)):
                self.sources.setdefault(".".join(parts[:depth]), (path, "", True))
            if parts:
                self.sources[".".join(parts)] = (path, text, is_package)

    def find_spec(
        self, fullname: str, path: Any = None, target: Any = None
    ) -> importlib.machinery.ModuleSpec | None:
        entry = self.sources.get(fullname)
        if entry is None:
            return None
        return importlib.util.spec_from_loader(fullname, self, origin=entry[0], is_package=entry[2])

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        path, text, _ = self.sources[module.__name__]
        module.__file__ = path
        exec(compile(text, path, "exec"), module.__dict__)  # noqa: S102


@contextlib.contextmanager
def _project_modules(files: dict[str, str]) -> Iterator[None]:
    finder = _ProjectFinder(files)
    saved = {name: sys.modules.pop(name) for name in list(finder.sources) if name in sys.modules}
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for name in finder.sources:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def _error(kind: str, exc: BaseException | str, files: dict[str, str] | None = None) -> Message:
    message = exc if isinstance(exc, str) else (str(exc) or type(exc).__name__)
    trace = None
    if files is not None and isinstance(exc, BaseException):
        frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename in files]
        lines = ["Traceback (most recent call last):\n", *traceback.format_list(frames)]
        trace = "".join(lines + traceback.format_exception_only(type(exc), exc))
    return {"t": "error", "kind": kind, "message": message, "traceback": trace}


def _execute(files: dict[str, str], function: str, args: Message, ctx: Context) -> Message:
    """Import ``main``, call the tool function and return the closing message."""
    try:
        func = getattr(importlib.import_module(ENTRY_FILE[:-3]), function)
    except Exception as exc:
        return _error("import_error", exc, files)
    try:
        inspect.signature(func).bind(ctx, **args)
    except TypeError as exc:
        return _error("bad_arguments", exc)
    try:
        value = func(ctx, **args)
        if inspect.iscoroutine(value):
            value = asyncio.run(value)
    except ToolError as exc:
        return _error("tool_error", exc, files)
    except Exception as exc:
        return _error("exception", exc, files) | {"message": f"{type(exc).__name__}: {exc}"}
    try:
        _json_dumps(value)
    except (TypeError, ValueError) as exc:
        return _error("bad_result", f"The tool returned a value that isn't JSON: {exc}")
    return {"t": "result", "value": value}


def _probe(files: dict[str, str], function: str) -> Message:
    """Import ``main`` and check the tool function exists, without calling it."""
    try:
        module = importlib.import_module(ENTRY_FILE[:-3])
    except Exception as exc:
        return _error("import_error", exc, files)
    if not callable(getattr(module, function, None)):
        return _error("import_error", f"main.py has no function named {function}.")
    return {"t": "result", "value": {"probe": "ok"}}


class _SandboxTransport:
    """Sends ``request`` lines to Hiro and blocks on stdin for the matching ``response``."""

    def __init__(self, emit: Callable[[Message], None]) -> None:
        self._emit, self._next_id = emit, 0

    def __call__(self, request: Message) -> Response:
        self._next_id += 1
        self._emit({"t": "request", "id": self._next_id} | request)
        line = sys.stdin.buffer.readline()
        reply = json.loads(line) if line else {}
        if reply.get("t") != "response" or reply.get("id") != self._next_id:
            raise ToolError("Lost the connection to Hiro.")
        if not reply.get("ok"):
            raise EgressError(str(reply.get("code")), str(reply.get("message")))
        return Response(reply["status"], reply["headers"], reply["body"], reply["truncated"])


def _limit_cpu(seconds: Any) -> None:
    with contextlib.suppress(ImportError, OSError, ValueError, TypeError):
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        soft = int(seconds) if hard == resource.RLIM_INFINITY else min(int(seconds), hard)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))


def sandbox_main(boot: Message, module: types.ModuleType) -> None:
    """Run one tool inside the sandbox, speaking the line protocol on the saved stdout."""
    limits = boot.get("limits") or {}
    _limit_cpu(limits.get("cpu_seconds"))
    package, public = types.ModuleType("hiro_ai"), types.ModuleType("hiro_ai.tools")
    package.__path__ = []
    for name in (*PUBLIC_NAMES, "RUNTIME_VERSION"):
        setattr(public, name, getattr(module, name))
    sys.modules.update({"hiro_ai": package, "hiro_ai.tools": public})
    sys.modules["hiro_ai.tools._runtime"] = module
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    def emit(message: Message) -> None:
        out.write(json.dumps(message).encode("utf-8") + b"\n")
        out.flush()

    logs = _Logs(emit, int(limits.get("max_log_lines", DEFAULT_MAX_LOG_LINES)))
    sys.stdout = printer = _PrintWriter(logs)
    names = tuple(boot.get("secret_names") or ())
    http = Http(_SandboxTransport(emit))
    ctx = Context(http, bool(boot["livemode"]), boot["function"], names, logs)
    with _project_modules(boot["files"]):
        if boot.get("probe"):
            closing = _probe(boot["files"], boot["function"])
        else:
            closing = _execute(boot["files"], boot["function"], boot["args"], ctx)
    printer.flush()
    emit(closing)
    os._exit(0)
