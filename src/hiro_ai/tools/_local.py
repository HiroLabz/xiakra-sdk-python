"""Local runs for ``hiro tools run``: the project executes in this process, without a sandbox.

SDK only; this file never ships into the sandbox. It reuses the runtime's project finder and
executor, and replaces the sandbox transport with :class:`LocalTransport`, which calls the web
with ``urllib``: https only, declared hosts only, redirects not followed, secrets read from
``HIRO_TOOL_SECRET_<NAME>`` and substituted with the same escaping rules Hiro uses, and redacted
from responses. There is no private-address check and no import rule here; Hiro applies both
on push and on server test runs.
"""

import contextlib
import importlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from hiro_ai.tools._runtime import (
    DEFAULT_MAX_LOG_LINES,
    ENTRY_FILE,
    SECRET_PLACEHOLDER,
    SPEC_ATTRIBUTE,
    Context,
    EgressError,
    Http,
    Message,
    Response,
    ToolSpec,
    _error,
    _execute,
    _Logs,
    _PrintWriter,
    _project_modules,
)

LOCAL_SECRET_ENV_PREFIX = "HIRO_TOOL_SECRET_"
LOCAL_HTTP_TIMEOUT_SECONDS = 12.0
PLACEHOLDER_RE = re.compile(r"\{\{secret:([A-Za-z0-9_]+)\}\}")
ENCODED_PLACEHOLDER_RE = re.compile(r"%7B%7Bsecret%3A([A-Za-z0-9_]+)%7D%7D", re.IGNORECASE)
PLACEHOLDER_PATTERNS = (PLACEHOLDER_RE, ENCODED_PLACEHOLDER_RE)


def substitute(text: str, values: dict[str, str], mode: str) -> str:
    def value_for(match: re.Match[str]) -> str:
        value = values[match.group(1)]
        if mode == "url":
            return urllib.parse.quote(value, safe="")
        if mode == "json":
            return json.dumps(value)[1:-1]
        return urllib.parse.quote_plus(value) if mode == "form" else value

    return ENCODED_PLACEHOLDER_RE.sub(value_for, PLACEHOLDER_RE.sub(value_for, text))


def redact(text: str, values: dict[str, str]) -> str:
    for name, value in values.items():
        for form in (value, urllib.parse.quote(value, safe=""), urllib.parse.quote_plus(value)):
            text = text.replace(form, SECRET_PLACEHOLDER % name)
    return text


def _host_allowed(host: str, allowed: tuple[str, ...]) -> bool:
    return any(host == a or (a.startswith("*.") and host.endswith(a[1:])) for a in allowed)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


class LocalTransport:
    """``hiro tools run`` on a developer machine: urllib, https only, declared hosts."""

    def __init__(self, spec: ToolSpec, calls: list[Message]) -> None:
        self._spec, self._calls = spec, calls
        self._opener = urllib.request.build_opener(_NoRedirect)

    def _secrets(self, request: Message) -> dict[str, str]:
        parts = urllib.parse.urlsplit(request["url"])
        host = (parts.hostname or "").lower()
        if parts.scheme != "https":
            raise EgressError("refused_scheme", "Only https:// URLs are allowed.")
        if "@" in parts.netloc:
            raise EgressError("refused_userinfo", "URLs can't carry a user name or password.")
        if not _host_allowed(host, self._spec.hosts):
            raise EgressError("refused_host", f"{host} isn't declared in @tool(hosts=...).")
        if any(p.search(parts.netloc) for p in PLACEHOLDER_PATTERNS):
            raise EgressError("refused_secret", "Secrets can't go in the host part of a URL.")
        texts = [request["url"], request["body"] or "", *request["headers"].values()]
        values: dict[str, str] = {}
        for name in {m for t in texts for p in PLACEHOLDER_PATTERNS for m in p.findall(t)}:
            value = os.environ.get(LOCAL_SECRET_ENV_PREFIX + name)
            hosts = self._spec.secrets.get(name)
            if hosts is None or value is None:
                raise EgressError("refused_secret", f"Set {LOCAL_SECRET_ENV_PREFIX}{name}.")
            if hosts and not _host_allowed(host, hosts):
                raise EgressError("refused_secret", f"{name} can't be sent to {host}.")
            values[name] = value
        return values

    def __call__(self, request: Message) -> Response:
        started, url = time.monotonic(), request["url"]
        record = {"seq": len(self._calls) + 1, "method": request["method"], "url": url}
        record |= {"status": None, "request_bytes": 0, "response_bytes": 0}
        record |= {"truncated": False, "error_code": None, "duration_ms": 0}
        self._calls.append(record)
        try:
            values = self._secrets(request)
            headers = {k: substitute(v, values, "raw") for k, v in request["headers"].items()}
            if any("\r" in v or "\n" in v for v in headers.values()):
                raise EgressError("refused_secret", "Header values can't contain line breaks.")
            body = request["body"]
            data = None if body is None else substitute(body, values, request["body_kind"])
            payload = None if data is None else data.encode("utf-8")
            record["request_bytes"] = len(payload or b"")
            target = substitute(url, values, "url")
            req = urllib.request.Request(target, payload, headers, method=request["method"])
            timeout = request["timeout"] or LOCAL_HTTP_TIMEOUT_SECONDS
            try:
                with self._opener.open(req, timeout=timeout) as raw:  # noqa: S310
                    status, got, text = raw.status, dict(raw.headers), raw.read()
            except urllib.error.HTTPError as exc:
                status, got, text = exc.code, dict(exc.headers), exc.read()
        except EgressError as exc:
            record["error_code"] = exc.code
            raise
        except OSError as exc:
            record["error_code"] = "network"
            raise EgressError("network", str(exc)) from exc
        finally:
            record["duration_ms"] = int((time.monotonic() - started) * 1000)
        record |= {"status": status, "response_bytes": len(text)}
        out = {k: redact(v, values) for k, v in got.items()}
        return Response(status, out, redact(text.decode("utf-8", "replace"), values), False)


def run_local(project_dir: str, arguments: Message, *, livemode: bool = False) -> Message:
    """Run a project from disk the way ``hiro tools run`` does, without a sandbox."""
    started, files = time.monotonic(), {}
    for root, dirs, names in os.walk(project_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "__")))
        for name in (n for n in names if n.endswith(".py")):
            rel = os.path.relpath(os.path.join(root, name), project_dir).replace(os.sep, "/")
            with open(os.path.join(root, name), encoding="utf-8") as handle:
                files[rel] = handle.read()
    logs: list[Message] = []
    calls: list[Message] = []
    log = _Logs(
        lambda m: logs.append({"level": m["level"], "message": m["message"]}), DEFAULT_MAX_LOG_LINES
    )
    closing = _error("import_error", f"{ENTRY_FILE} is missing.")
    if ENTRY_FILE in files:
        printer = _PrintWriter(log)
        with _project_modules(files), contextlib.redirect_stdout(printer):
            closing = _run_local_entry(files, arguments, livemode, log, calls)
            printer.flush()
    ok = closing["t"] == "result"
    error = None if ok else {k: closing[k] for k in ("kind", "message", "traceback")}
    elapsed = int((time.monotonic() - started) * 1000)
    result = {"ok": ok, "result": closing.get("value"), "error": error, "logs": logs}
    return result | {"calls": calls, "duration_ms": elapsed}


def _run_local_entry(
    files: dict[str, str], arguments: Message, livemode: bool, log: _Logs, calls: list[Message]
) -> Message:
    try:
        main = importlib.import_module(ENTRY_FILE[:-3])
    except Exception as exc:
        return _error("import_error", exc, files)
    marked = [
        v
        for v in vars(main).values()
        if isinstance(getattr(v, SPEC_ATTRIBUTE, None), ToolSpec)
        and getattr(v, "__module__", None) == main.__name__
    ]
    if len(marked) != 1:
        return _error("import_error", "main.py needs exactly one function marked with @tool.")
    spec: ToolSpec = getattr(marked[0], SPEC_ATTRIBUTE)
    http = Http(LocalTransport(spec, calls))
    ctx = Context(http, livemode, spec.name, tuple(spec.secrets), log)
    return _execute(files, marked[0].__name__, arguments, ctx)
