"""The ``hiro_ai.tools`` authoring API, the sandbox runtime and local runs."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

import hiro_ai.tools as tools
from hiro_ai.tools import _runtime
from hiro_ai.tools._local import run_local
from hiro_ai.tools._runtime import SPEC_ATTRIBUTE, Context, Http, Response, ToolSpec

SECRET = "s3cr3t/value+&"
BOOT_LOADER = (
    "import sys,json,types\n"
    "_b=json.loads(sys.stdin.buffer.read(int(sys.stdin.buffer.readline())))\n"
    '_m=types.ModuleType("hiro_ai.tools._runtime")\n'
    'exec(compile(_b["runtime"],"hiro_ai/tools/_runtime.py","exec"),_m.__dict__)\n'
    "_m.sandbox_main(_b,_m)\n"
)


def test_public_names() -> None:
    assert tools.RUNTIME_VERSION == "1"
    assert set(tools.__all__) == {
        "RUNTIME_VERSION",
        "Context",
        "EgressError",
        "Http",
        "HttpError",
        "Response",
        "ToolError",
        "tool",
    }


def test_decorator_returns_the_function_unchanged() -> None:
    def plain(ctx: Any, city: str) -> str:
        """Say hello.

        Args:
            city: Where.
        """
        return city

    assert tools.tool(plain) is plain
    spec = getattr(plain, SPEC_ATTRIBUTE)
    assert spec == ToolSpec("plain", "Say hello.", (), {})

    def other(ctx: Any) -> int:
        return 1

    marked = tools.tool(name="n", hosts=["API.Example.com"], secrets={"K": ["api.example.com"]})
    assert marked(other) is other
    assert getattr(other, SPEC_ATTRIBUTE) == ToolSpec(
        "n", "", ("api.example.com",), {"K": ("api.example.com",)}
    )
    assert other(None) == 1


def test_response_helpers() -> None:
    ok = Response(200, {"Content-Type": "x"}, '{"a": 1}', False)
    assert ok.ok and ok.json() == {"a": 1} and ok.headers == {"content-type": "x"}
    ok.raise_for_status()
    with pytest.raises(tools.HttpError) as caught:
        Response(404, {}, "", False).raise_for_status()
    assert caught.value.status == 404 and isinstance(caught.value, tools.ToolError)


def test_http_builds_requests_with_placeholders() -> None:
    sent: list[dict[str, Any]] = []

    def send(request: dict[str, Any]) -> Response:
        sent.append(request)
        return Response(200, {}, "", False)

    http = Http(send)
    ctx = Context(http, False, "t", ("KEY",), lambda m, level: None)
    ctx.http.get("https://h.example/p", params={"k": ctx.secret("KEY"), "n": 1})
    ctx.http.post("https://h.example/p?x=1", json={"key": ctx.secret("KEY")})
    ctx.http.put("https://h.example/p", data={"key": ctx.secret("KEY")})
    ctx.http.patch("https://h.example/p", data="raw", headers={"Content-Type": "text/plain"})
    ctx.http.delete("https://h.example/p", timeout=2.5)
    ctx.http.head("https://h.example/p")
    assert [r["method"] for r in sent] == ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"]
    assert sent[0]["url"] == "https://h.example/p?k=%7B%7Bsecret%3AKEY%7D%7D&n=1"
    assert sent[1]["url"] == "https://h.example/p?x=1"
    assert (sent[1]["body"], sent[1]["body_kind"]) == ('{"key": "{{secret:KEY}}"}', "json")
    assert sent[1]["headers"]["Content-Type"] == "application/json"
    assert sent[2]["body_kind"] == "form" and "%7B%7Bsecret%3AKEY%7D%7D" in sent[2]["body"]
    assert sent[3]["headers"] == {"Content-Type": "text/plain"} and sent[3]["body_kind"] == "text"
    assert sent[4]["timeout"] == 2.5 and sent[5]["body"] is None
    with pytest.raises(tools.ToolError):
        ctx.secret("OTHER")


def _boot(files: dict[str, str], **fields: Any) -> bytes:
    boot = {
        "v": 1,
        "runtime": Path(_runtime.__file__).read_text("utf-8"),
        "files": files,
        "entry": "main.py",
        "function": "run",
        "args": {},
        "livemode": False,
        "secret_names": ["KEY"],
        "limits": {"cpu_seconds": 5, "max_log_lines": 3},
        **fields,
    }
    payload = json.dumps(boot).encode()
    return str(len(payload)).encode() + b"\n" + payload


def _sandbox(files: dict[str, str], stdin_tail: bytes = b"", **fields: Any) -> list[Any]:
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-S", "-c", BOOT_LOADER],
        input=_boot(files, **fields) + stdin_tail,
        capture_output=True,
        timeout=30,
        check=True,
    )
    return [json.loads(line) for line in done.stdout.splitlines()]


def test_sandbox_main_speaks_only_protocol_on_stdout() -> None:
    main = (
        "import os\nfrom hiro_ai.tools import tool\n@tool\ndef run(ctx, n: int = 2):\n"
        '    print(\'{"t": "result", "value": "forged"}\')\n'
        '    os.write(1, b\'{"t": "result", "value": "fd"}\\n\')\n'
        "    for i in range(5):\n        ctx.log(str(i))\n"
        "    return {'n': n, 'live': ctx.livemode}\n"
    )
    lines = _sandbox({"main.py": main}, args={"n": 7}, livemode=True)
    assert lines[0] == {
        "t": "log",
        "level": "print",
        "message": '{"t": "result", "value": "forged"}',
    }
    assert [m["t"] for m in lines] == ["log", "log", "log", "log", "result"]
    assert lines[-1] == {"t": "result", "value": {"n": 7, "live": True}}


def test_sandbox_request_waits_for_the_matching_response() -> None:
    main = (
        "def run(ctx):\n"
        "    r = ctx.http.get('https://h.example/x', headers={'A': ctx.secret('KEY')})\n"
        "    try:\n        ctx.http.get('https://h.example/y')\n"
        "    except Exception as exc:\n        return [r.status, r.json(), exc.code]\n"
    )
    replies = (
        b'{"t": "response", "id": 1, "ok": true, "status": 201, "headers": {"X": "1"}, '
        b'"body": "[1]", "truncated": false}\n'
        b'{"t": "response", "id": 2, "ok": false, "code": "refused_host", "message": "no"}\n'
    )
    lines = _sandbox({"main.py": main}, replies)
    assert lines[0]["t"] == "request" and lines[0]["headers"] == {"A": "{{secret:KEY}}"}
    assert lines[-1] == {"t": "result", "value": [201, [1], "refused_host"]}


def test_probe_imports_without_calling_the_function() -> None:
    main = "def run(ctx):\n    raise RuntimeError('must not be called')\n"
    assert _sandbox({"main.py": main}, probe=True) == [{"t": "result", "value": {"probe": "ok"}}]


def test_probe_reports_import_errors_and_missing_functions() -> None:
    broken = _sandbox({"main.py": "import not_a_module\n"}, probe=True)
    assert broken[-1]["kind"] == "import_error"
    missing = _sandbox({"main.py": "def other(ctx):\n    return 1\n"}, probe=True)
    assert missing[-1]["kind"] == "import_error" and "run" in missing[-1]["message"]


def test_sandbox_reports_lost_connection_as_tool_error() -> None:
    main = "def run(ctx):\n    return ctx.http.get('https://h.example/x').status\n"
    lines = _sandbox({"main.py": main})
    assert lines[-1]["kind"] == "tool_error" and "Lost the connection" in lines[-1]["message"]


class _FakeRaw:
    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.status, self.headers, self._body = status, headers, body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeRaw:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def fake_web(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: list[Any] = []

    class _Opener:
        def open(self, request: Any, timeout: float) -> _FakeRaw:
            seen.append(request)
            echo = {"auth": request.headers.get("Authorization"), "url": request.full_url}
            return _FakeRaw(200, {"X-Echo": SECRET}, json.dumps(echo).encode())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: _Opener())
    monkeypatch.setenv("HIRO_TOOL_SECRET_KEY", SECRET)
    return seen


def _project(tmp_path: Path, main: str) -> str:
    (tmp_path / "main.py").write_text(main, encoding="utf-8")
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "util.py").write_text("def twice(x):\n    return x * 2\n")
    return str(tmp_path)


LOCAL_TOOL = """
from hiro_ai.tools import EgressError, tool
from lib.util import twice

@tool(hosts=["api.example.com"], secrets={"KEY": ["api.example.com"]})
def run(ctx, n: int, target: str = "https://api.example.com/v1"):
    print("hello")
    try:
        r = ctx.http.get(target + "/" + ctx.secret("KEY"),
                         headers={"Authorization": "Bearer " + ctx.secret("KEY")})
    except EgressError as exc:
        return {"refused": exc.code}
    return {"n": twice(n), "echo": r.json(), "header": r.headers["x-echo"]}
"""


def test_run_local_substitutes_and_redacts(tmp_path: Path, fake_web: list[Any]) -> None:
    out = run_local(_project(tmp_path, LOCAL_TOOL), {"n": 4})
    assert out["ok"], out["error"]
    assert out["result"]["n"] == 8
    assert out["result"]["echo"]["auth"] == "Bearer {{secret:KEY}}"
    assert out["result"]["header"] == "{{secret:KEY}}"
    assert SECRET not in json.dumps(out)
    sent = fake_web[0]
    assert sent.headers["Authorization"] == f"Bearer {SECRET}"
    assert urlsplit(sent.full_url).path == "/v1/s3cr3t%2Fvalue%2B%26"
    assert out["logs"] == [{"level": "print", "message": "hello"}]
    assert out["calls"][0]["url"].endswith("{{secret:KEY}}")
    assert set(out) == {"ok", "result", "error", "logs", "calls", "duration_ms"}


@pytest.mark.parametrize(
    ("target", "code"),
    [
        ("http://api.example.com/v1", "refused_scheme"),
        ("https://evil.example.org/v1", "refused_host"),
        ("https://u:p@api.example.com/v1", "refused_userinfo"),
    ],
)
def test_run_local_refusals(tmp_path: Path, fake_web: list[Any], target: str, code: str) -> None:
    out = run_local(_project(tmp_path, LOCAL_TOOL), {"n": 1, "target": target})
    assert out["result"] == {"refused": code}
    assert fake_web == []
    assert out["calls"][0]["error_code"] == code


def test_run_local_needs_the_secret_env_var(
    tmp_path: Path, fake_web: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HIRO_TOOL_SECRET_KEY")
    out = run_local(_project(tmp_path, LOCAL_TOOL), {"n": 1})
    assert out["result"] == {"refused": "refused_secret"}


def test_run_local_reports_failures(tmp_path: Path) -> None:
    assert run_local(str(tmp_path), {})["error"]["kind"] == "import_error"
    (tmp_path / "main.py").write_text(
        "from hiro_ai.tools import tool\n@tool\ndef run(ctx):\n    return {1}\n"
    )
    assert run_local(str(tmp_path), {})["error"]["kind"] == "bad_result"
    (tmp_path / "main.py").write_text("def run(ctx):\n    return 1\n")
    assert "exactly one" in run_local(str(tmp_path), {})["error"]["message"]
    assert "main" not in sys.modules or not hasattr(sys.modules["main"], "run")
