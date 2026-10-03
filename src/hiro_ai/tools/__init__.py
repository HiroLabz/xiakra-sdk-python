"""Write a custom Hiro tool in Python.

Mark one function with ``@tool`` in ``main.py``. Hiro runs it in a sandbox and makes every
web request for it, filling in secrets on the way out.
"""

from hiro_ai.tools._runtime import (
    RUNTIME_VERSION,
    Context,
    EgressError,
    Http,
    HttpError,
    Response,
    ToolError,
    tool,
)

__all__ = [
    "RUNTIME_VERSION",
    "Context",
    "EgressError",
    "Http",
    "HttpError",
    "Response",
    "ToolError",
    "tool",
]
