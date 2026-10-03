"""``hiro mcp`` — register this workspace's MCP server with the developer's coding agent.

One command, so a developer can go from "I have a Hiro account" to "Claude Code can build
me an agent" without reading anything. :mod:`.targets` holds the per-host knowledge (six
tools, three different container keys, two file formats), :mod:`.config_io` merges rather
than overwrites the developer's own config, :mod:`.spec` resolves the server address and
credential from the environment, and :mod:`.run` is the command itself.
"""

from __future__ import annotations
