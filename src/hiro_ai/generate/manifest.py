"""Fetches the workspace manifest that :func:`emit_client` turns into source."""

from __future__ import annotations

from typing import Unpack, cast

from hiro_ai.client import ClientOptions, resolve_config
from hiro_ai.constants import MANIFEST_PATH
from hiro_ai.http import RequestSpec, request
from hiro_ai.types import Manifest


def fetch_manifest(**overrides: Unpack[ClientOptions]) -> Manifest:
    """The manifest for the workspace this credential belongs to."""
    return cast(Manifest, request(RequestSpec(MANIFEST_PATH), resolve_config(**overrides)))
