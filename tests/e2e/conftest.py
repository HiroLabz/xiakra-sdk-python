"""Session fixtures for the live suite.

Only the fixture lives here: the constants and helpers are in
:mod:`live_support`, because a second module named ``conftest`` on ``sys.path``
shadows the package's own and breaks every other test's imports.
"""

from __future__ import annotations

import pytest

from e2e.live_support import Workspace, provision


@pytest.fixture(scope="session")
def workspace() -> Workspace:
    """The provisioned workspace, read back through the manifest the generator uses."""
    return provision()
