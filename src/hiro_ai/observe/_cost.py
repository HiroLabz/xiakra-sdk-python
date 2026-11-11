"""A cost the application states itself, in USD.

Sent as ``hiro.cost_usd``, which wins over a provider-reported or table-estimated cost on the
server (P03's ``ATTR_HIRO_COST_USD``). A value that is not a finite non-negative number is
ignored with a warning, because a bad cost must not break the call being measured.
"""

from __future__ import annotations

import logging
import math
from typing import Final

from hiro_ai.observe._config import SCOPE_NAME

LOGGER = logging.getLogger(SCOPE_NAME)
INVALID_COST_WARNING: Final[str] = (
    "hiro_ai.observe ignored a cost that is not a number at or above 0."
)


def valid_cost(value: object) -> float | None:
    """``value`` as a cost to send, or ``None`` when it cannot be one."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        LOGGER.warning(INVALID_COST_WARNING)
        return None
    try:
        cost = float(value)
    except ValueError:
        LOGGER.warning(INVALID_COST_WARNING)
        return None
    if not math.isfinite(cost) or cost < 0:
        LOGGER.warning(INVALID_COST_WARNING)
        return None
    return cost
