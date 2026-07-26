"""The tool layer.

Importing this package registers every tool. Anything that wants to run a tool
imports `registry` from here.

Adding a tool through the season:
  1. Write `ff_agent/tools/<thing>.py` with an `@tool(...)`-decorated function.
  2. Add it to the import list below.
That is the whole checklist.
"""

# Importing for the registration side effect. The `noqa: F401` is load-bearing.
from ff_agent.tools import (
    compare,  # noqa: F401, E402
    lineup,  # noqa: F401, E402
    opponent,  # noqa: F401, E402
    season,  # noqa: F401, E402
    trades,  # noqa: F401, E402
    waivers,  # noqa: F401, E402
)
from ff_agent.tools.base import NoParams, ToolRegistry, ToolSpec, registry, tool

__all__ = ["NoParams", "ToolRegistry", "ToolSpec", "registry", "tool"]
