"""Supplementary data providers.

Yahoo owns league state. These providers supply everything Yahoo does not:
usage metrics, news, Vegas lines, weather. Each implements `DataProvider` and is
independently disableable in `config/league.yaml`.

The contract that matters: **a provider failure degrades the analysis, it never
fails the run.** `enrich_league_state` collects warnings and moves on, so a
missing Odds API key or an nflverse outage costs you game-script reasoning
rather than your Sunday lineup advice.
"""

from ff_agent.data.providers.base import (
    DataProvider,
    ProviderContext,
    ProviderResult,
    build_providers,
    enrich_league_state,
)

__all__ = [
    "DataProvider",
    "ProviderContext",
    "ProviderResult",
    "build_providers",
    "enrich_league_state",
]
