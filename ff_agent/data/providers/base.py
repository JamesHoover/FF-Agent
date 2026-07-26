"""The provider protocol and the enrichment pipeline.

Adding a data source is: write a class implementing `DataProvider`, register it
in `PROVIDER_REGISTRY`, add a toggle to `config/league.yaml`. Nothing else in
the codebase changes.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ff_agent.config import LeagueConfig, Secrets, get_league_config, get_secrets
from ff_agent.models import LeagueState

logger = logging.getLogger(__name__)


@dataclass
class ProviderContext:
    """Everything a provider needs to do its job.

    Passed rather than reached for, so providers stay unit-testable.
    """

    config: LeagueConfig
    secrets: Secrets
    week: int
    season: int


@dataclass
class ProviderResult:
    """What a provider contributed, and what went wrong.

    `data` is provider-shaped and consumed by whoever asked for it. The
    enrichment pipeline uses `applied_to` purely for reporting how much of the
    roster a provider actually managed to cover — a join that silently matches
    3 of 15 players is worth surfacing.
    """

    provider: str
    ok: bool = True
    data: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    applied_to: int = 0

    @classmethod
    def failed(cls, provider: str, reason: str) -> ProviderResult:
        return cls(provider=provider, ok=False, warnings=[f"{provider}: {reason}"])

    @classmethod
    def skipped(cls, provider: str, reason: str) -> ProviderResult:
        # Not an error — a deliberately disabled or unconfigured provider.
        return cls(provider=provider, ok=True, warnings=[f"{provider} skipped: {reason}"])


@runtime_checkable
class DataProvider(Protocol):
    """A supplementary data source.

    Implementations must not raise from `enrich`; return a failed
    `ProviderResult` instead. The pipeline catches anyway, but a provider that
    reports its own failure gives a much better message.
    """

    #: Stable identifier, matching the key in config.providers.
    name: str

    def available(self, ctx: ProviderContext) -> tuple[bool, str]:
        """Whether this provider can run. Returns (ok, reason-if-not)."""
        ...

    async def enrich(self, state: LeagueState, ctx: ProviderContext) -> ProviderResult:
        """Annotate `state` in place and describe what was contributed."""
        ...


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def _registry() -> dict[str, type]:
    """Import providers lazily.

    nflverse drags in pandas/pyarrow; importing it at module scope would make
    the app container pay for a dependency only the sync task needs.
    """
    from ff_agent.data.providers.nflverse import NflverseProvider
    from ff_agent.data.providers.odds import OddsProvider
    from ff_agent.data.providers.sleeper import SleeperProvider
    from ff_agent.data.providers.weather import WeatherProvider

    return {
        "nflverse": NflverseProvider,
        "sleeper": SleeperProvider,
        "odds": OddsProvider,
        "weather": WeatherProvider,
    }


def build_providers(config: LeagueConfig | None = None) -> list[DataProvider]:
    """Instantiate every provider enabled in config."""
    cfg = config or get_league_config()
    providers: list[DataProvider] = []

    for name, cls in _registry().items():
        toggle = getattr(cfg.providers, name, None)
        if toggle is None or not toggle.enabled:
            logger.debug("Provider %s disabled in config", name)
            continue
        providers.append(cls(settings=toggle))

    return providers


async def enrich_league_state(
    state: LeagueState,
    config: LeagueConfig | None = None,
    secrets: Secrets | None = None,
    *,
    providers: list[DataProvider] | None = None,
) -> LeagueState:
    """Run every enabled provider against `state`, concurrently.

    Mutates and returns `state`. Provider outcomes land in
    `state.providers_used` and `state.provider_warnings` so a report can say
    what it was and wasn't working from.
    """
    cfg = config or get_league_config()
    ctx = ProviderContext(
        config=cfg,
        secrets=secrets or get_secrets(),
        week=state.current_week,
        season=state.season or cfg.season.year,
    )

    active = providers if providers is not None else build_providers(cfg)
    if not active:
        return state

    async def run(provider: DataProvider) -> ProviderResult:
        ok, reason = provider.available(ctx)
        if not ok:
            return ProviderResult.skipped(provider.name, reason)
        try:
            return await provider.enrich(state, ctx)
        except Exception as exc:  # noqa: BLE001 — the degradation boundary
            logger.warning("Provider %s failed: %s", provider.name, exc, exc_info=True)
            return ProviderResult.failed(provider.name, str(exc))

    results = await asyncio.gather(*(run(p) for p in active))

    for result in results:
        state.provider_warnings.extend(result.warnings)
        if result.ok and result.applied_to > 0 and result.provider not in state.providers_used:
            state.providers_used.append(result.provider)

    return state
