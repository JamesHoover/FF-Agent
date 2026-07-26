"""nflverse — snap counts, target share, air yards, red-zone usage.

This is the provider that answers the "advanced metrics" half of the spec.
Opportunity share is what leads fantasy production: a WR whose target share
jumped from 14% to 26% over three weeks is a buy before his box scores say so.

Heavy dependency (`nfl_data_py` pulls pandas + pyarrow), so:
  * the import is lazy, inside `enrich`,
  * only the sync-task image installs the `nflverse` extra,
  * pulls are cached, because they are whole-season parquet files.

Status: the weekly-stats join is implemented; play-by-play-derived metrics
(air yards share, red-zone touches) are stubbed and marked below.
"""

from __future__ import annotations

import logging
from typing import Any

from ff_agent.data.cache import ResponseCache
from ff_agent.data.identity import normalize_name
from ff_agent.data.providers.base import ProviderContext, ProviderResult
from ff_agent.models import LeagueState, UsageMetrics

logger = logging.getLogger(__name__)

#: Weeks of history used for the trailing usage window. Three weeks is the
#: conventional window: long enough to smooth a single blowout, short enough to
#: catch a role change.
TRAILING_WEEKS = 3


class NflverseProvider:
    name = "nflverse"

    def __init__(self, settings=None) -> None:
        self.settings = settings
        self.lookback_seasons = getattr(settings, "lookback_seasons", 2) if settings else 2
        # Weekly data updates once a day in-season.
        self._cache = ResponseCache("nflverse", ttl_seconds=21_600)

    def available(self, ctx: ProviderContext) -> tuple[bool, str]:
        try:
            import nfl_data_py  # noqa: F401
        except ImportError:
            return False, (
                "nfl_data_py not installed. Install the extra: "
                "`uv pip install -e '.[nflverse]'`"
            )
        return True, ""

    async def enrich(self, state: LeagueState, ctx: ProviderContext) -> ProviderResult:
        result = ProviderResult(provider=self.name)

        usage_by_name = await self._trailing_usage(ctx.season, ctx.week)
        if not usage_by_name:
            return ProviderResult.failed(
                self.name, f"no weekly data available for season {ctx.season}"
            )

        pool = [p for team in state.teams for p in team.players] + state.free_agents
        matched = 0
        for player in pool:
            metrics = usage_by_name.get(player.id.normalized_name)
            if metrics is None:
                continue
            matched += 1
            player.usage = metrics
            if player.id.gsis_id is None:
                player.id.gsis_id = metrics_gsis(metrics)

        result.applied_to = matched
        if matched == 0:
            result.warnings.append("nflverse: matched no players — name join may be broken")
        return result

    # -- data ---------------------------------------------------------------
    async def _trailing_usage(self, season: int, week: int) -> dict[str, UsageMetrics]:
        """Per-player usage over the trailing window, keyed by normalized name.

        Runs the blocking pandas work in a thread so it does not stall the event
        loop while other providers are in flight.
        """
        import asyncio

        cache_key = f"usage:{season}:{week}"
        if (cached := self._cache.get(cache_key)) is not None:
            return {name: UsageMetrics(**m) for name, m in cached.items()}

        metrics = await asyncio.to_thread(self._compute_usage, season, week)
        self._cache.set(cache_key, {name: m.model_dump() for name, m in metrics.items()})
        return metrics

    def _compute_usage(self, season: int, week: int) -> dict[str, UsageMetrics]:
        import nfl_data_py as nfl
        import pandas as pd

        start_week = max(1, week - TRAILING_WEEKS)
        try:
            weekly = nfl.import_weekly_data([season], downcast=True)
        except Exception as exc:  # noqa: BLE001 — nfl_data_py raises many shapes
            logger.warning("nflverse weekly pull failed for %s: %s", season, exc)
            return {}

        if weekly.empty:
            return {}

        window = weekly[(weekly["week"] >= start_week) & (weekly["week"] < week)]
        if window.empty:
            # Early in the season there is no trailing window yet; fall back to
            # whatever the season has so far rather than returning nothing.
            window = weekly[weekly["week"] < week]
        if window.empty:
            return {}

        # Team pass attempts per week, for target share.
        team_targets = (
            window.groupby(["recent_team", "week"])["targets"].sum().rename("team_targets")
        )
        window = window.join(team_targets, on=["recent_team", "week"])

        with pd.option_context("mode.chained_assignment", None):
            window["target_share_wk"] = window["targets"] / window["team_targets"].replace(0, pd.NA)

        grouped = window.groupby("player_display_name")
        metrics: dict[str, UsageMetrics] = {}

        for name, rows in grouped:
            weeks_sampled = int(rows["week"].nunique())
            if weeks_sampled == 0:
                continue

            metrics[normalize_name(str(name))] = UsageMetrics(
                target_share=_safe_mean(rows, "target_share_wk"),
                targets_per_game=_safe_mean(rows, "targets"),
                carries_per_game=_safe_mean(rows, "carries"),
                air_yards_share=_safe_mean(rows, "air_yards_share"),
                weeks_sampled=weeks_sampled,
                # TODO(snap_pct): nfl.import_snap_counts([season]) keyed by
                # player + week; join on pfr_player_name, which needs its own
                # alias map. Left unset rather than guessed.
                snap_pct=None,
                # TODO(red_zone): derive from nfl.import_pbp_data([season]) with
                # yardline_100 <= 20. That is a large pull — gate it behind a
                # config flag before enabling.
                red_zone_touches=None,
            )

        return metrics


def _safe_mean(rows: Any, column: str) -> float | None:
    """Column mean, tolerating a column nflverse renamed or dropped."""
    if column not in rows:
        return None
    series = rows[column].dropna()
    if series.empty:
        return None
    return round(float(series.mean()), 4)


def metrics_gsis(_metrics: UsageMetrics) -> str | None:
    """Placeholder for carrying gsis_id through the usage join.

    The weekly frame has `player_id` (gsis); wiring it through means widening
    UsageMetrics or returning a richer row. Not needed until something joins on
    gsis rather than name.
    """
    return None
