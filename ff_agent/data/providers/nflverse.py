"""nflverse — snap counts, target share, air yards, and the ID crosswalk.

This is the provider that answers the "advanced metrics" half of the spec.
Opportunity share is what leads fantasy production: a WR whose target share
jumped from 14% to 26% over three weeks is a buy before his box scores say so.

Uses `nflreadpy`, the maintained nflverse Python client. (The older
`nfl_data_py` is abandoned and pins `pandas<2` / `numpy<2`, which would drag the
whole project backwards.) It returns polars frames and pulls whole-season
parquet files, so:

  * the import is lazy, inside `enrich`,
  * only the sync-task image installs the `nflverse` extra,
  * results are cached.

## Joining on ID, not name

`load_ff_playerids()` is a crosswalk carrying `yahoo_id`, `gsis_id`, and
`sleeper_id` for the same player. That lets us resolve a Yahoo roster to nflverse
identity **exactly**, via Yahoo's own player id, rather than hoping
"Marvin Harrison Jr." normalizes to the same string in both sources. Name
matching remains as a fallback for players missing from the crosswalk (rookies,
recent signings) and for snap counts, which only publish a name.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ff_agent.data.cache import ResponseCache
from ff_agent.data.identity import normalize_name
from ff_agent.data.providers.base import ProviderContext, ProviderResult
from ff_agent.models import LeagueState, UsageMetrics

logger = logging.getLogger(__name__)

#: Weeks of history for the trailing usage window. Three is the conventional
#: choice: long enough to smooth one blowout, short enough to catch a role change.
TRAILING_WEEKS = 3


class NflverseProvider:
    name = "nflverse"

    def __init__(self, settings=None) -> None:
        self.settings = settings
        self.lookback_seasons = getattr(settings, "lookback_seasons", 2) if settings else 2
        # Weekly data refreshes about once a day in-season.
        self._cache = ResponseCache("nflverse", ttl_seconds=21_600)
        # The crosswalk changes only when players enter the league.
        self._id_cache = ResponseCache("nflverse_ids", ttl_seconds=86_400)

    def available(self, ctx: ProviderContext) -> tuple[bool, str]:
        try:
            import nflreadpy  # noqa: F401
        except ImportError:
            return False, (
                "nflreadpy not installed. Install the extra: "
                "`uv pip install -e '.[nflverse]'`"
            )
        return True, ""

    async def enrich(self, state: LeagueState, ctx: ProviderContext) -> ProviderResult:
        result = ProviderResult(provider=self.name)
        pool = [p for team in state.teams for p in team.players] + state.free_agents
        if not pool:
            return ProviderResult.skipped(self.name, "no players to enrich")

        # 1. Resolve identity first, so the usage join can key on gsis_id.
        crosswalk = await self._crosswalk()
        resolved_by_id = 0
        for player in pool:
            entry = None
            if player.id.yahoo_id and player.id.yahoo_id in crosswalk["by_yahoo"]:
                entry = crosswalk["by_yahoo"][player.id.yahoo_id]
                resolved_by_id += 1
            elif player.id.normalized_name in crosswalk["by_name"]:
                entry = crosswalk["by_name"][player.id.normalized_name]

            if entry:
                player.id.gsis_id = player.id.gsis_id or entry.get("gsis_id")
                player.id.sleeper_id = player.id.sleeper_id or entry.get("sleeper_id")

        # 2. Fetch both feeds. They are independent — snap counts come from
        # Pro-Football-Reference and weekly stats from nflverse — so one being
        # unavailable must not suppress the other.
        usage, snaps = await asyncio.gather(
            self._trailing_usage(ctx.season, ctx.week),
            self._snap_share(ctx.season, ctx.week),
        )

        matched = 0
        matched_exactly = 0
        for player in pool:
            metrics = None
            if player.id.gsis_id and player.id.gsis_id in usage["by_gsis"]:
                metrics = usage["by_gsis"][player.id.gsis_id]
                matched_exactly += 1
            elif player.id.normalized_name in usage["by_name"]:
                metrics = usage["by_name"][player.id.normalized_name]

            if metrics is not None:
                player.usage = metrics
                matched += 1

        # 3. Snap counts publish a name only, so this join is name-based even
        # when an id is available. Applied after usage because it writes onto the
        # UsageMetrics object the step above may have just replaced.
        snap_matched = 0
        for player in pool:
            snap_pct = snaps.get(player.id.normalized_name)
            if snap_pct is not None:
                player.usage.snap_pct = snap_pct
                # A player with only snap data still has a sampled window; without
                # this, `usage.has_data` stays False and the projection layer
                # ignores the snap share entirely.
                player.usage.weeks_sampled = max(player.usage.weeks_sampled, 1)
                snap_matched += 1

        result.applied_to = matched + snap_matched
        result.data = {
            "players_considered": len(pool),
            "identity_resolved_by_yahoo_id": resolved_by_id,
            "usage_matched": matched,
            "usage_matched_by_id": matched_exactly,
            "snap_share_matched": snap_matched,
        }

        if matched == 0 and snap_matched == 0:
            return ProviderResult.failed(
                self.name,
                f"no weekly stats or snap counts available for season {ctx.season}",
            )

        if matched == 0:
            result.warnings.append(
                "nflverse: snap share applied but no usage metrics matched — the "
                "weekly-stats join may be broken"
            )
        elif matched < len(pool) * 0.4:
            # Kickers and team defenses legitimately have no usage data, so a
            # partial match is normal; only flag when it looks structurally wrong.
            result.warnings.append(
                f"nflverse: usage matched only {matched}/{len(pool)} players "
                f"({matched_exactly} by id). Skill-position players missing here are "
                f"worth checking against MANUAL_ALIASES in ff_agent/data/identity.py"
            )
        return result

    # -- crosswalk ----------------------------------------------------------
    async def _crosswalk(self) -> dict[str, dict[str, dict]]:
        """Yahoo/gsis/sleeper id crosswalk, indexed by yahoo_id and by name."""
        if (cached := self._id_cache.get("ff_playerids")) is not None:
            return cached
        built = await asyncio.to_thread(self._build_crosswalk)
        self._id_cache.set("ff_playerids", built)
        return built

    def _build_crosswalk(self) -> dict[str, dict[str, dict]]:
        import nflreadpy as nfl

        try:
            frame = nfl.load_ff_playerids()
        except Exception as exc:  # noqa: BLE001 — network/parquet failures vary
            logger.warning("nflverse crosswalk pull failed: %s", exc)
            return {"by_yahoo": {}, "by_name": {}}

        by_yahoo: dict[str, dict] = {}
        by_name: dict[str, dict] = {}

        for row in frame.iter_rows(named=True):
            entry = {
                "gsis_id": _as_str(row.get("gsis_id")),
                "sleeper_id": _as_str(row.get("sleeper_id")),
                "position": row.get("position"),
            }
            if yahoo_id := _as_str(row.get("yahoo_id")):
                by_yahoo[yahoo_id] = entry
            if name := row.get("name"):
                # First writer wins: the crosswalk is roughly newest-first, and a
                # duplicate name is more likely a retired player than the active one.
                by_name.setdefault(normalize_name(str(name)), entry)

        logger.info(
            "nflverse crosswalk: %d players by yahoo_id, %d by name",
            len(by_yahoo),
            len(by_name),
        )
        return {"by_yahoo": by_yahoo, "by_name": by_name}

    # -- usage --------------------------------------------------------------
    async def _trailing_usage(self, season: int, week: int) -> dict[str, dict]:
        """Per-player usage over the trailing window.

        The blocking parquet read runs in a thread so it does not stall the event
        loop while the other providers are in flight.
        """
        cache_key = f"usage:{season}:{week}"
        if (cached := self._cache.get(cache_key)) is not None:
            return {
                index: {key: UsageMetrics(**m) for key, m in entries.items()}
                for index, entries in cached.items()
            }

        computed = await asyncio.to_thread(self._compute_usage, season, week)
        self._cache.set(
            cache_key,
            {
                index: {key: m.model_dump() for key, m in entries.items()}
                for index, entries in computed.items()
            },
        )
        return computed

    def _compute_usage(self, season: int, week: int) -> dict[str, dict]:
        import nflreadpy as nfl
        import polars as pl

        try:
            stats = nfl.load_player_stats(seasons=[season])
        except Exception as exc:  # noqa: BLE001
            logger.warning("nflverse weekly pull failed for %s: %s", season, exc)
            return {"by_gsis": {}, "by_name": {}}

        if stats.is_empty():
            return {"by_gsis": {}, "by_name": {}}

        window = self._window(stats, week)
        if window.is_empty():
            return {"by_gsis": {}, "by_name": {}}

        # target_share and air_yards_share are precomputed per week by nflverse,
        # so this is a straight mean over the window rather than a re-derivation.
        aggregated = window.group_by("player_id").agg(
            pl.col("player_display_name").first().alias("name"),
            pl.col("target_share").mean().alias("target_share"),
            pl.col("air_yards_share").mean().alias("air_yards_share"),
            pl.col("targets").mean().alias("targets_per_game"),
            pl.col("carries").mean().alias("carries_per_game"),
            pl.col("week").n_unique().alias("weeks_sampled"),
        )

        by_gsis: dict[str, UsageMetrics] = {}
        by_name: dict[str, UsageMetrics] = {}

        for row in aggregated.iter_rows(named=True):
            weeks = int(row["weeks_sampled"] or 0)
            if weeks == 0:
                continue
            metrics = UsageMetrics(
                target_share=_round(row["target_share"]),
                air_yards_share=_round(row["air_yards_share"]),
                targets_per_game=_round(row["targets_per_game"]),
                carries_per_game=_round(row["carries_per_game"]),
                weeks_sampled=weeks,
            )
            if gsis := _as_str(row.get("player_id")):
                by_gsis[gsis] = metrics
            if name := row.get("name"):
                by_name.setdefault(normalize_name(str(name)), metrics)

        return {"by_gsis": by_gsis, "by_name": by_name}

    # -- snap share ---------------------------------------------------------
    async def _snap_share(self, season: int, week: int) -> dict[str, float]:
        cache_key = f"snaps:{season}:{week}"
        if (cached := self._cache.get(cache_key)) is not None:
            return cached
        computed = await asyncio.to_thread(self._compute_snap_share, season, week)
        self._cache.set(cache_key, computed)
        return computed

    def _compute_snap_share(self, season: int, week: int) -> dict[str, float]:
        """Mean offensive snap share over the trailing window, keyed by name.

        Snap counts come from Pro-Football-Reference and carry only a player
        name, so this is the one join that cannot use an id.
        """
        import nflreadpy as nfl
        import polars as pl

        try:
            snaps = nfl.load_snap_counts(seasons=[season])
        except Exception as exc:  # noqa: BLE001
            logger.warning("nflverse snap counts unavailable for %s: %s", season, exc)
            return {}

        if snaps.is_empty():
            return {}

        window = self._window(snaps, week, type_column="game_type")
        if window.is_empty():
            return {}

        aggregated = window.group_by("player").agg(
            pl.col("offense_pct").mean().alias("snap_pct")
        )
        return {
            normalize_name(str(row["player"])): _round(row["snap_pct"])
            for row in aggregated.iter_rows(named=True)
            if row["player"] and row["snap_pct"] is not None
        }

    # -- shared -------------------------------------------------------------
    @staticmethod
    def _window(frame: Any, week: int, type_column: str = "season_type") -> Any:
        """Regular-season rows in the trailing window before `week`.

        Falls back to the whole season so far when the window is empty, which is
        what happens in weeks 1-3 before there is any history to trail.
        """
        import polars as pl

        if type_column in frame.columns:
            frame = frame.filter(pl.col(type_column) == "REG")

        start_week = max(1, week - TRAILING_WEEKS)
        window = frame.filter((pl.col("week") >= start_week) & (pl.col("week") < week))
        if window.is_empty():
            window = frame.filter(pl.col("week") < week)
        return window


def _as_str(value: Any) -> str | None:
    """Normalize an id to a string. The crosswalk mixes int and str columns."""
    if value is None or value == "":
        return None
    return str(value)


def _round(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None
