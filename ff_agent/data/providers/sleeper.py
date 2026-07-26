"""Sleeper API — player metadata, injury designations, market sentiment.

Free, no key, well-behaved JSON. Two things it gives us that Yahoo does not:

* **Cross-checked injury status.** Yahoo's designations sometimes lag the wire
  by a day, which matters most on Sunday morning.
* **Trending adds.** How many Sleeper users added a player in the last 24h is a
  usable proxy for whether your leaguemates are about to bid him up — which is
  what FAAB sizing actually hinges on.

The player index is ~5MB, so it is cached for a day.
"""

from __future__ import annotations

import logging

import httpx

from ff_agent.data.cache import ResponseCache
from ff_agent.data.identity import normalize_name
from ff_agent.data.providers.base import ProviderContext, ProviderResult
from ff_agent.models import InjuryStatus, LeagueState

logger = logging.getLogger(__name__)

BASE_URL = "https://api.sleeper.app/v1"

#: Sleeper's status strings -> our enum.
_STATUS_MAP = {
    "Questionable": InjuryStatus.QUESTIONABLE,
    "Doubtful": InjuryStatus.DOUBTFUL,
    "Out": InjuryStatus.OUT,
    "IR": InjuryStatus.IR,
    "PUP": InjuryStatus.PUP,
    "Sus": InjuryStatus.SUSPENDED,
    "NA": InjuryStatus.OUT,
}


class SleeperProvider:
    name = "sleeper"

    def __init__(self, settings=None) -> None:
        self.settings = settings
        # The player index changes slowly; trending changes hourly.
        self._players_cache = ResponseCache("sleeper_players", ttl_seconds=86_400)
        self._trending_cache = ResponseCache("sleeper_trending", ttl_seconds=3_600)

    def available(self, ctx: ProviderContext) -> tuple[bool, str]:
        return True, ""  # no credentials required

    async def enrich(self, state: LeagueState, ctx: ProviderContext) -> ProviderResult:
        result = ProviderResult(provider=self.name)

        async with httpx.AsyncClient(timeout=30.0) as http:
            index = await self._player_index(http)
            trending = await self._trending_adds(http)

        if not index:
            return ProviderResult.failed(self.name, "player index unavailable")

        # Everyone on a roster, plus the free-agent pool.
        pool = [p for team in state.teams for p in team.players] + state.free_agents

        matched = 0
        for player in pool:
            entry = index.get(player.id.normalized_name)
            if entry is None:
                continue
            matched += 1

            player.id.sleeper_id = entry.get("sleeper_id")
            player.id.gsis_id = player.id.gsis_id or entry.get("gsis_id")

            # Only escalate. Yahoo is authoritative for "this player is on IR in
            # our league"; Sleeper is better at fresh in-week designations, so we
            # take the more pessimistic of the two rather than overwriting.
            sleeper_status = _STATUS_MAP.get(entry.get("injury_status") or "")
            if sleeper_status and _severity(sleeper_status) > _severity(player.injury_status):
                player.injury_status = sleeper_status
                if entry.get("injury_body_part"):
                    player.injury_note = (
                        f"{entry['injury_body_part']} (Sleeper)"
                        if not player.injury_note
                        else f"{player.injury_note}; {entry['injury_body_part']} (Sleeper)"
                    )

        # Trending is keyed by sleeper_id, so it must run after the id join.
        trend_by_id = {str(t["player_id"]): t["count"] for t in trending}
        for player in state.free_agents:
            if player.id.sleeper_id and player.id.sleeper_id in trend_by_id:
                result.data.setdefault("trending_adds", {})[player.name] = trend_by_id[
                    player.id.sleeper_id
                ]

        result.applied_to = matched
        if matched < len(pool) * 0.5:
            result.warnings.append(
                f"sleeper: only matched {matched}/{len(pool)} players by name — "
                f"check ff_agent/data/identity.py MANUAL_ALIASES"
            )
        return result

    # -- fetching -----------------------------------------------------------
    async def _player_index(self, http: httpx.AsyncClient) -> dict[str, dict]:
        """Normalized-name -> player metadata, cached for a day."""
        cached = self._players_cache.get("all")
        if cached is not None:
            return cached

        response = await http.get(f"{BASE_URL}/players/nfl")
        response.raise_for_status()
        raw = response.json()

        index: dict[str, dict] = {}
        for sleeper_id, entry in raw.items():
            full_name = entry.get("full_name") or entry.get("last_name")
            if not full_name:
                continue
            index[normalize_name(full_name)] = {
                "sleeper_id": str(sleeper_id),
                "gsis_id": entry.get("gsis_id"),
                "injury_status": entry.get("injury_status"),
                "injury_body_part": entry.get("injury_body_part"),
                "team": entry.get("team"),
                "depth_chart_order": entry.get("depth_chart_order"),
                "years_exp": entry.get("years_exp"),
            }

        self._players_cache.set("all", index)
        return index

    async def _trending_adds(self, http: httpx.AsyncClient) -> list[dict]:
        """Most-added players across Sleeper in the last 24h."""
        cached = self._trending_cache.get("adds")
        if cached is not None:
            return cached
        try:
            response = await http.get(
                f"{BASE_URL}/players/nfl/trending/add",
                params={"lookback_hours": 24, "limit": 50},
            )
            response.raise_for_status()
            trending = response.json()
        except httpx.HTTPError as exc:
            logger.debug("Sleeper trending unavailable: %s", exc)
            return []
        self._trending_cache.set("adds", trending)
        return trending


def _severity(status: InjuryStatus) -> int:
    """Order statuses so we can take the worse of two sources."""
    ladder = {
        InjuryStatus.HEALTHY: 0,
        InjuryStatus.PROBABLE: 1,
        InjuryStatus.QUESTIONABLE: 2,
        InjuryStatus.DOUBTFUL: 3,
        InjuryStatus.BYE: 4,
        InjuryStatus.OUT: 5,
        InjuryStatus.SUSPENDED: 6,
        InjuryStatus.PUP: 7,
        InjuryStatus.IR: 8,
    }
    return ladder.get(status, 0)
