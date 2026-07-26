"""Vegas lines via The Odds API — game totals and spreads.

Why this matters more than it looks: the *implied team total* (roughly
`total / 2 - spread / 2`) is the single best public estimate of how many points
an offense will score. That drives game-script reasoning — whether a RB is
likely to be closing out a win on the ground or abandoned in a shootout, and
whether a WR's team will be throwing in the fourth quarter.

The free tier has a monthly request cap, so responses are cached aggressively
and one call covers every game in the week.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from ff_agent.data.cache import ResponseCache
from ff_agent.data.identity import normalize_team
from ff_agent.data.providers.base import ProviderContext, ProviderResult
from ff_agent.models import LeagueState

logger = logging.getLogger(__name__)

BASE_URL = "https://api.the-odds-api.com/v4"

#: Odds move, but not so fast that a fantasy decision changes hourly.
CACHE_TTL_SECONDS = 10_800  # 3h

#: The Odds API uses full team names; we key everything by abbreviation.
TEAM_NAME_TO_ABBR = {
    "arizona cardinals": "ARI", "atlanta falcons": "ATL", "baltimore ravens": "BAL",
    "buffalo bills": "BUF", "carolina panthers": "CAR", "chicago bears": "CHI",
    "cincinnati bengals": "CIN", "cleveland browns": "CLE", "dallas cowboys": "DAL",
    "denver broncos": "DEN", "detroit lions": "DET", "green bay packers": "GB",
    "houston texans": "HOU", "indianapolis colts": "IND", "jacksonville jaguars": "JAX",
    "kansas city chiefs": "KC", "las vegas raiders": "LV", "los angeles chargers": "LAC",
    "los angeles rams": "LA", "miami dolphins": "MIA", "minnesota vikings": "MIN",
    "new england patriots": "NE", "new orleans saints": "NO", "new york giants": "NYG",
    "new york jets": "NYJ", "philadelphia eagles": "PHI", "pittsburgh steelers": "PIT",
    "san francisco 49ers": "SF", "seattle seahawks": "SEA", "tampa bay buccaneers": "TB",
    "tennessee titans": "TEN", "washington commanders": "WAS",
}


@dataclass
class GameLine:
    """One game's betting market, reduced to what fantasy cares about."""

    home_team: str
    away_team: str
    total: float | None = None
    home_spread: float | None = None
    commence_time: str | None = None

    def implied_total(self, team: str) -> float | None:
        """Points this team is expected to score.

        A -7 favorite in a 48-point game is implied for 27.5; the underdog 20.5.
        """
        if self.total is None or self.home_spread is None:
            return None
        is_home = team == self.home_team
        spread = self.home_spread if is_home else -self.home_spread
        # Negative spread = favorite = expected to score more than half the total.
        return round(self.total / 2 - spread / 2, 2)

    def is_favorite(self, team: str) -> bool | None:
        if self.home_spread is None:
            return None
        spread = self.home_spread if team == self.home_team else -self.home_spread
        return spread < 0


class OddsProvider:
    name = "odds"

    def __init__(self, settings=None) -> None:
        self.settings = settings
        self.sport = getattr(settings, "sport", "americanfootball_nfl") if settings else (
            "americanfootball_nfl"
        )
        self.regions = getattr(settings, "regions", "us") if settings else "us"
        self._cache = ResponseCache("odds", ttl_seconds=CACHE_TTL_SECONDS)

    def available(self, ctx: ProviderContext) -> tuple[bool, str]:
        if not ctx.secrets.odds_ready:
            return False, "ODDS_API_KEY not set (free tier at https://the-odds-api.com/)"
        return True, ""

    async def enrich(self, state: LeagueState, ctx: ProviderContext) -> ProviderResult:
        result = ProviderResult(provider=self.name)

        lines = await self._fetch_lines(ctx)
        if not lines:
            return ProviderResult.failed(self.name, "no lines returned")

        by_team: dict[str, GameLine] = {}
        for line in lines:
            by_team[line.home_team] = line
            by_team[line.away_team] = line

        # Provider data is exposed for the analysis layer rather than written
        # onto Player: a line is a property of a *game*, not of a player, and
        # duplicating it per-player invites it drifting out of sync.
        result.data["lines_by_team"] = {
            team: {
                "opponent": line.away_team if team == line.home_team else line.home_team,
                "is_home": team == line.home_team,
                "total": line.total,
                "spread": (
                    line.home_spread
                    if team == line.home_team
                    else (-line.home_spread if line.home_spread is not None else None)
                ),
                "implied_total": line.implied_total(team),
                "is_favorite": line.is_favorite(team),
                "kickoff": line.commence_time,
            }
            for team, line in by_team.items()
        }

        pool = [p for team in state.teams for p in team.players] + state.free_agents
        result.applied_to = sum(1 for p in pool if p.nfl_team and p.nfl_team in by_team)
        return result

    async def _fetch_lines(self, ctx: ProviderContext) -> list[GameLine]:
        cache_key = f"{self.sport}:{ctx.season}:{ctx.week}"
        if (cached := self._cache.get(cache_key)) is not None:
            return [GameLine(**row) for row in cached]

        api_key = ctx.secrets.odds_api_key.get_secret_value()
        async with httpx.AsyncClient(timeout=30.0) as http:
            response = await http.get(
                f"{BASE_URL}/sports/{self.sport}/odds",
                params={
                    "apiKey": api_key,
                    "regions": self.regions,
                    "markets": "spreads,totals",
                    "oddsFormat": "american",
                },
            )

        if response.status_code == 401:
            raise RuntimeError("The Odds API rejected the key (401) — check ODDS_API_KEY")
        if response.status_code == 429:
            raise RuntimeError("The Odds API monthly quota exhausted (429)")
        response.raise_for_status()

        lines = [parsed for game in response.json() if (parsed := _parse_game(game))]
        self._cache.set(cache_key, [line.__dict__ for line in lines])

        remaining = response.headers.get("x-requests-remaining")
        if remaining is not None:
            logger.info("The Odds API requests remaining this month: %s", remaining)
        return lines


def _parse_game(game: dict) -> GameLine | None:
    """Reduce one Odds API game to a `GameLine`, averaging across books."""
    home = TEAM_NAME_TO_ABBR.get(str(game.get("home_team", "")).lower())
    away = TEAM_NAME_TO_ABBR.get(str(game.get("away_team", "")).lower())
    if not home or not away:
        logger.debug(
            "Unrecognized Odds API teams: %s @ %s",
            game.get("away_team"),
            game.get("home_team"),
        )
        return None

    totals: list[float] = []
    spreads: list[float] = []

    for book in game.get("bookmakers", []):
        for market in book.get("markets", []):
            if market.get("key") == "totals":
                for outcome in market.get("outcomes", []):
                    if outcome.get("point") is not None:
                        totals.append(float(outcome["point"]))
                        break
            elif market.get("key") == "spreads":
                for outcome in market.get("outcomes", []):
                    if (
                        TEAM_NAME_TO_ABBR.get(str(outcome.get("name", "")).lower()) == home
                        and outcome.get("point") is not None
                    ):
                        spreads.append(float(outcome["point"]))

    return GameLine(
        home_team=normalize_team(home) or home,
        away_team=normalize_team(away) or away,
        total=round(sum(totals) / len(totals), 2) if totals else None,
        home_spread=round(sum(spreads) / len(spreads), 2) if spreads else None,
        commence_time=game.get("commence_time"),
    )
