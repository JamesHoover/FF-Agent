"""Weather at outdoor stadiums, via open-meteo (free, no key).

Wind is the variable that actually moves fantasy outcomes. Sustained wind above
about 15mph starts suppressing deep passing and field goals; above 20mph it is a
real fade for kickers and vertical passing games. Temperature and rain matter
much less than people assume, so they are collected but weighted lightly.

Domes are skipped entirely — half the league plays indoors and checking is
wasted requests plus a chance of a spurious warning.
"""

from __future__ import annotations

import logging

import httpx

from ff_agent.data.cache import ResponseCache
from ff_agent.data.providers.base import ProviderContext, ProviderResult
from ff_agent.models import LeagueState

logger = logging.getLogger(__name__)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

#: Forecasts more than a few hours old are stale for a Sunday decision.
CACHE_TTL_SECONDS = 3_600

#: Stadium coordinates for outdoor and retractable-roof venues.
#: Retractable roofs are included because they are often open in good weather —
#: the forecast is still informative, just less decisive.
STADIUMS: dict[str, tuple[float, float, bool]] = {
    # team: (lat, lon, is_dome)
    "ARI": (33.5277, -112.2626, True),   # retractable, usually closed
    "ATL": (33.7554, -84.4009, True),    # retractable
    "BAL": (39.2780, -76.6227, False),
    "BUF": (42.7738, -78.7870, False),
    "CAR": (35.2258, -80.8528, False),
    "CHI": (41.8623, -87.6167, False),
    "CIN": (39.0954, -84.5160, False),
    "CLE": (41.5061, -81.6995, False),
    "DAL": (32.7473, -97.0945, True),    # retractable
    "DEN": (39.7439, -105.0201, False),
    "DET": (42.3400, -83.0456, True),
    "GB": (44.5013, -88.0622, False),
    "HOU": (29.6847, -95.4107, True),    # retractable
    "IND": (39.7601, -86.1639, True),    # retractable
    "JAX": (30.3239, -81.6373, False),
    "KC": (39.0489, -94.4839, False),
    "LA": (33.9535, -118.3392, True),    # SoFi, fixed canopy
    "LAC": (33.9535, -118.3392, True),
    "LV": (36.0909, -115.1833, True),
    "MIA": (25.9580, -80.2389, False),
    "MIN": (44.9738, -93.2578, True),
    "NE": (42.0909, -71.2643, False),
    "NO": (29.9511, -90.0812, True),
    "NYG": (40.8135, -74.0745, False),
    "NYJ": (40.8135, -74.0745, False),
    "PHI": (39.9008, -75.1675, False),
    "PIT": (40.4468, -80.0158, False),
    "SEA": (47.5952, -122.3316, False),
    "SF": (37.4033, -121.9694, False),
    "TB": (27.9759, -82.5033, False),
    "TEN": (36.1665, -86.7713, False),
    "WAS": (38.9078, -76.8645, False),
}


class WeatherProvider:
    name = "weather"

    def __init__(self, settings=None) -> None:
        self.settings = settings
        self.wind_concern_mph = (
            getattr(settings, "wind_concern_mph", 15) if settings else 15
        )
        self._cache = ResponseCache("weather", ttl_seconds=CACHE_TTL_SECONDS)

    def available(self, ctx: ProviderContext) -> tuple[bool, str]:
        return True, ""  # no credentials required

    async def enrich(self, state: LeagueState, ctx: ProviderContext) -> ProviderResult:
        result = ProviderResult(provider=self.name)

        # Only the teams actually relevant this week, and only outdoor venues.
        rostered_teams = {
            p.nfl_team
            for team in state.teams
            for p in team.players
            if p.nfl_team
        }
        venues = {
            team: STADIUMS[team]
            for team in rostered_teams
            if team in STADIUMS and not STADIUMS[team][2]
        }

        if not venues:
            return ProviderResult.skipped(
                self.name, "no rostered players at outdoor venues this week"
            )

        forecasts: dict[str, dict] = {}
        async with httpx.AsyncClient(timeout=20.0) as http:
            for team, (lat, lon, _) in venues.items():
                forecast = await self._fetch(http, team, lat, lon, ctx.week)
                if forecast:
                    forecasts[team] = forecast

        result.data["forecasts"] = forecasts
        result.data["wind_concern_mph"] = self.wind_concern_mph
        result.data["concerning"] = {
            team: f
            for team, f in forecasts.items()
            if (f.get("wind_mph") or 0) >= self.wind_concern_mph
        }
        result.applied_to = len(forecasts)
        return result

    async def _fetch(
        self, http: httpx.AsyncClient, team: str, lat: float, lon: float, week: int
    ) -> dict | None:
        cache_key = f"{team}:{week}"
        if (cached := self._cache.get(cache_key)) is not None:
            return cached

        try:
            response = await http.get(
                FORECAST_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "daily": "wind_speed_10m_max,temperature_2m_max,precipitation_sum",
                    "wind_speed_unit": "mph",
                    "temperature_unit": "fahrenheit",
                    "precipitation_unit": "inch",
                    "forecast_days": 7,
                    "timezone": "America/New_York",
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.debug("Weather fetch failed for %s: %s", team, exc)
            return None

        daily = response.json().get("daily", {})
        if not daily.get("time"):
            return None

        # Take the worst wind in the forecast window rather than trying to guess
        # the exact kickoff day. Refined once we join the game schedule.
        winds = [w for w in (daily.get("wind_speed_10m_max") or []) if w is not None]
        temps = [t for t in (daily.get("temperature_2m_max") or []) if t is not None]
        precip = [p for p in (daily.get("precipitation_sum") or []) if p is not None]

        forecast = {
            "team": team,
            "wind_mph": round(max(winds), 1) if winds else None,
            "temp_f": round(temps[0], 1) if temps else None,
            "precip_in": round(max(precip), 2) if precip else None,
            # TODO: once the NFL schedule is joined (nflverse `import_schedules`),
            # index into the specific kickoff day instead of the window max.
            "basis": "7-day window maximum",
        }
        self._cache.set(cache_key, forecast)
        return forecast


def describe_conditions(forecast: dict, wind_concern_mph: float = 15) -> str | None:
    """One-line human summary, or None when conditions are unremarkable."""
    wind = forecast.get("wind_mph")
    precip = forecast.get("precip_in")
    temp = forecast.get("temp_f")

    notes = []
    if wind and wind >= wind_concern_mph:
        severity = "significant" if wind >= 20 else "moderate"
        notes.append(f"{severity} wind ({wind:.0f} mph)")
    if precip and precip >= 0.25:
        notes.append(f"rain ({precip:.2f} in)")
    if temp is not None and temp <= 25:
        notes.append(f"cold ({temp:.0f}°F)")

    return ", ".join(notes) if notes else None
