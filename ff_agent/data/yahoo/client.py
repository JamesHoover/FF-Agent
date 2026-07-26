"""Read-only Yahoo Fantasy API client.

Every request passes through `ff_agent.safety.assert_read_only` before the
socket opens, so the advisory-only guarantee is structural rather than a
convention someone has to remember.

Yahoo's JSON is awkward (see parse.py) but the HTTP surface is simple: one base
URL, `?format=json`, bearer auth.
"""

from __future__ import annotations

import logging
from types import TracebackType
from typing import Any, Self

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from ff_agent.config import Secrets
from ff_agent.data.yahoo.auth import YahooAuth
from ff_agent.safety import assert_read_only

logger = logging.getLogger(__name__)

BASE_URL = "https://fantasysports.yahooapis.com/fantasy/v2"

DEFAULT_TIMEOUT = httpx.Timeout(30.0, connect=10.0)


class YahooError(RuntimeError):
    """A Yahoo API request failed."""


class YahooRateLimited(YahooError):
    """Yahoo returned 999 / 429. Retryable."""


class YahooClient:
    """Async, read-only Yahoo Fantasy client.

    Usage::

        async with YahooClient() as yahoo:
            league = await yahoo.get(f"league/{league_key}/settings")
    """

    def __init__(
        self,
        secrets: Secrets | None = None,
        *,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
    ) -> None:
        self._auth = YahooAuth(secrets)
        self._http = httpx.AsyncClient(timeout=timeout, follow_redirects=True)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    # -- core ---------------------------------------------------------------
    @retry(
        retry=retry_if_exception_type(YahooRateLimited),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET a Yahoo Fantasy resource and return the decoded JSON body.

        `path` is relative to the v2 base, e.g. `league/nfl.l.123456/settings`.
        """
        url = f"{BASE_URL}/{path.lstrip('/')}"

        # The guarantee. Refuses anything that is not a read.
        assert_read_only("GET", url)

        query = {"format": "json", **(params or {})}
        token = await self._auth.access_token(self._http)

        response = await self._http.get(
            url,
            params=query,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        )

        # An expired token mid-run: refresh once and retry immediately.
        if response.status_code == 401:
            logger.debug("Yahoo returned 401; refreshing access token and retrying once")
            self._auth.invalidate()
            token = await self._auth.access_token(self._http)
            response = await self._http.get(
                url,
                params=query,
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            )

        # Yahoo signals throttling with a nonstandard 999 as well as 429.
        if response.status_code in (429, 999):
            raise YahooRateLimited(
                f"Yahoo throttled the request ({response.status_code}) for {path}"
            )

        if response.status_code >= 400:
            raise YahooError(
                f"Yahoo GET {path} failed ({response.status_code}): {response.text[:400]}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise YahooError(
                f"Yahoo returned non-JSON for {path}: {response.text[:200]}"
            ) from exc

    # -- convenience wrappers ----------------------------------------------
    # Thin, so the resource paths live in one place instead of being scattered
    # through the service layer.

    async def league_settings(self, league_key: str) -> dict[str, Any]:
        return await self.get(f"league/{league_key}/settings")

    async def league_metadata(self, league_key: str) -> dict[str, Any]:
        return await self.get(f"league/{league_key}/metadata")

    async def standings(self, league_key: str) -> dict[str, Any]:
        return await self.get(f"league/{league_key}/standings")

    async def teams(self, league_key: str) -> dict[str, Any]:
        return await self.get(f"league/{league_key}/teams")

    async def team_roster(self, team_key: str, week: int | None = None) -> dict[str, Any]:
        path = f"team/{team_key}/roster"
        return await self.get(path, params={"week": week} if week else None)

    async def scoreboard(self, league_key: str, week: int | None = None) -> dict[str, Any]:
        path = f"league/{league_key}/scoreboard"
        return await self.get(path, params={"week": week} if week else None)

    async def transactions(self, league_key: str, count: int = 50) -> dict[str, Any]:
        return await self.get(f"league/{league_key}/transactions", params={"count": count})

    async def free_agents(
        self,
        league_key: str,
        *,
        position: str | None = None,
        start: int = 0,
        count: int = 25,
        status: str = "A",
    ) -> dict[str, Any]:
        """Available players.

        `status`: A=all available, FA=free agents only, W=on waivers, T=taken.
        Yahoo caps `count` at 25 per page, so callers paginate via `start`.
        """
        filters = [f"status={status}", f"start={start}", f"count={count}", "sort=AR"]
        if position:
            filters.append(f"position={position}")
        return await self.get(f"league/{league_key}/players;{';'.join(filters)}")

    async def players_by_key(self, league_key: str, player_keys: list[str]) -> dict[str, Any]:
        """Fetch specific players with league-scoped stats. Yahoo caps this at 25."""
        keys = ",".join(player_keys[:25])
        return await self.get(f"league/{league_key}/players;player_keys={keys}/stats")

    async def draft_results(self, league_key: str) -> dict[str, Any]:
        return await self.get(f"league/{league_key}/draftresults")

    async def user_leagues(self, game_key: str = "nfl") -> dict[str, Any]:
        """Every league the authenticated user is in. Used to discover league_id."""
        return await self.get(f"users;use_login=1/games;game_keys={game_key}/leagues")

    async def user_teams(self, game_key: str = "nfl") -> dict[str, Any]:
        """The authenticated user's own team in each league.

        Complements `user_leagues`: a team_key embeds its league key
        (`461.l.123456.t.4`), so this yields both halves of the bootstrap config
        in one call.
        """
        return await self.get(f"users;use_login=1/games;game_keys={game_key}/teams")
