"""Assemble a complete `LeagueState` from Yahoo.

One function, `fetch_league_state`, is the entry point for the whole data layer.
Everything downstream — analysis, tools, the app — consumes its output and never
talks to Yahoo directly. That boundary is what makes the tools testable: hand
them a `LeagueState` fixture and no network is involved.

Failures are collected into `provider_warnings` rather than raised, except for
the league metadata and team fetches, without which there is nothing to analyze.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime

from ff_agent.config import LeagueConfig, get_league_config
from ff_agent.data.yahoo import parse
from ff_agent.data.yahoo.client import YahooClient, YahooError
from ff_agent.models import LeagueState

logger = logging.getLogger(__name__)

#: Yahoo caps player pages at 25. Two pages of the top available players is
#: plenty for waiver analysis and keeps the sync fast.
FREE_AGENT_PAGES = 4
FREE_AGENT_PAGE_SIZE = 25


async def fetch_league_state(
    config: LeagueConfig | None = None,
    *,
    week: int | None = None,
    include_free_agents: bool = True,
    client: YahooClient | None = None,
) -> LeagueState:
    """Fetch one full snapshot of the league.

    Args:
        config: League config; loaded from disk when omitted.
        week: Week to fetch matchups/rosters for. Defaults to Yahoo's current week.
        include_free_agents: Skip the free-agent pages when only roster state is
            needed — it is the slowest part of the sync.
        client: Inject a client for testing. When omitted one is created and
            closed here.
    """
    cfg = config or get_league_config()
    league_key = cfg.league.league_key

    owns_client = client is None
    yahoo = client or YahooClient()
    warnings: list[str] = []

    try:
        # --- required: metadata tells us the current week ------------------
        metadata_payload = await yahoo.league_metadata(league_key)
        metadata = parse.parse_league_metadata(metadata_payload)
        current_week = week or metadata.get("current_week") or 1

        # --- required: teams with standings --------------------------------
        standings_payload = await yahoo.standings(league_key)
        teams = parse.parse_teams(
            standings_payload,
            my_team_key=cfg.league.my_team_key,
            my_team_name=cfg.league.my_team_name,
        )
        if not teams:
            raise YahooError(
                f"Yahoo returned no teams for {league_key}. Check that league_id in "
                f"config/league.yaml is correct and that your account is in this league."
            )

        if not any(t.is_mine for t in teams):
            warnings.append(
                f"Could not identify your team. Set league.my_team_key in config/league.yaml "
                f"to one of: {', '.join(f'{t.name} ({t.team_key})' for t in teams)}"
            )

        # --- rosters, matchups, transactions, free agents in parallel ------
        roster_task = asyncio.gather(
            *(yahoo.team_roster(t.team_key, week=current_week) for t in teams),
            return_exceptions=True,
        )
        scoreboard_task = asyncio.create_task(yahoo.scoreboard(league_key, week=current_week))
        transactions_task = asyncio.create_task(yahoo.transactions(league_key, count=50))
        free_agent_task = asyncio.create_task(
            _fetch_free_agents(yahoo, league_key) if include_free_agents else _empty()
        )

        roster_payloads, scoreboard, transactions_payload, free_agents = await asyncio.gather(
            roster_task,
            _capture(scoreboard_task, "scoreboard", warnings),
            _capture(transactions_task, "transactions", warnings),
            _capture(free_agent_task, "free agents", warnings),
        )

        for team, payload in zip(teams, roster_payloads, strict=True):
            if isinstance(payload, BaseException):
                warnings.append(f"Roster fetch failed for {team.name}: {payload}")
                continue
            team.roster = parse.parse_roster(payload)

        matchups = parse.parse_matchups(scoreboard, current_week) if scoreboard else []
        transactions = (
            parse.parse_transactions(transactions_payload) if transactions_payload else []
        )

        providers_used = ["yahoo"]

        return LeagueState(
            league_key=league_key,
            league_name=metadata.get("name") or league_key,
            current_week=current_week,
            season=metadata.get("season") or cfg.season.year,
            fetched_at=datetime.now(UTC),
            teams=teams,
            free_agents=free_agents or [],
            matchups=matchups,
            recent_transactions=transactions,
            providers_used=providers_used,
            provider_warnings=warnings,
        )
    finally:
        if owns_client:
            await yahoo.aclose()


async def _fetch_free_agents(yahoo: YahooClient, league_key: str) -> list:
    """Page through the top available players, sorted by Yahoo's actual rank."""
    from ff_agent.models import Player  # local import keeps the module import light

    players: list[Player] = []
    for page in range(FREE_AGENT_PAGES):
        payload = await yahoo.free_agents(
            league_key,
            start=page * FREE_AGENT_PAGE_SIZE,
            count=FREE_AGENT_PAGE_SIZE,
        )
        page_players = parse.parse_players(payload)
        if not page_players:
            break  # ran off the end of the list
        players.extend(page_players)
    return players


async def _empty() -> list:
    return []


async def _capture(coro, label: str, warnings: list[str]):
    """Await `coro`, converting failure into a warning and a None result.

    Supplementary fetches should degrade the report, not abort the sync.
    """
    try:
        return await coro
    except Exception as exc:  # noqa: BLE001 — deliberately broad; this is the degradation boundary
        logger.warning("Yahoo %s fetch failed: %s", label, exc)
        warnings.append(f"Yahoo {label} unavailable: {exc}")
        return None


async def discover_leagues(game_key: str = "nfl") -> list[dict]:
    """List the authenticated user's leagues and their own team in each.

    This is the bootstrap step, and it deliberately takes **no config**: you need
    it precisely when `config/league.yaml` is still unfilled, so requiring a
    valid `league_id` here would be circular.

    Returns one entry per league with everything needed to fill in the config.
    """
    async with YahooClient() as yahoo:
        leagues_payload = await yahoo.user_leagues(game_key)
        teams_payload = await yahoo.user_teams(game_key)

    # Map league_key -> the user's team in it. A team_key is
    # "<game>.l.<league>.t.<team>", so the league key is its first three parts.
    my_teams: dict[str, dict[str, str]] = {}
    for node in parse.iter_collection(teams_payload, "teams"):
        scalars = parse.flatten_scalars(node)
        team_key = str(scalars.get("team_key", ""))
        parts = team_key.split(".")
        if len(parts) >= 3:
            my_teams[".".join(parts[:3])] = {
                "team_key": team_key,
                "team_name": str(scalars.get("name", "")),
            }

    discovered: list[dict] = []
    for node in parse.iter_collection(leagues_payload, "leagues"):
        metadata = parse.parse_league_metadata(node)
        league_key = metadata.get("league_key")
        if not league_key:
            continue

        # league_id is the segment after ".l." — the value config/league.yaml wants.
        parts = str(league_key).split(".")
        league_id = parts[2] if len(parts) >= 3 else None

        discovered.append(
            {
                **metadata,
                "league_id": league_id,
                "game_key": parts[0] if parts else game_key,
                **my_teams.get(str(league_key), {}),
            }
        )

    return discovered


async def describe_league(config: LeagueConfig | None = None) -> dict:
    """Fetch settings + metadata for confirming config/league.yaml.

    Used by `python -m ff_agent.cli sync-league` so you can eyeball what Yahoo
    reports against what you committed, instead of guessing.
    """
    cfg = config or get_league_config()
    async with YahooClient() as yahoo:
        metadata = parse.parse_league_metadata(await yahoo.league_metadata(cfg.league.league_key))
        settings = parse.parse_league_settings(
            await yahoo.league_settings(cfg.league.league_key)
        )
        teams = parse.parse_teams(
            await yahoo.standings(cfg.league.league_key),
            my_team_key=cfg.league.my_team_key,
            my_team_name=cfg.league.my_team_name,
        )
    return {
        "metadata": metadata,
        "settings": settings,
        "teams": [
            {"name": t.name, "team_key": t.team_key, "manager": t.manager, "is_mine": t.is_mine}
            for t in teams
        ],
    }
