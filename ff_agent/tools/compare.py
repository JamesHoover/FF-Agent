"""Player comparison.

Supports the horizons the spec asks for: this week, rest of season, playoff
weeks, and trade value. The horizon genuinely changes the answer — a 34-year-old
RB on a hot streak is a better start this week and a worse keeper.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from ff_agent.analysis.projections import ProjectionInputs, project_player
from ff_agent.analysis.scoring import ScoringEngine
from ff_agent.config import get_league_config
from ff_agent.models import (
    Confidence,
    Evidence,
    LeagueState,
    Player,
    Recommendation,
    ToolResult,
)
from ff_agent.tools.base import tool


class Horizon(StrEnum):
    THIS_WEEK = "THIS_WEEK"
    REST_OF_SEASON = "REST_OF_SEASON"
    PLAYOFFS = "PLAYOFFS"
    TRADE_VALUE = "TRADE_VALUE"


class CompareParams(BaseModel):
    players: list[str] = Field(
        description="Two or more player names to compare. Partial names are matched.",
        min_length=2,
    )
    horizon: Horizon = Field(
        default=Horizon.THIS_WEEK,
        description=(
            "THIS_WEEK for a start/sit call, REST_OF_SEASON for a hold/trade call, "
            "PLAYOFFS to weight weeks 15-17, TRADE_VALUE for what each is worth."
        ),
    )


@tool(
    "compare_players",
    description=(
        "Compare two or more players across a chosen horizon (this week, rest of "
        "season, playoffs, or trade value). Call this whenever the user names "
        "multiple players and asks which is better, who to start, who to trade, or "
        "who to keep."
    ),
    params=CompareParams,
    category="analysis",
)
def compare_players(state: LeagueState, params: CompareParams) -> ToolResult:
    cfg = get_league_config()
    engine = ScoringEngine(cfg)
    week = state.current_week

    resolved: list[Player] = []
    not_found: list[str] = []
    for name in params.players:
        player = state.find_player(name)
        if player is None:
            not_found.append(name)
        else:
            resolved.append(player)

    if len(resolved) < 2:
        return ToolResult(
            tool="compare_players",
            summary=f"Could not find enough players to compare. Unmatched: {', '.join(not_found)}",
            week=week,
            warnings=[
                f"'{n}' did not match any player on a roster or in the free-agent pool."
                for n in not_found
            ],
        )

    inputs = ProjectionInputs(games_elapsed=max(1, week - 1))
    for player in resolved:
        if player.projection is None:
            player.projection = project_player(player, engine, inputs)

    scored = sorted(
        (
            (player, _horizon_score(player, params.horizon, cfg, week))
            for player in resolved
        ),
        key=lambda pair: pair[1],
        reverse=True,
    )
    winner, winner_score = scored[0]
    runner_up, runner_up_score = scored[1]
    margin = winner_score - runner_up_score

    # A small margin between two players is genuinely a toss-up, and saying so is
    # more useful than manufacturing a preference.
    relative_margin = margin / runner_up_score if runner_up_score else 0.0
    if relative_margin >= 0.20:
        confidence = Confidence.HIGH
    elif relative_margin >= 0.07:
        confidence = Confidence.MEDIUM
    else:
        confidence = Confidence.LOW

    recommendation = Recommendation(
        headline=f"{winner.name} over {runner_up.name} for {_horizon_label(params.horizon)}",
        action=_action_for(params.horizon, winner, runner_up),
        reasoning=_reasoning_for(params.horizon, winner, runner_up, margin),
        confidence=confidence,
        expected_value=round(margin, 2),
        risks=_risks_for(winner, runner_up, relative_margin),
        alternatives=(
            [f"{runner_up.name} is close enough that either choice is defensible."]
            if confidence is Confidence.LOW
            else []
        ),
        evidence=[e for player, _ in scored for e in _evidence_for(player, state)],
    )

    return ToolResult(
        tool="compare_players",
        summary=(
            f"{winner.name} rates ahead of {runner_up.name} "
            f"({winner_score:.1f} vs {runner_up_score:.1f}) for "
            f"{_horizon_label(params.horizon)}"
        ),
        recommendations=[recommendation],
        week=week,
        warnings=[f"'{n}' not found." for n in not_found],
        detail={
            "horizon": params.horizon.value,
            "scoring_format": engine.format_name,
            "players": [
                {
                    "name": player.name,
                    "position": player.position.value,
                    "team": player.nfl_team,
                    "owner": (owner.name if (owner := state.owner_of(player)) else "Free agent"),
                    "score": round(score, 2),
                    "projected": player.projection.mean if player.projection else None,
                    "floor": player.projection.floor if player.projection else None,
                    "ceiling": player.projection.ceiling if player.projection else None,
                    "consistency": _consistency_label(player),
                    "status": player.injury_status.value,
                    "bye_week": player.bye_week,
                    "target_share": player.usage.target_share,
                    "carries_per_game": player.usage.carries_per_game,
                    "season_points": player.season_points,
                    "percent_owned": player.percent_owned,
                }
                for player, score in scored
            ],
        },
    )


# ---------------------------------------------------------------------------
# Horizon scoring
# ---------------------------------------------------------------------------
def _horizon_score(player: Player, horizon: Horizon, cfg, current_week: int) -> float:
    """Reduce a player to one number for the requested horizon."""
    projection = player.projection
    if projection is None:
        return 0.0

    if horizon is Horizon.THIS_WEEK:
        return projection.mean

    if horizon is Horizon.PLAYOFFS:
        # Playoff weeks reward ceiling — you need a big week to survive, not a
        # steady one. A bye in the playoff window is irrelevant (byes end before
        # week 15), so it is not penalized here.
        return 0.4 * projection.mean + 0.6 * projection.ceiling

    if horizon is Horizon.REST_OF_SEASON:
        # Expected weekly points, discounted for a bye that is still ahead — a
        # bye is one week of zero you have to cover from the wire. A bye already
        # behind us costs nothing, which is why this needs the current week.
        weeks_left = max(1, cfg.season.regular_season_weeks - current_week + 1)
        score = projection.mean
        if player.bye_week and player.bye_week >= current_week:
            score *= (weeks_left - 1) / weeks_left
        return score

    if horizon is Horizon.TRADE_VALUE:
        # Trade value is production plus positional scarcity: an elite TE is worth
        # more than a WR who scores the same, because the drop-off behind him is
        # steeper. TODO: derive scarcity from this league's actual replacement
        # levels rather than these static multipliers.
        scarcity = {"QB": 0.95, "RB": 1.10, "WR": 1.00, "TE": 1.15, "K": 0.5, "DEF": 0.5}
        return projection.mean * scarcity.get(player.position.value, 1.0)

    return projection.mean


def _horizon_label(horizon: Horizon) -> str:
    return {
        Horizon.THIS_WEEK: "this week",
        Horizon.REST_OF_SEASON: "the rest of the season",
        Horizon.PLAYOFFS: "the playoffs",
        Horizon.TRADE_VALUE: "trade value",
    }[horizon]


def _action_for(horizon: Horizon, winner: Player, runner_up: Player) -> str:
    if horizon is Horizon.THIS_WEEK:
        return f"Start {winner.name}."
    if horizon is Horizon.TRADE_VALUE:
        return f"{winner.name} is the more valuable trade asset."
    if horizon is Horizon.PLAYOFFS:
        return f"Prioritize {winner.name} for your playoff roster."
    return f"Hold {winner.name} as the better rest-of-season asset."


def _reasoning_for(horizon: Horizon, winner: Player, runner_up: Player, margin: float) -> str:
    parts = [
        f"{winner.name} rates {margin:.1f} points higher on a "
        f"{_horizon_label(horizon)} basis."
    ]

    wp, rp = winner.projection, runner_up.projection
    if wp and rp:
        if horizon is Horizon.PLAYOFFS and wp.ceiling > rp.ceiling:
            parts.append(
                f"His ceiling ({wp.ceiling:.1f}) is the relevant number in the playoffs, "
                f"and it is {wp.ceiling - rp.ceiling:.1f} higher."
            )
        elif wp.floor > rp.floor:
            parts.append(
                f"He also has the safer floor ({wp.floor:.1f} vs {rp.floor:.1f}), so this "
                f"is not a case of trading safety for upside."
            )
        else:
            parts.append(
                f"Note that {runner_up.name} has the higher floor "
                f"({rp.floor:.1f} vs {wp.floor:.1f}) — the edge here is in upside."
            )

    if (
        winner.usage.target_share
        and runner_up.usage.target_share
        and winner.usage.target_share > runner_up.usage.target_share
    ):
        parts.append(
                f"Usage backs it up: {winner.usage.target_share:.1%} target share versus "
                f"{runner_up.usage.target_share:.1%}."
            )

    return " ".join(parts)


def _risks_for(winner: Player, runner_up: Player, relative_margin: float) -> list[str]:
    risks = []
    if relative_margin < 0.07:
        risks.append("The gap is small enough that this is close to a coin flip.")
    if winner.injury_status.value != "HEALTHY":
        risks.append(
            f"{winner.name} is {winner.injury_status.value.lower()}"
            + (f" ({winner.injury_note})" if winner.injury_note else "")
            + "."
        )
    if not winner.usage.has_data:
        risks.append(
            f"No usage data matched for {winner.name}, so this rests on scoring pace "
            f"alone and is less reliable than it looks."
        )
    return risks


def _evidence_for(player: Player, state: LeagueState) -> list[Evidence]:
    evidence = []
    if player.projection:
        evidence.append(
            Evidence(
                label=f"{player.name} projection",
                value=(
                    f"{player.projection.mean:.1f} "
                    f"({player.projection.floor:.1f}–{player.projection.ceiling:.1f})"
                ),
                source=player.projection.source,
            )
        )
    if player.season_points is not None:
        evidence.append(
            Evidence(
                label=f"{player.name} season points",
                value=f"{player.season_points:.1f}",
                source="yahoo",
            )
        )
    owner = state.owner_of(player)
    evidence.append(
        Evidence(
            label=f"{player.name} rostered by",
            value=owner.name if owner else "Free agent",
            source="yahoo",
        )
    )
    return evidence


def _consistency_label(player: Player) -> str:
    """Describe week-to-week reliability from the projection spread.

    A label rather than a number, because the underlying volatility model is a
    positional prior — presenting it as a precise consistency score would imply
    per-player measurement we do not have.
    """
    projection = player.projection
    if projection is None or projection.mean == 0:
        return "unknown"
    ratio = projection.spread / projection.mean
    if ratio < 0.8:
        return "steady"
    if ratio < 1.3:
        return "normal"
    return "volatile"
