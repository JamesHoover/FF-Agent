"""Season-level strategy: standings, playoff outlook, roster health, bye planning."""

from __future__ import annotations

from pydantic import BaseModel

from ff_agent.analysis.projections import ProjectionInputs, project_roster
from ff_agent.analysis.scoring import ScoringEngine
from ff_agent.analysis.strategy import current_phase, playoff_outlook, roster_strengths
from ff_agent.config import get_league_config
from ff_agent.models import (
    Confidence,
    Evidence,
    LeagueState,
    Recommendation,
    ToolResult,
)
from ff_agent.tools.base import NoParams, tool


class SeasonParams(BaseModel):
    pass


@tool(
    "season_outlook",
    description=(
        "Assess season-long position: standings, playoff outlook, roster strengths and "
        "weaknesses by position, upcoming bye-week problems, and what phase of the "
        "season strategy should reflect. Call this when the user asks how their season "
        "is going, about playoff chances, or what their team needs."
    ),
    params=SeasonParams,
    category="season",
)
def season_outlook(state: LeagueState, params: SeasonParams) -> ToolResult:
    cfg = get_league_config()
    engine = ScoringEngine(cfg)
    week = state.current_week

    team = state.my_team
    if team is None:
        return ToolResult(
            tool="season_outlook",
            summary="Could not identify your team.",
            week=week,
            warnings=["Set league.my_team_key in config/league.yaml."],
        )

    project_roster(team.players, engine, ProjectionInputs(games_elapsed=max(1, week - 1)))

    outlook = playoff_outlook(state, cfg)
    strengths = roster_strengths(team, cfg)
    phase = current_phase(week, cfg)

    recommendations: list[Recommendation] = []

    # --- playoff position --------------------------------------------------
    if outlook.get("available"):
        in_position = outlook["in_playoff_position"]
        recommendations.append(
            Recommendation(
                headline=(
                    f"{team.record}, {_ordinal(outlook['position'])} of {len(state.teams)}"
                    + (" — in playoff position" if in_position else " — outside the cut")
                ),
                action=(
                    "Stay the course and play for weekly wins."
                    if in_position
                    else f"You are {outlook['games_back_of_cutoff']} game(s) back with "
                    f"{outlook['weeks_remaining']} to play — you need to take more risk."
                ),
                reasoning=(
                    f"It is the {phase.value.lower().replace('_', ' ')} phase of the season. "
                    + (
                        "Prioritizing weekly production over speculative upside is correct "
                        "from here."
                        if phase.value in ("PLAYOFF_PUSH", "PLAYOFFS")
                        else "There is still time for upside bets to pay off, so favor "
                        "ceiling over floor on close calls."
                    )
                ),
                confidence=Confidence.MEDIUM,
                evidence=[
                    Evidence(label="Record", value=team.record, source="yahoo"),
                    Evidence(
                        label="Points for", value=f"{team.points_for:.1f}", source="yahoo"
                    ),
                    Evidence(
                        label="Playoff spots", value=str(outlook["playoff_spots"]), source="config"
                    ),
                    Evidence(label="Basis", value=outlook["basis"], source="internal"),
                ],
            )
        )

    # --- positional weaknesses ---------------------------------------------
    thin = [
        (position, data)
        for position, data in strengths.items()
        if data["thin"] and data["starters_required"] > 0
    ]
    if thin:
        recommendations.append(
            Recommendation(
                headline=f"Thin at {', '.join(p for p, _ in thin)}",
                action="Target these positions on the wire and in trades.",
                reasoning=(
                    "You have no more players at these positions than you are required to "
                    "start, so an injury or a bye forces a bad start. That is the kind of "
                    "problem worth spending FAAB on before it happens rather than after."
                ),
                confidence=Confidence.HIGH,
                evidence=[
                    Evidence(
                        label=position,
                        value=f"{data['count']} rostered, {data['starters_required']} required",
                        source="internal",
                    )
                    for position, data in thin
                ],
            )
        )

    # --- bye week collisions -----------------------------------------------
    bye_problems = _bye_collisions(team, cfg, week)
    if bye_problems:
        recommendations.append(
            Recommendation(
                headline=f"Bye-week crunch in week{'s' if len(bye_problems) > 1 else ''} "
                f"{', '.join(str(w) for w in bye_problems)}",
                action="Plan a streaming pickup a week ahead of these.",
                reasoning=(
                    "Multiple starters share a bye in these weeks. Waiting until that week "
                    "to solve it means bidding against everyone else with the same problem."
                ),
                confidence=Confidence.HIGH,
                evidence=[
                    Evidence(
                        label=f"Week {w}",
                        value=", ".join(
                            p.name for p in team.players if p.bye_week == w
                        ),
                        source="yahoo",
                    )
                    for w in bye_problems
                ],
            )
        )

    return ToolResult(
        tool="season_outlook",
        summary=(
            f"{team.record}, {_ordinal(outlook.get('position') or 0)} place — "
            f"{phase.value.lower().replace('_', ' ')} season"
        ),
        recommendations=recommendations,
        week=week,
        warnings=list(state.provider_warnings),
        detail={
            "phase": phase.value,
            "outlook": outlook,
            "roster_strengths": strengths,
            "bye_collisions": bye_problems,
            "scoring_format": engine.format_name,
            "standings": [
                {
                    "team": t.name,
                    "record": t.record,
                    "points_for": round(t.points_for, 1),
                    "points_against": round(t.points_against, 1),
                    "is_mine": t.is_mine,
                }
                for t in sorted(state.teams, key=lambda t: (t.wins, t.points_for), reverse=True)
            ],
        },
    )


@tool(
    "league_snapshot",
    description=(
        "Return the raw current state of the league: standings, every roster, recent "
        "transactions, and which data providers contributed. Call this when the user "
        "asks what the data says, wants to see rosters, or asks about another team."
    ),
    params=NoParams,
    category="reference",
    supports_narrative=False,
)
def league_snapshot(state: LeagueState, params: NoParams) -> ToolResult:
    return ToolResult(
        tool="league_snapshot",
        summary=(
            f"{state.league_name}, week {state.current_week} — "
            f"{len(state.teams)} teams, {len(state.free_agents)} free agents tracked"
        ),
        week=state.current_week,
        warnings=list(state.provider_warnings),
        detail={
            "league": state.league_name,
            "week": state.current_week,
            "season": state.season,
            "fetched_at": state.fetched_at.isoformat(),
            "providers_used": state.providers_used,
            "teams": [
                {
                    "name": t.name,
                    "manager": t.manager,
                    "record": t.record,
                    "points_for": round(t.points_for, 1),
                    "faab_remaining": t.faab_remaining,
                    "is_mine": t.is_mine,
                    "roster": [
                        {
                            "slot": s.slot,
                            "player": s.player.name if s.player else None,
                            "position": s.player.position.value if s.player else None,
                            "team": s.player.nfl_team if s.player else None,
                            "status": s.player.injury_status.value if s.player else None,
                        }
                        for s in t.roster
                    ],
                }
                for t in state.teams
            ],
            "recent_transactions": [
                {
                    "type": t.type,
                    "timestamp": t.timestamp.isoformat() if t.timestamp else None,
                    "added": t.players_added,
                    "dropped": t.players_dropped,
                    "faab_bid": t.faab_bid,
                }
                for t in state.recent_transactions[:25]
            ],
        },
    )


def _bye_collisions(team, cfg, current_week: int) -> list[int]:
    """Weeks where two or more of this roster's players share a bye."""
    counts: dict[int, int] = {}
    for player in team.players:
        if player.bye_week and player.bye_week >= current_week:
            counts[player.bye_week] = counts.get(player.bye_week, 0) + 1
    return sorted(week for week, count in counts.items() if count >= 2)


def _ordinal(n: int) -> str:
    if not n:
        return "unranked"
    # 11th/12th/13th are the exceptions to the 1st/2nd/3rd pattern.
    in_teens = 10 <= n % 100 <= 20
    suffix = "th" if in_teens else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"
