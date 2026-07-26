"""Weekly opponent analysis.

What the spec asks for: their likely lineup, where they are strong and weak, who
their boom and bust candidates are, and — the actually actionable part — whether
that changes what *you* should do.

The key insight this tool encodes: your opponent's projection changes your
optimal objective, not your optimal players. You cannot pick players to counter
theirs (fantasy has no defense), but you absolutely should take more variance
when you are a big underdog and less when you are a big favorite.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ff_agent.analysis.optimizer import Objective, optimize_lineup
from ff_agent.analysis.projections import (
    ProjectionInputs,
    points_needed,
    project_roster,
    win_probability,
)
from ff_agent.analysis.scoring import ScoringEngine
from ff_agent.config import get_league_config
from ff_agent.models import (
    Confidence,
    Evidence,
    FantasyTeam,
    LeagueState,
    Recommendation,
    ToolResult,
)
from ff_agent.tools.base import tool


class OpponentParams(BaseModel):
    week: int | None = Field(default=None, description="Week to analyze. Defaults to current.")


@tool(
    "analyze_opponent",
    description=(
        "Analyze this week's opponent: their likely lineup, strengths, weaknesses, "
        "boom/bust candidates, and how their projection should change your own lineup "
        "strategy. Call this when the user asks about their matchup or opponent."
    ),
    params=OpponentParams,
    category="weekly",
)
def analyze_opponent(state: LeagueState, params: OpponentParams) -> ToolResult:
    cfg = get_league_config()
    engine = ScoringEngine(cfg)
    week = params.week or state.current_week

    team = state.my_team
    opponent = state.my_opponent(week)

    if team is None or opponent is None:
        return ToolResult(
            tool="analyze_opponent",
            summary="No matchup found for this week.",
            week=week,
            warnings=[
                "Either your team could not be identified or Yahoo returned no "
                "scoreboard for this week (common in the preseason and after the "
                "regular season ends)."
            ],
        )

    inputs = ProjectionInputs(games_elapsed=max(1, week - 1))
    project_roster(team.players, engine, inputs)
    project_roster(opponent.players, engine, inputs)

    mine = optimize_lineup(team.players, cfg.roster, week=week, objective=Objective.EXPECTED)
    theirs = optimize_lineup(
        opponent.players, cfg.roster, week=week, objective=Objective.EXPECTED
    )

    wp = win_probability(mine.projected_total, theirs.projected_total)
    margin = mine.projected_total - theirs.projected_total
    needed = points_needed(theirs.projected_total, target_probability=0.5)

    recommendations: list[Recommendation] = []

    # --- the strategic call -------------------------------------------------
    recommendations.append(
        _strategy_recommendation(margin, wp, needed, mine, opponent, cfg, week, team)
    )

    # --- their boom/bust players -------------------------------------------
    starters = [a.player for a in theirs.assignments if a.player is not None]
    booms = sorted(
        (p for p in starters if p.projection),
        key=lambda p: p.projection.ceiling - p.projection.mean,
        reverse=True,
    )[:2]
    busts = sorted(
        (p for p in starters if p.projection and p.projection.mean > 5),
        key=lambda p: p.projection.mean - p.projection.floor,
        reverse=True,
    )[:2]

    if booms:
        recommendations.append(
            Recommendation(
                headline=f"Their swing players: {', '.join(p.name for p in booms)}",
                action="Watch these before making your final call.",
                reasoning=(
                    "These are the players most likely to decide the matchup in either "
                    "direction. If one is ruled out before kickoff, your win probability "
                    "moves enough to reconsider how much risk to take."
                ),
                confidence=Confidence.MEDIUM,
                evidence=[
                    Evidence(
                        label=p.name,
                        value=(
                            f"{p.projection.mean:.1f} projected, "
                            f"{p.projection.floor:.1f}–{p.projection.ceiling:.1f} range"
                        ),
                        source=p.projection.source,
                    )
                    for p in booms
                ],
            )
        )

    # --- their injury exposure ---------------------------------------------
    injured = [p for p in starters if p.injury_status.value != "HEALTHY"]
    if injured:
        recommendations.append(
            Recommendation(
                headline=f"{len(injured)} of their starters carry a designation",
                action="Recheck Sunday morning — their projection may fall.",
                reasoning=(
                    "An opponent starting questionable players is more likely to "
                    "underperform their projection, which argues for protecting your "
                    "floor rather than chasing upside."
                ),
                confidence=Confidence.MEDIUM,
                evidence=[
                    Evidence(
                        label=p.name,
                        value=p.injury_status.value
                        + (f" — {p.injury_note}" if p.injury_note else ""),
                        source="yahoo",
                    )
                    for p in injured
                ],
            )
        )

    return ToolResult(
        tool="analyze_opponent",
        summary=(
            f"vs {opponent.name} ({opponent.record}): projected "
            f"{mine.projected_total:.1f}–{theirs.projected_total:.1f}, "
            f"{wp:.0%} to win"
        ),
        recommendations=recommendations,
        week=week,
        warnings=list(state.provider_warnings),
        detail={
            "opponent": {
                "name": opponent.name,
                "manager": opponent.manager,
                "record": opponent.record,
                "standing": opponent.standing,
                "points_for": round(opponent.points_for, 1),
                "points_against": round(opponent.points_against, 1),
            },
            "my_projected": mine.projected_total,
            "opponent_projected": theirs.projected_total,
            "margin": round(margin, 2),
            "win_probability": wp,
            "points_needed_for_coin_flip": needed,
            "their_likely_lineup": [
                {
                    "slot": a.slot,
                    "player": a.player.name if a.player else None,
                    "position": a.player.position.value if a.player else None,
                    "projected": a.points,
                    "floor": (
                        a.player.projection.floor if a.player and a.player.projection else None
                    ),
                    "ceiling": (
                        a.player.projection.ceiling if a.player and a.player.projection else None
                    ),
                    "status": a.player.injury_status.value if a.player else None,
                }
                for a in theirs.assignments
            ],
            "their_boom_candidates": [p.name for p in booms],
            "their_bust_candidates": [p.name for p in busts],
            "strength_by_position": _position_comparison(team, opponent, cfg),
        },
    )


def _strategy_recommendation(
    margin: float,
    wp: float,
    needed: float,
    mine,
    opponent: FantasyTeam,
    cfg,
    week: int,
    team: FantasyTeam,
) -> Recommendation:
    """Translate the projected margin into a concrete strategic posture."""
    if margin < -15:
        ceiling_lineup = optimize_lineup(
            team.players, cfg.roster, week=week, objective=Objective.CEILING
        )
        upside_available = ceiling_lineup.projected_total - mine.projected_total
        return Recommendation(
            headline=f"You are a {abs(margin):.1f}-point underdog — take variance",
            action=(
                f"Swap toward your highest-ceiling options. You need roughly "
                f"{needed:.0f} points to make this a coin flip."
            ),
            reasoning=(
                f"At {wp:.0%} to win, the lineup that maximizes expected points is "
                f"probably not enough. Maximizing ceiling instead lowers your average "
                f"score but raises the odds of the outcome you actually need. Run the "
                f"lineup tool with objective=CEILING to see the specific swaps"
                + (
                    f" — it finds about {upside_available:.1f} points of additional ceiling."
                    if upside_available > 0
                    else "."
                )
            ),
            confidence=Confidence.HIGH,
            expected_value=round(margin, 2),
            risks=[
                "A ceiling lineup will lose by more when it misses. That is the "
                "correct trade when you are a heavy underdog, but it will look wrong "
                "in hindsight roughly two times out of three."
            ],
            alternatives=[
                "If you are comfortably in playoff position and this week is not "
                "must-win, playing the expected-points lineup protects your points-for "
                "tiebreaker."
            ],
            evidence=[
                Evidence(label="Win probability", value=f"{wp:.0%}", source="internal"),
                Evidence(
                    label="Points needed for 50%", value=f"{needed:.0f}", source="internal"
                ),
            ],
        )

    if margin > 15:
        return Recommendation(
            headline=f"You are a {margin:.1f}-point favorite — protect the floor",
            action="Prefer your safest options; avoid boom-or-bust starts.",
            reasoning=(
                f"At {wp:.0%} to win, your main risk is a bust rather than a shortfall. "
                f"A floor-oriented lineup lowers your ceiling but reduces the chance of "
                f"losing a game you should win."
            ),
            confidence=Confidence.HIGH,
            expected_value=round(margin, 2),
            risks=[
                f"{opponent.name} has averaged {opponent.points_for / max(1, week - 1):.1f} "
                f"per week — a projection edge is not a guarantee."
            ],
            alternatives=[
                "If you need points-for for a tiebreaker, the expected-points lineup is "
                "the better choice."
            ],
            evidence=[Evidence(label="Win probability", value=f"{wp:.0%}", source="internal")],
        )

    return Recommendation(
        headline=f"Close matchup — {wp:.0%} to win",
        action="Play the highest expected-points lineup.",
        reasoning=(
            f"With a projected margin of {margin:+.1f}, neither extra variance nor extra "
            f"safety helps. Maximizing expected points is correct, and small start/sit "
            f"decisions genuinely matter this week."
        ),
        confidence=Confidence.MEDIUM,
        expected_value=round(margin, 2),
        risks=["A coin-flip matchup will turn on one or two players' outcomes."],
        evidence=[
            Evidence(label="Win probability", value=f"{wp:.0%}", source="internal"),
            Evidence(
                label="Points needed for 50%", value=f"{needed:.0f}", source="internal"
            ),
        ],
    )


def _position_comparison(mine: FantasyTeam, theirs: FantasyTeam, cfg) -> dict[str, dict]:
    """Where you are stronger and weaker than them, by position."""
    from ff_agent.analysis.strategy import roster_strengths

    my_strengths = roster_strengths(mine, cfg)
    their_strengths = roster_strengths(theirs, cfg)

    return {
        position: {
            "mine": my_strengths[position]["starter_points"],
            "theirs": their_strengths[position]["starter_points"],
            "edge": round(
                my_strengths[position]["starter_points"]
                - their_strengths[position]["starter_points"],
                2,
            ),
        }
        for position in my_strengths
    }
