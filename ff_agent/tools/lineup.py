"""Weekly lineup advisor.

The most-used tool. Answers: what should I start, why, and how confident should
I be — including the case where the answer is "your lineup is already right",
which is a real and useful answer.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ff_agent.analysis.optimizer import Objective, diff_lineups, optimize_lineup, score_for
from ff_agent.analysis.projections import ProjectionInputs, project_roster, win_probability
from ff_agent.analysis.scoring import ScoringEngine
from ff_agent.analysis.strategy import choose_objective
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


class LineupParams(BaseModel):
    week: int | None = Field(
        default=None, description="Week to analyze. Defaults to the current week."
    )
    objective: Objective | None = Field(
        default=None,
        description=(
            "Override what to maximize: EXPECTED (default), CEILING when you need "
            "upside to beat a strong opponent, or FLOOR when protecting a lead."
        ),
    )
    include_questionable: bool = Field(
        default=True,
        description="Treat QUESTIONABLE players as startable, with a projection haircut.",
    )


@tool(
    "recommend_lineup",
    description=(
        "Recommend the optimal starting lineup for a week, with per-player reasoning "
        "and confidence. Call this when the user asks who to start or sit, whether "
        "their lineup is set correctly, or what their best lineup is."
    ),
    params=LineupParams,
    category="weekly",
)
def recommend_lineup(state: LeagueState, params: LineupParams) -> ToolResult:
    cfg = get_league_config()
    engine = ScoringEngine(cfg)
    week = params.week or state.current_week

    team = state.my_team
    if team is None:
        return ToolResult(
            tool="recommend_lineup",
            summary="Could not identify your team.",
            week=week,
            warnings=[
                "Set league.my_team_key in config/league.yaml. Run "
                "`python -m ff_agent.cli sync-league` to list team keys."
            ],
        )

    # Projections first — the optimizer reads Player.projection.
    project_roster(
        team.players,
        engine,
        ProjectionInputs(games_elapsed=max(1, week - 1)),
    )

    if params.objective is not None:
        objective = params.objective
        objective_reason = f"Objective overridden to {objective.value} by request."
    else:
        objective, objective_reason = choose_objective(state, week=week, config=cfg)

    # Favor whoever is already starting when projections tie, so the tool does
    # not recommend churn that gains nothing.
    current_starters = {
        slot.player.id.normalized_name
        for slot in team.roster
        if slot.is_starting and slot.player is not None
    }

    optimal = optimize_lineup(
        team.players,
        cfg.roster,
        week=week,
        objective=objective,
        exclude_unavailable=True,
        prefer=current_starters,
    )
    swaps = diff_lineups(team.roster, optimal)

    recommendations: list[Recommendation] = []

    # --- the headline recommendation: the swaps, or confirmation ------------
    if swaps:
        total_gain = round(sum(gain for _, _, gain in swaps), 2)
        for bench_player, start_player, gain in swaps:
            recommendations.append(
                _swap_recommendation(bench_player, start_player, gain, objective)
            )
        headline = (
            f"{len(swaps)} lineup change{'s' if len(swaps) > 1 else ''} recommended "
            f"(+{total_gain:.1f} projected points)"
        )
    else:
        headline = "Your lineup is already optimal — no changes needed"
        recommendations.append(
            Recommendation(
                headline=headline,
                action="No changes.",
                reasoning=(
                    f"Every slot is filled with the best available option on an "
                    f"{objective.label} basis. {objective_reason}"
                ),
                confidence=Confidence.HIGH,
                evidence=[
                    Evidence(
                        label="Projected total",
                        value=f"{optimal.projected_total:.1f}",
                        source="internal",
                    )
                ],
            )
        )

    # --- matchup context ----------------------------------------------------
    opponent = state.my_opponent(week)
    matchup_detail: dict = {}
    if opponent is not None:
        project_roster(opponent.players, engine, ProjectionInputs(games_elapsed=max(1, week - 1)))
        opponent_optimal = optimize_lineup(
            opponent.players, cfg.roster, week=week, objective=Objective.EXPECTED
        )
        wp = win_probability(optimal.projected_total, opponent_optimal.projected_total)
        matchup_detail = {
            "opponent": opponent.name,
            "opponent_record": opponent.record,
            "my_projected": optimal.projected_total,
            "opponent_projected": opponent_optimal.projected_total,
            "win_probability": wp,
        }
        recommendations.append(
            Recommendation(
                headline=(
                    f"Projected {optimal.projected_total:.1f} – "
                    f"{opponent_optimal.projected_total:.1f} vs {opponent.name}"
                ),
                action=f"Win probability approximately {wp:.0%}.",
                reasoning=objective_reason,
                confidence=Confidence.MEDIUM,
                expected_value=round(optimal.projected_total - opponent_optimal.projected_total, 2),
                evidence=[
                    Evidence(label="Opponent record", value=opponent.record, source="yahoo"),
                    Evidence(
                        label="Projected margin",
                        value=f"{optimal.projected_total - opponent_optimal.projected_total:+.1f}",
                        source="internal",
                    ),
                ],
            )
        )

    warnings = list(state.provider_warnings)
    if optimal.unfilled_slots:
        warnings.append(
            f"Could not fill: {', '.join(optimal.unfilled_slots)}. You may not have a "
            f"healthy, non-bye player eligible for those slots."
        )

    return ToolResult(
        tool="recommend_lineup",
        summary=headline,
        recommendations=recommendations,
        week=week,
        warnings=warnings,
        detail={
            "objective": objective.value,
            "objective_reason": objective_reason,
            "scoring_format": engine.format_name,
            "projected_total": optimal.projected_total,
            "lineup": [
                {
                    "slot": a.slot,
                    "player": a.player.name if a.player else None,
                    "position": a.player.position.value if a.player else None,
                    "team": a.player.nfl_team if a.player else None,
                    "projected": a.points,
                    "floor": (
                        a.player.projection.floor if a.player and a.player.projection else None
                    ),
                    "ceiling": (
                        a.player.projection.ceiling if a.player and a.player.projection else None
                    ),
                    "status": a.player.injury_status.value if a.player else None,
                }
                for a in optimal.assignments
            ],
            "bench": [
                {
                    "player": p.name,
                    "position": p.position.value,
                    "projected": round(score_for(p, objective), 2),
                    "status": p.injury_status.value,
                }
                for p in optimal.benched
            ],
            "matchup": matchup_detail,
        },
    )


def _swap_recommendation(
    bench_player: Player, start_player: Player, gain: float, objective: Objective
) -> Recommendation:
    """Build the explanation for one start/sit swap."""
    evidence: list[Evidence] = []

    for label, player in (("Start", start_player), ("Bench", bench_player)):
        if player.projection:
            evidence.append(
                Evidence(
                    label=f"{label} {player.name} projection",
                    value=(
                        f"{player.projection.mean:.1f} "
                        f"(floor {player.projection.floor:.1f}, "
                        f"ceiling {player.projection.ceiling:.1f})"
                    ),
                    source=player.projection.source,
                )
            )
        if player.usage.target_share is not None:
            evidence.append(
                Evidence(
                    label=f"{player.name} target share",
                    value=f"{player.usage.target_share:.1%} over {player.usage.weeks_sampled}w",
                    source="nflverse",
                )
            )
        if player.injury_status.value != "HEALTHY":
            evidence.append(
                Evidence(
                    label=f"{player.name} status",
                    value=player.injury_status.value
                    + (f" — {player.injury_note}" if player.injury_note else ""),
                    source="yahoo",
                )
            )

    # Confidence follows the size of the edge relative to the noise. A 0.4-point
    # projected edge is not a real edge; an 8-point one usually is.
    if gain >= 5.0:
        confidence = Confidence.HIGH
    elif gain >= 1.5:
        confidence = Confidence.MEDIUM
    else:
        confidence = Confidence.LOW

    risks = []
    if start_player.injury_status.value == "QUESTIONABLE":
        risks.append(
            f"{start_player.name} is questionable — confirm his status before kickoff."
        )
    if (
        start_player.projection
        and bench_player.projection
        and start_player.projection.floor < bench_player.projection.floor
    ):
        risks.append(
                f"{start_player.name} has the lower floor "
                f"({start_player.projection.floor:.1f} vs {bench_player.projection.floor:.1f}), "
                f"so this swap adds variance."
            )
    if gain < 1.5:
        risks.append(
            "The projected edge is inside the model's margin of error — this is close "
            "enough to be a coin flip."
        )

    return Recommendation(
        headline=f"Start {start_player.name} over {bench_player.name}",
        action=f"Bench {bench_player.name} ({bench_player.position.value}), "
        f"start {start_player.name} ({start_player.position.value})",
        reasoning=(
            f"Projects {gain:+.1f} points better on an {objective.label} basis."
        ),
        confidence=confidence,
        expected_value=gain,
        risks=risks,
        alternatives=[
            f"Keep {bench_player.name} in the lineup if you have information the model "
            f"does not — a late practice report or a beat-writer note."
        ],
        evidence=evidence,
    )
