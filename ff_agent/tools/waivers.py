"""Waiver wire advisor.

Ranks available players by *marginal* points added, not raw projection. That
distinction is the whole tool: a 9-point WR is worthless if your worst starting
WR already projects 11, and valuable if he projects 6. FAAB sizing then follows
from the marginal gain plus how much competition the player is likely to draw.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ff_agent.analysis.optimizer import Objective, optimize_lineup
from ff_agent.analysis.projections import ProjectionInputs, project_player, project_roster
from ff_agent.analysis.scoring import ScoringEngine
from ff_agent.config import get_league_config
from ff_agent.models import (
    Confidence,
    Evidence,
    LeagueState,
    Player,
    Position,
    Recommendation,
    ToolResult,
)
from ff_agent.tools.base import tool

#: Below this, a pickup does nothing for you now *or* at the player's ceiling.
#: Same reasoning as the lineup tool's churn threshold: the projection error is
#: far larger than half a point, so anything under it is noise.
MIN_USEFUL_GAIN = 0.5


class WaiverParams(BaseModel):
    limit: int = Field(default=6, ge=1, le=25, description="How many targets to return.")
    position: Position | None = Field(
        default=None, description="Restrict to one position."
    )
    include_stashes: bool = Field(
        default=True,
        description="Include long-term stashes that do not help this week.",
    )


@tool(
    "recommend_waivers",
    description=(
        "Rank the best available free agents by how much they would actually improve "
        "the lineup, with suggested FAAB bids and who to drop. Call this when the user "
        "asks about the waiver wire, free agents, pickups, drops, or FAAB bidding."
    ),
    params=WaiverParams,
    category="weekly",
)
def recommend_waivers(state: LeagueState, params: WaiverParams) -> ToolResult:
    cfg = get_league_config()
    engine = ScoringEngine(cfg)
    week = state.current_week

    team = state.my_team
    if team is None:
        return ToolResult(
            tool="recommend_waivers",
            summary="Could not identify your team.",
            week=week,
            warnings=["Set league.my_team_key in config/league.yaml."],
        )

    if not state.free_agents:
        return ToolResult(
            tool="recommend_waivers",
            summary="No free-agent data available.",
            week=week,
            warnings=["The Yahoo free-agent fetch returned nothing — re-run the sync."],
        )

    inputs = ProjectionInputs(games_elapsed=max(1, week - 1))
    project_roster(team.players, engine, inputs)
    candidates = [p for p in state.free_agents if p.position != Position.UNKNOWN]
    if params.position:
        candidates = [p for p in candidates if p.position == params.position]
    for player in candidates:
        if player.projection is None:
            player.projection = project_player(player, engine, inputs)

    baseline = optimize_lineup(
        team.players, cfg.roster, week=week, objective=Objective.EXPECTED
    )
    baseline_total = baseline.projected_total

    # The drop candidate: worst bench player who is not undroppable. Computed
    # once because a pickup almost always costs a roster spot.
    drop_candidate = _worst_droppable(team.players, baseline)

    baseline_ceiling = optimize_lineup(
        team.players, cfg.roster, week=week, objective=Objective.CEILING
    ).projected_total

    scored: list[tuple[Player, float, float]] = []
    for candidate in candidates:
        # Marginal value = what the optimal lineup becomes with this player on the
        # roster, minus what it is now. This automatically handles positional need.
        with_candidate = optimize_lineup(
            [*team.players, candidate], cfg.roster, week=week, objective=Objective.EXPECTED
        )
        gain = round(with_candidate.projected_total - baseline_total, 2)

        # Upside value, by the same marginal logic but on ceilings: "if he hits,
        # how much better is my lineup?" Ranking stashes by raw ceiling instead
        # floods the list with backup QBs, whose ceilings look great and are
        # worth nothing in a one-QB league because you can never start them.
        # Running it through the optimizer makes the slot structure do that work.
        with_candidate_ceiling = optimize_lineup(
            [*team.players, candidate], cfg.roster, week=week, objective=Objective.CEILING
        )
        ceiling_gain = round(with_candidate_ceiling.projected_total - baseline_ceiling, 2)

        scored.append((candidate, gain, ceiling_gain))

    # This week's help first; upside breaks ties and orders the stashes.
    scored.sort(key=lambda row: (row[1], row[2]), reverse=True)

    faab_budget = (
        team.faab_remaining
        if team.faab_remaining is not None
        else cfg.waivers.faab_budget
    )

    # A player who cannot crack the lineup even at his ceiling is not a stash —
    # he is a wasted roster spot. Recommending him is how a waiver list fills up
    # with backup quarterbacks. They stay in `ranked` for transparency, but they
    # do not get a recommendation.
    worth_recommending = [
        row for row in scored if row[1] > MIN_USEFUL_GAIN or row[2] > MIN_USEFUL_GAIN
    ]

    recommendations: list[Recommendation] = []
    for rank, (player, gain, ceiling_gain) in enumerate(
        worth_recommending[: params.limit], start=1
    ):
        is_stash = gain <= 0.5
        if is_stash and not params.include_stashes:
            continue
        recommendations.append(
            _waiver_recommendation(
                player=player,
                gain=gain,
                ceiling_gain=ceiling_gain,
                rank=rank,
                drop_candidate=drop_candidate,
                faab_budget=faab_budget,
                waiver_type=cfg.waivers.type,
                state=state,
            )
        )

    top = scored[0] if scored else None
    if top and top[1] > 1.0:
        summary = (
            f"Top target: {top[0].name} ({top[0].position.value}), "
            f"+{top[1]:.1f} projected points to your lineup"
        )
    else:
        summary = (
            "No available player meaningfully improves your starting lineup — "
            "consider a stash or stand pat"
        )

    return ToolResult(
        tool="recommend_waivers",
        summary=summary,
        recommendations=recommendations,
        week=week,
        warnings=list(state.provider_warnings),
        detail={
            "waiver_type": cfg.waivers.type,
            "faab_remaining": faab_budget,
            "baseline_projected": baseline_total,
            "drop_candidate": drop_candidate.name if drop_candidate else None,
            "candidates_evaluated": len(scored),
            "ranked": [
                {
                    "rank": i,
                    "player": p.name,
                    "position": p.position.value,
                    "team": p.nfl_team,
                    "marginal_points": gain,
                    "upside_points": ceiling_gain,
                    "projected": p.projection.mean if p.projection else None,
                    "ceiling": p.projection.ceiling if p.projection else None,
                    "percent_owned": p.percent_owned,
                    "status": p.injury_status.value,
                }
                for i, (p, gain, ceiling_gain) in enumerate(scored[: params.limit * 2], start=1)
            ],
        },
    )


def _waiver_recommendation(
    *,
    player: Player,
    gain: float,
    ceiling_gain: float,
    rank: int,
    drop_candidate: Player | None,
    faab_budget: int,
    waiver_type: str,
    state: LeagueState,
) -> Recommendation:
    is_stash = gain <= 0.5
    bid = _suggest_bid(gain, faab_budget, player)

    evidence = [
        Evidence(
            label="Marginal lineup value",
            value=f"{gain:+.1f} projected points this week",
            source="internal",
        )
    ]
    if player.projection:
        evidence.append(
            Evidence(
                label="Projection",
                value=(
                    f"{player.projection.mean:.1f} "
                    f"(ceiling {player.projection.ceiling:.1f})"
                ),
                source=player.projection.source,
            )
        )
    if player.percent_owned is not None:
        evidence.append(
            Evidence(
                label="Rostered in",
                value=f"{player.percent_owned:.0f}% of Yahoo leagues",
                source="yahoo",
            )
        )
    if player.usage.target_share is not None:
        evidence.append(
            Evidence(
                label="Target share",
                value=f"{player.usage.target_share:.1%} over {player.usage.weeks_sampled}w",
                source="nflverse",
            )
        )

    if is_stash:
        action = f"Stash {player.name}"
        if ceiling_gain >= 1.0 and player.projection:
            reasoning = (
                f"He does not help this week, but if he hits his ceiling "
                f"({player.projection.ceiling:.1f}) your lineup gains {ceiling_gain:.1f} "
                f"points — he would actually crack it, unlike most high-ceiling "
                f"free agents at positions you are already set at. A bet on role "
                f"change, not current production."
            )
        else:
            reasoning = (
                f"Speculative only. Even at his ceiling he adds roughly "
                f"{ceiling_gain:.1f} points to your optimal lineup, because you are "
                f"already set at {player.position.value}. Worth a roster spot only if "
                f"you have one to spare."
            )
        confidence = Confidence.LOW
    else:
        action = f"Claim {player.name} ({player.position.value})"
        if waiver_type == "faab":
            action += f" — bid ${bid}"
        if drop_candidate:
            action += f", drop {drop_candidate.name}"
        reasoning = (
            f"Adding him raises your optimal lineup by {gain:.1f} points, because he "
            f"beats your current {player.position.value} options rather than just "
            f"scoring well in the abstract."
        )
        confidence = Confidence.HIGH if gain >= 3.0 else Confidence.MEDIUM

    risks = []
    if drop_candidate and not is_stash:
        risks.append(
            f"You would be dropping {drop_candidate.name}, which is irreversible if "
            f"someone else claims him."
        )
    if player.injury_status.value != "HEALTHY":
        risks.append(f"{player.name} is {player.injury_status.value.lower()}.")
    if player.percent_owned is not None and player.percent_owned > 40:
        risks.append(
            f"At {player.percent_owned:.0f}% rostered he is widely known — expect "
            f"competing claims and bid accordingly."
        )
    if not player.usage.has_data:
        risks.append("No usage data matched — this projection rests on scoring pace alone.")

    return Recommendation(
        headline=f"#{rank}: {player.name} ({player.position.value}, {player.nfl_team or 'FA'})",
        action=action,
        reasoning=reasoning,
        confidence=confidence,
        expected_value=gain,
        risks=risks,
        alternatives=[],
        evidence=evidence,
        detail={"suggested_bid": bid, "is_stash": is_stash},
    )


def _suggest_bid(gain: float, faab_budget: int, player: Player) -> int:
    """Suggest a FAAB bid.

    Anchored on marginal points rather than name recognition: roughly 3% of the
    remaining budget per projected point added, scaled up when the player is
    widely owned (competition) and floored at $1 so a claim actually processes.
    """
    if faab_budget <= 0:
        return 0
    if gain <= 0.5:
        return max(1, int(faab_budget * 0.01))  # token bid on a stash

    base = faab_budget * 0.03 * gain

    # Widely-rostered players draw competing bids; win the ones worth winning.
    if player.percent_owned is not None and player.percent_owned > 40:
        base *= 1.5

    # Never blow the whole budget on one week.
    return max(1, min(int(round(base)), int(faab_budget * 0.5)))


def _worst_droppable(players: list[Player], baseline) -> Player | None:
    """The least valuable player who is safe to drop.

    Never suggests dropping someone in the optimal starting lineup, or anyone
    Yahoo flags undroppable.
    """
    starters = {
        a.player.id.normalized_name for a in baseline.assignments if a.player is not None
    }
    droppable = [
        p
        for p in players
        if p.id.normalized_name not in starters
        and not p.is_undroppable
        # An IR player occupies an IR slot, not a bench slot, so dropping him
        # does not free the space a pickup needs.
        and p.injury_status.value != "IR"
    ]
    if not droppable:
        return None
    return min(droppable, key=lambda p: p.projection.mean if p.projection else 0.0)
