"""Trade advisor.

**Status: scaffolded, not finished.** The surface is real and the surplus-value
math works, but two pieces the spec asks for are deliberately not implemented
yet, because doing them badly is worse than not doing them:

* **"Likelihood they accept"** needs a model of each manager's revealed
  preferences — what they have added, dropped, and bid on. The transaction
  history to build that is already being fetched (`state.recent_transactions`);
  turning it into a preference model is the next real piece of work here.
* **Multi-player packages.** Currently only 1-for-1 swaps are enumerated.
  Packages need a combinatorial search plus a roster-slot feasibility check.

What it does today: for each opposing roster, find 1-for-1 swaps where both sides
gain in *their own* terms — my starting lineup improves, and the player I send
fills a hole on theirs. That mutual-gain framing is the only kind of trade
proposal worth sending, so it is the right thing to build first.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ff_agent.analysis.optimizer import Objective, optimize_lineup
from ff_agent.analysis.projections import ProjectionInputs, project_roster
from ff_agent.analysis.scoring import ScoringEngine
from ff_agent.analysis.strategy import roster_strengths
from ff_agent.config import get_league_config
from ff_agent.models import (
    Confidence,
    Evidence,
    FantasyTeam,
    LeagueState,
    Player,
    Recommendation,
    ToolResult,
)
from ff_agent.tools.base import tool


class TradeParams(BaseModel):
    limit: int = Field(default=5, ge=1, le=20, description="How many ideas to return.")
    target_team: str | None = Field(
        default=None, description="Restrict to one team, by name or team_key."
    )
    min_gain: float = Field(
        default=1.0,
        description="Minimum projected points my lineup must gain for an idea to appear.",
    )


@tool(
    "explore_trades",
    description=(
        "Find mutually beneficial 1-for-1 trade ideas: swaps that improve my starting "
        "lineup while also filling a need on the other team's roster. Call this when the "
        "user asks about trades, trade targets, buy-low or sell-high candidates, or who "
        "to trade with."
    ),
    params=TradeParams,
    category="analysis",
    experimental=True,
)
def explore_trades(state: LeagueState, params: TradeParams) -> ToolResult:
    cfg = get_league_config()
    engine = ScoringEngine(cfg)
    week = state.current_week

    team = state.my_team
    if team is None:
        return ToolResult(
            tool="explore_trades",
            summary="Could not identify your team.",
            week=week,
            warnings=["Set league.my_team_key in config/league.yaml."],
        )

    if week > cfg.season.trade_deadline_week:
        return ToolResult(
            tool="explore_trades",
            summary=(
                f"The trade deadline (week {cfg.season.trade_deadline_week}) has passed."
            ),
            week=week,
            detail={"deadline_week": cfg.season.trade_deadline_week},
        )

    inputs = ProjectionInputs(games_elapsed=max(1, week - 1))
    project_roster(team.players, engine, inputs)

    my_baseline = optimize_lineup(
        team.players, cfg.roster, week=week, objective=Objective.EXPECTED
    ).projected_total

    partners = [t for t in state.teams if not t.is_mine]
    if params.target_team:
        needle = params.target_team.lower()
        partners = [
            t for t in partners if needle in t.name.lower() or needle == t.team_key.lower()
        ]

    ideas: list[tuple[float, float, Player, Player, FantasyTeam]] = []

    for partner in partners:
        project_roster(partner.players, engine, inputs)
        partner_baseline = optimize_lineup(
            partner.players, cfg.roster, week=week, objective=Objective.EXPECTED
        ).projected_total
        partner_needs = roster_strengths(partner, cfg)

        for send in team.players:
            if send.is_undroppable:
                continue
            for receive in partner.players:
                if receive.is_undroppable:
                    continue

                # My side of the deal.
                my_after = optimize_lineup(
                    [p for p in team.players if p is not send] + [receive],
                    cfg.roster,
                    week=week,
                    objective=Objective.EXPECTED,
                ).projected_total
                my_gain = my_after - my_baseline
                if my_gain < params.min_gain:
                    continue

                # Their side, evaluated in *their* terms — a trade only gets sent
                # if it plausibly helps them too.
                their_after = optimize_lineup(
                    [p for p in partner.players if p is not receive] + [send],
                    cfg.roster,
                    week=week,
                    objective=Objective.EXPECTED,
                ).projected_total
                their_gain = their_after - partner_baseline
                if their_gain <= 0:
                    continue

                # Does the player I'm sending address a position they're thin at?
                fills_need = partner_needs.get(send.position.value, {}).get("thin", False)
                if fills_need:
                    their_gain *= 1.25  # weight ideas that solve a real problem

                ideas.append((my_gain, their_gain, send, receive, partner))

    # Rank by my gain, then by how good it is for them — a trade they will
    # actually accept is worth more than a marginally better one they won't.
    ideas.sort(key=lambda i: (i[0], i[1]), reverse=True)

    recommendations = [
        _trade_recommendation(my_gain, their_gain, send, receive, partner, state)
        for my_gain, their_gain, send, receive, partner in ideas[: params.limit]
    ]

    summary = (
        f"{len(recommendations)} mutually beneficial 1-for-1 idea"
        f"{'s' if len(recommendations) != 1 else ''} found"
        if recommendations
        else "No 1-for-1 trades found that improve both rosters"
    )

    return ToolResult(
        tool="explore_trades",
        summary=summary,
        recommendations=recommendations,
        week=week,
        warnings=[
            *state.provider_warnings,
            "Trade analysis is 1-for-1 only and does not yet estimate acceptance "
            "likelihood — see the module docstring in ff_agent/tools/trades.py.",
        ],
        detail={
            "deadline_week": cfg.season.trade_deadline_week,
            "weeks_until_deadline": cfg.season.trade_deadline_week - week,
            "partners_evaluated": len(partners),
            "combinations_evaluated": sum(
                len(team.players) * len(p.players) for p in partners
            ),
        },
    )


def _trade_recommendation(
    my_gain: float,
    their_gain: float,
    send: Player,
    receive: Player,
    partner: FantasyTeam,
    state: LeagueState,
) -> Recommendation:
    return Recommendation(
        headline=f"Send {send.name} to {partner.name} for {receive.name}",
        action=(
            f"Offer {send.name} ({send.position.value}) for "
            f"{receive.name} ({receive.position.value}) to {partner.manager or partner.name}."
        ),
        reasoning=(
            f"Your optimal lineup improves by {my_gain:.1f} points. Theirs improves by "
            f"about {their_gain:.1f} in their own roster context, which is what makes this "
            f"worth sending rather than a lowball they will ignore."
        ),
        confidence=Confidence.LOW if my_gain < 3 else Confidence.MEDIUM,
        expected_value=round(my_gain, 2),
        risks=[
            "Acceptance likelihood is not modeled yet — this is a value argument, not a "
            "prediction that they will say yes.",
            f"You lose {send.name}'s depth, which matters if {receive.position.value} "
            f"injuries follow.",
        ],
        alternatives=[
            f"A package built around {send.name} may be more palatable if they value him "
            f"less than the model does."
        ],
        evidence=[
            Evidence(
                label=f"Sending {send.name}",
                value=(
                    f"{send.projection.mean:.1f} projected"
                    if send.projection
                    else "no projection"
                ),
                source="internal",
            ),
            Evidence(
                label=f"Receiving {receive.name}",
                value=(
                    f"{receive.projection.mean:.1f} projected"
                    if receive.projection
                    else "no projection"
                ),
                source="internal",
            ),
            Evidence(
                label="Their record", value=partner.record, source="yahoo"
            ),
        ],
        detail={
            "my_gain": round(my_gain, 2),
            "their_gain": round(their_gain, 2),
            "partner_team_key": partner.team_key,
        },
    )
