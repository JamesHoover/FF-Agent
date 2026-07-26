"""Season-phase strategy.

The spec's point: the right decision in week 2 is not the right decision in week
15. Early on, a player's upside matters more than his floor because you have
time to absorb a bad week and roster construction still has room to improve. In
the playoffs, only this week's ceiling matters — there is no next week.

`upside_weight` is the one number that expresses this, and it is what makes the
optimizer choose between `Objective.EXPECTED`, `FLOOR`, and `CEILING`.
"""

from __future__ import annotations

from ff_agent.analysis.optimizer import Objective
from ff_agent.config import LeagueConfig, get_league_config
from ff_agent.models import FantasyTeam, LeagueState, SeasonPhase


def current_phase(week: int, config: LeagueConfig | None = None) -> SeasonPhase:
    """Which part of the season we are in."""
    cfg = config or get_league_config()
    season = cfg.season
    strategy = cfg.strategy

    if week <= 0:
        return SeasonPhase.PRESEASON
    if week >= season.playoff_start_week:
        return (
            SeasonPhase.PLAYOFFS
            if week <= season.championship_week
            else SeasonPhase.OFFSEASON
        )
    if week <= strategy.early_season_through_week:
        return SeasonPhase.EARLY
    if week >= strategy.playoff_push_from_week:
        return SeasonPhase.PLAYOFF_PUSH
    return SeasonPhase.MID


def upside_weight(week: int, config: LeagueConfig | None = None) -> float:
    """How much to favor ceiling over floor, 0.0 (pure floor) to 1.0 (pure ceiling)."""
    cfg = config or get_league_config()
    s = cfg.strategy
    return {
        SeasonPhase.PRESEASON: s.early_season_upside_weight,
        SeasonPhase.EARLY: s.early_season_upside_weight,
        SeasonPhase.MID: s.mid_season_upside_weight,
        SeasonPhase.PLAYOFF_PUSH: s.playoff_push_upside_weight,
        SeasonPhase.PLAYOFFS: s.playoffs_upside_weight,
        SeasonPhase.OFFSEASON: s.mid_season_upside_weight,
    }[current_phase(week, cfg)]


def choose_objective(
    state: LeagueState,
    *,
    week: int | None = None,
    config: LeagueConfig | None = None,
) -> tuple[Objective, str]:
    """Pick the lineup objective for this specific week, and say why.

    Two forces combine:

    * **Season phase** — playoffs push toward ceiling.
    * **This week's matchup** — a big underdog needs variance to have any chance;
      a big favorite should protect the floor. This effect is strong enough to
      override the phase default, because it is about this game rather than a
      general posture.

    Returns the objective plus a plain-language reason, so the recommendation can
    explain itself rather than asserting.
    """
    cfg = config or get_league_config()
    target_week = week or state.current_week
    phase = current_phase(target_week, cfg)

    matchup = state.my_matchup(target_week)
    my_proj = matchup.projected_points if matchup else None
    opp_proj = matchup.opponent_projected_points if matchup else None

    if my_proj is not None and opp_proj is not None and opp_proj > 0:
        margin = my_proj - opp_proj
        # A ~15-point projected gap is large in fantasy terms; beyond that the
        # favorite/underdog logic dominates the phase default.
        if margin < -15:
            return (
                Objective.CEILING,
                f"You are projected {abs(margin):.1f} points behind, so the lineup that "
                f"maximizes expected points is unlikely to be enough. Maximizing ceiling "
                f"gives you the best chance of the outcome you actually need.",
            )
        if margin > 15:
            return (
                Objective.FLOOR,
                f"You are projected {margin:.1f} points ahead. Protecting the floor is "
                f"worth more than chasing upside — the main risk this week is a bust, "
                f"not a shortfall.",
            )

    if phase is SeasonPhase.PLAYOFFS:
        return (
            Objective.CEILING,
            "It is the playoffs. There is no next week, so weekly ceiling is what matters.",
        )
    if phase is SeasonPhase.PLAYOFF_PUSH:
        return (
            Objective.EXPECTED,
            "You are in the playoff push, where consistent weekly production matters "
            "more than upside — the goal is to not lose a winnable week.",
        )
    return (
        Objective.EXPECTED,
        f"It is the {phase.value.lower().replace('_', ' ')} season with a close matchup, "
        f"so maximizing expected points is the right default.",
    )


def playoff_outlook(state: LeagueState, config: LeagueConfig | None = None) -> dict:
    """A rough read on playoff position.

    Deliberately simple — games back and remaining schedule, not a Monte Carlo.
    A simulated playoff probability requires modeling every other team's
    remaining games, which is worth doing but is not what this function claims
    to be. `basis` says so explicitly rather than implying more rigor.
    """
    cfg = config or get_league_config()
    mine = state.my_team
    if mine is None:
        return {"available": False, "reason": "could not identify your team"}

    standings = sorted(
        state.teams,
        key=lambda t: (t.wins, t.points_for),
        reverse=True,
    )
    position = next(
        (i + 1 for i, t in enumerate(standings) if t.team_key == mine.team_key), None
    )

    weeks_left = max(0, cfg.season.regular_season_weeks - state.current_week + 1)

    # Assume half the league makes the playoffs unless config says otherwise.
    playoff_spots = max(2, len(state.teams) // 2)
    cutoff_team = standings[playoff_spots - 1] if len(standings) >= playoff_spots else None
    games_back = (cutoff_team.wins - mine.wins) if cutoff_team else 0

    return {
        "available": True,
        "position": position,
        "record": mine.record,
        "points_for": round(mine.points_for, 1),
        "weeks_remaining": weeks_left,
        "playoff_spots": playoff_spots,
        "games_back_of_cutoff": max(0, games_back),
        "in_playoff_position": bool(position and position <= playoff_spots),
        "phase": current_phase(state.current_week, cfg).value,
        "basis": (
            "Current standings and games remaining. This is not a simulated playoff "
            "probability — it does not model other teams' remaining schedules."
        ),
    }


def roster_strengths(
    team: FantasyTeam, config: LeagueConfig | None = None
) -> dict[str, dict]:
    """Per-position strength summary, for spotting what a roster actually needs.

    Returns projected starter points and depth by position, which is the input
    to both trade targeting and waiver prioritization.
    """
    cfg = config or get_league_config()
    result: dict[str, dict] = {}

    for position in ("QB", "RB", "WR", "TE", "K", "DEF"):
        players = team.players_at(position)
        projections = sorted(
            (p.projection.mean for p in players if p.projection is not None),
            reverse=True,
        )
        # How many of this position the league requires as dedicated starters.
        required = cfg.roster.starters.get(position, 0)

        result[position] = {
            "count": len(players),
            "starters_required": required,
            "best": round(projections[0], 2) if projections else 0.0,
            "starter_points": round(sum(projections[:required]), 2) if required else 0.0,
            "depth_points": round(sum(projections[required:]), 2),
            "thin": len(players) <= required,
        }

    return result
