"""Point projections with a floor and a ceiling.

Design stance: a projection is a *distribution*, not a number. The mean tells
you who to start on average; the spread tells you who to start when you need
variance. Reporting only a mean throws away the information that makes start/sit
decisions interesting.

Current implementation is a blend of:
  1. Yahoo's own season-to-date scoring pace (the baseline),
  2. a usage adjustment from nflverse trailing target/carry share,
  3. a game-environment adjustment from the Vegas implied team total,
  4. an availability haircut for injury designations.

Then floor/ceiling come from a position-specific volatility model — quarterbacks
are far more predictable week to week than tight ends, and that is a real,
well-documented effect worth encoding rather than using one variance for all.

This is a deliberately simple model. It is honest about being simple, which is
why `Projection.source` records what actually fed it. Improving it is the
highest-leverage change available and the natural next thing to work on.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ff_agent.analysis.scoring import ScoringEngine
from ff_agent.models import InjuryStatus, Player, Position, Projection

logger = logging.getLogger(__name__)

#: Week-to-week coefficient of variation by position, from historical scoring
#: distributions. TEs and defenses are wildly volatile; QBs are not.
POSITION_VOLATILITY: dict[Position, float] = {
    Position.QB: 0.30,
    Position.RB: 0.42,
    Position.WR: 0.48,
    Position.TE: 0.55,
    Position.K: 0.45,
    Position.DEF: 0.60,
    Position.UNKNOWN: 0.45,
}

#: Multiplier applied to a projection for players carrying a designation.
#: QUESTIONABLE is a real haircut: those players play most of the time, but when
#: they do they are often on a reduced snap count.
AVAILABILITY_MULTIPLIER: dict[InjuryStatus, float] = {
    InjuryStatus.HEALTHY: 1.0,
    InjuryStatus.PROBABLE: 0.98,
    InjuryStatus.QUESTIONABLE: 0.85,
    InjuryStatus.DOUBTFUL: 0.35,
    InjuryStatus.OUT: 0.0,
    InjuryStatus.IR: 0.0,
    InjuryStatus.PUP: 0.0,
    InjuryStatus.SUSPENDED: 0.0,
    InjuryStatus.BYE: 0.0,
}

#: League-average implied team total. Deviations from this scale a projection.
LEAGUE_AVERAGE_IMPLIED_TOTAL = 22.5

#: How much of a game-environment swing flows through to an individual player.
#: Less than 1.0 because a team scoring more does not lift every player equally.
GAME_ENVIRONMENT_SENSITIVITY = 0.45


@dataclass
class ProjectionInputs:
    """External context for a projection. All optional — see module docstring."""

    #: `lines_by_team` payload from the odds provider.
    vegas_lines: dict[str, dict] | None = None
    #: `forecasts` payload from the weather provider.
    weather: dict[str, dict] | None = None
    #: Games elapsed this season, for converting season points to a per-game pace.
    games_elapsed: int = 1


def project_player(
    player: Player,
    engine: ScoringEngine,
    inputs: ProjectionInputs | None = None,
) -> Projection:
    """Project one player for the upcoming week."""
    ctx = inputs or ProjectionInputs()
    sources: list[str] = []

    baseline = _baseline_points(player, ctx.games_elapsed)
    if baseline is None:
        # No scoring history at all — a rookie or a just-signed player. Fall back
        # to a position-replacement level so the optimizer has something to work
        # with, and mark the projection as weak.
        baseline = _replacement_level(player.position)
        sources.append("replacement-level")
    else:
        sources.append("season-pace")

    mean = baseline

    usage_factor = _usage_adjustment(player, engine)
    if usage_factor is not None:
        mean *= usage_factor
        sources.append("usage")

    env_factor = _game_environment_adjustment(player, ctx.vegas_lines)
    if env_factor is not None:
        mean *= env_factor
        sources.append("vegas")

    weather_factor = _weather_adjustment(player, ctx.weather)
    if weather_factor is not None:
        mean *= weather_factor
        sources.append("weather")

    availability = AVAILABILITY_MULTIPLIER.get(player.injury_status, 1.0)
    mean *= availability
    if availability != 1.0:
        sources.append("availability")

    volatility = POSITION_VOLATILITY.get(player.position, 0.45)
    std_dev = mean * volatility

    # ~10th/90th percentiles on a normal approximation (1.28 sigma). Real
    # fantasy scoring is right-skewed, so the ceiling is stretched slightly and
    # the floor is clamped at zero — a player cannot score meaningfully negative.
    floor = max(0.0, mean - 1.28 * std_dev)
    ceiling = mean + 1.45 * std_dev

    return Projection(
        mean=round(mean, 2),
        floor=round(floor, 2),
        ceiling=round(ceiling, 2),
        std_dev=round(std_dev, 2),
        source="+".join(sources),
    )


def project_roster(
    players: list[Player],
    engine: ScoringEngine,
    inputs: ProjectionInputs | None = None,
) -> list[Player]:
    """Project every player in place and return them.

    Mutates `Player.projection` rather than returning a parallel structure, so
    downstream code (the optimizer especially) has one place to look.
    """
    for player in players:
        player.projection = project_player(player, engine, inputs)
    return players


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
def _baseline_points(player: Player, games_elapsed: int) -> float | None:
    """Season points per game, from Yahoo's season total."""
    if player.season_points is None:
        return None
    games = max(1, player.games_played or games_elapsed)
    if games <= 0:
        return None
    return player.season_points / games


def _replacement_level(position: Position) -> float:
    """Roughly what a freely-available starter at this position scores.

    Used only when a player has no history. These are half-PPR-ish and only
    need to be in the right neighborhood — they exist to keep an unprojected
    player from being treated as a zero.
    """
    return {
        Position.QB: 15.0,
        Position.RB: 8.0,
        Position.WR: 8.0,
        Position.TE: 6.0,
        Position.K: 7.5,
        Position.DEF: 6.0,
    }.get(position, 5.0)


def _usage_adjustment(player: Player, engine: ScoringEngine) -> float | None:
    """Scale a projection by how a player's recent role compares to positional norm.

    A WR with a 28% target share is being used like a WR1 regardless of what his
    box scores have looked like; a 12% share is a WR3 role. Because the baseline
    is backward-looking season pace, this is what lets the projection react to a
    role change before the points show up.
    """
    usage = player.usage
    if not usage.has_data:
        return None

    if player.position in (Position.WR, Position.TE):
        if usage.target_share is None:
            return None
        norm = 0.19 if player.position == Position.WR else 0.15
        ratio = usage.target_share / norm
    elif player.position == Position.RB:
        if usage.carries_per_game is None:
            return None
        norm = 12.0
        ratio = usage.carries_per_game / norm
    else:
        return None  # QB/K/DEF usage is not meaningfully captured this way

    # Clamp hard. A 3x target share does not mean 3x the points, and an extreme
    # ratio is usually a small sample or a bad name join rather than a real signal.
    clamped = max(0.7, min(1.35, 0.5 + 0.5 * ratio))
    return round(clamped, 3)


def _game_environment_adjustment(
    player: Player, lines_by_team: dict[str, dict] | None
) -> float | None:
    """Scale by the Vegas implied team total.

    A player on a team implied for 30 points is in a materially better spot than
    the same player implied for 16.
    """
    if not lines_by_team or not player.nfl_team:
        return None
    line = lines_by_team.get(player.nfl_team)
    if not line:
        return None
    implied = line.get("implied_total")
    if implied is None:
        return None

    deviation = (implied - LEAGUE_AVERAGE_IMPLIED_TOTAL) / LEAGUE_AVERAGE_IMPLIED_TOTAL
    factor = 1.0 + deviation * GAME_ENVIRONMENT_SENSITIVITY
    return round(max(0.75, min(1.25, factor)), 3)


def _weather_adjustment(player: Player, weather: dict[str, dict] | None) -> float | None:
    """Downgrade passing games and kickers in high wind.

    Only wind is modeled. Rain and cold have much weaker measured effects on
    fantasy scoring than intuition suggests, so applying a penalty for them
    would add noise, not signal.
    """
    if not weather or not player.nfl_team:
        return None
    forecast = weather.get(player.nfl_team)
    if not forecast:
        return None
    wind = forecast.get("wind_mph")
    if not wind or wind < 15:
        return None

    # Kickers and deep passing suffer most; running backs are mildly helped by
    # the run-heavier game script that windy games produce.
    severity = min(1.0, (wind - 15) / 15)  # 0 at 15mph, 1.0 at 30mph
    if player.position == Position.K:
        return round(1.0 - 0.25 * severity, 3)
    if player.position == Position.QB:
        return round(1.0 - 0.15 * severity, 3)
    if player.position in (Position.WR, Position.TE):
        return round(1.0 - 0.12 * severity, 3)
    if player.position == Position.RB:
        return round(1.0 + 0.05 * severity, 3)
    return None


# ---------------------------------------------------------------------------
# Matchup-level math
# ---------------------------------------------------------------------------
def win_probability(
    my_projected: float,
    opponent_projected: float,
    *,
    combined_sigma: float = 26.0,
) -> float:
    """Probability of outscoring the opponent.

    Models each team's weekly score as normal around its projection. `sigma` is
    the standard deviation of the *margin*, which is why it is large — roughly
    26 points is the historical spread of head-to-head margins in a typical
    lineup, and using a smaller number produces overconfident probabilities.

        >>> round(win_probability(120, 100), 2)
        0.78
        >>> win_probability(100, 100)
        0.5
    """
    import math

    margin = my_projected - opponent_projected
    # Normal CDF via erf; no scipy dependency needed for one function.
    return round(0.5 * (1.0 + math.erf(margin / (combined_sigma * math.sqrt(2.0)))), 4)


def points_needed(opponent_projected: float, *, target_probability: float = 0.5,
                  combined_sigma: float = 26.0) -> float:
    """How many points you need to hit `target_probability` of winning.

    The inverse of `win_probability`. Useful for framing an underdog week: "you
    need 128 to be a coin flip" is more actionable than "you're a 31% underdog".
    """
    import math

    # Inverse normal CDF via the rational approximation of the probit function.
    p = max(1e-6, min(1 - 1e-6, target_probability))
    z = math.sqrt(2.0) * _erfinv(2.0 * p - 1.0)
    return round(opponent_projected + z * combined_sigma, 2)


def _erfinv(x: float) -> float:
    """Inverse error function (Giles' approximation). Accurate to ~1e-6."""
    import math

    w = -math.log((1.0 - x) * (1.0 + x))
    if w < 5.0:
        w -= 2.5
        p = 2.81022636e-08
        for c in (3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087,
                  -0.00125372503, -0.00417768164, 0.246640727, 1.50140941):
            p = p * w + c
    else:
        w = math.sqrt(w) - 3.0
        p = -0.000200214257
        for c in (0.000100950558, 0.00134934322, -0.00367342844, 0.00573950773,
                  -0.0076224613, 0.00943887047, 1.00167406, 2.83297682):
            p = p * w + c
    return p * x
