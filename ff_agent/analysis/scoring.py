"""League-specific scoring.

Fantasy advice is worthless if it is computed against the wrong scoring rules —
half-PPR versus full-PPR flips a meaningful number of start/sit calls, and a
4-point passing TD league values quarterbacks completely differently than a
6-point one. So every points calculation in this codebase routes through here,
parameterized by `config/league.yaml`.

The engine takes a raw stat line and returns points. It does not project stats;
that is `projections.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ff_agent.config import LeagueConfig, ScoringConfig, get_league_config
from ff_agent.models import Position


@dataclass
class StatLine:
    """A raw box score. Every field optional — sources vary in what they report."""

    # Passing
    passing_yards: float = 0.0
    passing_tds: float = 0.0
    interceptions: float = 0.0
    passing_two_pt: float = 0.0

    # Rushing
    rushing_yards: float = 0.0
    rushing_tds: float = 0.0
    rushing_two_pt: float = 0.0

    # Receiving
    receptions: float = 0.0
    receiving_yards: float = 0.0
    receiving_tds: float = 0.0
    receiving_two_pt: float = 0.0

    # Misc
    fumbles_lost: float = 0.0

    # Kicking
    fg_made_0_39: float = 0.0
    fg_made_40_49: float = 0.0
    fg_made_50_plus: float = 0.0
    fg_missed: float = 0.0
    extra_points: float = 0.0

    # Team defense
    sacks: float = 0.0
    def_interceptions: float = 0.0
    fumble_recoveries: float = 0.0
    def_tds: float = 0.0
    safeties: float = 0.0
    blocked_kicks: float = 0.0
    points_allowed: float | None = None

    extra: dict[str, float] = field(default_factory=dict)


class ScoringEngine:
    """Turns stat lines into league points.

    Construct once per run and pass around; it is stateless and cheap to hold.
    """

    def __init__(self, config: LeagueConfig | None = None) -> None:
        self._config = config or get_league_config()
        self.rules: ScoringConfig = self._config.scoring

    # -- public -------------------------------------------------------------
    @property
    def ppr(self) -> float:
        return self.rules.receiving.reception

    @property
    def format_name(self) -> str:
        """How a human would describe this league's scoring."""
        ppr = self.ppr
        if ppr == 0:
            base = "Standard"
        elif ppr == 0.5:
            base = "Half-PPR"
        elif ppr == 1.0:
            base = "Full PPR"
        else:
            base = f"{ppr}-PPR"
        return f"{base}, {self.rules.passing.touchdown:g}pt passing TD"

    def score(self, stats: StatLine, position: Position | None = None) -> float:
        """Total fantasy points for a stat line.

        `position` only matters for team defense, whose points-allowed bucket
        does not apply to skill players.
        """
        total = 0.0
        total += self._score_passing(stats)
        total += self._score_rushing(stats)
        total += self._score_receiving(stats)
        total += self._score_misc(stats)
        total += self._score_kicking(stats)
        if position == Position.DEF:
            total += self._score_defense(stats)
        return round(total, 2)

    def score_breakdown(
        self, stats: StatLine, position: Position | None = None
    ) -> dict[str, float]:
        """Per-category contribution, for explaining where points come from."""
        breakdown = {
            "passing": round(self._score_passing(stats), 2),
            "rushing": round(self._score_rushing(stats), 2),
            "receiving": round(self._score_receiving(stats), 2),
            "misc": round(self._score_misc(stats), 2),
            "kicking": round(self._score_kicking(stats), 2),
        }
        if position == Position.DEF:
            breakdown["defense"] = round(self._score_defense(stats), 2)
        return {k: v for k, v in breakdown.items() if v != 0.0}

    # -- categories ---------------------------------------------------------
    def _score_passing(self, s: StatLine) -> float:
        r = self.rules.passing
        points = 0.0
        if r.yards_per_point:
            points += s.passing_yards / r.yards_per_point
        points += s.passing_tds * r.touchdown
        points += s.interceptions * r.interception
        points += s.passing_two_pt * r.two_point
        return points

    def _score_rushing(self, s: StatLine) -> float:
        r = self.rules.rushing
        points = 0.0
        if r.yards_per_point:
            points += s.rushing_yards / r.yards_per_point
        points += s.rushing_tds * r.touchdown
        points += s.rushing_two_pt * r.two_point
        return points

    def _score_receiving(self, s: StatLine) -> float:
        r = self.rules.receiving
        points = 0.0
        if r.yards_per_point:
            points += s.receiving_yards / r.yards_per_point
        points += s.receiving_tds * r.touchdown
        points += s.receptions * r.reception
        points += s.receiving_two_pt * r.two_point
        return points

    def _score_misc(self, s: StatLine) -> float:
        return s.fumbles_lost * self.rules.misc.fumble_lost

    def _score_kicking(self, s: StatLine) -> float:
        r = self.rules.kicking
        return (
            s.fg_made_0_39 * r.fg_0_39
            + s.fg_made_40_49 * r.fg_40_49
            + s.fg_made_50_plus * r.fg_50_plus
            + s.fg_missed * r.fg_missed
            + s.extra_points * r.extra_point
        )

    def _score_defense(self, s: StatLine) -> float:
        r = self.rules.defense
        points = (
            s.sacks * r.sack
            + s.def_interceptions * r.interception
            + s.fumble_recoveries * r.fumble_recovery
            + s.def_tds * r.touchdown
            + s.safeties * r.safety
            + s.blocked_kicks * r.block_kick
        )
        if s.points_allowed is not None:
            points += self.points_allowed_score(s.points_allowed)
        return points

    def points_allowed_score(self, points_allowed: float) -> float:
        """Score the points-allowed bucket.

        Buckets are evaluated in ascending `max_points` order, first match wins,
        so config order does not matter.
        """
        buckets = sorted(self.rules.defense.points_allowed, key=lambda b: b.max_points)
        for bucket in buckets:
            if points_allowed <= bucket.max_points:
                return bucket.points
        return buckets[-1].points if buckets else 0.0

    # -- helpers used by the projection layer -------------------------------
    def value_of_target(self) -> float:
        """Expected points added by one additional target.

        Rough but genuinely useful: a target is worth the reception credit times
        catch rate, plus expected yards, plus a small TD share. Used to translate
        a target-share change into a points delta.
        """
        r = self.rules.receiving
        catch_rate = 0.65
        yards_per_target = 8.0
        td_per_target = 0.045
        return round(
            catch_rate * r.reception
            + (yards_per_target / r.yards_per_point if r.yards_per_point else 0.0)
            + td_per_target * r.touchdown,
            3,
        )

    def value_of_carry(self) -> float:
        """Expected points added by one additional carry."""
        r = self.rules.rushing
        yards_per_carry = 4.3
        td_per_carry = 0.03
        return round(
            (yards_per_carry / r.yards_per_point if r.yards_per_point else 0.0)
            + td_per_carry * r.touchdown,
            3,
        )
