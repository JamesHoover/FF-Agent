"""Optimal lineup selection.

Given a roster of projected players and a slot structure that includes flex
positions, find the assignment that maximizes projected points. This is an
assignment problem, and it is small enough (roughly 15 players into 9 slots)
that an exact greedy-with-flex-aware-ordering solution is both correct and
instant — no need for scipy's Hungarian algorithm.

The key correctness detail: **fill the most constrained slots first**. If you
fill FLEX before RB2 you can strand yourself, e.g. putting your only remaining
RB in the FLEX slot and leaving RB2 empty. Sorting slots by how few players are
eligible for them avoids that entirely.

`objective` is what makes this more than a projections sort: the same roster
optimizes differently depending on whether you want the highest expected score
(usual) or the highest ceiling (when you are a big underdog and need variance).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from ff_agent.config import RosterConfig
from ff_agent.models import Player, Position, RosterSlot


class Objective(StrEnum):
    """What the optimizer is maximizing."""

    #: Highest expected points. The default and right answer most weeks.
    EXPECTED = "EXPECTED"
    #: Highest 90th-percentile outcome. For when you must beat a strong opponent.
    CEILING = "CEILING"
    #: Highest 10th-percentile outcome. For protecting a lead as a big favorite.
    FLOOR = "FLOOR"

    @property
    def label(self) -> str:
        """Phrase for user-facing prose, e.g. "on an expected-points basis"."""
        return {
            Objective.EXPECTED: "expected-points",
            Objective.CEILING: "ceiling",
            Objective.FLOOR: "floor",
        }[self]


@dataclass
class SlotAssignment:
    slot: str
    player: Player | None
    points: float = 0.0
    #: Set when this player is *not* the highest-projected option for the slot,
    #: which happens when they are worth more in another slot.
    note: str | None = None


@dataclass
class OptimalLineup:
    assignments: list[SlotAssignment] = field(default_factory=list)
    benched: list[Player] = field(default_factory=list)
    objective: Objective = Objective.EXPECTED
    unfilled_slots: list[str] = field(default_factory=list)

    @property
    def projected_total(self) -> float:
        return round(sum(a.points for a in self.assignments), 2)

    @property
    def starters(self) -> list[Player]:
        return [a.player for a in self.assignments if a.player is not None]

    def player_slot(self, player: Player) -> str | None:
        for a in self.assignments:
            if a.player is not None and a.player.id.normalized_name == player.id.normalized_name:
                return a.slot
        return None


def score_for(player: Player, objective: Objective) -> float:
    """Extract the number the optimizer should maximize for this player.

    An unprojected player scores 0 rather than being dropped, so a roster with
    missing projections still produces a valid (if uninformative) lineup.
    """
    projection = player.projection
    if projection is None:
        return 0.0
    if objective is Objective.CEILING:
        return projection.ceiling
    if objective is Objective.FLOOR:
        return projection.floor
    return projection.mean


def optimize_lineup(
    players: list[Player],
    roster_config: RosterConfig,
    *,
    week: int | None = None,
    objective: Objective = Objective.EXPECTED,
    exclude_unavailable: bool = True,
    prefer: set[str] | None = None,
) -> OptimalLineup:
    """Assign players to starting slots to maximize `objective`.

    Args:
        players: Every player available to start (typically `team.players`).
        roster_config: Slot structure and flex eligibility from league config.
        week: Used to exclude players on bye.
        objective: What to maximize.
        exclude_unavailable: Drop OUT/IR/bye players. Turn off to see what a
            lineup would look like if a questionable player were cleared.
        prefer: Normalized names to favor when scores tie — pass the currently
            starting players. Two players projecting identically are genuinely
            interchangeable, and without this the optimizer picks by name and
            "recommends" a swap worth zero points. Churn for no expected gain is
            bad advice, so incumbents win ties.

    Returns:
        An `OptimalLineup`. Slots that could not be filled are listed in
        `unfilled_slots` rather than raising — a real roster can genuinely lack
        a startable kicker.
    """
    preferred = prefer or set()
    eligible = [p for p in players if _is_available(p, week, exclude_unavailable)]

    slots = roster_config.starter_slots
    # Most constrained first. Ties broken by slot name for deterministic output.
    ordered_slots = sorted(
        slots,
        key=lambda s: (len(roster_config.eligible_positions(s)), s),
    )

    remaining = {p.id.normalized_name: p for p in eligible}
    assignments: list[SlotAssignment] = []
    unfilled: list[str] = []

    for slot in ordered_slots:
        allowed = {Position(p) for p in roster_config.eligible_positions(slot) if _valid(p)}
        candidates = [p for p in remaining.values() if p.position in allowed]

        if not candidates:
            unfilled.append(slot)
            assignments.append(SlotAssignment(slot=slot, player=None))
            continue

        best = max(
            candidates,
            key=lambda p: (
                score_for(p, objective),
                p.id.normalized_name in preferred,
                p.name,
            ),
        )
        del remaining[best.id.normalized_name]
        assignments.append(
            SlotAssignment(slot=slot, player=best, points=round(score_for(best, objective), 2))
        )

    # Present in the league's configured slot order, not the solve order — the
    # solve order is an implementation detail and looks arbitrary to a reader.
    slot_order = {slot: i for i, slot in enumerate(dict.fromkeys(slots))}
    assignments.sort(key=lambda a: (slot_order.get(a.slot, 99), -a.points))

    benched = sorted(
        remaining.values(), key=lambda p: score_for(p, objective), reverse=True
    )
    # Players excluded as unavailable still belong on the bench list, so the
    # caller can see the whole roster accounted for.
    excluded = [p for p in players if p.id.normalized_name not in remaining and p not in benched]
    benched.extend(
        p
        for p in excluded
        if not any(
            a.player is not None and a.player.id.normalized_name == p.id.normalized_name
            for a in assignments
        )
    )

    return OptimalLineup(
        assignments=assignments,
        benched=benched,
        objective=objective,
        unfilled_slots=unfilled,
    )


#: Swaps projected to gain less than this are not worth surfacing. The
#: projection model's error is far larger than a tenth of a point, so anything
#: below this is noise dressed up as advice.
MIN_MEANINGFUL_GAIN = 0.1


def diff_lineups(
    current: list[RosterSlot],
    optimal: OptimalLineup,
    *,
    min_gain: float = MIN_MEANINGFUL_GAIN,
) -> list[tuple[Player, Player, float]]:
    """Compare the currently-set lineup to the optimal one.

    Returns (bench_this, start_this, points_gained) tuples — the actual
    actionable output of a lineup check. An empty list means the lineup is
    already optimal, which is a perfectly good answer and worth saying plainly.

    Swaps worth less than `min_gain` are dropped. A recommendation to reshuffle
    for zero expected points is worse than no recommendation: it costs the
    manager a decision and teaches them to distrust the tool.
    """
    current_starters = {
        s.player.id.normalized_name: s.player
        for s in current
        if s.is_starting and s.player is not None
    }
    optimal_starters = {
        a.player.id.normalized_name: a.player
        for a in optimal.assignments
        if a.player is not None
    }

    should_start = [p for name, p in optimal_starters.items() if name not in current_starters]
    should_bench = [p for name, p in current_starters.items() if name not in optimal_starters]

    # Pair them by projected-points delta, largest gain first. The pairing is
    # presentational — the swaps are not individually independent — but it is how
    # a manager actually reads the recommendation.
    should_start.sort(key=lambda p: score_for(p, optimal.objective), reverse=True)
    should_bench.sort(key=lambda p: score_for(p, optimal.objective))

    swaps = []
    for bench_player, start_player in zip(should_bench, should_start, strict=False):
        gain = score_for(start_player, optimal.objective) - score_for(
            bench_player, optimal.objective
        )
        if gain < min_gain:
            continue
        swaps.append((bench_player, start_player, round(gain, 2)))

    return swaps


def _is_available(player: Player, week: int | None, exclude_unavailable: bool) -> bool:
    if not exclude_unavailable:
        return True
    if week is not None and player.on_bye(week):
        return False
    return player.is_startable


def _valid(position_name: str) -> bool:
    """Whether a config-declared position maps to a real one."""
    try:
        Position(position_name)
        return True
    except ValueError:
        return False
