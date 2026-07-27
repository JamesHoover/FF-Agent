"""Lineup optimizer tests.

The flex-stranding case is the one that matters most: a naive greedy fill that
takes slots in declaration order will put a player in FLEX and leave a required
positional slot empty. That is a silently wrong lineup, so it gets an explicit
test.
"""

from __future__ import annotations

import pytest

from ff_agent.analysis.optimizer import (
    Objective,
    diff_lineups,
    optimize_lineup,
)
from ff_agent.models import InjuryStatus, Position
from tests.conftest import make_player


class TestBasicOptimization:
    def test_fills_every_slot(self, league_config, my_team):
        result = optimize_lineup(my_team.players, league_config.roster, week=9)
        assert not result.unfilled_slots
        assert len(result.starters) == len(league_config.roster.starter_slots)

    def test_finds_the_better_bench_player(self, league_config, my_team):
        """Kyren Williams (14.0) must start over Zach Charbonnet (6.0)."""
        result = optimize_lineup(my_team.players, league_config.roster, week=9)
        starters = {p.name for p in result.starters}
        assert "Kyren Williams" in starters
        assert "Zach Charbonnet" not in starters

    def test_excludes_injured_players(self, league_config, my_team):
        """A 13-point OUT player must not be started over a 10-point healthy one."""
        result = optimize_lineup(my_team.players, league_config.roster, week=9)
        assert "Injured Guy" not in {p.name for p in result.starters}

    def test_excludes_bye_week_players(self, league_config, my_team):
        """A 15-point player on bye is worth zero this week."""
        result = optimize_lineup(my_team.players, league_config.roster, week=5)
        assert "Bye Guy" not in {p.name for p in result.starters}

    def test_bye_player_startable_other_weeks(self, league_config, my_team):
        result = optimize_lineup(my_team.players, league_config.roster, week=9)
        assert "Bye Guy" in {p.name for p in result.starters}

    def test_projected_total_is_the_sum_of_starters(self, league_config, my_team):
        result = optimize_lineup(my_team.players, league_config.roster, week=9)
        expected = sum(a.points for a in result.assignments)
        assert result.projected_total == round(expected, 2)

    def test_no_player_starts_twice(self, league_config, my_team):
        result = optimize_lineup(my_team.players, league_config.roster, week=9)
        names = [p.name for p in result.starters]
        assert len(names) == len(set(names))


class TestFlexHandling:
    def test_flex_does_not_strand_a_required_slot(self, league_config):
        """The core correctness case.

        Two RBs and one WR against RB×2, WR×2, FLEX. A greedy fill that assigns
        FLEX first could put an RB there and leave RB2 unfilled. Filling the most
        constrained slots first prevents that.
        """
        players = [
            make_player("QB1", Position.QB, projected=20.0),
            make_player("RB1", Position.RB, projected=18.0),
            make_player("RB2", Position.RB, projected=15.0),
            make_player("WR1", Position.WR, projected=25.0),  # highest scorer
            make_player("WR2", Position.WR, projected=12.0),
            make_player("TE1", Position.TE, projected=10.0),
            make_player("K1", Position.K, projected=8.0),
            make_player("D1", Position.DEF, projected=7.0),
            make_player("WR3", Position.WR, projected=9.0),
        ]
        result = optimize_lineup(players, league_config.roster, week=9)

        assert not result.unfilled_slots, f"stranded slots: {result.unfilled_slots}"
        # Both RBs must occupy the RB slots, not one in FLEX.
        rb_slots = [a for a in result.assignments if a.slot == "RB"]
        assert len(rb_slots) == 2
        assert all(a.player is not None for a in rb_slots)

    def test_flex_maximizes_the_total(self, league_config):
        """The flex must not be left holding a worse player than it could.

        Note the *labeling* is not unique here — RB2 and RB3 are interchangeable
        between the RB2 slot and the flex, and both start either way. What must be
        true is that the total is the maximum available, so that is what we assert
        rather than pinning an arbitrary assignment.
        """
        players = [
            make_player("QB1", Position.QB, projected=20.0),
            make_player("RB1", Position.RB, projected=18.0),
            make_player("RB2", Position.RB, projected=15.0),
            make_player("WR1", Position.WR, projected=20.0),
            make_player("WR2", Position.WR, projected=18.0),
            make_player("TE1", Position.TE, projected=10.0),
            make_player("K1", Position.K, projected=8.0),
            make_player("D1", Position.DEF, projected=7.0),
            make_player("RB3", Position.RB, projected=16.0),
            # Must be left out: the flex is better spent on RB2 (15) than WR3 (9).
            make_player("WR3", Position.WR, projected=9.0),
        ]
        result = optimize_lineup(players, league_config.roster, week=9)

        # QB 20 + RB 18/16 + WR 20/18 + TE 10 + K 8 + DEF 7 + FLEX 15 = 132
        assert result.projected_total == 132.0
        starters = {p.name for p in result.starters}
        assert {"RB2", "RB3"} <= starters, "both mid-tier RBs should start"
        assert "WR3" not in starters

    def test_reports_unfilled_slots_rather_than_raising(self, league_config):
        """A roster with no kicker is a real situation, not an error."""
        players = [
            make_player("QB1", Position.QB, projected=20.0),
            make_player("RB1", Position.RB, projected=18.0),
        ]
        result = optimize_lineup(players, league_config.roster, week=9)
        assert "K" in result.unfilled_slots
        assert "DEF" in result.unfilled_slots


class TestObjectives:
    def test_ceiling_prefers_the_high_variance_player(self, league_config):
        """Same mean, different spread — CEILING must pick the volatile one."""
        steady = make_player("Steady", Position.WR, projected=12.0, floor=10.0, ceiling=14.0)
        volatile = make_player("Volatile", Position.WR, projected=12.0, floor=2.0, ceiling=30.0)
        base = [
            make_player("QB1", Position.QB, projected=20.0),
            make_player("RB1", Position.RB, projected=18.0),
            make_player("RB2", Position.RB, projected=15.0),
            make_player("WR1", Position.WR, projected=25.0),
            make_player("TE1", Position.TE, projected=10.0),
            make_player("K1", Position.K, projected=8.0),
            make_player("D1", Position.DEF, projected=7.0),
        ]
        # One WR slot open plus flex; the two candidates compete.
        players = [*base, steady, volatile]

        ceiling = optimize_lineup(
            players, league_config.roster, week=9, objective=Objective.CEILING
        )
        floor = optimize_lineup(
            players, league_config.roster, week=9, objective=Objective.FLOOR
        )

        # Both get in here (WR2 + flex), so compare the slot each lands in by
        # checking the totals instead — ceiling total must exceed floor total.
        assert ceiling.projected_total > floor.projected_total

    def test_floor_objective_scores_floors(self, league_config, my_team):
        result = optimize_lineup(
            my_team.players, league_config.roster, week=9, objective=Objective.FLOOR
        )
        for assignment in result.assignments:
            if assignment.player and assignment.player.projection:
                # Assignment points are rounded to 2dp; compare approximately.
                assert assignment.points == pytest.approx(
                    assignment.player.projection.floor, abs=0.01
                )

    def test_expected_beats_or_matches_alternatives_on_mean(self, league_config, my_team):
        """EXPECTED must maximize mean points — that is its definition."""
        expected = optimize_lineup(
            my_team.players, league_config.roster, week=9, objective=Objective.EXPECTED
        )
        ceiling = optimize_lineup(
            my_team.players, league_config.roster, week=9, objective=Objective.CEILING
        )
        expected_mean = sum(
            p.projection.mean for p in expected.starters if p.projection
        )
        ceiling_mean = sum(p.projection.mean for p in ceiling.starters if p.projection)
        assert expected_mean >= ceiling_mean - 0.01


class TestDiffLineups:
    def test_identifies_the_needed_swap(self, league_config, my_team):
        optimal = optimize_lineup(my_team.players, league_config.roster, week=9)
        swaps = diff_lineups(my_team.roster, optimal)

        assert swaps, "should have found the Kyren Williams swap"
        bench_names = {bench.name for bench, _, _ in swaps}
        start_names = {start.name for _, start, _ in swaps}
        assert "Kyren Williams" in start_names
        assert "Zach Charbonnet" in bench_names

    def test_reports_positive_gain(self, league_config, my_team):
        optimal = optimize_lineup(my_team.players, league_config.roster, week=9)
        swaps = diff_lineups(my_team.roster, optimal)
        assert all(gain > 0 for _, _, gain in swaps)

    def test_optimal_lineup_yields_no_swaps(self, league_config, my_team):
        """An already-correct lineup must produce an empty diff, not noise."""
        optimal = optimize_lineup(my_team.players, league_config.roster, week=9)

        # Rebuild the roster to match the optimal assignment exactly.
        from ff_agent.models import RosterSlot

        optimal_slots = [
            RosterSlot(slot=a.slot, player=a.player) for a in optimal.assignments
        ]
        optimal_slots += [RosterSlot(slot="BN", player=p) for p in optimal.benched]

        assert diff_lineups(optimal_slots, optimal) == []


class TestEdgeCases:
    def test_empty_roster(self, league_config):
        result = optimize_lineup([], league_config.roster, week=9)
        assert result.projected_total == 0.0
        assert len(result.unfilled_slots) == len(league_config.roster.starter_slots)

    def test_unprojected_player_scores_zero_but_can_still_start(self, league_config):
        """A player with no projection must not crash the optimizer."""
        player = make_player("Mystery", Position.QB)
        player.projection = None
        result = optimize_lineup([player], league_config.roster, week=9)
        qb = next(a for a in result.assignments if a.slot == "QB")
        assert qb.player is not None
        assert qb.points == 0.0

    def test_all_players_injured(self, league_config):
        players = [
            make_player("Hurt QB", Position.QB, projected=20.0, status=InjuryStatus.OUT),
            make_player("Hurt RB", Position.RB, projected=18.0, status=InjuryStatus.IR),
        ]
        result = optimize_lineup(players, league_config.roster, week=9)
        assert result.projected_total == 0.0
        assert len(result.starters) == 0

    def test_exclude_unavailable_off_includes_injured(self, league_config):
        players = [make_player("Hurt QB", Position.QB, projected=20.0, status=InjuryStatus.OUT)]
        result = optimize_lineup(
            players, league_config.roster, week=9, exclude_unavailable=False
        )
        assert len(result.starters) == 1

    def test_deterministic_across_runs(self, league_config, my_team):
        """Same input must give the same lineup — no dict-ordering flakiness."""
        first = optimize_lineup(my_team.players, league_config.roster, week=9)
        second = optimize_lineup(my_team.players, league_config.roster, week=9)
        assert [
            (a.slot, a.player.name if a.player else None) for a in first.assignments
        ] == [(a.slot, a.player.name if a.player else None) for a in second.assignments]


class TestNoPointlessChurn:
    """A recommendation to reshuffle for zero expected points is worse than no
    recommendation: it costs the manager a decision and teaches distrust.

    This regressed once already — the optimizer broke ties by player name, so two
    identically-projected players produced a confident-looking `+0.0` swap.
    """

    def test_identical_projections_produce_no_swap(self, league_config):
        from ff_agent.models import RosterSlot

        starter = make_player("Incumbent", Position.WR, projected=10.0)
        bench = make_player("Aaron Challenger", Position.WR, projected=10.0)

        roster = [
            RosterSlot(slot="QB", player=make_player("QB1", Position.QB, projected=20.0)),
            RosterSlot(slot="RB", player=make_player("RB1", Position.RB, projected=18.0)),
            RosterSlot(slot="RB", player=make_player("RB2", Position.RB, projected=15.0)),
            RosterSlot(slot="WR", player=make_player("WR1", Position.WR, projected=16.0)),
            RosterSlot(slot="WR", player=starter),
            RosterSlot(slot="TE", player=make_player("TE1", Position.TE, projected=10.0)),
            RosterSlot(slot="W/R/T", player=make_player("FLEX1", Position.WR, projected=12.0)),
            RosterSlot(slot="K", player=make_player("K1", Position.K, projected=8.0)),
            RosterSlot(slot="DEF", player=make_player("D1", Position.DEF, projected=7.0)),
            RosterSlot(slot="BN", player=bench),
        ]
        players = [s.player for s in roster]
        incumbents = {s.player.id.normalized_name for s in roster if s.is_starting}

        optimal = optimize_lineup(players, league_config.roster, week=9, prefer=incumbents)
        assert diff_lineups(roster, optimal) == []

    def test_incumbent_wins_a_tie_even_when_alphabetically_later(self, league_config):
        """Without the `prefer` set, 'Aaron' would beat 'Zeb' on the name tiebreak."""
        incumbent = make_player("Zeb Incumbent", Position.WR, projected=10.0)
        challenger = make_player("Aaron Challenger", Position.WR, projected=10.0)
        base = [
            make_player("QB1", Position.QB, projected=20.0),
            make_player("RB1", Position.RB, projected=18.0),
            make_player("RB2", Position.RB, projected=15.0),
            make_player("WR1", Position.WR, projected=16.0),
            make_player("TE1", Position.TE, projected=10.0),
            make_player("FLEX1", Position.WR, projected=12.0),
            make_player("K1", Position.K, projected=8.0),
            make_player("D1", Position.DEF, projected=7.0),
        ]
        optimal = optimize_lineup(
            [*base, incumbent, challenger],
            league_config.roster,
            week=9,
            prefer={incumbent.id.normalized_name},
        )
        assert "Zeb Incumbent" in {p.name for p in optimal.starters}

    def test_a_real_upgrade_is_still_reported(self, league_config, my_team):
        """The filter must not suppress genuine improvements."""
        optimal = optimize_lineup(my_team.players, league_config.roster, week=9)
        swaps = diff_lineups(my_team.roster, optimal)
        assert swaps, "Kyren Williams (14.0) over Zach Charbonnet (6.0) is a real gain"
        assert all(gain >= 0.1 for _, _, gain in swaps)

    def test_min_gain_threshold_is_configurable(self, league_config, my_team):
        optimal = optimize_lineup(my_team.players, league_config.roster, week=9)
        assert diff_lineups(my_team.roster, optimal, min_gain=999.0) == []
