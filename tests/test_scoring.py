"""Scoring engine tests.

Scoring must be exactly right — every projection and every recommendation is
denominated in these points, so an error here is invisible and corrupts
everything downstream.
"""

from __future__ import annotations

import pytest

from ff_agent.analysis.projections import points_needed, win_probability
from ff_agent.analysis.scoring import ScoringEngine, StatLine
from ff_agent.models import Position


class TestScoringEngine:
    def test_half_ppr_receiving_line(self, league_config):
        engine = ScoringEngine(league_config)
        # 8 catches, 95 yards, 1 TD in half-PPR:
        # 8 * 0.5 + 9.5 + 6 = 19.5
        stats = StatLine(receptions=8, receiving_yards=95, receiving_tds=1)
        assert engine.score(stats) == pytest.approx(19.5)

    def test_passing_line(self, league_config):
        engine = ScoringEngine(league_config)
        # 300 yards / 25 = 12, + 3 TD * 4 = 12, - 1 INT = -1  ->  23
        stats = StatLine(passing_yards=300, passing_tds=3, interceptions=1)
        assert engine.score(stats) == pytest.approx(23.0)

    def test_rushing_line_with_fumble(self, league_config):
        engine = ScoringEngine(league_config)
        # 120 / 10 = 12, + 6 = 18, - 2 fumble = 16
        stats = StatLine(rushing_yards=120, rushing_tds=1, fumbles_lost=1)
        assert engine.score(stats) == pytest.approx(16.0)

    def test_combined_line(self, league_config):
        engine = ScoringEngine(league_config)
        stats = StatLine(
            rushing_yards=80, rushing_tds=1, receptions=4, receiving_yards=35
        )
        # 8 + 6 + 2 + 3.5 = 19.5
        assert engine.score(stats) == pytest.approx(19.5)

    def test_ppr_setting_changes_the_answer(self, league_config):
        """The reason scoring is parameterized at all."""
        stats = StatLine(receptions=10, receiving_yards=100)

        half = ScoringEngine(league_config)
        assert half.score(stats) == pytest.approx(15.0)

        league_config.scoring.receiving.reception = 1.0
        full = ScoringEngine(league_config)
        assert full.score(stats) == pytest.approx(20.0)

        league_config.scoring.receiving.reception = 0.0
        standard = ScoringEngine(league_config)
        assert standard.score(stats) == pytest.approx(10.0)

    def test_format_name(self, league_config):
        engine = ScoringEngine(league_config)
        assert "Half-PPR" in engine.format_name
        assert "4pt passing TD" in engine.format_name

    def test_kicking_by_distance(self, league_config):
        engine = ScoringEngine(league_config)
        # 3 + 4 + 5 + 2 XP = 14
        stats = StatLine(
            fg_made_0_39=1, fg_made_40_49=1, fg_made_50_plus=1, extra_points=2
        )
        assert engine.score(stats) == pytest.approx(14.0)

    def test_zero_stat_line_scores_zero(self, league_config):
        engine = ScoringEngine(league_config)
        assert engine.score(StatLine()) == 0.0

    def test_breakdown_omits_empty_categories(self, league_config):
        engine = ScoringEngine(league_config)
        breakdown = engine.score_breakdown(
            StatLine(receptions=5, receiving_yards=60), Position.WR
        )
        assert "receiving" in breakdown
        assert "passing" not in breakdown

    def test_breakdown_sums_to_total(self, league_config):
        engine = ScoringEngine(league_config)
        stats = StatLine(
            passing_yards=250, passing_tds=2, rushing_yards=30, fumbles_lost=1
        )
        breakdown = engine.score_breakdown(stats)
        assert sum(breakdown.values()) == pytest.approx(engine.score(stats), abs=0.02)


class TestDefenseScoring:
    def test_points_allowed_buckets(self, league_config):
        engine = ScoringEngine(league_config)
        assert engine.points_allowed_score(0) == 10.0
        assert engine.points_allowed_score(3) == 7.0
        assert engine.points_allowed_score(10) == 4.0
        assert engine.points_allowed_score(17) == 1.0
        assert engine.points_allowed_score(24) == 0.0
        assert engine.points_allowed_score(30) == -1.0
        assert engine.points_allowed_score(45) == -4.0

    def test_bucket_boundaries_are_inclusive(self, league_config):
        engine = ScoringEngine(league_config)
        # 6 is the top of the 7-point bucket, 7 falls into the next one.
        assert engine.points_allowed_score(6) == 7.0
        assert engine.points_allowed_score(7) == 4.0

    def test_defense_line(self, league_config):
        engine = ScoringEngine(league_config)
        stats = StatLine(
            sacks=4, def_interceptions=2, fumble_recoveries=1, points_allowed=13
        )
        # 4 + 4 + 2 + 4 (points-allowed bucket) = 14
        assert engine.score(stats, Position.DEF) == pytest.approx(14.0)

    def test_points_allowed_ignored_for_skill_players(self, league_config):
        """A WR must not get defensive points-allowed credit."""
        engine = ScoringEngine(league_config)
        stats = StatLine(receptions=5, receiving_yards=50, points_allowed=0)
        assert engine.score(stats, Position.WR) == pytest.approx(7.5)


class TestMarginalValues:
    def test_target_is_worth_more_in_full_ppr(self, league_config):
        half = ScoringEngine(league_config)
        half_value = half.value_of_target()

        league_config.scoring.receiving.reception = 1.0
        full = ScoringEngine(league_config)
        assert full.value_of_target() > half_value

    def test_carry_and_target_values_are_plausible(self, league_config):
        engine = ScoringEngine(league_config)
        # Sanity bounds: a target is worth roughly 1-3 points, a carry under 1.
        assert 0.5 < engine.value_of_target() < 3.0
        assert 0.1 < engine.value_of_carry() < 1.0


class TestWinProbability:
    def test_equal_projections_is_a_coin_flip(self):
        assert win_probability(100.0, 100.0) == 0.5

    def test_higher_projection_favors_you(self):
        assert win_probability(120.0, 100.0) > 0.5
        assert win_probability(100.0, 120.0) < 0.5

    def test_symmetric(self):
        assert win_probability(115.0, 100.0) == pytest.approx(
            1 - win_probability(100.0, 115.0), abs=1e-4
        )

    def test_bounded(self):
        assert 0.0 < win_probability(300.0, 50.0) <= 1.0
        assert 0.0 <= win_probability(50.0, 300.0) < 1.0

    def test_twenty_point_favorite_is_not_overconfident(self):
        """A 20-point projected edge is meaningful but far from certain.

        Guards against shrinking sigma and producing 95% probabilities that the
        model cannot support.
        """
        assert 0.70 < win_probability(120.0, 100.0) < 0.85

    def test_points_needed_inverts_win_probability(self):
        needed = points_needed(110.0, target_probability=0.5)
        assert needed == pytest.approx(110.0, abs=0.5)

    def test_points_needed_for_higher_confidence_is_more(self):
        assert points_needed(110.0, target_probability=0.75) > points_needed(
            110.0, target_probability=0.5
        )

    def test_points_needed_round_trips(self):
        target = 0.7
        needed = points_needed(100.0, target_probability=target)
        assert win_probability(needed, 100.0) == pytest.approx(target, abs=0.01)
