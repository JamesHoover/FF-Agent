"""Provider tests.

Two things worth pinning:

1. **The degradation contract.** A provider that fails must produce a warning and
   let the run continue. If this regresses, a missing API key takes down your
   Sunday lineup advice.
2. **The nflverse join chain.** Yahoo id first (exact), then name (fallback).
   Getting this wrong silently produces empty usage metrics, which degrades every
   projection without any visible error.

Network-touching provider internals are stubbed; the real nflverse pull is
covered by the manual probe documented in the README, not by this suite.
"""

from __future__ import annotations

import pytest

from ff_agent.config import get_secrets
from ff_agent.data.providers.base import (
    ProviderContext,
    ProviderResult,
    build_providers,
    enrich_league_state,
)
from ff_agent.models import InjuryStatus, Position, UsageMetrics
from tests.conftest import make_player


@pytest.fixture
def ctx(league_config) -> ProviderContext:
    return ProviderContext(
        config=league_config, secrets=get_secrets(), week=9, season=2026
    )


class TestDegradationContract:
    async def test_a_raising_provider_does_not_fail_the_run(self, league_config, league_state):
        class Exploding:
            name = "exploding"

            def available(self, ctx):
                return True, ""

            async def enrich(self, state, ctx):
                raise RuntimeError("upstream is on fire")

        result = await enrich_league_state(
            league_state, league_config, providers=[Exploding()]
        )
        assert result is league_state  # the run continues
        assert any("on fire" in w for w in result.provider_warnings)
        assert "exploding" not in result.providers_used

    async def test_unavailable_provider_is_skipped_not_failed(
        self, league_config, league_state
    ):
        class NeedsKey:
            name = "needs_key"

            def available(self, ctx):
                return False, "NO_KEY not set"

            async def enrich(self, state, ctx):
                raise AssertionError("must not be called when unavailable")

        result = await enrich_league_state(
            league_state, league_config, providers=[NeedsKey()]
        )
        assert any("skipped" in w and "NO_KEY" in w for w in result.provider_warnings)

    async def test_successful_provider_is_recorded(self, league_config, league_state):
        class Works:
            name = "works"

            def available(self, ctx):
                return True, ""

            async def enrich(self, state, ctx):
                return ProviderResult(provider="works", applied_to=5)

        result = await enrich_league_state(league_state, league_config, providers=[Works()])
        assert "works" in result.providers_used

    async def test_a_provider_that_applied_nothing_is_not_credited(
        self, league_config, league_state
    ):
        """Reports say which providers contributed; one that matched zero players
        did not contribute, and claiming otherwise overstates the evidence."""

        class Empty:
            name = "empty"

            def available(self, ctx):
                return True, ""

            async def enrich(self, state, ctx):
                return ProviderResult(provider="empty", applied_to=0)

        result = await enrich_league_state(league_state, league_config, providers=[Empty()])
        assert "empty" not in result.providers_used

    async def test_one_failure_does_not_block_the_others(self, league_config, league_state):
        class Bad:
            name = "bad"

            def available(self, ctx):
                return True, ""

            async def enrich(self, state, ctx):
                raise RuntimeError("nope")

        class Good:
            name = "good"

            def available(self, ctx):
                return True, ""

            async def enrich(self, state, ctx):
                return ProviderResult(provider="good", applied_to=3)

        result = await enrich_league_state(
            league_state, league_config, providers=[Bad(), Good()]
        )
        assert "good" in result.providers_used


class TestProviderRegistry:
    def test_config_disables_providers(self, league_config):
        """The test config disables all four, so none should be built."""
        assert build_providers(league_config) == []

    def test_enabling_one_builds_it(self, league_config):
        league_config.providers.sleeper.enabled = True
        names = {p.name for p in build_providers(league_config)}
        assert names == {"sleeper"}

    async def test_no_providers_is_a_no_op(self, league_config, league_state):
        before = list(league_state.providers_used)
        result = await enrich_league_state(league_state, league_config, providers=[])
        assert result.providers_used == before


class TestNflverseJoinChain:
    """The nflverse provider resolves identity, then joins usage.

    Yahoo id is exact and preferred; name is the fallback. These tests stub the
    two data pulls so the chain is verified without a network call.
    """

    def _provider_with(self, monkeypatch, crosswalk, usage, snaps):
        from ff_agent.data.providers.nflverse import NflverseProvider

        provider = NflverseProvider()

        async def fake_crosswalk():
            return crosswalk

        async def fake_usage(season, week):
            return usage

        async def fake_snaps(season, week):
            return snaps

        monkeypatch.setattr(provider, "_crosswalk", fake_crosswalk)
        monkeypatch.setattr(provider, "_trailing_usage", fake_usage)
        monkeypatch.setattr(provider, "_snap_share", fake_snaps)
        return provider

    async def test_prefers_yahoo_id_over_name(self, ctx, league_state, monkeypatch):
        """A player whose name would mismatch must still join via yahoo_id."""
        player = make_player("Marvin Harrison Jr.", Position.WR)
        player.id.yahoo_id = "40001"
        league_state.free_agents = [player]
        league_state.teams = []

        provider = self._provider_with(
            monkeypatch,
            crosswalk={
                "by_yahoo": {"40001": {"gsis_id": "00-0039337", "sleeper_id": "11632"}},
                "by_name": {},  # deliberately empty: only the id path can work
            },
            usage={
                "by_gsis": {"00-0039337": UsageMetrics(target_share=0.24, weeks_sampled=3)},
                "by_name": {},
            },
            snaps={},
        )
        result = await provider.enrich(league_state, ctx)

        assert result.data["identity_resolved_by_yahoo_id"] == 1
        assert result.data["usage_matched_by_id"] == 1
        assert player.id.gsis_id == "00-0039337"
        assert player.usage.target_share == 0.24

    async def test_falls_back_to_name_when_yahoo_id_is_unknown(
        self, ctx, league_state, monkeypatch
    ):
        """Rookies and recent signings are missing from the crosswalk by id."""
        player = make_player("Unlisted Rookie", Position.RB)
        player.id.yahoo_id = "99999"  # not in the crosswalk
        league_state.free_agents = [player]
        league_state.teams = []

        provider = self._provider_with(
            monkeypatch,
            crosswalk={"by_yahoo": {}, "by_name": {}},
            usage={
                "by_gsis": {},
                "by_name": {"unlisted rookie": UsageMetrics(carries_per_game=9.0, weeks_sampled=2)},
            },
            snaps={},
        )
        result = await provider.enrich(league_state, ctx)

        assert result.data["identity_resolved_by_yahoo_id"] == 0
        assert result.data["usage_matched"] == 1
        assert player.usage.carries_per_game == 9.0

    async def test_snap_share_joins_by_name(self, ctx, league_state, monkeypatch):
        """Snap counts come from PFR and carry only a name, so this join is
        name-based even when an id is available."""
        player = make_player("Bijan Robinson", Position.RB)
        league_state.free_agents = [player]
        league_state.teams = []

        provider = self._provider_with(
            monkeypatch,
            crosswalk={"by_yahoo": {}, "by_name": {}},
            usage={"by_gsis": {}, "by_name": {}},
            snaps={"bijan robinson": 0.71},
        )
        result = await provider.enrich(league_state, ctx)

        assert result.data["snap_share_matched"] == 1
        assert player.usage.snap_pct == 0.71

    async def test_empty_upstream_reports_failure(self, ctx, league_state, monkeypatch):
        provider = self._provider_with(
            monkeypatch,
            crosswalk={"by_yahoo": {}, "by_name": {}},
            usage={"by_gsis": {}, "by_name": {}},
            snaps={},
        )
        result = await provider.enrich(league_state, ctx)
        assert not result.ok
        assert result.warnings


class TestSleeperSeverityLadder:
    """Sleeper escalates an injury designation but never downgrades one.

    Yahoo is authoritative for league state (an IR'd player is IR'd); Sleeper is
    fresher on in-week designations. Taking the worse of the two is the safe
    combination — downgrading could start a player who is actually out.
    """

    def test_escalates_to_the_worse_status(self):
        from ff_agent.data.providers.sleeper import _severity

        assert _severity(InjuryStatus.OUT) > _severity(InjuryStatus.QUESTIONABLE)
        assert _severity(InjuryStatus.QUESTIONABLE) > _severity(InjuryStatus.HEALTHY)
        assert _severity(InjuryStatus.IR) > _severity(InjuryStatus.OUT)

    def test_healthy_is_the_floor(self):
        from ff_agent.data.providers.sleeper import _severity

        assert _severity(InjuryStatus.HEALTHY) == 0


class TestOddsImpliedTotal:
    """Implied team total is the number that drives game-script reasoning, so the
    arithmetic gets pinned."""

    def test_favorite_is_implied_for_more_than_half_the_total(self):
        from ff_agent.data.providers.odds import GameLine

        # 48-point total, home favored by 7.
        line = GameLine(home_team="KC", away_team="LV", total=48.0, home_spread=-7.0)
        assert line.implied_total("KC") == 27.5
        assert line.implied_total("LV") == 20.5
        assert line.is_favorite("KC") is True
        assert line.is_favorite("LV") is False

    def test_implied_totals_sum_to_the_game_total(self):
        from ff_agent.data.providers.odds import GameLine

        line = GameLine(home_team="BUF", away_team="MIA", total=51.5, home_spread=-3.5)
        assert line.implied_total("BUF") + line.implied_total("MIA") == pytest.approx(51.5)

    def test_pickem_splits_evenly(self):
        from ff_agent.data.providers.odds import GameLine

        line = GameLine(home_team="SF", away_team="SEA", total=44.0, home_spread=0.0)
        assert line.implied_total("SF") == line.implied_total("SEA") == 22.0

    def test_missing_market_returns_none(self):
        from ff_agent.data.providers.odds import GameLine

        assert GameLine(home_team="SF", away_team="SEA").implied_total("SF") is None


class TestWeatherConditions:
    def test_high_wind_is_described(self):
        from ff_agent.data.providers.weather import describe_conditions

        note = describe_conditions({"wind_mph": 24.0}, wind_concern_mph=15)
        assert note is not None
        assert "wind" in note.lower()

    def test_calm_conditions_are_not_mentioned(self):
        """Only surface weather when it actually matters, or it becomes noise."""
        from ff_agent.data.providers.weather import describe_conditions

        assert describe_conditions({"wind_mph": 6.0, "temp_f": 62.0}) is None

    def test_domes_are_excluded_from_lookup(self):
        from ff_agent.data.providers.weather import STADIUMS

        assert STADIUMS["DET"][2] is True  # dome
        assert STADIUMS["GB"][2] is False  # outdoor
