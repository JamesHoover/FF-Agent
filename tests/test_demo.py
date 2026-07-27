"""Demo league tests.

The demo league exists so the whole system is runnable without Yahoo access, so
two properties matter: it must be *valid* (every tool runs against it) and
*interesting* (it contains the problems the tools exist to find). A demo roster
that is already optimal demonstrates nothing.

It must also be unmistakably synthetic — the one genuinely dangerous failure
here is demo output being taken for real advice.
"""

from __future__ import annotations

import pytest

from ff_agent.data.demo import DEMO_WARNING, build_demo_state
from ff_agent.models import InjuryStatus, Position
from ff_agent.tools import registry


@pytest.fixture
def demo(league_config):
    return build_demo_state(week=9, config=league_config)


class TestShape:
    def test_has_teams_and_free_agents(self, demo):
        assert len(demo.teams) == 10
        assert demo.free_agents

    def test_my_team_is_identifiable(self, demo):
        assert demo.my_team is not None
        assert sum(1 for t in demo.teams if t.is_mine) == 1

    def test_my_team_survives_the_standings_sort(self, demo):
        """Regression: `_draft_teams` sorts into standings order, so the team at
        index 0 is the league leader. Perturbations keyed off `teams[0]` landed
        on a rival's roster and my own team came out perfectly optimal."""
        mine = demo.my_team
        assert any(p.injury_status is InjuryStatus.QUESTIONABLE for p in mine.players)
        assert any(p.injury_status is InjuryStatus.IR for p in mine.players)

    def test_rosters_are_full(self, demo):
        for team in demo.teams:
            assert len(team.roster) == 15
            assert len(team.starters) == 9

    def test_no_player_is_on_two_rosters(self, demo):
        seen: set[str] = set()
        for team in demo.teams:
            for player in team.players:
                assert player.id.normalized_name not in seen, player.name
                seen.add(player.id.normalized_name)

    def test_free_agents_are_not_rostered(self, demo):
        rostered = {p.id.normalized_name for t in demo.teams for p in t.players}
        assert not rostered & {p.id.normalized_name for p in demo.free_agents}

    def test_every_team_has_a_matchup(self, demo):
        keys = {m.team_key for m in demo.matchups}
        assert keys == {t.team_key for t in demo.teams}

    def test_my_matchup_resolves_to_a_real_opponent(self, demo):
        opponent = demo.my_opponent(9)
        assert opponent is not None
        assert not opponent.is_mine


class TestClearlyLabelledSynthetic:
    """The dangerous failure mode is demo output mistaken for real advice."""

    def test_state_carries_the_warning(self, demo):
        assert demo.provider_warnings == [DEMO_WARNING]
        assert demo.providers_used == ["demo"]

    def test_warning_reaches_tool_output(self, demo):
        import asyncio

        result = asyncio.run(registry.invoke("recommend_lineup", demo, {}))
        assert any("DEMO DATA" in w for w in result.warnings)

    def test_league_name_says_synthetic(self, demo):
        assert "synthetic" in demo.league_name.lower()


class TestInteresting:
    """Each planted problem corresponds to a tool that should find it."""

    def test_lineup_is_fixable(self, demo):
        """`_assign_slots` fills best-first, so without a deliberate demotion the
        roster starts optimal and the lineup tool has nothing to say."""
        import asyncio

        result = asyncio.run(registry.invoke("recommend_lineup", demo, {}))
        swaps = [r for r in result.recommendations if r.action.startswith("Bench")]
        assert swaps, "demo roster should contain a fixable lineup mistake"
        assert max(r.expected_value or 0 for r in swaps) >= 1.0, "should be a clear one"

    def test_has_a_real_waiver_target(self, demo):
        import asyncio

        result = asyncio.run(registry.invoke("recommend_waivers", demo, {"limit": 5}))
        assert result.recommendations
        assert result.recommendations[0].expected_value > 1.0

    def test_has_an_injured_starter(self, demo):
        mine = demo.my_team
        assert any(
            p.injury_status is InjuryStatus.QUESTIONABLE for p in mine.starters
        )

    def test_has_transactions(self, demo):
        assert len(demo.recent_transactions) >= 5


class TestDeterminism:
    def test_same_seed_gives_the_same_league(self, league_config):
        a = build_demo_state(week=9, seed=42, config=league_config)
        b = build_demo_state(week=9, seed=42, config=league_config)
        assert [t.name for t in a.teams] == [t.name for t in b.teams]
        assert [p.name for p in a.my_team.players] == [p.name for p in b.my_team.players]

    def test_different_seeds_differ(self, league_config):
        a = build_demo_state(week=9, seed=1, config=league_config)
        b = build_demo_state(week=9, seed=2, config=league_config)
        assert [p.name for p in a.my_team.players] != [p.name for p in b.my_team.players]


class TestEveryToolRunsOnDemoData:
    @pytest.mark.parametrize("tool_name", [s.name for s in registry.all()])
    async def test_tool_produces_output(self, demo, tool_name):
        params = (
            {"players": [demo.my_team.players[0].name, demo.my_team.players[1].name]}
            if tool_name == "compare_players"
            else {}
        )
        result = await registry.invoke(tool_name, demo, params)
        assert result.summary
        assert result.model_dump_json()


class TestWaiverUsefulnessFilter:
    """Ranking stashes by raw ceiling floods the list with backup QBs: their
    ceilings look great and are worth nothing in a one-QB league."""

    async def test_does_not_recommend_players_who_cannot_crack_the_lineup(self, demo):
        result = await registry.invoke("recommend_waivers", demo, {"limit": 10})
        for rec in result.recommendations:
            named = rec.headline.split(": ")[1]
            row = next(
                r for r in result.detail["ranked"] if named.startswith(r["player"])
            )
            assert row["marginal_points"] > 0.5 or row["upside_points"] > 0.5

    async def test_reports_upside_alongside_current_value(self, demo):
        result = await registry.invoke("recommend_waivers", demo, {"limit": 5})
        assert all("upside_points" in row for row in result.detail["ranked"])

    async def test_backup_qbs_are_not_recommended(self, demo):
        """The concrete symptom that motivated the filter."""
        result = await registry.invoke("recommend_waivers", demo, {"limit": 10})
        recommended_qbs = [
            rec for rec in result.recommendations if "(QB," in rec.headline
        ]
        assert not recommended_qbs, (
            "a QB should only be recommended if he would actually start, which in "
            "a one-QB league with a healthy starter he would not"
        )

    async def test_still_finds_the_genuinely_useful_pickup(self, demo):
        """The filter must not suppress real value."""
        result = await registry.invoke("recommend_waivers", demo, {"limit": 10})
        assert result.recommendations
        assert result.recommendations[0].confidence.value in {"HIGH", "MEDIUM"}


class TestDemoNeedsNoCredentials:
    def test_builds_with_no_environment(self, league_config, monkeypatch):
        for key in ("YAHOO_CLIENT_ID", "YAHOO_CLIENT_SECRET", "YAHOO_REFRESH_TOKEN",
                    "ANTHROPIC_API_KEY", "ODDS_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        state = build_demo_state(week=9, config=league_config)
        assert state.my_team is not None


class TestPlayerPoolIntegrity:
    def test_pool_is_large_enough_for_a_free_agent_market(self):
        """10 teams x 15 roster spots = 150 drafted; a thin pool leaves no wire."""
        from ff_agent.data.demo import PLAYER_POOL

        assert sum(len(v) for v in PLAYER_POOL.values()) >= 190

    def test_no_duplicate_names_in_the_pool(self):
        from ff_agent.data.demo import PLAYER_POOL

        names = [name for entries in PLAYER_POOL.values() for name, _ in entries]
        assert len(names) == len(set(names))

    def test_every_position_is_represented(self):
        from ff_agent.data.demo import PLAYER_POOL

        assert set(PLAYER_POOL) == {
            Position.QB, Position.RB, Position.WR, Position.TE, Position.K, Position.DEF
        }
