"""Tool layer tests.

Every tool runs against the in-memory `league_state` fixture, so this suite
needs no credentials and no network. That is the payoff of tools receiving state
instead of fetching it.
"""

from __future__ import annotations

import pytest

from ff_agent.models import Confidence, ToolResult
from ff_agent.tools import registry


class TestRegistry:
    def test_expected_tools_are_registered(self):
        names = {spec.name for spec in registry.all()}
        assert {
            "recommend_lineup",
            "compare_players",
            "recommend_waivers",
            "analyze_opponent",
            "season_outlook",
            "explore_trades",
            "league_snapshot",
        } <= names

    def test_unknown_tool_raises_with_a_useful_message(self):
        with pytest.raises(KeyError, match="Available:"):
            registry.get("no_such_tool")

    def test_anthropic_definitions_are_wellformed(self):
        for definition in registry.anthropic_definitions():
            assert definition["name"]
            assert len(definition["description"]) > 40, "descriptions guide tool choice"
            schema = definition["input_schema"]
            assert schema["type"] == "object"
            assert schema.get("additionalProperties") is False

    def test_descriptions_say_when_to_call(self):
        """Prescriptive descriptions measurably improve tool selection."""
        for spec in registry.all():
            assert "call this" in spec.description.lower()

    async def test_params_are_validated(self, league_config, league_state):
        with pytest.raises(Exception):  # noqa: B017 — pydantic ValidationError
            await registry.invoke("compare_players", league_state, {"players": ["only one"]})


class TestRecommendLineup:
    async def test_returns_the_swap(self, league_config, league_state):
        result = await registry.invoke("recommend_lineup", league_state, {})
        assert isinstance(result, ToolResult)
        assert result.recommendations
        text = " ".join(r.headline for r in result.recommendations)
        assert "Kyren Williams" in text

    async def test_detail_includes_a_full_lineup(self, league_config, league_state):
        result = await registry.invoke("recommend_lineup", league_state, {})
        lineup = result.detail["lineup"]
        assert len(lineup) == len(league_config.roster.starter_slots)
        assert all("slot" in row and "projected" in row for row in lineup)

    async def test_reports_objective_and_reason(self, league_config, league_state):
        result = await registry.invoke("recommend_lineup", league_state, {})
        assert result.detail["objective"] in {"EXPECTED", "CEILING", "FLOOR"}
        assert result.detail["objective_reason"]

    async def test_objective_override_is_respected(self, league_config, league_state):
        result = await registry.invoke(
            "recommend_lineup", league_state, {"objective": "CEILING"}
        )
        assert result.detail["objective"] == "CEILING"

    async def test_every_recommendation_explains_itself(self, league_config, league_state):
        """The spec requires reasoning and confidence on every recommendation."""
        result = await registry.invoke("recommend_lineup", league_state, {})
        for rec in result.recommendations:
            assert rec.headline
            assert rec.action
            assert rec.reasoning
            assert isinstance(rec.confidence, Confidence)

    async def test_handles_missing_team_gracefully(self, league_config, league_state):
        for team in league_state.teams:
            team.is_mine = False
        result = await registry.invoke("recommend_lineup", league_state, {})
        assert result.warnings
        assert "my_team_key" in result.warnings[0]


class TestComparePlayers:
    async def test_picks_the_better_player(self, league_config, league_state):
        result = await registry.invoke(
            "compare_players",
            league_state,
            {"players": ["CeeDee Lamb", "Jaylen Waddle"]},
        )
        assert "CeeDee Lamb" in result.recommendations[0].headline

    async def test_partial_name_matching(self, league_config, league_state):
        result = await registry.invoke(
            "compare_players", league_state, {"players": ["Lamb", "Waddle"]}
        )
        assert result.recommendations

    async def test_unmatched_player_is_reported(self, league_config, league_state):
        result = await registry.invoke(
            "compare_players",
            league_state,
            {"players": ["Nonexistent Person", "Also Fake"]},
        )
        assert result.warnings
        assert not result.recommendations

    @pytest.mark.parametrize(
        "horizon", ["THIS_WEEK", "REST_OF_SEASON", "PLAYOFFS", "TRADE_VALUE"]
    )
    async def test_every_horizon_works(self, league_config, league_state, horizon):
        result = await registry.invoke(
            "compare_players",
            league_state,
            {"players": ["CeeDee Lamb", "Trey McBride"], "horizon": horizon},
        )
        assert result.detail["horizon"] == horizon
        assert result.recommendations

    async def test_close_call_gets_low_confidence(self, league_config, league_state):
        """Two near-identical players should be called a toss-up, not a preference."""
        from ff_agent.models import Position
        from tests.conftest import make_player

        league_state.free_agents.extend(
            [
                make_player("Twin A", Position.WR, projected=10.0),
                make_player("Twin B", Position.WR, projected=10.1),
            ]
        )
        result = await registry.invoke(
            "compare_players", league_state, {"players": ["Twin A", "Twin B"]}
        )
        assert result.recommendations[0].confidence is Confidence.LOW

    async def test_identifies_the_owner(self, league_config, league_state):
        result = await registry.invoke(
            "compare_players",
            league_state,
            {"players": ["CeeDee Lamb", "Breakout RB"]},
        )
        owners = {p["name"]: p["owner"] for p in result.detail["players"]}
        assert owners["CeeDee Lamb"] == "Test Team"
        assert owners["Breakout RB"] == "Free agent"


class TestRecommendWaivers:
    async def test_ranks_by_marginal_value_not_raw_projection(
        self, league_config, league_state
    ):
        """The central behavior: 'Breakout RB' (13.5) beats 'Solid WR' (9.5) because
        the roster is thin at RB and deep at WR."""
        result = await registry.invoke("recommend_waivers", league_state, {"limit": 4})
        ranked = result.detail["ranked"]
        by_name = {row["player"]: row for row in ranked}
        assert by_name["Breakout RB"]["marginal_points"] > by_name["Solid WR"]["marginal_points"]

    async def test_top_target_is_the_rb(self, league_config, league_state):
        result = await registry.invoke("recommend_waivers", league_state, {"limit": 4})
        assert "Breakout RB" in result.summary

    async def test_suggests_a_faab_bid(self, league_config, league_state):
        result = await registry.invoke("recommend_waivers", league_state, {"limit": 3})
        top = result.recommendations[0]
        assert top.detail["suggested_bid"] >= 1
        assert "$" in top.action

    async def test_bid_never_exceeds_half_the_budget(self, league_config, league_state):
        result = await registry.invoke("recommend_waivers", league_state, {"limit": 6})
        budget = result.detail["faab_remaining"]
        for rec in result.recommendations:
            assert rec.detail["suggested_bid"] <= budget * 0.5 + 1

    async def test_identifies_a_drop_candidate(self, league_config, league_state):
        result = await registry.invoke("recommend_waivers", league_state, {"limit": 3})
        assert result.detail["drop_candidate"] is not None

    async def test_never_drops_an_optimal_starter(self, league_config, league_state):
        result = await registry.invoke("recommend_waivers", league_state, {"limit": 3})
        drop = result.detail["drop_candidate"]
        # Bijan and Lamb are certain starters.
        assert drop not in {"Bijan Robinson", "CeeDee Lamb", "Josh Allen"}

    async def test_position_filter(self, league_config, league_state):
        result = await registry.invoke(
            "recommend_waivers", league_state, {"limit": 5, "position": "RB"}
        )
        assert all(row["position"] == "RB" for row in result.detail["ranked"])

    async def test_empty_free_agent_pool(self, league_config, league_state):
        league_state.free_agents = []
        result = await registry.invoke("recommend_waivers", league_state, {})
        assert result.warnings


class TestAnalyzeOpponent:
    async def test_reports_projections_and_win_probability(
        self, league_config, league_state
    ):
        result = await registry.invoke("analyze_opponent", league_state, {})
        assert result.detail["opponent"]["name"] == "Rival Squad"
        assert 0.0 <= result.detail["win_probability"] <= 1.0
        assert result.detail["their_likely_lineup"]

    async def test_gives_a_strategic_recommendation(self, league_config, league_state):
        result = await registry.invoke("analyze_opponent", league_state, {})
        assert result.recommendations
        assert result.recommendations[0].reasoning

    async def test_underdog_advises_variance(self, league_config, league_state):
        """A large projected deficit must push toward ceiling."""
        opponent = league_state.team("nfl.l.123456.t.2")
        for player in opponent.players:
            if player.projection:
                player.projection.mean *= 3
                player.projection.ceiling *= 3
                player.projection.floor *= 3

        result = await registry.invoke("analyze_opponent", league_state, {})
        text = " ".join(
            r.headline + r.action + r.reasoning for r in result.recommendations
        ).lower()
        assert "underdog" in text or "ceiling" in text or "variance" in text

    async def test_position_comparison_present(self, league_config, league_state):
        result = await registry.invoke("analyze_opponent", league_state, {})
        comparison = result.detail["strength_by_position"]
        assert "RB" in comparison
        assert "edge" in comparison["RB"]

    async def test_no_matchup_handled(self, league_config, league_state):
        league_state.matchups = []
        result = await registry.invoke("analyze_opponent", league_state, {})
        assert result.warnings


class TestSeasonOutlook:
    async def test_reports_standing_and_phase(self, league_config, league_state):
        result = await registry.invoke("season_outlook", league_state, {})
        assert result.detail["outlook"]["available"]
        assert result.detail["phase"] in {
            "PRESEASON", "EARLY", "MID", "PLAYOFF_PUSH", "PLAYOFFS", "OFFSEASON"
        }

    async def test_week_nine_is_mid_season(self, league_config, league_state):
        result = await registry.invoke("season_outlook", league_state, {})
        assert result.detail["phase"] == "MID"

    async def test_reports_roster_strengths(self, league_config, league_state):
        result = await registry.invoke("season_outlook", league_state, {})
        strengths = result.detail["roster_strengths"]
        assert "RB" in strengths
        assert "starter_points" in strengths["RB"]

    async def test_flags_thin_positions(self, league_config, league_state):
        """One QB against a required QB slot is thin, and should be surfaced."""
        result = await registry.invoke("season_outlook", league_state, {})
        assert result.detail["roster_strengths"]["QB"]["thin"] is True

    async def test_outlook_states_its_basis(self, league_config, league_state):
        """It must not imply more rigor than it has."""
        result = await registry.invoke("season_outlook", league_state, {})
        assert "not a simulated" in result.detail["outlook"]["basis"]


class TestExploreTrades:
    async def test_returns_ideas_or_says_none(self, league_config, league_state):
        result = await registry.invoke("explore_trades", league_state, {"limit": 3})
        assert result.summary
        for rec in result.recommendations:
            assert rec.detail["my_gain"] > 0
            assert rec.detail["their_gain"] > 0

    async def test_discloses_its_limitations(self, league_config, league_state):
        """An experimental tool should say what it does not do."""
        result = await registry.invoke("explore_trades", league_state, {"limit": 2})
        assert any("acceptance likelihood" in w.lower() for w in result.warnings)

    async def test_respects_the_deadline(self, league_config, league_state):
        league_state.current_week = 13  # past the week-12 deadline
        result = await registry.invoke("explore_trades", league_state, {})
        assert "deadline" in result.summary.lower()
        assert not result.recommendations


class TestLeagueSnapshot:
    async def test_returns_full_state(self, league_config, league_state):
        result = await registry.invoke("league_snapshot", league_state, {})
        assert len(result.detail["teams"]) == 2
        assert result.detail["week"] == 9
        assert result.detail["providers_used"] == ["yahoo"]


class TestAllToolsAreRobust:
    """Smoke tests over every registered tool, so a new tool cannot regress these."""

    @pytest.mark.parametrize("tool_name", [s.name for s in registry.all()])
    async def test_returns_a_valid_result(self, league_config, league_state, tool_name):
        params = (
            {"players": ["CeeDee Lamb", "Jaylen Waddle"]}
            if tool_name == "compare_players"
            else {}
        )
        result = await registry.invoke(tool_name, league_state, params)
        assert isinstance(result, ToolResult)
        assert result.tool == tool_name
        assert result.summary

    @pytest.mark.parametrize("tool_name", [s.name for s in registry.all()])
    async def test_survives_an_empty_league(self, league_config, tool_name):
        """A tool must degrade rather than crash on empty state."""
        from ff_agent.models import LeagueState

        empty = LeagueState(league_key="nfl.l.1", current_week=1, season=2026)
        params = {"players": ["a", "b"]} if tool_name == "compare_players" else {}
        result = await registry.invoke(tool_name, empty, params)
        assert isinstance(result, ToolResult)

    @pytest.mark.parametrize("tool_name", [s.name for s in registry.all()])
    async def test_result_is_json_serializable(self, league_config, league_state, tool_name):
        """Tool output crosses a Flyte boundary and goes to the LLM as JSON."""
        params = (
            {"players": ["CeeDee Lamb", "Jaylen Waddle"]}
            if tool_name == "compare_players"
            else {}
        )
        result = await registry.invoke(tool_name, league_state, params)
        assert result.model_dump_json()
