"""The read-only guarantee is the one property that must never regress.

If any of these fail, the agent can mutate league state and the core promise of
the project is broken.
"""

from __future__ import annotations

import pytest

from ff_agent.safety import (
    FORBIDDEN_INTENTS,
    ReadOnlyViolation,
    assert_intent_allowed,
    assert_read_only,
)


class TestReadOnlyRequests:
    def test_get_is_allowed(self):
        assert_read_only("GET", "https://fantasysports.yahooapis.com/fantasy/v2/league/x")

    @pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
    def test_mutating_methods_are_refused(self, method):
        with pytest.raises(ReadOnlyViolation):
            assert_read_only(method, "https://fantasysports.yahooapis.com/fantasy/v2/league/x")

    def test_lowercase_method_still_refused(self):
        """Case must not be a bypass."""
        with pytest.raises(ReadOnlyViolation):
            assert_read_only("post", "https://example.com/roster")

    def test_put_to_roster_is_refused(self):
        """PUT /roster is Yahoo's set-lineup endpoint — the exact thing to block."""
        with pytest.raises(ReadOnlyViolation):
            assert_read_only(
                "PUT",
                "https://fantasysports.yahooapis.com/fantasy/v2/team/nfl.l.1.t.1/roster",
            )

    def test_post_to_transactions_is_refused(self):
        with pytest.raises(ReadOnlyViolation):
            assert_read_only(
                "POST",
                "https://fantasysports.yahooapis.com/fantasy/v2/league/nfl.l.1/transactions",
            )

    def test_get_on_a_write_path_is_allowed(self):
        """Reading transaction history is legitimate and must keep working."""
        assert_read_only(
            "GET",
            "https://fantasysports.yahooapis.com/fantasy/v2/league/nfl.l.1/transactions",
        )


class TestForbiddenIntents:
    @pytest.mark.parametrize(
        "intent",
        ["set_lineup", "add_player", "drop_player", "accept_trade", "spend_faab",
         "draft_player", "update_settings"],
    )
    def test_write_intents_refused(self, intent):
        with pytest.raises(ReadOnlyViolation):
            assert_intent_allowed(intent)

    @pytest.mark.parametrize(
        "intent",
        ["recommend_lineup", "compare_players", "recommend_waivers", "explore_trades",
         "analyze_opponent", "season_outlook"],
    )
    def test_advisory_intents_allowed(self, intent):
        assert_intent_allowed(intent)

    def test_forbidden_set_covers_every_spec_constraint(self):
        """The spec's explicit prohibitions must each map to a blocked intent."""
        for required in (
            "set_lineup", "add_player", "drop_player", "accept_trade",
            "reject_trade", "spend_faab", "draft_player", "update_settings",
        ):
            assert required in FORBIDDEN_INTENTS


class TestRegistryEnforcement:
    def test_no_registered_tool_implies_a_write(self):
        """Every tool in the registry must be advisory."""
        from ff_agent.tools import registry

        for spec in registry.all():
            assert_intent_allowed(spec.name)  # raises if it implies a write

    async def test_invoking_a_write_tool_fails(self, league_state):
        from ff_agent.tools import registry

        with pytest.raises(ReadOnlyViolation):
            await registry.invoke("set_lineup", league_state, {})

    def test_yahoo_client_only_exposes_reads(self):
        """No method on the client should issue a non-GET request."""
        import inspect

        from ff_agent.data.yahoo.client import YahooClient

        source = inspect.getsource(YahooClient)
        for verb in (".post(", ".put(", ".delete(", ".patch("):
            assert verb not in source, f"YahooClient contains {verb}"
