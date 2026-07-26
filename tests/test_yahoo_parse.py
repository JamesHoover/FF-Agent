"""Yahoo JSON parsing tests.

Yahoo's response shape is the most fragile part of this project, and it cannot be
exercised without credentials — so these tests pin the shape using payloads
structured exactly like the real API's (index-keyed collections, lists of
single-key dicts).

If Yahoo changes something and the sync starts returning empty rosters, these
are the tests that should tell you where.
"""

from __future__ import annotations

from ff_agent.data.identity import normalize_name, normalize_team
from ff_agent.data.yahoo import parse
from ff_agent.models import InjuryStatus, Position


class TestTraversalPrimitives:
    def test_flatten_scalars_merges_a_list_of_dicts(self):
        node = [{"a": 1}, {"b": 2}, {"c": {"d": 3}}]
        assert parse.flatten_scalars(node) == {"a": 1, "b": 2, "d": 3}

    def test_flatten_scalars_prefers_the_shallowest_value(self):
        """Yahoo repeats key names at different depths; outermost should win."""
        node = {"position": "QB", "nested": {"position": "BN"}}
        assert parse.flatten_scalars(node)["position"] == "QB"

    def test_flatten_scalars_skips_count(self):
        assert "count" not in parse.flatten_scalars({"count": 5, "name": "x"})

    def test_iter_collection_unwraps_index_keyed_dicts(self):
        node = {"players": {"0": {"player": "a"}, "1": {"player": "b"}, "count": 2}}
        assert parse.iter_collection(node, "players") == ["a", "b"]

    def test_iter_collection_sorts_numerically(self):
        """String keys must not sort '10' before '2'."""
        node = {
            "teams": {str(i): {"team": f"t{i}"} for i in range(12)} | {"count": 12}
        }
        assert parse.iter_collection(node, "teams") == [f"t{i}" for i in range(12)]

    def test_iter_collection_on_a_plain_list(self):
        node = {"players": [{"player": "a"}, {"player": "b"}]}
        assert parse.iter_collection(node, "players") == ["a", "b"]

    def test_iter_collection_missing_key(self):
        assert parse.iter_collection({"other": 1}, "players") == []

    def test_subtree_finds_nested_keys(self):
        node = {"a": {"b": [{"c": {"target": 42}}]}}
        assert parse.subtree(node, "target") == 42

    def test_subtree_missing_returns_none(self):
        assert parse.subtree({"a": 1}, "nope") is None


class TestPlayerParsing:
    #: Structured exactly like Yahoo's: a list whose first element is a list of
    #: single-key dicts, followed by sibling dicts.
    PLAYER_NODE = [
        [
            {"player_key": "449.p.30977"},
            {"player_id": "30977"},
            {
                "name": {
                    "full": "Josh Allen",
                    "first": "Josh",
                    "last": "Allen",
                    "ascii_first": "Josh",
                    "ascii_last": "Allen",
                }
            },
            {"editorial_team_abbr": "Buf"},
            {"bye_weeks": {"week": "12"}},
            {"display_position": "QB"},
            {"primary_position": "QB"},
            {"eligible_positions": [{"position": "QB"}]},
            {"percent_owned": "99"},
        ],
        {"selected_position": [{"coverage_type": "week"}, {"position": "QB"}]},
    ]

    def test_parses_core_fields(self):
        player = parse.parse_player(self.PLAYER_NODE)
        assert player is not None
        assert player.name == "Josh Allen"
        assert player.id.yahoo_id == "30977"
        assert player.position is Position.QB
        assert player.nfl_team == "BUF"
        assert player.bye_week == 12

    def test_normalizes_name(self):
        player = parse.parse_player(self.PLAYER_NODE)
        assert player.id.normalized_name == "josh allen"

    def test_position_comes_from_primary_not_selected(self):
        """A benched QB is still a QB.

        `selected_position` is where he is; `primary_position` is what he is. Using
        the wrong one makes every benched player position 'BN'.
        """
        node = [
            [
                {"player_id": "1"},
                {"name": {"full": "Benched Guy"}},
                {"primary_position": "WR"},
            ],
            {"selected_position": [{"position": "BN"}]},
        ]
        assert parse.parse_player(node).position is Position.WR

    def test_missing_name_returns_none(self):
        assert parse.parse_player([[{"player_id": "1"}]]) is None

    def test_missing_optional_fields_do_not_raise(self):
        node = [[{"player_id": "9"}, {"name": {"full": "Sparse Guy"}}]]
        player = parse.parse_player(node)
        assert player is not None
        assert player.nfl_team is None
        assert player.bye_week is None
        assert player.injury_status is InjuryStatus.HEALTHY

    def test_parses_injury_status(self):
        node = [
            [
                {"player_id": "2"},
                {"name": {"full": "Hurt Guy"}},
                {"primary_position": "RB"},
                {"status": "Q"},
                {"status_full": "Questionable"},
                {"injury_note": "Ankle"},
            ]
        ]
        player = parse.parse_player(node)
        assert player.injury_status is InjuryStatus.QUESTIONABLE
        assert player.injury_note == "Ankle"

    def test_dst_maps_to_def(self):
        node = [[{"player_id": "3"}, {"name": {"full": "Ravens"}}, {"primary_position": "DST"}]]
        assert parse.parse_player(node).position is Position.DEF

    def test_unknown_position_does_not_drop_the_player(self):
        node = [[{"player_id": "4"}, {"name": {"full": "Odd Guy"}}, {"primary_position": "XX"}]]
        player = parse.parse_player(node)
        assert player is not None
        assert player.position is Position.UNKNOWN


class TestInjuryStatusMapping:
    def test_known_codes(self):
        assert parse.parse_injury_status("O") is InjuryStatus.OUT
        assert parse.parse_injury_status("IR") is InjuryStatus.IR
        assert parse.parse_injury_status("D") is InjuryStatus.DOUBTFUL
        assert parse.parse_injury_status("SUSP") is InjuryStatus.SUSPENDED

    def test_ir_variants(self):
        assert parse.parse_injury_status("IR-R") is InjuryStatus.IR
        assert parse.parse_injury_status("IR-NR") is InjuryStatus.IR

    def test_empty_is_healthy(self):
        assert parse.parse_injury_status(None) is InjuryStatus.HEALTHY
        assert parse.parse_injury_status("") is InjuryStatus.HEALTHY

    def test_unknown_code_falls_back_to_healthy(self):
        """An unrecognized code must not crash the sync."""
        assert parse.parse_injury_status("ZZZ") is InjuryStatus.HEALTHY

    def test_playable_statuses(self):
        assert InjuryStatus.QUESTIONABLE.is_playable
        assert not InjuryStatus.OUT.is_playable
        assert not InjuryStatus.IR.is_playable


class TestRosterParsing:
    def test_preserves_slot_assignment(self):
        payload = {
            "players": {
                "0": {
                    "player": [
                        [{"player_id": "1"}, {"name": {"full": "Starter QB"}},
                         {"primary_position": "QB"}],
                        {"selected_position": [{"position": "QB"}]},
                    ]
                },
                "1": {
                    "player": [
                        [{"player_id": "2"}, {"name": {"full": "Bench WR"}},
                         {"primary_position": "WR"}],
                        {"selected_position": [{"position": "BN"}]},
                    ]
                },
                "count": 2,
            }
        }
        slots = parse.parse_roster(payload)
        assert len(slots) == 2
        assert slots[0].slot == "QB"
        assert slots[0].is_starting
        assert slots[1].slot == "BN"
        assert not slots[1].is_starting

    def test_missing_selected_position_defaults_to_bench(self):
        payload = {
            "players": {
                "0": {
                    "player": [
                        [{"player_id": "1"}, {"name": {"full": "Someone"}},
                         {"primary_position": "TE"}]
                    ]
                },
                "count": 1,
            }
        }
        assert parse.parse_roster(payload)[0].slot == "BN"


class TestMatchupParsing:
    def test_creates_two_matchups_per_pairing(self):
        """One head-to-head produces a row for each team, so lookup works either way."""
        payload = {
            "matchups": {
                "0": {
                    "matchup": {
                        "week": "9",
                        "is_playoffs": "0",
                        "teams": {
                            "0": {
                                "team": [
                                    [{"team_key": "nfl.l.1.t.1"}, {"name": "A"}],
                                    {"team_points": {"total": "95.5"}},
                                    {"team_projected_points": {"total": "110.2"}},
                                ]
                            },
                            "1": {
                                "team": [
                                    [{"team_key": "nfl.l.1.t.2"}, {"name": "B"}],
                                    {"team_points": {"total": "88.1"}},
                                    {"team_projected_points": {"total": "105.0"}},
                                ]
                            },
                            "count": 2,
                        },
                    }
                },
                "count": 1,
            }
        }
        matchups = parse.parse_matchups(payload, week=9)
        assert len(matchups) == 2

        a = next(m for m in matchups if m.team_key == "nfl.l.1.t.1")
        assert a.opponent_team_key == "nfl.l.1.t.2"
        assert a.projected_points == 110.2
        assert a.actual_points == 95.5
        assert a.opponent_projected_points == 105.0

    def test_incomplete_matchup_is_skipped(self):
        payload = {"matchups": {"0": {"matchup": {"teams": {"count": 0}}}, "count": 1}}
        assert parse.parse_matchups(payload, week=1) == []


class TestLeagueMetadata:
    def test_parses_week_and_season(self):
        payload = {
            "fantasy_content": {
                "league": [
                    {
                        "league_key": "449.l.123",
                        "name": "My League",
                        "season": "2026",
                        "current_week": "9",
                        "num_teams": "12",
                        "scoring_type": "head",
                    }
                ]
            }
        }
        metadata = parse.parse_league_metadata(payload)
        assert metadata["current_week"] == 9
        assert metadata["season"] == 2026
        assert metadata["num_teams"] == 12
        assert metadata["name"] == "My League"

    def test_defaults_week_to_one(self):
        assert parse.parse_league_metadata({"fantasy_content": {}})["current_week"] == 1


class TestIdentityNormalization:
    def test_strips_generational_suffix(self):
        assert normalize_name("Marvin Harrison Jr.") == "marvin harrison"
        assert normalize_name("Odell Beckham Jr") == "odell beckham"
        assert normalize_name("Robert Griffin III") == "robert griffin"

    def test_strips_punctuation(self):
        assert normalize_name("D'Andre Swift") == "dandre swift"
        assert normalize_name("Ja'Marr Chase") == "jamarr chase"

    def test_strips_accents(self):
        assert normalize_name("Nuñez") == "nunez"

    def test_case_insensitive(self):
        assert normalize_name("JOSH ALLEN") == normalize_name("josh allen")

    def test_does_not_strip_a_mid_name_suffix_token(self):
        """'Sr' in the middle of a name is part of it, not a suffix."""
        assert normalize_name("Vic Sr Fangio") == "vic sr fangio"

    def test_empty_input(self):
        assert normalize_name("") == ""

    def test_team_abbreviation_aliases(self):
        assert normalize_team("JAC") == "JAX"
        assert normalize_team("WSH") == "WAS"
        assert normalize_team("LAR") == "LA"
        assert normalize_team("Buf") == "BUF"

    def test_team_abbreviation_passthrough(self):
        assert normalize_team("KC") == "KC"
        assert normalize_team(None) is None
