"""Config layering tests.

`config/league.yaml` is committed to a public repo, so the identifying values
(league id, team key, team name) are placeholders there and come from the
environment or a gitignored local file instead.

Two things must hold, and both are easy to break silently:

* the committed file alone must *refuse* to load, rather than quietly running
  against a placeholder league;
* the environment layer must win, because that is the only layer available
  inside a container.
"""

from __future__ import annotations

import pytest

from ff_agent.config import LeagueConfig, reset_caches

IDENTITY_VARS = ("FF_LEAGUE_ID", "FF_MY_TEAM_KEY", "FF_MY_TEAM_NAME", "FF_GAME_KEY")


@pytest.fixture
def committed_config(tmp_path, monkeypatch):
    """A copy of the committed config, with its placeholders intact."""
    import shutil
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / "config" / "league.yaml"
    dst = tmp_path / "league.yaml"
    shutil.copy(src, dst)
    for var in IDENTITY_VARS:
        monkeypatch.delenv(var, raising=False)
    reset_caches()
    yield dst
    reset_caches()


class TestCommittedFileHasNoRealValues:
    def test_league_yaml_ships_a_placeholder(self):
        """Guards against re-committing a real league id."""
        from pathlib import Path

        text = (Path(__file__).resolve().parent.parent / "config" / "league.yaml").read_text()
        assert 'league_id: "REPLACE_ME"' in text, (
            "config/league.yaml must ship a placeholder league_id — this file is public"
        )

    def test_placeholder_alone_refuses_to_load(self, committed_config):
        with pytest.raises(Exception, match="FF_LEAGUE_ID"):
            LeagueConfig.load(committed_config)


class TestEnvironmentLayer:
    def test_env_supplies_the_identity(self, committed_config, monkeypatch):
        monkeypatch.setenv("FF_LEAGUE_ID", "987654")
        monkeypatch.setenv("FF_MY_TEAM_NAME", "Test Squad")
        cfg = LeagueConfig.load(committed_config)
        assert cfg.league.league_id == "987654"
        assert cfg.league.league_key == "nfl.l.987654"
        assert cfg.league.my_team_name == "Test Squad"

    def test_blank_env_does_not_override(self, committed_config, monkeypatch):
        """An exported-but-empty var must not shadow a real value from a file."""
        (committed_config.with_name("league.local.yaml")).write_text(
            'league:\n  league_id: "111111"\n  my_team_name: "Local"\n'
        )
        monkeypatch.setenv("FF_LEAGUE_ID", "   ")
        cfg = LeagueConfig.load(committed_config)
        assert cfg.league.league_id == "111111"

    def test_game_key_is_overridable(self, committed_config, monkeypatch):
        monkeypatch.setenv("FF_LEAGUE_ID", "5")
        monkeypatch.setenv("FF_MY_TEAM_NAME", "T")
        monkeypatch.setenv("FF_GAME_KEY", "449")
        assert LeagueConfig.load(committed_config).league.league_key == "449.l.5"


class TestLocalFileLayer:
    def test_local_file_supplies_the_identity(self, committed_config):
        committed_config.with_name("league.local.yaml").write_text(
            'league:\n  league_id: "111111"\n  my_team_name: "From Local"\n'
        )
        cfg = LeagueConfig.load(committed_config)
        assert cfg.league.league_id == "111111"

    def test_env_beats_local_file(self, committed_config, monkeypatch):
        """The container has no local file, so env must be the strongest layer."""
        committed_config.with_name("league.local.yaml").write_text(
            'league:\n  league_id: "111111"\n  my_team_name: "From Local"\n'
        )
        monkeypatch.setenv("FF_LEAGUE_ID", "987654")
        assert LeagueConfig.load(committed_config).league.league_id == "987654"

    def test_partial_local_file_keeps_the_rest(self, committed_config, monkeypatch):
        """A local file overriding one key must not wipe scoring or roster."""
        monkeypatch.setenv("FF_LEAGUE_ID", "5")
        monkeypatch.setenv("FF_MY_TEAM_NAME", "T")
        committed_config.with_name("league.local.yaml").write_text(
            'league:\n  my_team_key: "nfl.l.5.t.2"\n'
        )
        cfg = LeagueConfig.load(committed_config)
        assert cfg.league.my_team_key == "nfl.l.5.t.2"
        assert cfg.scoring.ppr == 0.5
        assert len(cfg.roster.starter_slots) == 9
        assert cfg.season.playoff_start_week == 15


class TestDeepMerge:
    def test_nested_override_preserves_siblings(self):
        from ff_agent.config import _deep_merge

        base = {"a": {"x": 1, "y": 2}, "b": 3}
        assert _deep_merge(base, {"a": {"y": 99}}) == {"a": {"x": 1, "y": 99}, "b": 3}

    def test_does_not_mutate_the_base(self):
        from ff_agent.config import _deep_merge

        base = {"a": {"x": 1}}
        _deep_merge(base, {"a": {"x": 2}})
        assert base == {"a": {"x": 1}}


class TestDotEnvIsActuallyRead:
    """`.env` is not loaded into os.environ by anything.

    The first version of this layering used `os.getenv`, which meant a value set
    in `.env` worked in a container (real env vars) and silently did nothing
    locally. Sourcing it through pydantic-settings — the same mechanism the
    credentials use — is what makes the two environments behave alike.
    """

    def test_identity_env_model_reads_the_dotenv_file(self, tmp_path, monkeypatch):
        from ff_agent.config import LeagueIdentityEnv

        env_file = tmp_path / ".env"
        env_file.write_text("FF_LEAGUE_ID=246810\nFF_MY_TEAM_NAME=Dotenv Team\n")
        # Point the model at this temp .env instead of the repo's (which the
        # autouse fixture has already detached).
        config = {**LeagueIdentityEnv.model_config, "env_file": env_file}
        monkeypatch.setattr(LeagueIdentityEnv, "model_config", config)

        overrides = LeagueIdentityEnv().as_overrides()
        assert overrides["league_id"] == "246810"
        assert overrides["my_team_name"] == "Dotenv Team"

    def test_unset_fields_are_omitted(self, monkeypatch):
        """Blank/absent values must not shadow a lower layer."""
        from ff_agent.config import LeagueIdentityEnv

        for var in IDENTITY_VARS:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("FF_LEAGUE_ID", "  ")
        assert "league_id" not in LeagueIdentityEnv().as_overrides()


class TestDemoNeedsNoLeagueIdentity:
    """Demo mode exists for the case where nothing is configured yet.

    Making it require FF_LEAGUE_ID defeated its entire purpose — it broke the
    moment the committed config became a placeholder.
    """

    def test_demo_config_loads_with_no_identity_configured(self, monkeypatch):
        from ff_agent.data.demo import demo_config

        for var in IDENTITY_VARS:
            monkeypatch.delenv(var, raising=False)
        cfg = demo_config()
        assert cfg.league.league_id == "000000"

    def test_demo_keeps_the_real_scoring_rules(self, monkeypatch):
        """The point of reading the YAML at all: the demo reflects your league."""
        from ff_agent.data.demo import demo_config

        cfg = demo_config()
        assert len(cfg.roster.starter_slots) == 9
        assert cfg.scoring.ppr == 0.5

    def test_demo_state_builds_with_nothing_configured(self, monkeypatch):
        from ff_agent.data.demo import build_demo_state

        for var in IDENTITY_VARS:
            monkeypatch.delenv(var, raising=False)
        state = build_demo_state(week=9)
        assert state.my_team is not None
        assert len(state.teams) == 10


class TestExplicitOverrides:
    def test_overrides_win_over_everything(self, committed_config, monkeypatch):
        monkeypatch.setenv("FF_LEAGUE_ID", "987654")
        cfg = LeagueConfig.load(
            committed_config,
            overrides={"league": {"league_id": "555", "my_team_name": "Override"}},
        )
        assert cfg.league.league_id == "555"
