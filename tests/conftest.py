"""Test fixtures.

The important one is `league_state`: a complete `LeagueState` built in memory.
Because tools receive state rather than fetching it, every tool is testable
against this with no network and no credentials — which is the property that
keeps this codebase maintainable as tools are added mid-season.
"""

from __future__ import annotations

import pytest

from ff_agent.config import LeagueConfig
from ff_agent.data.identity import normalize_name
from ff_agent.models import (
    FantasyTeam,
    InjuryStatus,
    LeagueState,
    Matchup,
    Player,
    PlayerId,
    Position,
    Projection,
    RosterSlot,
    UsageMetrics,
)

LEAGUE_YAML = """
league:
  game_key: nfl
  league_id: "123456"
  my_team_key: "nfl.l.123456.t.1"
  my_team_name: "Test Team"
season:
  year: 2026
  regular_season_weeks: 14
  playoff_start_week: 15
  championship_week: 17
  trade_deadline_week: 12
roster:
  starters:
    QB: 1
    RB: 2
    WR: 2
    TE: 1
    "W/R/T": 1
    K: 1
    DEF: 1
  bench: 6
  ir: 2
  flex_eligibility:
    "W/R/T": [RB, WR, TE]
scoring:
  receiving:
    reception: 0.5
  defense:
    points_allowed:
      - { max_points: 0, points: 10.0 }
      - { max_points: 6, points: 7.0 }
      - { max_points: 13, points: 4.0 }
      - { max_points: 20, points: 1.0 }
      - { max_points: 27, points: 0.0 }
      - { max_points: 34, points: -1.0 }
      - { max_points: 999, points: -4.0 }
waivers:
  type: faab
  faab_budget: 100
providers:
  nflverse:
    enabled: false
  sleeper:
    enabled: false
  odds:
    enabled: false
  weather:
    enabled: false
"""


@pytest.fixture(autouse=True)
def _isolate_from_real_dotenv(monkeypatch):
    """Stop the developer's real `.env` from leaking into tests.

    `LeagueIdentityEnv` and `Secrets` read `REPO_ROOT/.env` through
    pydantic-settings, so without this a machine with `FF_LEAGUE_ID` set would
    silently override the fixture league id — and the suite would pass or fail
    depending on whose laptop it ran on. Clearing the env vars alone is not
    enough; the file itself has to be detached.
    """
    from ff_agent.config import LeagueIdentityEnv, Secrets

    for model in (LeagueIdentityEnv, Secrets):
        monkeypatch.setattr(
            model, "model_config", {**model.model_config, "env_file": None}
        )
    for var in ("FF_LEAGUE_ID", "FF_MY_TEAM_KEY", "FF_MY_TEAM_NAME", "FF_GAME_KEY"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def league_config(tmp_path, monkeypatch) -> LeagueConfig:
    """A config with every external provider disabled."""
    path = tmp_path / "league.yaml"
    path.write_text(LEAGUE_YAML)
    monkeypatch.setenv("FF_LEAGUE_CONFIG", str(path))
    monkeypatch.setenv("FF_CACHE_DIR", str(tmp_path / "cache"))

    from ff_agent.config import reset_caches

    reset_caches()
    config = LeagueConfig.load(path)
    yield config
    reset_caches()


#: Games played in the fixture season-to-date. Used to back-derive season_points
#: from a desired per-game projection.
FIXTURE_GAMES_PLAYED = 8


def make_player(
    name: str,
    position: Position,
    *,
    projected: float = 10.0,
    floor: float | None = None,
    ceiling: float | None = None,
    team: str = "KC",
    status: InjuryStatus = InjuryStatus.HEALTHY,
    bye_week: int | None = None,
    target_share: float | None = None,
    percent_owned: float | None = None,
    season_points: float | None = None,
) -> Player:
    """Build a projected player. Defaults give a plausible mid-tier starter.

    `season_points` is derived from `projected` unless given explicitly. That
    matters more than it looks: the tools call `project_roster`, which *recomputes*
    `Player.projection` from season pace and overwrites whatever was set here. A
    fixture that sets only `projection` therefore has it silently discarded, and
    every player at a position collapses to the same replacement-level number —
    which makes lineup assertions pass for the wrong reason. Deriving
    `season_points` so the projection layer reproduces `projected` keeps the
    fixture's intent intact through that recomputation.
    """
    return Player(
        id=PlayerId(
            yahoo_id=str(abs(hash(name)) % 100000),
            full_name=name,
            normalized_name=normalize_name(name),
        ),
        position=position,
        nfl_team=team,
        bye_week=bye_week,
        injury_status=status,
        percent_owned=percent_owned,
        games_played=FIXTURE_GAMES_PLAYED,
        season_points=(
            season_points
            if season_points is not None
            else projected * FIXTURE_GAMES_PLAYED
        ),
        projection=Projection(
            mean=projected,
            floor=floor if floor is not None else projected * 0.6,
            ceiling=ceiling if ceiling is not None else projected * 1.5,
            std_dev=projected * 0.35,
            source="test",
        ),
        usage=UsageMetrics(target_share=target_share, weeks_sampled=3 if target_share else 0),
    )


@pytest.fixture
def my_team() -> FantasyTeam:
    """A roster with a clear suboptimal start, for lineup tests.

    Backup RB (Kyren Williams, 14.0) outprojects starting RB2 (Zach Charbonnet,
    6.0), so the optimizer must find that swap.
    """
    roster = [
        RosterSlot(slot="QB", player=make_player("Josh Allen", Position.QB, projected=22.0)),
        RosterSlot(slot="RB", player=make_player("Bijan Robinson", Position.RB, projected=18.0)),
        RosterSlot(slot="RB", player=make_player("Zach Charbonnet", Position.RB, projected=6.0)),
        RosterSlot(
            slot="WR",
            player=make_player("CeeDee Lamb", Position.WR, projected=16.0, target_share=0.28),
        ),
        RosterSlot(
            slot="WR",
            player=make_player("Jaylen Waddle", Position.WR, projected=11.0, target_share=0.21),
        ),
        RosterSlot(slot="TE", player=make_player("Trey McBride", Position.TE, projected=12.0)),
        RosterSlot(slot="W/R/T", player=make_player("Chris Olave", Position.WR, projected=10.0)),
        RosterSlot(slot="K", player=make_player("Harrison Butker", Position.K, projected=8.0)),
        RosterSlot(
            slot="DEF",
            player=make_player("Ravens", Position.DEF, projected=7.0, team="BAL"),
        ),
        # The bench player who should be starting.
        RosterSlot(slot="BN", player=make_player("Kyren Williams", Position.RB, projected=14.0)),
        RosterSlot(slot="BN", player=make_player("Jerry Jeudy", Position.WR, projected=8.0)),
        RosterSlot(
            slot="BN",
            player=make_player("Injured Guy", Position.WR, projected=13.0, status=InjuryStatus.OUT),
        ),
        # Projected just above Olave so he wins the flex slot in week 9 — which is
        # what `test_bye_player_startable_other_weeks` checks — while leaving the
        # flex weak enough that a 13.5 free-agent RB is a real upgrade. Raising
        # this makes the roster deep at RB and silently invalidates the waiver
        # tests, so the two numbers are coupled on purpose.
        RosterSlot(
            slot="BN",
            player=make_player("Bye Guy", Position.RB, projected=10.5, bye_week=5),
        ),
    ]
    return FantasyTeam(
        team_key="nfl.l.123456.t.1",
        name="Test Team",
        manager="Me",
        is_mine=True,
        roster=roster,
        wins=5,
        losses=3,
        points_for=980.5,
        points_against=910.2,
        standing=3,
        faab_remaining=64,
    )


@pytest.fixture
def opponent_team() -> FantasyTeam:
    roster = [
        RosterSlot(slot="QB", player=make_player("Patrick Mahomes", Position.QB, projected=20.0)),
        RosterSlot(slot="RB", player=make_player("Saquon Barkley", Position.RB, projected=17.0)),
        RosterSlot(slot="RB", player=make_player("James Cook", Position.RB, projected=12.0)),
        RosterSlot(slot="WR", player=make_player("Tyreek Hill", Position.WR, projected=15.0)),
        RosterSlot(slot="WR", player=make_player("Mike Evans", Position.WR, projected=12.0)),
        RosterSlot(slot="TE", player=make_player("Mark Andrews", Position.TE, projected=10.0)),
        RosterSlot(slot="W/R/T", player=make_player("Rome Odunze", Position.WR, projected=9.0)),
        RosterSlot(slot="K", player=make_player("Jake Elliott", Position.K, projected=8.0)),
        RosterSlot(
            slot="DEF",
            player=make_player("Steelers", Position.DEF, projected=8.0, team="PIT"),
        ),
        RosterSlot(
            slot="BN",
            player=make_player("Questionable Guy", Position.WR, projected=11.0,
                               status=InjuryStatus.QUESTIONABLE),
        ),
    ]
    return FantasyTeam(
        team_key="nfl.l.123456.t.2",
        name="Rival Squad",
        manager="Them",
        roster=roster,
        wins=6,
        losses=2,
        points_for=1020.0,
        points_against=890.0,
        standing=1,
        faab_remaining=30,
    )


@pytest.fixture
def free_agents() -> list[Player]:
    return [
        # Clearly better than Charbonnet — should top the waiver ranking.
        make_player("Breakout RB", Position.RB, projected=13.5, percent_owned=22.0,
                    target_share=None, team="ARI"),
        # Good player, but WR is already deep — low marginal value.
        make_player("Solid WR", Position.WR, projected=9.5, percent_owned=45.0, team="NYJ"),
        # Stash: low projection, high ceiling.
        make_player("Upside Stash", Position.RB, projected=3.0, ceiling=16.0,
                    percent_owned=4.0, team="LV"),
        make_player("Streaming DEF", Position.DEF, projected=8.5, percent_owned=15.0, team="DEN"),
    ]


@pytest.fixture
def league_state(my_team, opponent_team, free_agents) -> LeagueState:
    return LeagueState(
        league_key="nfl.l.123456",
        league_name="Test League",
        current_week=9,
        season=2026,
        teams=[my_team, opponent_team],
        free_agents=free_agents,
        matchups=[
            Matchup(
                week=9,
                team_key="nfl.l.123456.t.1",
                opponent_team_key="nfl.l.123456.t.2",
                projected_points=110.0,
                opponent_projected_points=111.0,
            ),
            Matchup(
                week=9,
                team_key="nfl.l.123456.t.2",
                opponent_team_key="nfl.l.123456.t.1",
                projected_points=111.0,
                opponent_projected_points=110.0,
            ),
        ],
        providers_used=["yahoo"],
    )
