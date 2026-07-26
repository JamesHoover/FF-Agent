"""Domain models.

Everything that crosses a boundary — provider to analysis, analysis to tool,
tool to app or LLM — is one of these. They are Pydantic models so they
serialize cleanly as Flyte task inputs/outputs and as JSON for the LLM.

Provider-specific shapes (Yahoo's deeply nested arrays, nflverse dataframes)
stay inside their provider module and are translated into these on the way out.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class Position(StrEnum):
    QB = "QB"
    RB = "RB"
    WR = "WR"
    TE = "TE"
    K = "K"
    DEF = "DEF"
    # Yahoo also reports these; kept so parsing never drops a player.
    DL = "DL"
    LB = "LB"
    DB = "DB"
    UNKNOWN = "UNKNOWN"


class InjuryStatus(StrEnum):
    HEALTHY = "HEALTHY"
    PROBABLE = "PROBABLE"
    QUESTIONABLE = "QUESTIONABLE"
    DOUBTFUL = "DOUBTFUL"
    OUT = "OUT"
    IR = "IR"
    PUP = "PUP"
    SUSPENDED = "SUSPENDED"
    BYE = "BYE"

    @property
    def is_playable(self) -> bool:
        return self in {
            InjuryStatus.HEALTHY,
            InjuryStatus.PROBABLE,
            InjuryStatus.QUESTIONABLE,
        }


class Confidence(StrEnum):
    """How much weight to put on a recommendation.

    Deliberately coarse. A three-decimal confidence score implies precision the
    underlying projections do not have.
    """

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class SeasonPhase(StrEnum):
    PRESEASON = "PRESEASON"
    EARLY = "EARLY"
    MID = "MID"
    PLAYOFF_PUSH = "PLAYOFF_PUSH"
    PLAYOFFS = "PLAYOFFS"
    OFFSEASON = "OFFSEASON"


# ---------------------------------------------------------------------------
# Players
# ---------------------------------------------------------------------------
class PlayerId(BaseModel):
    """Cross-source identity.

    Every source names players differently. `yahoo_id` is authoritative for
    anything roster-related; the others are populated opportunistically so
    external metrics can be joined. See ff_agent/data/identity.py.
    """

    yahoo_id: str | None = None
    gsis_id: str | None = None  # nflverse / NFL official
    sleeper_id: str | None = None
    full_name: str
    normalized_name: str = ""

    def __hash__(self) -> int:
        return hash((self.yahoo_id, self.normalized_name))


class UsageMetrics(BaseModel):
    """Opportunity share. The signal that leads fantasy points.

    All optional — a provider being unavailable degrades the analysis rather
    than failing it.
    """

    snap_pct: float | None = None
    target_share: float | None = None
    air_yards_share: float | None = None
    targets_per_game: float | None = None
    carries_per_game: float | None = None
    red_zone_touches: float | None = None
    routes_run_pct: float | None = None
    weeks_sampled: int = 0

    @property
    def has_data(self) -> bool:
        return self.weeks_sampled > 0


class Projection(BaseModel):
    """A points projection with a distribution, not just a mean.

    Floor/ceiling are what make start/sit reasoning possible: the same mean can
    be the right or wrong start depending on whether you need upside.
    """

    mean: float = 0.0
    floor: float = 0.0  # ~10th percentile
    ceiling: float = 0.0  # ~90th percentile
    std_dev: float = 0.0
    source: str = "internal"

    @property
    def spread(self) -> float:
        return self.ceiling - self.floor


class Player(BaseModel):
    id: PlayerId
    position: Position = Position.UNKNOWN
    nfl_team: str | None = None
    bye_week: int | None = None
    injury_status: InjuryStatus = InjuryStatus.HEALTHY
    injury_note: str | None = None

    # Populated by the analysis layer.
    projection: Projection | None = None
    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    season_points: float | None = None
    games_played: int | None = None

    # Yahoo roster context
    percent_owned: float | None = None
    is_undroppable: bool = False

    @property
    def name(self) -> str:
        return self.id.full_name

    @property
    def is_startable(self) -> bool:
        return self.injury_status.is_playable

    def on_bye(self, week: int) -> bool:
        return self.bye_week == week


# ---------------------------------------------------------------------------
# Rosters and teams
# ---------------------------------------------------------------------------
class RosterSlot(BaseModel):
    slot: str  # "QB", "W/R/T", "BN", "IR"
    player: Player | None = None

    @property
    def is_starting(self) -> bool:
        return self.slot not in {"BN", "IR"}


class FantasyTeam(BaseModel):
    team_key: str
    name: str
    manager: str | None = None
    is_mine: bool = False

    roster: list[RosterSlot] = Field(default_factory=list)

    wins: int = 0
    losses: int = 0
    ties: int = 0
    points_for: float = 0.0
    points_against: float = 0.0
    standing: int | None = None

    faab_remaining: int | None = None
    waiver_priority: int | None = None
    moves_used: int | None = None

    @property
    def players(self) -> list[Player]:
        return [s.player for s in self.roster if s.player is not None]

    @property
    def starters(self) -> list[Player]:
        return [s.player for s in self.roster if s.is_starting and s.player is not None]

    @property
    def bench(self) -> list[Player]:
        return [s.player for s in self.roster if s.slot == "BN" and s.player is not None]

    def players_at(self, position: Position | str) -> list[Player]:
        want = Position(position) if isinstance(position, str) else position
        return [p for p in self.players if p.position == want]

    @property
    def record(self) -> str:
        base = f"{self.wins}-{self.losses}"
        return f"{base}-{self.ties}" if self.ties else base


# ---------------------------------------------------------------------------
# League state
# ---------------------------------------------------------------------------
class Matchup(BaseModel):
    week: int
    team_key: str
    opponent_team_key: str
    projected_points: float | None = None
    opponent_projected_points: float | None = None
    actual_points: float | None = None
    opponent_actual_points: float | None = None
    is_playoffs: bool = False


class Transaction(BaseModel):
    transaction_id: str
    type: str  # add, drop, add/drop, trade, commish
    timestamp: datetime | None = None
    team_key: str | None = None
    players_added: list[str] = Field(default_factory=list)
    players_dropped: list[str] = Field(default_factory=list)
    faab_bid: int | None = None


class LeagueState(BaseModel):
    """One complete snapshot of the league. The input to every analysis tool.

    Produced by the sync task, cached by Flyte, and passed to tools so a tool
    never fetches its own data — which keeps tools pure and testable.
    """

    league_key: str
    league_name: str = ""
    current_week: int = 1
    season: int = 0
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    teams: list[FantasyTeam] = Field(default_factory=list)
    free_agents: list[Player] = Field(default_factory=list)
    matchups: list[Matchup] = Field(default_factory=list)
    recent_transactions: list[Transaction] = Field(default_factory=list)

    # Which providers actually contributed. Surfaced in reports so a thin
    # recommendation is visibly thin rather than silently so.
    providers_used: list[str] = Field(default_factory=list)
    provider_warnings: list[str] = Field(default_factory=list)

    @property
    def my_team(self) -> FantasyTeam | None:
        return next((t for t in self.teams if t.is_mine), None)

    def team(self, team_key: str) -> FantasyTeam | None:
        return next((t for t in self.teams if t.team_key == team_key), None)

    def my_matchup(self, week: int | None = None) -> Matchup | None:
        mine = self.my_team
        if mine is None:
            return None
        target = week or self.current_week
        return next(
            (m for m in self.matchups if m.week == target and m.team_key == mine.team_key),
            None,
        )

    def my_opponent(self, week: int | None = None) -> FantasyTeam | None:
        m = self.my_matchup(week)
        return self.team(m.opponent_team_key) if m else None

    def find_player(self, query: str) -> Player | None:
        """Case-insensitive lookup across rosters and free agents."""
        from ff_agent.data.identity import normalize_name

        target = normalize_name(query)
        pool = [p for t in self.teams for p in t.players] + self.free_agents
        exact = next((p for p in pool if p.id.normalized_name == target), None)
        if exact:
            return exact
        return next((p for p in pool if target in p.id.normalized_name), None)

    def owner_of(self, player: Player) -> FantasyTeam | None:
        for t in self.teams:
            if any(p.id.normalized_name == player.id.normalized_name for p in t.players):
                return t
        return None


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------
class Evidence(BaseModel):
    """One supporting fact, with attribution.

    Every recommendation carries these so "what data supports it?" is always
    answerable, and so a claim sourced from a degraded provider is visible.
    """

    label: str
    value: str
    source: str = "internal"


class Recommendation(BaseModel):
    """The unit of output. Every tool returns these.

    The shape mirrors what the spec asks of every recommendation: what to do,
    why, how confident, what the risk is, and what else you could do instead.
    """

    headline: str
    action: str
    reasoning: str = ""
    confidence: Confidence = Confidence.MEDIUM
    expected_value: float | None = None
    risks: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    # Free-form structured payload for the app to render richly (tables, deltas).
    detail: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """What every tool hands back.

    `summary` is the one-liner. `recommendations` is the ranked substance.
    `narrative` is the LLM-written prose, filled in only when a client asked
    for it — the deterministic layer never needs it.
    """

    tool: str
    summary: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    narrative: str | None = None
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    week: int | None = None
    warnings: list[str] = Field(default_factory=list)
    detail: dict[str, Any] = Field(default_factory=dict)


class Report(BaseModel):
    """A bundle of tool results produced by one scheduled run."""

    report_id: str
    kind: str  # nightly_sync | waiver_report | lineup_check | final_lineup | manual
    week: int
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    headline: str = ""
    results: list[ToolResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
