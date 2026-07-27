"""Configuration and credential loading.

Two distinct things, deliberately kept apart:

* **Settings** (`Secrets`) — credentials. Read from the environment only. Locally
  that environment is populated from `.env`; on Union it is populated from the
  secret store (see `ff_agent/pipelines/environments.py`). Same variable names
  either way, so there is one code path.

* **League config** (`LeagueConfig`) — non-secret, committed, human-edited YAML.

Nothing in this module prints or logs a secret value.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEAGUE_CONFIG = REPO_ROOT / "config" / "league.yaml"


# ---------------------------------------------------------------------------
# Secrets
# ---------------------------------------------------------------------------
class Secrets(BaseSettings):
    """Credentials, sourced from the environment.

    Every field is optional so the app can start in a degraded state and tell
    you *which* credential is missing, rather than crashing on import.
    """

    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    yahoo_client_id: SecretStr | None = None
    yahoo_client_secret: SecretStr | None = None
    yahoo_refresh_token: SecretStr | None = None

    anthropic_api_key: SecretStr | None = None

    odds_api_key: SecretStr | None = None

    @field_validator("*", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: Any) -> Any:
        """Treat an empty or whitespace-only value as absent.

        `.env.example` ships keys with no value, and a Union secret created with
        `--value ""` is a legitimate way to satisfy a task's secret requirement
        for an unused provider. Both arrive here as `""`, which is *not* None —
        so without this, `llm_ready` reports True and the client fails later with
        an opaque 401 instead of the actionable "key not set" message.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def missing(self, *names: str) -> list[str]:
        """Return which of `names` are unset, for actionable error messages."""
        return [n for n in names if getattr(self, n, None) is None]

    @property
    def yahoo_ready(self) -> bool:
        return not self.missing("yahoo_client_id", "yahoo_client_secret", "yahoo_refresh_token")

    @property
    def llm_ready(self) -> bool:
        return not self.missing("anthropic_api_key")

    @property
    def odds_ready(self) -> bool:
        return not self.missing("odds_api_key")


# ---------------------------------------------------------------------------
# League config
# ---------------------------------------------------------------------------
class LeagueIdentityEnv(BaseSettings):
    """The league-identity layer, sourced the same way credentials are.

    Deliberately a `BaseSettings` rather than raw `os.getenv`: pydantic-settings
    reads `.env`, and a bare `os.getenv` does not — nothing loads `.env` into the
    process environment. Reading these two layers by different mechanisms is how
    you get a value that works in a container and silently does nothing locally.
    """

    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_prefix="FF_",
        extra="ignore",
        case_sensitive=False,
    )

    league_id: str | None = None
    my_team_key: str | None = None
    my_team_name: str | None = None
    game_key: str | None = None

    def as_overrides(self) -> dict[str, str]:
        """Only the fields actually set, so blanks never shadow another layer."""
        return {
            key: value.strip()
            for key, value in self.model_dump().items()
            if isinstance(value, str) and value.strip()
        }


class LeagueIdentity(BaseModel):
    """Which league and team this agent advises.

    None of this is secret — reading the league still requires your OAuth token —
    but it *is* identifying, and `config/league.yaml` is committed to a public
    repo. So these three fields are sourced from the environment
    (`FF_LEAGUE_ID`, `FF_MY_TEAM_KEY`, `FF_MY_TEAM_NAME`) when set, and the
    committed YAML holds placeholders. See `LeagueConfig.load`.
    """

    game_key: str = "nfl"
    league_id: str
    my_team_key: str | None = None
    my_team_name: str

    @property
    def league_key(self) -> str:
        """Yahoo's composite key, e.g. `nfl.l.123456`."""
        return f"{self.game_key}.l.{self.league_id}"

    @field_validator("league_id")
    @classmethod
    def _reject_placeholder(cls, v: str) -> str:
        if v.strip().upper().startswith("REPLACE_ME"):
            raise ValueError(
                "No league id configured. Set FF_LEAGUE_ID in .env (locally) or as a "
                "Union secret (in production) to the digits from your Yahoo league URL: "
                "https://football.fantasysports.yahoo.com/f1/<league_id>. "
                "Alternatively put it in config/league.local.yaml, which is gitignored."
            )
        return v


class SeasonConfig(BaseModel):
    year: int
    regular_season_weeks: int = 14
    playoff_start_week: int = 15
    championship_week: int = 17
    trade_deadline_week: int = 12


class RosterConfig(BaseModel):
    starters: dict[str, int]
    bench: int = 6
    ir: int = 2
    flex_eligibility: dict[str, list[str]] = Field(default_factory=dict)

    @property
    def starter_slots(self) -> list[str]:
        """Flattened slot list, one entry per startable spot."""
        slots: list[str] = []
        for slot, count in self.starters.items():
            slots.extend([slot] * count)
        return slots

    def eligible_positions(self, slot: str) -> list[str]:
        """Positions that may fill `slot`. Single-position slots map to themselves."""
        return self.flex_eligibility.get(slot, [slot])


class PassingScoring(BaseModel):
    yards_per_point: float = 25.0
    touchdown: float = 4.0
    interception: float = -1.0
    two_point: float = 2.0


class RushingScoring(BaseModel):
    yards_per_point: float = 10.0
    touchdown: float = 6.0
    two_point: float = 2.0


class ReceivingScoring(BaseModel):
    yards_per_point: float = 10.0
    touchdown: float = 6.0
    reception: float = 0.5
    two_point: float = 2.0


class MiscScoring(BaseModel):
    fumble_lost: float = -2.0


class KickingScoring(BaseModel):
    fg_0_39: float = 3.0
    fg_40_49: float = 4.0
    fg_50_plus: float = 5.0
    fg_missed: float = 0.0
    extra_point: float = 1.0


class PointsAllowedBucket(BaseModel):
    max_points: int
    points: float


class DefenseScoring(BaseModel):
    sack: float = 1.0
    interception: float = 2.0
    fumble_recovery: float = 2.0
    touchdown: float = 6.0
    safety: float = 2.0
    block_kick: float = 2.0
    points_allowed: list[PointsAllowedBucket] = Field(default_factory=list)


class ScoringConfig(BaseModel):
    passing: PassingScoring = Field(default_factory=PassingScoring)
    rushing: RushingScoring = Field(default_factory=RushingScoring)
    receiving: ReceivingScoring = Field(default_factory=ReceivingScoring)
    misc: MiscScoring = Field(default_factory=MiscScoring)
    kicking: KickingScoring = Field(default_factory=KickingScoring)
    defense: DefenseScoring = Field(default_factory=DefenseScoring)

    @property
    def ppr(self) -> float:
        """Convenience accessor — the single number people actually ask about."""
        return self.receiving.reception


class WaiverConfig(BaseModel):
    type: Literal["faab", "priority"] = "faab"
    faab_budget: int = 100
    process_day: int = 2
    min_bid: int = 0


class ProviderToggle(BaseModel):
    """Base for provider config. `enabled: false` removes the provider entirely."""

    enabled: bool = True

    model_config = {"extra": "allow"}


class ProvidersConfig(BaseModel):
    yahoo: ProviderToggle = Field(default_factory=ProviderToggle)
    nflverse: ProviderToggle = Field(default_factory=ProviderToggle)
    sleeper: ProviderToggle = Field(default_factory=ProviderToggle)
    odds: ProviderToggle = Field(default_factory=ProviderToggle)
    weather: ProviderToggle = Field(default_factory=ProviderToggle)

    def enabled_names(self) -> list[str]:
        return [name for name in self.model_fields if getattr(self, name).enabled]


class StrategyConfig(BaseModel):
    early_season_upside_weight: float = 0.65
    mid_season_upside_weight: float = 0.45
    playoff_push_upside_weight: float = 0.30
    playoffs_upside_weight: float = 0.70
    early_season_through_week: int = 4
    playoff_push_from_week: int = 11


class ReportingConfig(BaseModel):
    timezone: str = "America/New_York"
    retain_reports: int = 40


class LeagueConfig(BaseModel):
    """The whole committed configuration tree."""

    league: LeagueIdentity
    season: SeasonConfig
    roster: RosterConfig
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    waivers: WaiverConfig = Field(default_factory=WaiverConfig)
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)

    @classmethod
    def load(
        cls,
        path: str | Path | None = None,
        *,
        overrides: dict[str, Any] | None = None,
    ) -> LeagueConfig:
        """Load config from YAML, then apply the local and environment layers.

        Four layers, each overriding the last:

        1. ``config/league.yaml`` — committed. Scoring, roster shape, strategy:
           everything that describes *how the league works* and is safe to
           publish.
        2. ``config/league.local.yaml`` — gitignored, optional. Any subset of the
           same structure. This is the convenient place for private values when
           working locally.
        3. Environment / ``.env`` — ``FF_LEAGUE_ID``, ``FF_MY_TEAM_KEY``,
           ``FF_MY_TEAM_NAME``, ``FF_GAME_KEY``. The layer that works in a
           container, where there is no local file to mount.
        4. ``overrides`` — an explicit dict from the caller. Used by the demo
           league, which needs the scoring and roster shape from the YAML but has
           no real league identity to supply.

        The split exists because this repo is public: the identifying values are
        not secret, but they do not belong in a committed file.
        """
        resolved = Path(path or os.getenv("FF_LEAGUE_CONFIG") or DEFAULT_LEAGUE_CONFIG)
        if not resolved.exists():
            raise FileNotFoundError(
                f"League config not found at {resolved}. Copy config/league.yaml and set "
                f"FF_LEAGUE_CONFIG, or pass an explicit path."
            )
        raw: dict[str, Any] = yaml.safe_load(resolved.read_text()) or {}

        local = resolved.with_name(f"{resolved.stem}.local{resolved.suffix}")
        if local.exists():
            raw = _deep_merge(raw, yaml.safe_load(local.read_text()) or {})

        raw.setdefault("league", {}).update(LeagueIdentityEnv().as_overrides())

        if overrides:
            raw = _deep_merge(raw, overrides)

        return cls.model_validate(raw)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into `base`, returning a new dict.

    Nested rather than top-level so a local file can override just
    `league.league_id` without having to restate the whole `league` block.
    """
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Accessors
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def get_secrets() -> Secrets:
    return Secrets()


@functools.lru_cache(maxsize=8)
def get_league_config(path: str | None = None) -> LeagueConfig:
    return LeagueConfig.load(path)


def cache_dir() -> Path:
    """Where providers park cached responses. Overridable for the container."""
    d = Path(os.getenv("FF_CACHE_DIR", REPO_ROOT / ".cache" / "ff-agent"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def reset_caches() -> None:
    """Drop memoized config. Used by tests and the app's reload button."""
    get_secrets.cache_clear()
    get_league_config.cache_clear()
