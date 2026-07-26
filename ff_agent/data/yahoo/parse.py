"""Translate Yahoo's JSON into domain models.

Yahoo's Fantasy API returns a shape that is hostile to read directly. A player
arrives as a list whose first element is a *list of single-key dicts* and whose
later elements are dicts::

    {"player": [
        [{"player_key": "449.p.100"}, {"player_id": "100"},
         {"name": {"full": "Josh Allen", "first": "Josh", ...}}, ...],
        {"selected_position": [{"coverage_type": "week"}, {"position": "QB"}]}
    ]}

and collections are dicts keyed by stringified indices plus a `count`::

    {"players": {"0": {...}, "1": {...}, "count": 2}}

Rather than index into that everywhere, this module provides three primitives —
`iter_collection`, `flatten_scalars`, `subtree` — and every parser is written in
terms of them. Traversal is breadth-first so shallower keys win, which matters
because the same key name (`position`) appears at several depths.

These parsers are defensive by design: a field Yahoo renames or omits should
degrade one player, not fail the sync.
"""

from __future__ import annotations

import logging
from collections import deque
from datetime import UTC, datetime
from typing import Any

from ff_agent.data.identity import normalize_name, normalize_team
from ff_agent.models import (
    FantasyTeam,
    InjuryStatus,
    Matchup,
    Player,
    PlayerId,
    Position,
    RosterSlot,
    Transaction,
)

logger = logging.getLogger(__name__)

JsonNode = Any


# ---------------------------------------------------------------------------
# Traversal primitives
# ---------------------------------------------------------------------------
def iter_collection(node: JsonNode, item_key: str) -> list[JsonNode]:
    """Yield the item nodes from a Yahoo index-keyed collection.

    Finds the first `item_key` collection anywhere in `node` and returns the
    inner values, skipping `count`.

        >>> iter_collection({"players": {"0": {"player": 1}, "count": 1}}, "players")
        [1]
    """
    container = subtree(node, item_key)
    if container is None:
        return []

    # Yahoo sometimes gives a plain list instead of an index-keyed dict.
    if isinstance(container, list):
        candidates = container
    elif isinstance(container, dict):
        candidates = [
            container[k] for k in sorted(container.keys(), key=_index_sort) if k != "count"
        ]
    else:
        return []

    # Each item is usually {"<singular>": <payload>}; unwrap when it is.
    singular = item_key.rstrip("s") if item_key.endswith("s") else item_key
    unwrapped = []
    for item in candidates:
        if isinstance(item, dict) and singular in item:
            unwrapped.append(item[singular])
        else:
            unwrapped.append(item)
    return unwrapped


def _index_sort(key: str) -> tuple[int, str | int]:
    """Sort index-like keys numerically, everything else last."""
    return (0, int(key)) if key.isdigit() else (1, key)


def flatten_scalars(node: JsonNode, max_depth: int = 8) -> dict[str, Any]:
    """Collapse a subtree's scalar leaves into one flat dict, shallowest-first.

    Breadth-first with `setdefault`, so when the same key appears at multiple
    depths the outermost wins — which is what we want for Yahoo, where nested
    repeats are usually the less specific occurrence.

        >>> flatten_scalars([{"a": 1}, {"b": {"c": 2}}]) == {"a": 1, "c": 2}
        True
    """
    result: dict[str, Any] = {}
    queue: deque[tuple[JsonNode, int]] = deque([(node, 0)])

    while queue:
        current, depth = queue.popleft()
        if depth > max_depth:
            continue
        if isinstance(current, list):
            for item in current:
                queue.append((item, depth + 1))
        elif isinstance(current, dict):
            for key, value in current.items():
                if isinstance(value, list | dict):
                    queue.append((value, depth + 1))
                elif key != "count":
                    result.setdefault(key, value)
    return result


def subtree(node: JsonNode, key: str, max_depth: int = 8) -> JsonNode | None:
    """Breadth-first search for the first value stored under `key`."""
    queue: deque[tuple[JsonNode, int]] = deque([(node, 0)])
    while queue:
        current, depth = queue.popleft()
        if depth > max_depth:
            continue
        if isinstance(current, dict):
            if key in current:
                return current[key]
            for value in current.values():
                if isinstance(value, list | dict):
                    queue.append((value, depth + 1))
        elif isinstance(current, list):
            for item in current:
                queue.append((item, depth + 1))
    return None


def _as_float(value: Any) -> float | None:
    """Yahoo returns numbers as strings, and empty strings for null."""
    if value in (None, "", "-", "--"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    f = _as_float(value)
    return int(f) if f is not None else None


# ---------------------------------------------------------------------------
# Players
# ---------------------------------------------------------------------------
#: Yahoo's terse status codes. `status_full` gives prose but is not always set.
_STATUS_CODES = {
    "Q": InjuryStatus.QUESTIONABLE,
    "D": InjuryStatus.DOUBTFUL,
    "O": InjuryStatus.OUT,
    "IR": InjuryStatus.IR,
    "IR-R": InjuryStatus.IR,
    "IR-NR": InjuryStatus.IR,
    "PUP": InjuryStatus.PUP,
    "PUP-R": InjuryStatus.PUP,
    "NFI": InjuryStatus.PUP,
    "SUSP": InjuryStatus.SUSPENDED,
    "NA": InjuryStatus.OUT,
    "P": InjuryStatus.PROBABLE,
    "BYE": InjuryStatus.BYE,
}


def parse_injury_status(code: str | None, full: str | None = None) -> InjuryStatus:
    if code:
        mapped = _STATUS_CODES.get(code.strip().upper())
        if mapped:
            return mapped
    if full:
        try:
            return InjuryStatus(full.strip().upper())
        except ValueError:
            pass
    return InjuryStatus.HEALTHY


def parse_position(raw: str | None) -> Position:
    if not raw:
        return Position.UNKNOWN
    cleaned = raw.strip().upper()
    # Yahoo uses "DEF" for team defense; some endpoints say "DST".
    if cleaned in {"DST", "D/ST"}:
        return Position.DEF
    try:
        return Position(cleaned)
    except ValueError:
        return Position.UNKNOWN


def parse_player(node: JsonNode) -> Player | None:
    """Build a `Player` from a Yahoo player node.

    Returns None when the node has no usable name, which is the only field we
    genuinely cannot work without.
    """
    scalars = flatten_scalars(node)

    name_node = subtree(node, "name")
    name_fields = flatten_scalars(name_node) if name_node else {}
    full_name = name_fields.get("full") or scalars.get("full") or ""
    if not full_name:
        logger.debug("Skipping Yahoo player node with no name: keys=%s", list(scalars)[:8])
        return None

    # `selected_position` is the current lineup slot; `primary_position` /
    # `display_position` describe eligibility. Prefer the specific one.
    position_raw = (
        scalars.get("primary_position")
        or scalars.get("display_position")
        or scalars.get("position")
    )

    player_id = PlayerId(
        yahoo_id=str(scalars.get("player_id")) if scalars.get("player_id") else None,
        full_name=full_name,
        normalized_name=normalize_name(full_name),
    )

    return Player(
        id=player_id,
        position=parse_position(position_raw),
        nfl_team=normalize_team(scalars.get("editorial_team_abbr")),
        bye_week=_as_int(subtree(node, "bye_weeks") and flatten_scalars(
            subtree(node, "bye_weeks")
        ).get("week")),
        injury_status=parse_injury_status(scalars.get("status"), scalars.get("status_full")),
        injury_note=scalars.get("injury_note") or None,
        percent_owned=_as_float(scalars.get("percent_owned") or scalars.get("value")),
        is_undroppable=str(scalars.get("is_undroppable", "0")) == "1",
        season_points=_as_float(scalars.get("total")),
    )


def parse_players(node: JsonNode) -> list[Player]:
    """Parse every player in a `players` collection, skipping unusable nodes."""
    players = []
    for item in iter_collection(node, "players"):
        player = parse_player(item)
        if player is not None:
            players.append(player)
    return players


# ---------------------------------------------------------------------------
# Rosters
# ---------------------------------------------------------------------------
def parse_roster(node: JsonNode) -> list[RosterSlot]:
    """Parse a team roster into slots, preserving Yahoo's slot assignment."""
    slots: list[RosterSlot] = []
    for item in iter_collection(node, "players"):
        player = parse_player(item)
        if player is None:
            continue

        selected = subtree(item, "selected_position")
        slot_name = "BN"
        if selected is not None:
            slot_name = flatten_scalars(selected).get("position") or "BN"

        # A player's slot is where they are, not what they are: a QB in the BN
        # slot is benched. Keep the player's own position on the Player.
        slots.append(RosterSlot(slot=str(slot_name), player=player))
    return slots


# ---------------------------------------------------------------------------
# Teams and standings
# ---------------------------------------------------------------------------
def parse_team(node: JsonNode, my_team_key: str | None, my_team_name: str | None) -> FantasyTeam:
    scalars = flatten_scalars(node)

    team_key = str(scalars.get("team_key", ""))
    name = str(scalars.get("name", "")) or team_key

    managers = subtree(node, "managers")
    manager_name = None
    if managers is not None:
        manager_name = flatten_scalars(managers).get("nickname")

    standings_node = subtree(node, "team_standings")
    standings = flatten_scalars(standings_node) if standings_node else {}

    # `outcome_totals` holds the W/L/T record.
    outcome_node = subtree(node, "outcome_totals")
    outcome = flatten_scalars(outcome_node) if outcome_node else {}

    # Three ways to recognize your own team, most reliable first. team_key is
    # exact; the name match is a convenience for before you've set the key; and
    # Yahoo's own ownership flag is the fallback when neither is configured.
    is_mine = any(
        (
            bool(my_team_key) and team_key == my_team_key,
            bool(my_team_name) and normalize_name(name) == normalize_name(my_team_name or ""),
            str(scalars.get("is_owned_by_current_login", "0")) == "1",
        )
    )

    return FantasyTeam(
        team_key=team_key,
        name=name,
        manager=manager_name,
        is_mine=is_mine,
        wins=_as_int(outcome.get("wins")) or 0,
        losses=_as_int(outcome.get("losses")) or 0,
        ties=_as_int(outcome.get("ties")) or 0,
        points_for=_as_float(standings.get("points_for")) or 0.0,
        points_against=_as_float(standings.get("points_against")) or 0.0,
        standing=_as_int(standings.get("rank")),
        faab_remaining=_as_int(scalars.get("faab_balance")),
        waiver_priority=_as_int(scalars.get("waiver_priority")),
        moves_used=_as_int(scalars.get("number_of_moves")),
    )


def parse_teams(
    payload: JsonNode,
    my_team_key: str | None = None,
    my_team_name: str | None = None,
) -> list[FantasyTeam]:
    return [
        parse_team(item, my_team_key, my_team_name)
        for item in iter_collection(payload, "teams")
    ]


# ---------------------------------------------------------------------------
# League metadata
# ---------------------------------------------------------------------------
def parse_league_metadata(payload: JsonNode) -> dict[str, Any]:
    """Pull the league-level fields worth carrying: name, week, season, keys."""
    scalars = flatten_scalars(payload, max_depth=4)
    return {
        "league_key": scalars.get("league_key"),
        "name": scalars.get("name"),
        "season": _as_int(scalars.get("season")),
        "current_week": _as_int(scalars.get("current_week")) or 1,
        "start_week": _as_int(scalars.get("start_week")),
        "end_week": _as_int(scalars.get("end_week")),
        "num_teams": _as_int(scalars.get("num_teams")),
        "scoring_type": scalars.get("scoring_type"),
        "is_finished": str(scalars.get("is_finished", "0")) == "1",
    }


def parse_league_settings(payload: JsonNode) -> dict[str, Any]:
    """Extract the settings the agent needs to confirm against config/league.yaml.

    Returned as a plain dict for display rather than merged into config
    automatically: silently overriding a human's committed config from a remote
    source makes the agent's behavior hard to reason about.
    """
    settings_node = subtree(payload, "settings")
    scalars = flatten_scalars(settings_node) if settings_node else {}

    roster_positions = []
    for item in iter_collection(settings_node or payload, "roster_positions"):
        rp = flatten_scalars(item)
        if rp.get("position"):
            roster_positions.append(
                {"position": rp["position"], "count": _as_int(rp.get("count")) or 0}
            )

    stat_modifiers = []
    modifiers_node = subtree(settings_node or payload, "stat_modifiers")
    for item in iter_collection(modifiers_node or {}, "stats"):
        stat = flatten_scalars(item)
        if stat.get("stat_id") is not None:
            stat_modifiers.append(
                {"stat_id": str(stat["stat_id"]), "value": _as_float(stat.get("value"))}
            )

    return {
        "scoring_type": scalars.get("scoring_type"),
        "uses_faab": str(scalars.get("uses_faab", "0")) == "1",
        "waiver_type": scalars.get("waiver_type"),
        "waiver_rule": scalars.get("waiver_rule"),
        "trade_end_date": scalars.get("trade_end_date"),
        "playoff_start_week": _as_int(scalars.get("playoff_start_week")),
        "num_playoff_teams": _as_int(scalars.get("num_playoff_teams")),
        "max_teams": _as_int(scalars.get("max_teams")),
        "roster_positions": roster_positions,
        "stat_modifiers": stat_modifiers,
    }


# ---------------------------------------------------------------------------
# Scoreboard / matchups
# ---------------------------------------------------------------------------
def parse_matchups(payload: JsonNode, week: int) -> list[Matchup]:
    """Parse a scoreboard into one `Matchup` per team (two per head-to-head)."""
    matchups: list[Matchup] = []

    for matchup_node in iter_collection(payload, "matchups"):
        teams = iter_collection(matchup_node, "teams")
        if len(teams) < 2:
            continue

        meta = flatten_scalars(matchup_node, max_depth=2)
        is_playoffs = str(meta.get("is_playoffs", "0")) == "1"
        matchup_week = _as_int(meta.get("week")) or week

        parsed: list[tuple[str, float | None, float | None]] = []
        for team_node in teams:
            scalars = flatten_scalars(team_node)
            team_key = str(scalars.get("team_key", ""))

            points_node = subtree(team_node, "team_points")
            actual = _as_float(flatten_scalars(points_node).get("total")) if points_node else None

            proj_node = subtree(team_node, "team_projected_points")
            projected = (
                _as_float(flatten_scalars(proj_node).get("total")) if proj_node else None
            )
            parsed.append((team_key, projected, actual))

        (a_key, a_proj, a_actual), (b_key, b_proj, b_actual) = parsed[0], parsed[1]
        matchups.append(
            Matchup(
                week=matchup_week,
                team_key=a_key,
                opponent_team_key=b_key,
                projected_points=a_proj,
                opponent_projected_points=b_proj,
                actual_points=a_actual,
                opponent_actual_points=b_actual,
                is_playoffs=is_playoffs,
            )
        )
        matchups.append(
            Matchup(
                week=matchup_week,
                team_key=b_key,
                opponent_team_key=a_key,
                projected_points=b_proj,
                opponent_projected_points=a_proj,
                actual_points=b_actual,
                opponent_actual_points=a_actual,
                is_playoffs=is_playoffs,
            )
        )

    return matchups


# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------
def parse_transactions(payload: JsonNode) -> list[Transaction]:
    """Parse recent league transactions.

    Used for two things: reading what the wire has done (FAAB market signal),
    and inferring what other managers value.
    """
    transactions: list[Transaction] = []

    for node in iter_collection(payload, "transactions"):
        scalars = flatten_scalars(node, max_depth=3)
        txn_id = str(scalars.get("transaction_id", "")) or str(scalars.get("transaction_key", ""))
        if not txn_id:
            continue

        timestamp = None
        if (raw_ts := _as_int(scalars.get("timestamp"))) is not None:
            timestamp = datetime.fromtimestamp(raw_ts, tz=UTC)

        added: list[str] = []
        dropped: list[str] = []
        for player_node in iter_collection(node, "players"):
            player_scalars = flatten_scalars(player_node)
            name_node = subtree(player_node, "name")
            player_name = (
                flatten_scalars(name_node).get("full") if name_node else None
            ) or player_scalars.get("full")
            if not player_name:
                continue
            # `transaction_data.type` is "add" or "drop" per player.
            data_node = subtree(player_node, "transaction_data")
            per_player = flatten_scalars(data_node) if data_node else {}
            if per_player.get("type") == "drop":
                dropped.append(player_name)
            else:
                added.append(player_name)

        transactions.append(
            Transaction(
                transaction_id=txn_id,
                type=str(scalars.get("type", "unknown")),
                timestamp=timestamp,
                team_key=scalars.get("team_key"),
                players_added=added,
                players_dropped=dropped,
                faab_bid=_as_int(scalars.get("faab_bid")),
            )
        )

    return transactions
