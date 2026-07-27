"""A synthetic league, for running the agent without Yahoo access.

Why this exists: Yahoo gates its Fantasy API behind an approval process, and the
Streamlit app, the tools, and the report pipeline should all be exercisable
before that lands. Because tools receive a `LeagueState` rather than fetching
one, a synthetic state runs the entire system end to end — everything except the
Yahoo adapter itself, which needs live data regardless.

It is also the fastest way to work on a tool: no network, no credentials,
deterministic output, instant iteration.

## This is not real data

Player names are real NFL players so the output reads naturally, but **every
number is invented**. `LeagueState.providers_used` is `["demo"]` and a warning
is attached to the state so any report built from it says so on its face. Never
make an actual roster decision from demo output.

## Deterministic

Seeded, so the same week always produces the same league. That matters for
development: a bug you see is a bug you can reproduce.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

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
    RosterSlot,
    Transaction,
)

DEFAULT_SEED = 20260726

#: Real players, ordered by roughly how they are drafted. Position rank drives
#: the scoring curve below, so order here is what makes the league feel real.
PLAYER_POOL: dict[Position, list[tuple[str, str]]] = {
    Position.QB: [
        ("Josh Allen", "BUF"), ("Lamar Jackson", "BAL"), ("Jayden Daniels", "WAS"),
        ("Jalen Hurts", "PHI"), ("Patrick Mahomes", "KC"), ("Joe Burrow", "CIN"),
        ("C.J. Stroud", "HOU"), ("Justin Herbert", "LAC"), ("Bo Nix", "DEN"),
        ("Caleb Williams", "CHI"), ("Kyler Murray", "ARI"), ("Brock Purdy", "SF"),
        ("Dak Prescott", "DAL"), ("Trevor Lawrence", "JAX"), ("Jared Goff", "DET"),
        ("Tua Tagovailoa", "MIA"), ("Baker Mayfield", "TB"), ("Drake Maye", "NE"),
        ("Geno Smith", "LV"), ("Sam Darnold", "SEA"),
        ("Michael Penix Jr.", "ATL"), ("J.J. McCarthy", "MIN"), ("Cam Ward", "TEN"),
        ("Bryce Young", "CAR"), ("Anthony Richardson", "IND"), ("Jordan Love", "GB"),
    ],
    Position.RB: [
        ("Bijan Robinson", "ATL"), ("Saquon Barkley", "PHI"), ("Jahmyr Gibbs", "DET"),
        ("De'Von Achane", "MIA"), ("Ashton Jeanty", "LV"), ("Christian McCaffrey", "SF"),
        ("Derrick Henry", "BAL"), ("Josh Jacobs", "GB"), ("Bucky Irving", "TB"),
        ("Kyren Williams", "LA"), ("Chase Brown", "CIN"), ("James Cook", "BUF"),
        ("Breece Hall", "NYJ"), ("Kenneth Walker III", "SEA"), ("Alvin Kamara", "NO"),
        ("Omarion Hampton", "LAC"), ("Chuba Hubbard", "CAR"), ("David Montgomery", "DET"),
        ("TreVeyon Henderson", "NE"), ("Tony Pollard", "TEN"), ("Aaron Jones", "MIN"),
        ("Isiah Pacheco", "KC"), ("RJ Harvey", "DEN"), ("Rhamondre Stevenson", "NE"),
        ("Travis Etienne Jr.", "JAX"), ("Zach Charbonnet", "SEA"), ("Tyjae Spears", "TEN"),
        ("Jaylen Warren", "PIT"), ("Rachaad White", "TB"), ("Najee Harris", "LAC"),
        ("Brian Robinson Jr.", "WAS"), ("Jordan Mason", "MIN"), ("Tyrone Tracy Jr.", "NYG"),
        ("Braelon Allen", "NYJ"), ("Ray Davis", "BUF"), ("Blake Corum", "LA"),
        ("Roschon Johnson", "CHI"), ("Kareem Hunt", "KC"), ("Justice Hill", "BAL"),
        ("Tank Bigsby", "JAX"),
        ("Jerome Ford", "CLE"), ("Nick Chubb", "HOU"), ("Austin Ekeler", "WAS"),
        ("Antonio Gibson", "NE"), ("Zamir White", "LV"), ("Devin Singletary", "NYG"),
        ("Jaydon Blue", "DAL"), ("Cam Skattebo", "NYG"), ("Kaleb Johnson", "PIT"),
        ("Bhayshul Tuten", "JAX"), ("Trey Benson", "ARI"), ("MarShawn Lloyd", "GB"),
        ("Will Shipley", "PHI"), ("Isaac Guerendo", "SF"), ("Emanuel Wilson", "GB"),
    ],
    Position.WR: [
        ("Ja'Marr Chase", "CIN"), ("Justin Jefferson", "MIN"), ("CeeDee Lamb", "DAL"),
        ("Puka Nacua", "LA"), ("Malik Nabers", "NYG"), ("Amon-Ra St. Brown", "DET"),
        ("Nico Collins", "HOU"), ("Brian Thomas Jr.", "JAX"), ("Drake London", "ATL"),
        ("A.J. Brown", "PHI"), ("Tyreek Hill", "MIA"), ("Ladd McConkey", "LAC"),
        ("Marvin Harrison Jr.", "ARI"), ("Tee Higgins", "CIN"), ("Garrett Wilson", "NYJ"),
        ("Davante Adams", "LA"), ("Jaxon Smith-Njigba", "SEA"), ("Terry McLaurin", "WAS"),
        ("DK Metcalf", "PIT"), ("Mike Evans", "TB"), ("Courtland Sutton", "DEN"),
        ("Zay Flowers", "BAL"), ("DeVonta Smith", "PHI"), ("Jaylen Waddle", "MIA"),
        ("Rome Odunze", "CHI"), ("Chris Olave", "NO"), ("Jerry Jeudy", "CLE"),
        ("Jameson Williams", "DET"), ("Khalil Shakir", "BUF"), ("Rashee Rice", "KC"),
        ("Calvin Ridley", "TEN"), ("Keon Coleman", "BUF"), ("Jakobi Meyers", "LV"),
        ("Josh Downs", "IND"), ("Ricky Pearsall", "SF"), ("Tetairoa McMillan", "CAR"),
        ("Matthew Golden", "GB"), ("Jayden Reed", "GB"), ("Wan'Dale Robinson", "NYG"),
        ("Darnell Mooney", "ATL"), ("Cedric Tillman", "CLE"), ("Quentin Johnston", "LAC"),
        ("Adam Thielen", "CAR"), ("Michael Pittman Jr.", "IND"), ("Xavier Legette", "CAR"),
        ("Christian Kirk", "HOU"), ("Romeo Doubs", "GB"), ("Demario Douglas", "NE"),
        ("Tre Tucker", "LV"), ("Alec Pierce", "IND"),
        ("Marvin Mims Jr.", "DEN"), ("Dontayvion Wicks", "GB"), ("Luther Burden III", "CHI"),
        ("Jalen McMillan", "TB"), ("Jalen Coker", "CAR"), ("Kayshon Boutte", "NE"),
        ("Elic Ayomanor", "TEN"), ("Jack Bech", "LV"), ("Kyle Williams", "NE"),
        ("Isaiah Bond", "CLE"), ("Savion Williams", "GB"), ("Tory Horton", "SEA"),
        ("Pat Bryant", "DEN"), ("Andrei Iosivas", "CIN"), ("Troy Franklin", "DEN"),
    ],
    Position.TE: [
        ("Brock Bowers", "LV"), ("Trey McBride", "ARI"), ("George Kittle", "SF"),
        ("Sam LaPorta", "DET"), ("Travis Kelce", "KC"), ("T.J. Hockenson", "MIN"),
        ("Mark Andrews", "BAL"), ("David Njoku", "CLE"), ("Evan Engram", "DEN"),
        ("Tucker Kraft", "GB"), ("Dalton Kincaid", "BUF"), ("Colston Loveland", "CHI"),
        ("Jonnu Smith", "PIT"), ("Hunter Henry", "NE"), ("Isaiah Likely", "BAL"),
        ("Dallas Goedert", "PHI"), ("Cade Otton", "TB"), ("Pat Freiermuth", "PIT"),
        ("Zach Ertz", "WAS"), ("Chig Okonkwo", "TEN"),
        ("Mason Taylor", "NYJ"), ("Harold Fannin Jr.", "CLE"), ("Elijah Arroyo", "SEA"),
        ("Brenton Strange", "JAX"), ("Theo Johnson", "NYG"), ("Ja'Tavion Sanders", "CAR"),
    ],
    Position.K: [
        ("Brandon Aubrey", "DAL"), ("Cameron Dicker", "LAC"), ("Chris Boswell", "PIT"),
        ("Jake Bates", "DET"), ("Harrison Butker", "KC"), ("Ka'imi Fairbairn", "HOU"),
        ("Tyler Bass", "BUF"), ("Jason Sanders", "MIA"), ("Younghoe Koo", "ATL"),
        ("Wil Lutz", "DEN"), ("Jake Elliott", "PHI"), ("Cairo Santos", "CHI"),
        ("Chase McLaughlin", "TB"), ("Matt Gay", "WAS"), ("Evan McPherson", "CIN"),
        ("Joshua Karty", "LA"),
    ],
    Position.DEF: [
        ("Broncos", "DEN"), ("Ravens", "BAL"), ("Texans", "HOU"), ("Eagles", "PHI"),
        ("Steelers", "PIT"), ("Vikings", "MIN"), ("Bills", "BUF"), ("Lions", "DET"),
        ("Packers", "GB"), ("Chargers", "LAC"), ("Seahawks", "SEA"), ("Cardinals", "ARI"),
        ("49ers", "SF"), ("Chiefs", "KC"), ("Commanders", "WAS"), ("Buccaneers", "TB"),
    ],
}

#: Points-per-game for the best and worst player at each position. Everything in
#: between is interpolated, which produces the steep-then-flat curve real fantasy
#: scoring has — and, importantly, the positional scarcity that makes the waiver
#: and trade tools produce interesting answers.
SCORING_CURVE: dict[Position, tuple[float, float]] = {
    Position.QB: (24.0, 11.0),
    Position.RB: (21.0, 3.5),
    Position.WR: (19.5, 4.0),
    Position.TE: (15.0, 3.0),
    Position.K: (9.5, 6.0),
    Position.DEF: (10.0, 4.0),
}

#: Bye week per NFL team.
BYE_WEEKS: dict[str, int] = {
    "PIT": 5, "CHI": 5, "GB": 5, "LV": 5,
    "HOU": 6, "MIN": 6, "DET": 6, "LAC": 6,
    "BAL": 7, "BUF": 7, "JAX": 7, "PHI": 7,
    "CIN": 8, "DAL": 8, "KC": 8, "TEN": 8,
    "ARI": 9, "CAR": 9, "NYG": 9, "TB": 9,
    "ATL": 10, "IND": 10, "NE": 10, "NO": 10,
    "CLE": 11, "LA": 11, "MIA": 11, "SEA": 11,
    "DEN": 12, "NYJ": 12, "SF": 12, "WAS": 12,
}

TEAM_NAMES = [
    "The Replacements", "Gridiron Gurus", "Pigskin Prophets", "End Zone Elite",
    "Blitz Brigade", "Hail Mary Heroes", "Fourth and Long", "Red Zone Raiders",
    "Play Action Pros", "Two Minute Drill",
]

MANAGER_NAMES = [
    "You", "Marcus", "Priya", "Dane", "Kelsey", "Tomas", "Ines", "Rob", "Wen", "Alexis",
]

#: Roster shape dealt to each team. Sums to 15 (9 starters + 6 bench).
DRAFT_SHAPE = [
    Position.QB, Position.RB, Position.RB, Position.WR, Position.WR,
    Position.TE, Position.RB, Position.WR, Position.WR, Position.RB,
    Position.WR, Position.TE, Position.K, Position.DEF, Position.QB,
]

DEMO_WARNING = (
    "DEMO DATA — this league is synthetic. Player names are real but every "
    "projection, score, and roster is invented. Do not make roster decisions "
    "from this."
)


#: Synthetic league identity. The demo needs the *scoring and roster shape* from
#: config/league.yaml, but has no real league to point at — and requiring one
#: would defeat the purpose, since demo mode exists precisely for the case where
#: nothing is configured yet.
DEMO_IDENTITY = {
    "league": {
        "league_id": "000000",
        "my_team_key": "demo.l.000000.t.1",
        "my_team_name": "The Replacements",
        "game_key": "demo",
    }
}


def demo_config() -> LeagueConfig:
    """League config for the demo, with a synthetic identity substituted in.

    Real scoring, roster slots, and season dates; fake league id. So the demo
    reflects *your* league's rules — half-PPR, your flex setup — while needing no
    credentials or configuration at all.
    """
    return LeagueConfig.load(overrides=DEMO_IDENTITY)


def build_demo_state(
    week: int = 9,
    *,
    seed: int = DEFAULT_SEED,
    config: LeagueConfig | None = None,
    num_teams: int = 10,
) -> LeagueState:
    """Build a complete synthetic `LeagueState`.

    The generated league is deliberately *not* tidy — my team has a fixable
    lineup, a thin position, an injured starter, and a bye-week collision — so
    every tool has something real to say. A perfectly optimized roster would
    exercise none of the interesting code paths.
    """
    cfg = config or demo_config()
    rng = random.Random(seed)

    pool = _build_players(rng)
    teams = _draft_teams(pool, rng, num_teams)

    # Select by the flag, not by index: _draft_teams sorts into standings order,
    # so teams[0] is the league leader, not necessarily mine.
    mine = next(team for team in teams if team.is_mine)
    _make_my_team_interesting(mine, pool, week, rng)

    matchups = _pair_matchups(teams, week, rng)
    free_agents = _remaining_free_agents(pool, teams, rng)

    return LeagueState(
        league_key="demo.l.000000",
        league_name="Demo League (synthetic data)",
        current_week=week,
        season=cfg.season.year,
        fetched_at=datetime.now(UTC),
        teams=teams,
        free_agents=free_agents,
        matchups=matchups,
        recent_transactions=_recent_transactions(teams, free_agents, week, rng),
        providers_used=["demo"],
        provider_warnings=[DEMO_WARNING],
    )


# ---------------------------------------------------------------------------
# Player generation
# ---------------------------------------------------------------------------
def _build_players(rng: random.Random) -> dict[Position, list[Player]]:
    """Turn the name pool into players with a realistic scoring spread."""
    built: dict[Position, list[Player]] = {}

    for position, entries in PLAYER_POOL.items():
        best, worst = SCORING_CURVE[position]
        count = len(entries)
        players: list[Player] = []

        for rank, (name, nfl_team) in enumerate(entries):
            # Interpolate down the curve, then jitter so rank order is not a
            # perfect predictor — real seasons have surprises, and a tool that
            # only ever confirms draft order is not being tested.
            fraction = rank / max(1, count - 1)
            base = best - (best - worst) * (fraction**0.75)
            per_game = max(1.0, base + rng.gauss(0, base * 0.12))

            games = rng.randint(7, 8)
            players.append(
                Player(
                    id=PlayerId(
                        yahoo_id=f"demo-{position.value}-{rank}",
                        full_name=name,
                        normalized_name=normalize_name(name),
                    ),
                    position=position,
                    nfl_team=nfl_team,
                    bye_week=BYE_WEEKS.get(nfl_team),
                    injury_status=InjuryStatus.HEALTHY,
                    season_points=round(per_game * games, 1),
                    games_played=games,
                    percent_owned=round(max(1.0, 99.0 - fraction * 96), 1),
                )
            )

        built[position] = players

    return built


def _draft_teams(
    pool: dict[Position, list[Player]], rng: random.Random, num_teams: int
) -> list[FantasyTeam]:
    """Snake-draft the pool into rosters.

    Snake order matters: it produces the uneven positional strength that makes
    trade and waiver analysis meaningful. Dealing round-robin would give every
    team a near-identical roster.
    """
    available = {position: list(players) for position, players in pool.items()}
    rosters: list[list[Player]] = [[] for _ in range(num_teams)]

    for round_index, position in enumerate(DRAFT_SHAPE):
        order = range(num_teams) if round_index % 2 == 0 else reversed(range(num_teams))
        for team_index in order:
            candidates = available[position]
            if not candidates:
                continue
            # Mostly best-available, occasionally a reach — again, so rosters
            # differ enough for the trade finder to have something to find.
            pick_index = 0 if rng.random() < 0.75 else min(len(candidates) - 1, 1)
            rosters[team_index].append(candidates.pop(pick_index))

    teams: list[FantasyTeam] = []
    for index, players in enumerate(rosters):
        wins = rng.randint(2, 7)
        losses = 8 - wins
        teams.append(
            FantasyTeam(
                team_key=f"demo.l.000000.t.{index + 1}",
                name=TEAM_NAMES[index % len(TEAM_NAMES)],
                manager=MANAGER_NAMES[index % len(MANAGER_NAMES)],
                is_mine=(index == 0),
                roster=_assign_slots(players),
                wins=wins,
                losses=losses,
                points_for=round(sum(p.season_points or 0 for p in players) * 0.62, 1),
                points_against=round(rng.uniform(820, 1010), 1),
                standing=index + 1,
                faab_remaining=rng.choice([100, 87, 64, 52, 41, 33, 22, 15, 8, 3]),
                waiver_priority=index + 1,
            )
        )

    teams.sort(key=lambda t: (t.wins, t.points_for), reverse=True)
    for rank, team in enumerate(teams, start=1):
        team.standing = rank
    return teams


def _assign_slots(players: list[Player]) -> list[RosterSlot]:
    """Fill starting slots best-first, bench the rest.

    Uses the standard shape rather than reading league config, because the demo
    league defines its own roster and should not silently reshape itself when
    someone edits `config/league.yaml` for their real league.
    """
    remaining = sorted(players, key=lambda p: p.season_points or 0, reverse=True)
    slots: list[RosterSlot] = []

    def take(position: Position) -> Player | None:
        for player in remaining:
            if player.position is position:
                remaining.remove(player)
                return player
        return None

    for slot_name, position in [
        ("QB", Position.QB), ("RB", Position.RB), ("RB", Position.RB),
        ("WR", Position.WR), ("WR", Position.WR), ("TE", Position.TE),
    ]:
        slots.append(RosterSlot(slot=slot_name, player=take(position)))

    flex = next(
        (p for p in remaining if p.position in (Position.RB, Position.WR, Position.TE)),
        None,
    )
    if flex:
        remaining.remove(flex)
    slots.append(RosterSlot(slot="W/R/T", player=flex))

    slots.append(RosterSlot(slot="K", player=take(Position.K)))
    slots.append(RosterSlot(slot="DEF", player=take(Position.DEF)))
    slots.extend(RosterSlot(slot="BN", player=p) for p in remaining)
    return slots


def _make_my_team_interesting(
    team: FantasyTeam, pool: dict[Position, list[Player]], week: int, rng: random.Random
) -> None:  # noqa: ARG001 — `pool` kept for future perturbations
    """Introduce the problems the tools exist to find.

    Without this the demo roster is already optimal and every tool answers "no
    change needed", which demonstrates nothing.
    """
    starters = [s for s in team.roster if s.is_starting and s.player]
    bench = [s for s in team.roster if s.slot == "BN" and s.player]

    # 1. A fixable lineup.
    #
    #    `_assign_slots` fills best-first, so the roster starts out already
    #    optimal and every tool would answer "no change needed". To give the
    #    optimizer something real to find, actively *demote* a strong starter and
    #    promote a clearly weaker bench player in his place — the mistake a
    #    manager makes by forgetting to update a lineup.
    flex_slot = next((s for s in starters if s.slot == "W/R/T"), None)
    flex_eligible_bench = sorted(
        (s for s in bench if s.player.position in (Position.RB, Position.WR)),
        key=lambda s: s.player.season_points or 0,
        reverse=True,
    )
    if flex_slot and flex_eligible_bench:
        # Pick a bench player several points per game worse, so the resulting
        # recommendation is unambiguous rather than a coin flip.
        demoted = flex_slot.player
        target_points = (demoted.season_points or 0) * 0.6
        promoted_slot = min(
            flex_eligible_bench,
            key=lambda s: abs((s.player.season_points or 0) - target_points),
        )
        flex_slot.player, promoted_slot.player = promoted_slot.player, demoted

    # 2. An injured starter, so availability handling and the risk notes fire.
    injurable = [s for s in starters if s.player.position in (Position.RB, Position.WR)]
    if injurable:
        hurt = rng.choice(injurable).player
        hurt.injury_status = InjuryStatus.QUESTIONABLE
        hurt.injury_note = rng.choice(["hamstring", "ankle", "shoulder", "knee"])

    # 3. A bench player on IR, so the drop-candidate logic has to skip him.
    if bench:
        stashed = min(bench, key=lambda s: s.player.season_points or 0).player
        stashed.injury_status = InjuryStatus.IR

    # 4. A bye-week collision two weeks out, for the season tool to flag.
    upcoming_bye = week + 2
    for slot in starters[:2]:
        if slot.player and slot.player.injury_status is InjuryStatus.HEALTHY:
            slot.player.bye_week = upcoming_bye


def _pair_matchups(
    teams: list[FantasyTeam], week: int, rng: random.Random
) -> list[Matchup]:
    """Pair teams head-to-head, with my team drawn against a strong opponent."""
    others = [t for t in teams if not t.is_mine]
    mine = next(t for t in teams if t.is_mine)

    # Face the best available opponent — an interesting matchup exercises the
    # underdog/variance branch of the strategy logic.
    opponent = max(others, key=lambda t: t.points_for)
    remaining = [t for t in others if t is not opponent]
    rng.shuffle(remaining)

    pairs = [(mine, opponent)]
    pairs += [
        (remaining[i], remaining[i + 1]) for i in range(0, len(remaining) - 1, 2)
    ]

    matchups: list[Matchup] = []
    for home, away in pairs:
        matchups.append(
            Matchup(week=week, team_key=home.team_key, opponent_team_key=away.team_key)
        )
        matchups.append(
            Matchup(week=week, team_key=away.team_key, opponent_team_key=home.team_key)
        )
    return matchups


def _remaining_free_agents(
    pool: dict[Position, list[Player]],
    teams: list[FantasyTeam],
    rng: random.Random,
) -> list[Player]:
    """Everyone undrafted, plus a deliberately good RB to find."""
    rostered = {
        p.id.normalized_name for team in teams for p in team.players
    }
    free_agents = [
        player
        for players in pool.values()
        for player in players
        if player.id.normalized_name not in rostered
    ]

    # A genuine waiver target: someone whose recent role change makes him worth
    # more than his season line suggests. Without one, the waiver tool correctly
    # but unhelpfully reports "nobody helps you".
    breakout = next((p for p in free_agents if p.position is Position.RB), None)
    if breakout:
        breakout.season_points = round((breakout.season_points or 20) * 2.4, 1)
        breakout.percent_owned = 18.0

    free_agents.sort(key=lambda p: p.season_points or 0, reverse=True)
    return free_agents[:40]


def _recent_transactions(
    teams: list[FantasyTeam],
    free_agents: list[Player],
    week: int,
    rng: random.Random,
) -> list[Transaction]:
    """A plausible transaction log, for the market-signal parts of the analysis."""
    now = datetime.now(UTC)
    transactions: list[Transaction] = []

    for index in range(12):
        team = rng.choice(teams)
        added = rng.choice(free_agents) if free_agents else None
        if added is None:
            break
        dropped = rng.choice(team.bench) if team.bench else None
        transactions.append(
            Transaction(
                transaction_id=f"demo-txn-{index}",
                type="add/drop" if dropped else "add",
                timestamp=now - timedelta(days=rng.randint(1, 12), hours=rng.randint(0, 23)),
                team_key=team.team_key,
                players_added=[added.name],
                players_dropped=[dropped.name] if dropped else [],
                faab_bid=rng.choice([0, 1, 2, 5, 9, 14, 23, 38]),
            )
        )

    transactions.sort(key=lambda t: t.timestamp or now, reverse=True)
    return transactions
