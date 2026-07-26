"""Cross-source player identity.

Yahoo says "Marvin Harrison Jr.", nflverse says "M.Harrison", Sleeper says
"Marvin Harrison". Joining external metrics onto a Yahoo roster needs a stable
key, and there isn't one — so we normalize aggressively and match on that.

This is intentionally simple and will mismatch occasionally. The fix when it
does is to add an entry to `MANUAL_ALIASES` rather than to complicate the
normalizer, because every rule added here risks collapsing two real players
into one.
"""

from __future__ import annotations

import re
import unicodedata

#: Suffixes and honorifics that differ between sources.
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}

#: Defensive team naming differs the most. Yahoo uses full city + nickname.
_DEF_SUFFIXES = ("defense", "dst", "def", "d/st")

#: Known mismatches. Keyed by normalized name -> canonical normalized name.
#: Add to this when a join misses rather than loosening the normalizer.
MANUAL_ALIASES: dict[str, str] = {
    # "hollywood brown": "marquise brown",
    # "chig okonkwo": "chigoziem okonkwo",
}


def normalize_name(name: str) -> str:
    """Reduce a player name to a comparable key.

    Lowercases, strips accents, punctuation, and generational suffixes.

        >>> normalize_name("Marvin Harrison Jr.")
        'marvin harrison'
        >>> normalize_name("D'Andre Swift")
        'dandre swift'
    """
    if not name:
        return ""

    # Strip accents: "Nuñez" -> "Nunez"
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_only = "".join(c for c in decomposed if not unicodedata.combining(c))

    lowered = ascii_only.lower().strip()
    # Drop punctuation entirely rather than replacing with space, so "D'Andre"
    # becomes "dandre" and matches sources that omit the apostrophe.
    depunctuated = re.sub(r"[^\w\s]", "", lowered)
    tokens = [t for t in depunctuated.split() if t]

    # Trailing generational suffix only — "Vic Sr Fangio" would be a real name.
    if tokens and tokens[-1] in _SUFFIXES:
        tokens = tokens[:-1]

    normalized = " ".join(tokens)
    return MANUAL_ALIASES.get(normalized, normalized)


def normalize_team_defense(name: str) -> str:
    """Normalize a team-defense name to just the nickname.

        >>> normalize_team_defense("Baltimore Ravens")
        'ravens'
        >>> normalize_team_defense("San Francisco DEF")
        'san francisco'
    """
    normalized = normalize_name(name)
    for suffix in _DEF_SUFFIXES:
        if normalized.endswith(f" {suffix}"):
            normalized = normalized[: -len(suffix) - 1].strip()
    tokens = normalized.split()
    return tokens[-1] if len(tokens) > 1 else normalized


#: NFL team abbreviations as used by nflverse. Yahoo mostly agrees; the
#: exceptions are listed in TEAM_ABBR_ALIASES.
TEAM_ABBREVIATIONS = frozenset(
    {
        "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE",
        "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
        "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG",
        "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS",
    }
)

#: Sources disagree on a handful of abbreviations.
TEAM_ABBR_ALIASES = {
    "JAC": "JAX",
    "WSH": "WAS",
    "LAR": "LA",
    "STL": "LA",
    "SD": "LAC",
    "OAK": "LV",
}


def normalize_team(abbr: str | None) -> str | None:
    """Canonicalize an NFL team abbreviation to the nflverse spelling."""
    if not abbr:
        return None
    upper = abbr.strip().upper()
    upper = TEAM_ABBR_ALIASES.get(upper, upper)
    return upper if upper in TEAM_ABBREVIATIONS else upper or None
