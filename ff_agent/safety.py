"""The read-only guarantee.

The agent is an advisor. It must never submit a lineup, make a claim, accept a
trade, or otherwise mutate league state. That promise is enforced here rather
than left to convention, so a future tool cannot violate it by accident.

Two layers:

1. `assert_read_only(method, url)` — every outbound Yahoo request passes through
   this. Anything that is not a read is refused before the socket is opened.
2. `FORBIDDEN_INTENTS` — a vocabulary check used by the LLM tool layer, so a
   model-generated tool call cannot smuggle in a write.

If you ever *do* want write access, that is a deliberate, reviewed change to
this file and nowhere else.
"""

from __future__ import annotations

READ_ONLY_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# Yahoo Fantasy write endpoints all live under these path segments.
WRITE_PATH_MARKERS = (
    "/transactions",
    "/roster",  # PUT /roster is the lineup-set endpoint
    "/draftresults",
)

# Vocabulary the tool layer refuses to act on, regardless of who asked.
FORBIDDEN_INTENTS = frozenset(
    {
        "set_lineup",
        "submit_lineup",
        "start_player",
        "bench_player",
        "add_player",
        "drop_player",
        "add_drop",
        "claim_player",
        "waiver_claim",
        "place_bid",
        "spend_faab",
        "propose_trade",
        "accept_trade",
        "reject_trade",
        "cancel_trade",
        "draft_player",
        "submit_pick",
        "edit_league",
        "update_settings",
    }
)


class ReadOnlyViolation(RuntimeError):
    """Raised when something attempts to mutate league state."""


def assert_read_only(method: str, url: str) -> None:
    """Refuse any request that could change league state.

    Called by the Yahoo client on every request. Raises rather than returning a
    bool so a caller cannot ignore the result.
    """
    normalized = method.upper()
    if normalized not in READ_ONLY_METHODS:
        raise ReadOnlyViolation(
            f"{normalized} {url} was blocked. This agent is advisory only and may "
            f"only issue {sorted(READ_ONLY_METHODS)} requests. If you intended to "
            f"read data, use GET. Writes are refused by design — see ff_agent/safety.py."
        )

    # A GET to a write path is harmless, but a mistyped method on one is not, so
    # we surface the combination loudly during development.
    lowered = url.lower()
    for marker in WRITE_PATH_MARKERS:
        if marker in lowered and normalized != "GET":
            raise ReadOnlyViolation(
                f"{normalized} to a mutating Yahoo path ({marker}) was blocked: {url}"
            )


def assert_intent_allowed(intent: str) -> None:
    """Refuse a tool invocation whose name implies a write.

    Guards the LLM tool-dispatch path: even if a model hallucinates a
    `set_lineup` tool, dispatch fails here instead of finding a handler.
    """
    if intent in FORBIDDEN_INTENTS:
        raise ReadOnlyViolation(
            f"The tool '{intent}' does not exist and will not be created. This agent "
            f"only advises; all roster actions stay with the manager."
        )


#: Appended to every system prompt. See ff_agent/llm/prompts.py.
ADVISOR_ONLY_CLAUSE = """
You are an advisor with read-only access. You cannot and must not attempt to
change the team: no lineup submissions, no adds or drops, no waiver claims, no
FAAB spending, no trade proposals or responses, no draft picks, no league
setting changes. You have no tools that can do these things. Every
recommendation is for a human to execute or ignore. If asked to take an action,
explain what you recommend and that the manager must perform it.
""".strip()
