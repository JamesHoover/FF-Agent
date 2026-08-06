"""Yahoo Fantasy attribution.

A condition of Yahoo's Fantasy Sports API approval:

    Developer must provide clear attribution to Yahoo Fantasy wherever Yahoo
    Fantasy Information is displayed (i.e. "Fantasy data provided by Yahoo
    Fantasy"). ... For websites and web-based Developer Applications,
    attribution must appear in the footer of each page where Yahoo Fantasy
    Information is displayed and must include a hyperlink to an official Yahoo
    Fantasy webpage.

    -- https://sports.yahoo.com/developer/

Every surface renders it from here rather than hardcoding the sentence, so the
wording stays identical everywhere and there is one place to edit if Yahoo
revises the terms.

The required phrase is `ATTRIBUTION_TEXT` verbatim. Anything a caller adds sits
*around* it — never inside it.
"""

from __future__ import annotations

# An official Yahoo Fantasy webpage, as the terms require the link to point at.
YAHOO_FANTASY_URL = "https://football.fantasysports.yahoo.com/"

ATTRIBUTION_TEXT = "Fantasy data provided by Yahoo Fantasy"

# Shown alongside the attribution when the numbers on screen are synthetic.
# Demo mode displays no Yahoo Fantasy Information at all, and attributing
# invented projections to Yahoo would be a misrepresentation in the opposite
# direction from the one the terms guard against. The required sentence still
# renders — this only makes clear what it does and does not cover.
DEMO_QUALIFIER = "Demo mode: the figures above are synthetic, not Yahoo Fantasy data."


def attribution_markdown(*, demo: bool = False) -> str:
    """Streamlit/markdown form, for the app footer."""
    line = f"[{ATTRIBUTION_TEXT}]({YAHOO_FANTASY_URL})"
    return f"{DEMO_QUALIFIER} {line}" if demo else line


def attribution_html(*, demo: bool = False) -> str:
    """HTML form, for the Union run-report page."""
    link = (
        f'<a href="{YAHOO_FANTASY_URL}" target="_blank" rel="noopener">{ATTRIBUTION_TEXT}</a>'
    )
    prefix = f"{DEMO_QUALIFIER} " if demo else ""
    return (
        "<hr style='margin-top:24px'>"
        f"<p style='font-size:0.85em;color:#666'>{prefix}{link}</p>"
    )


def attribution_text(*, demo: bool = False) -> str:
    """Plain-text form, for CLI output."""
    line = f"{ATTRIBUTION_TEXT} — {YAHOO_FANTASY_URL}"
    return f"{DEMO_QUALIFIER} {line}" if demo else line
