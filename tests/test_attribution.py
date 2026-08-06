"""Yahoo attribution tests.

Yahoo granted Fantasy API access on the condition that "Fantasy data provided by
Yahoo Fantasy" appears, hyperlinked, in the footer of every page displaying their
data. That is a term of access, not a nicety — losing it loses the API. So the
required sentence and the link are asserted literally, and each surface that
renders a page is checked separately, because the failure mode is always one
surface quietly forgetting.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ff_agent.attribution import (
    ATTRIBUTION_TEXT,
    YAHOO_FANTASY_URL,
    attribution_html,
    attribution_markdown,
    attribution_text,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

RENDERERS = pytest.mark.parametrize(
    "render", [attribution_markdown, attribution_html, attribution_text]
)


APP = REPO_ROOT / "app" / "streamlit_app.py"


@pytest.fixture(scope="module")
def source() -> str:
    return APP.read_text()


def _run_app():
    """Execute the Streamlit app once and return the resulting page."""
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP), default_timeout=90).run()


@pytest.fixture
def demo_app(monkeypatch):
    """The app rendered against the synthetic league — no credentials needed."""
    monkeypatch.setenv("FF_DEMO", "1")
    return _run_app()


class TestRequiredWording:
    def test_the_phrase_is_what_yahoo_asked_for(self):
        """Yahoo's terms quote this sentence. Rewording it is a breach."""
        assert ATTRIBUTION_TEXT == "Fantasy data provided by Yahoo Fantasy"

    @RENDERERS
    def test_every_rendering_contains_the_phrase_verbatim(self, render):
        assert ATTRIBUTION_TEXT in render()

    @RENDERERS
    def test_demo_mode_still_contains_the_phrase_verbatim(self, render):
        """The demo qualifier must sit around the sentence, never inside it."""
        assert ATTRIBUTION_TEXT in render(demo=True)


class TestHyperlink:
    def test_url_is_an_official_yahoo_fantasy_page(self):
        assert YAHOO_FANTASY_URL.startswith("https://")
        assert YAHOO_FANTASY_URL.endswith(".yahoo.com/") or ".yahoo.com/" in YAHOO_FANTASY_URL

    def test_markdown_renders_a_link(self):
        assert f"[{ATTRIBUTION_TEXT}]({YAHOO_FANTASY_URL})" in attribution_markdown()

    def test_html_renders_an_anchor(self):
        html = attribution_html()
        assert f'href="{YAHOO_FANTASY_URL}"' in html
        assert f">{ATTRIBUTION_TEXT}</a>" in html

    def test_text_form_includes_the_url(self):
        """A terminal cannot hyperlink, so the URL has to be readable."""
        assert YAHOO_FANTASY_URL in attribution_text()


class TestDemoModeIsHonest:
    """Demo mode displays no Yahoo data at all.

    Attributing invented projections to Yahoo misrepresents them in the opposite
    direction from the one the terms guard against, so the qualifier is part of
    complying rather than an exception to it.
    """

    @RENDERERS
    def test_demo_says_the_figures_are_synthetic(self, render):
        assert "synthetic" in render(demo=True).lower()

    @RENDERERS
    def test_real_mode_says_no_such_thing(self, render):
        assert "synthetic" not in render().lower()


class TestUnionReportPage:
    def test_rendered_report_html_carries_the_footer(self):
        from ff_agent.models import Report
        from ff_agent.pipelines.tasks import _render_html

        html = _render_html(Report(report_id="t-01", kind="waiver_report", week=9))
        assert ATTRIBUTION_TEXT in html
        assert YAHOO_FANTASY_URL in html

    def test_footer_comes_last(self):
        """A "footer" rendered above the content is not a footer."""
        from ff_agent.models import Recommendation, Report, ToolResult
        from ff_agent.pipelines.tasks import _render_html

        result = ToolResult(
            tool="recommend_lineup",
            summary="Start Player A over Player B",
            recommendations=[
                Recommendation(
                    headline="Start A", action="Start A", reasoning="More points"
                )
            ],
        )
        html = _render_html(
            Report(report_id="t-01", kind="lineup_check", week=9, results=[result])
        )
        assert html.index(ATTRIBUTION_TEXT) > html.index("recommend_lineup")


class TestStreamlitFooter:
    """The app is run for real, because the failure modes here are not visible
    in the source.

    The first version of this footer ran from a `finally` on the theory that
    `st.stop()` raises. It does — but Streamlit *discards* every element written
    after a stop, so the block executed and rendered nothing. The attribution
    vanished from precisely the error pages it was supposed to cover, and the
    source read as though it worked. Hence `AppTest`.
    """

    def test_footer_is_the_last_thing_on_the_page(self, demo_app):
        captions = demo_app.main.caption
        assert captions, "no captions rendered at all — did the app fail to run?"
        assert ATTRIBUTION_TEXT in captions[-1].value
        assert YAHOO_FANTASY_URL in captions[-1].value

    def test_footer_survives_an_error_page(self, monkeypatch, tmp_path):
        """Formerly an `st.stop()` path, which silently dropped the footer."""
        from ff_agent.config import reset_caches

        monkeypatch.setenv("FF_DEMO", "1")
        monkeypatch.setenv("FF_LEAGUE_CONFIG", str(tmp_path / "missing.yaml"))
        reset_caches()

        app = _run_app()
        assert any("Could not load" in e.value for e in app.error), (
            "expected the config-failure page"
        )
        assert ATTRIBUTION_TEXT in app.main.caption[-1].value

    def test_footer_survives_an_unexpected_crash(self, monkeypatch):
        """A crash can leave Yahoo data on the page above it, still needing the
        footer."""
        from ff_agent.tools import registry

        def boom():
            raise RuntimeError("boom")

        monkeypatch.setenv("FF_DEMO", "1")
        monkeypatch.setattr(registry, "by_category", boom)

        app = _run_app()
        assert any("unexpected error" in e.value for e in app.error)
        assert ATTRIBUTION_TEXT in app.main.caption[-1].value

    def test_demo_mode_needs_no_league_identity(self, demo_app):
        """The exact configuration the container runs: FF_DEMO=1, nothing else.

        Making `config/league.yaml` a placeholder for the public repo turned the
        app's config guard into a dead end here — it called `get_league_config`,
        which demands a real FF_LEAGUE_ID, in the one mode that exists for having
        no league configured. The deployed app rendered an error page and no
        tabs.
        """
        assert not demo_app.error, [e.value for e in demo_app.error]
        assert len(demo_app.tabs) > 1, "demo mode rendered no tool tabs"

    def test_demo_mode_is_reflected_in_the_footer(self, demo_app):
        assert "synthetic" in demo_app.main.caption[-1].value.lower()

    def test_app_does_not_hardcode_the_sentence(self, source):
        """Hand-rolling the wording in the app defeats the single source."""
        assert "attribution_markdown" in source
        assert ATTRIBUTION_TEXT not in source
