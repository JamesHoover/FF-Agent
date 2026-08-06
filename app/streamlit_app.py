"""Streamlit UI for the fantasy football advisor.

Two ways to interact:

* **Tool panels** (sidebar) — run any registered tool with typed inputs. The
  forms are generated from each tool's Pydantic params model, so a new tool shows
  up here automatically with no UI code.
* **Chat** — free-form questions. Claude picks and calls the tools.

Deployed as a Union app; see `app/union_app.py`. Run locally with:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import streamlit as st

from ff_agent.attribution import attribution_markdown
from ff_agent.config import get_league_config, get_secrets, reset_caches
from ff_agent.data.demo import demo_config
from ff_agent.models import Confidence, LeagueState, Recommendation, ToolResult
from ff_agent.tools import registry
from ff_agent.tools.forms import FieldKind, FieldSpec, describe_params

logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="Fantasy Football Advisor",
    page_icon="🏈",
    layout="wide",
)

CONFIDENCE_STYLE = {
    Confidence.HIGH: ("🟢", "High confidence"),
    Confidence.MEDIUM: ("🟡", "Medium confidence"),
    Confidence.LOW: ("⚪", "Low confidence — close call"),
}


# ---------------------------------------------------------------------------
# Async bridge
# ---------------------------------------------------------------------------
def run_async(coro):
    """Run a coroutine from Streamlit's synchronous script context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Streamlit's newer runtimes may already have a loop; use a fresh one.
            raise RuntimeError
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner="Syncing league data from Yahoo…")
def load_state(week: int | None = None, demo: bool = False, _nonce: int = 0) -> dict:
    """Fetch and enrich league state, or build the synthetic one.

    Returns a dict rather than the model because Streamlit's cache pickles the
    result, and a plain dict round-trips more predictably. `_nonce` is how the
    refresh button busts the cache.
    """
    if demo:
        from ff_agent.data.demo import build_demo_state

        # No `config=` — the default is `demo_config()`, which layers the demo's
        # own identity over the committed scoring and roster rules. Passing
        # `get_league_config()` here would demand a real FF_LEAGUE_ID to build a
        # league that is entirely synthetic.
        return build_demo_state(week=week or 9).model_dump(mode="json")

    from ff_agent.data.providers import enrich_league_state
    from ff_agent.data.yahoo import fetch_league_state

    async def _load() -> LeagueState:
        config = get_league_config()
        state = await fetch_league_state(config, week=week)
        return await enrich_league_state(state, config)

    return run_async(_load()).model_dump(mode="json")


def get_state(week: int | None = None, demo: bool = False) -> LeagueState:
    nonce = st.session_state.get("refresh_nonce", 0)
    return LeagueState.model_validate(load_state(week, demo=demo, _nonce=nonce))


def demo_mode_requested() -> bool:
    """Whether to run on synthetic data.

    Defaults on when Yahoo is not configured, so the app is usable out of the
    box rather than showing a credentials wall — which is the state anyone
    waiting on Yahoo API approval is in.
    """
    if os.getenv("FF_DEMO", "").strip().lower() in {"1", "true", "yes"}:
        return True
    return st.session_state.get("demo_mode", not get_secrets().yahoo_ready)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render_recommendation(rec: Recommendation, *, index: int) -> None:
    icon, label = CONFIDENCE_STYLE.get(rec.confidence, ("•", rec.confidence.value))

    with st.container(border=True):
        st.markdown(f"#### {rec.headline}")
        st.markdown(f"**{rec.action}**")

        if rec.reasoning:
            st.markdown(rec.reasoning)

        cols = st.columns([1, 1])
        cols[0].caption(f"{icon} {label}")
        if rec.expected_value is not None:
            cols[1].caption(f"Expected value: {rec.expected_value:+.1f} pts")

        if rec.risks:
            with st.expander("Risks", expanded=False):
                for risk in rec.risks:
                    st.markdown(f"- {risk}")

        if rec.alternatives:
            with st.expander("Alternatives", expanded=False):
                for alt in rec.alternatives:
                    st.markdown(f"- {alt}")

        if rec.evidence:
            with st.expander("Supporting data", expanded=False):
                st.table(
                    [
                        {"Fact": e.label, "Value": e.value, "Source": e.source}
                        for e in rec.evidence
                    ]
                )


def render_result(result: ToolResult) -> None:
    st.subheader(result.summary)

    if result.narrative:
        st.markdown(result.narrative)
        st.divider()

    for i, rec in enumerate(result.recommendations):
        render_recommendation(rec, index=i)

    # Tool-specific tables. Keeping these in one place beats scattering
    # per-tool rendering across the app.
    detail = result.detail
    if lineup := detail.get("lineup"):
        st.markdown("##### Recommended lineup")
        st.dataframe(lineup, width="stretch", hide_index=True)
        if bench := detail.get("bench"):
            with st.expander("Bench"):
                st.dataframe(bench, width="stretch", hide_index=True)

    if ranked := detail.get("ranked"):
        st.markdown("##### All candidates evaluated")
        st.dataframe(ranked, width="stretch", hide_index=True)

    if players := detail.get("players"):
        st.markdown("##### Comparison")
        st.dataframe(players, width="stretch", hide_index=True)

    if lineup := detail.get("their_likely_lineup"):
        st.markdown("##### Their likely lineup")
        st.dataframe(lineup, width="stretch", hide_index=True)

    if standings := detail.get("standings"):
        st.markdown("##### Standings")
        st.dataframe(standings, width="stretch", hide_index=True)

    if result.warnings:
        with st.expander(f"⚠️ {len(result.warnings)} data caveat(s)"):
            for warning in result.warnings:
                st.caption(warning)

    with st.expander("Raw output (JSON)"):
        st.json(result.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Tool forms
# ---------------------------------------------------------------------------
def render_tool_form(spec, state: LeagueState) -> None:
    """Generate an input form from the tool's Pydantic params model.

    This is why a new tool needs no UI work: the schema drives the widgets. The
    schema interpretation itself lives in `ff_agent.tools.forms` so it can be
    tested without a Streamlit runtime.
    """
    values: dict[str, Any] = {}
    with st.form(key=f"form-{spec.name}"):
        st.caption(spec.description)

        for field in describe_params(spec.params_model):
            value = _render_field(field, f"{spec.name}-{field.name}", state)
            if value not in (None, "", []):
                values[field.name] = value

        submitted = st.form_submit_button("Run analysis", type="primary")

    if submitted:
        with st.spinner(f"Running {spec.name}…"):
            try:
                result = run_async(registry.invoke(spec.name, state, values))
            except Exception as exc:  # noqa: BLE001 — surfaced to the user
                st.error(f"{spec.name} failed: {exc}")
                st.exception(exc)
                return

            if spec.supports_narrative and st.session_state.get("use_llm", True):
                result.narrative = _narrate(result)

        st.session_state[f"result-{spec.name}"] = result.model_dump(mode="json")

    # Persist the last result across reruns so expanders do not wipe it.
    if cached := st.session_state.get(f"result-{spec.name}"):
        render_result(ToolResult.model_validate(cached))


#: Shown as the "leave unset" choice for optional enum fields.
UNSET = "(default)"


def _render_field(field: FieldSpec, key: str, state: LeagueState) -> Any:
    """Render one FieldSpec as a Streamlit widget and return its value."""
    if field.kind is FieldKind.ENUM:
        options = [UNSET, *field.options] if field.optional_enum else list(field.options)
        chosen = st.selectbox(field.label, options, help=field.description, key=key)
        return None if chosen == UNSET else chosen

    if field.kind is FieldKind.BOOLEAN:
        return st.checkbox(
            field.label,
            value=bool(field.default) if field.default is not None else True,
            help=field.description,
            key=key,
        )

    if field.kind is FieldKind.INTEGER:
        # `week` is the one field whose sensible default comes from the data
        # rather than the schema.
        fallback = state.current_week if field.name == "week" else 1
        return st.number_input(
            field.label,
            min_value=int(field.minimum) if field.minimum is not None else 0,
            max_value=int(field.maximum) if field.maximum is not None else 25,
            value=int(field.default) if field.default is not None else int(fallback),
            step=1,
            help=field.description,
            key=key,
        )

    if field.kind is FieldKind.NUMBER:
        return st.number_input(
            field.label,
            value=float(field.default) if field.default is not None else 0.0,
            help=field.description,
            key=key,
        )

    if field.kind is FieldKind.ARRAY:
        # The player-list case: a multiselect over everyone we know about beats
        # free text, because it removes the name-matching failure mode entirely.
        roster_names = sorted(
            {p.name for t in state.teams for p in t.players}
            | {p.name for p in state.free_agents}
        )
        return st.multiselect(field.label, roster_names, help=field.description, key=key)

    # A None default must render as an empty box, not the literal string "None"
    # — which would then be submitted and fail validation.
    return st.text_input(
        field.label,
        value="" if field.default is None else str(field.default),
        help=field.description,
        key=key,
    )


def _narrate(result: ToolResult) -> str | None:
    from ff_agent.llm import AdvisorLLM

    llm = AdvisorLLM()
    if not llm.available:
        return None
    try:
        return run_async(llm.narrate(result))
    except Exception as exc:  # noqa: BLE001 — the numbers are still valid
        st.caption(f"Narration unavailable: {exc}")
        return None


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
def render_chat(state: LeagueState) -> None:
    from ff_agent.llm import AdvisorLLM

    llm = AdvisorLLM()
    if not llm.available:
        st.info(
            "Chat needs `ANTHROPIC_API_KEY`. Set it in `.env` locally, or create the "
            "Union secret `ff-anthropic-api-key`. The tool panels work without it."
        )
        return

    st.caption(
        "Ask anything — who to start, whether to make a claim, how a trade looks. "
        "The agent runs the real analysis tools to answer."
    )

    history = st.session_state.setdefault("chat_history", [])
    display = st.session_state.setdefault("chat_display", [])

    for entry in display:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            if entry.get("tools"):
                st.caption(f"Tools used: {', '.join(entry['tools'])}")

    prompt = st.chat_input("e.g. Should I start Achane or Gibbs this week?")
    if not prompt:
        return

    display.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"), st.spinner("Thinking…"):
        try:
            turn = run_async(llm.chat(history, state))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Chat failed: {exc}")
            history.pop()
            display.pop()
            return

        st.markdown(turn.text)
        if turn.tools_called:
            st.caption(f"Tools used: {', '.join(dict.fromkeys(turn.tools_called))}")
        for result in turn.tool_results:
            with st.expander(f"Detail: {result.tool}"):
                render_result(result)

    display.append(
        {"role": "assistant", "content": turn.text, "tools": list(dict.fromkeys(turn.tools_called))}
    )


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def render_reports() -> None:
    from ff_agent.pipelines.reports import list_reports

    reports = list_reports(limit=20)
    if not reports:
        st.info(
            "No saved reports yet. Scheduled runs write them here; you can also "
            "generate one from the tool panels."
        )
        return

    labels = [
        f"{r.kind.replace('_', ' ').title()} — Week {r.week} — {r.generated_at:%b %d %H:%M}"
        for r in reports
    ]
    choice = st.selectbox("Report", range(len(reports)), format_func=lambda i: labels[i])
    report = reports[choice]

    st.markdown(f"### {report.headline}")
    st.caption(f"Generated {report.generated_at:%A %B %d, %Y at %H:%M} UTC")

    for result in report.results:
        with st.expander(result.tool, expanded=bool(result.recommendations)):
            render_result(result)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
# What the footer says about the data on screen. Re-initialized on every script
# run (Streamlit re-executes this module top to bottom), so it never carries a
# stale value the way `st.session_state` would. `main` updates it once the mode
# is actually known — which can be *after* the initial guess, since a failed
# Yahoo load falls back to the demo league.
_page = {"demo": False}


def render_footer() -> None:
    """Attribution footer, required on every page showing Yahoo Fantasy data.

    This app is a single Streamlit page with tabs, so one call at the bottom of
    the script covers every tab.

    Reaching that call on the error paths is the fiddly part. Streamlit
    *discards* anything written after `st.stop()` — a `finally` block does run,
    but its elements never reach the page. So `main` returns instead of stopping,
    and unexpected exceptions are caught below, which leaves ordinary control
    flow as the only way the script ends.
    """
    st.divider()
    st.caption(attribution_markdown(demo=_page["demo"]))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("🏈 Fantasy Football Advisor")

    secrets = get_secrets()
    demo = demo_mode_requested()
    _page["demo"] = demo

    # Config must load in either mode — the demo league still reads scoring and
    # roster shape from it. It just must not be loaded the *same* way: the demo
    # supplies its own league identity, and checking the real one here dead-ends
    # the app on an error page in exactly the configuration the container runs
    # (FF_DEMO=1, no FF_LEAGUE_ID), which is the one demo mode exists to serve.
    try:
        demo_config() if demo else get_league_config()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load `config/league.yaml`: {exc}")
        return

    if demo:
        st.warning(
            "**Demo mode — synthetic data.** Player names are real; every "
            "projection, score, and roster is invented. Do not make roster "
            "decisions from this. "
            + (
                "Connect Yahoo to use your real league."
                if not secrets.yahoo_ready
                else "Turn off *Use demo league* in the sidebar to use your real league."
            )
        )
    elif not secrets.yahoo_ready:
        # Unreachable in practice (demo defaults on without Yahoo), but explicit
        # beats a confusing empty page if that default ever changes.
        st.error(
            "**Yahoo credentials are not configured.** Copy `.env.example` to "
            "`.env` and run `python scripts/yahoo_auth.py`."
        )
        return

    # -- sidebar ------------------------------------------------------------
    with st.sidebar:
        st.markdown("### Advisory only")
        st.caption(
            "This agent reads your league and recommends. It cannot set lineups, "
            "make claims, or accept trades — every action stays with you."
        )
        st.divider()

        if st.button("🔄 Refresh league data", width="stretch"):
            st.session_state["refresh_nonce"] = st.session_state.get("refresh_nonce", 0) + 1
            reset_caches()
            st.cache_data.clear()
            st.rerun()

        st.checkbox(
            "Use demo league",
            value=demo,
            key="demo_mode",
            disabled=not secrets.yahoo_ready,
            help=(
                "Synthetic data — no credentials needed."
                if not secrets.yahoo_ready
                else "Switch between the demo league and your real Yahoo league."
            ),
        )

        # The LLM is optional. Presenting the toggle as available when there is
        # no key just produces a silent no-op and a confused user.
        llm_ready = secrets.llm_ready
        st.checkbox(
            "Write explanations with Claude",
            value=llm_ready,
            key="use_llm",
            disabled=not llm_ready,
            help=(
                "Needs ANTHROPIC_API_KEY. Without it you still get every "
                "recommendation, confidence level, and risk — just phrased from "
                "templates instead of written prose."
                if not llm_ready
                else "Off: numbers only, no LLM calls."
            ),
        )

    try:
        state = get_state(demo=demo)
    except Exception as exc:  # noqa: BLE001
        if demo:
            # Nothing to fall back to; the demo builder itself failed.
            st.error(f"Could not build the demo league: {exc}")
            st.exception(exc)
            return

        # Having credentials is not the same as having working access — Yahoo
        # gates the Fantasy API behind a separate approval, so a configured app
        # can still be refused. Fall back rather than dead-ending on an error the
        # user cannot act on from here.
        st.error(
            "**Could not load your Yahoo league.** Showing the demo league "
            f"instead.\n\n`{exc}`"
        )
        if "additional_authorization_required" in str(exc):
            st.info(
                "Yahoo returned `additional_authorization_required`. That means the "
                "Fantasy Sports API has not been approved for your developer "
                "account — apply at https://sports.yahoo.com/developer/ . Your "
                "credentials themselves are fine."
            )
        demo = _page["demo"] = True
        state = get_state(demo=True)

    with st.sidebar:
        st.divider()
        st.markdown(f"**{state.league_name}**")
        st.caption(f"Week {state.current_week} · {state.season} season")
        if team := state.my_team:
            st.metric(team.name, team.record, f"{team.points_for:.0f} pts")
            if team.faab_remaining is not None:
                st.caption(f"FAAB remaining: ${team.faab_remaining}")
        st.caption(f"Data: {', '.join(state.providers_used) or 'yahoo'}")
        if state.provider_warnings:
            with st.expander(f"⚠️ {len(state.provider_warnings)} caveat(s)"):
                for warning in state.provider_warnings:
                    st.caption(warning)

    # -- main area ----------------------------------------------------------
    grouped = registry.by_category()
    category_order = ["weekly", "analysis", "season", "reference"]
    ordered = [c for c in category_order if c in grouped] + [
        c for c in grouped if c not in category_order
    ]

    # Build the tab list as (label, renderer) pairs so the order can change
    # without the index arithmetic drifting out of sync with it.
    panels: list[tuple[str, Any]] = []

    def tool_panel(category: str):
        def render() -> None:
            specs = grouped[category]
            picked = st.radio(
                "Tool",
                range(len(specs)),
                format_func=lambda i, s=specs: (
                    s[i].name.replace("_", " ").title()
                    + (" (experimental)" if s[i].experimental else "")
                ),
                horizontal=True,
                key=f"pick-{category}",
            )
            spec = specs[picked]
            if spec.experimental:
                st.warning(
                    "This tool is scaffolded but not finished — see its module "
                    "docstring for what is missing."
                )
            render_tool_form(spec, state)

        return render

    chat_panel = ("💬 Chat", lambda: render_chat(state))

    # Chat needs an API key. When there isn't one it goes last, because a dead
    # tab in the default position makes the app look broken rather than degraded.
    if secrets.llm_ready:
        panels.append(chat_panel)
    panels += [(category.title(), tool_panel(category)) for category in ordered]
    panels.append(("📄 Reports", render_reports))
    if not secrets.llm_ready:
        panels.append(chat_panel)

    for tab, (_, render) in zip(st.tabs([label for label, _ in panels]), panels, strict=True):
        with tab:
            render()


try:
    main()
except Exception as exc:  # noqa: BLE001
    # A crash partway through can still leave Yahoo data on the page above it,
    # so the footer has to survive one. Catching is what lets the script reach
    # `render_footer` — an escaping exception would take the footer with it.
    #
    # `st.rerun()` and `st.stop()` raise from BaseException, not Exception, so
    # Streamlit's own control flow passes through this untouched.
    st.error("The advisor hit an unexpected error.")
    st.exception(exc)

render_footer()
