"""Streamlit UI for the fantasy football advisor.

Two ways to interact:

* **Tool panels** (sidebar) — run any registered tool with typed inputs. The
  forms are generated from each tool's Pydantic params model, so a new tool shows
  up here automatically with no UI code.
* **Chat** — free-form questions. Claude picks and calls the tools.

Deployed as a Union app; see `app/app.py`. Run locally with:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import streamlit as st

from ff_agent.config import get_league_config, get_secrets, reset_caches
from ff_agent.models import Confidence, LeagueState, Recommendation, ToolResult
from ff_agent.tools import registry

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
def load_state(week: int | None = None, _nonce: int = 0) -> dict:
    """Fetch and enrich league state.

    Returns a dict rather than the model because Streamlit's cache pickles the
    result, and a plain dict round-trips more predictably. `_nonce` is how the
    refresh button busts the cache.
    """
    from ff_agent.data.providers import enrich_league_state
    from ff_agent.data.yahoo import fetch_league_state

    async def _load() -> LeagueState:
        config = get_league_config()
        state = await fetch_league_state(config, week=week)
        return await enrich_league_state(state, config)

    return run_async(_load()).model_dump(mode="json")


def get_state(week: int | None = None) -> LeagueState:
    nonce = st.session_state.get("refresh_nonce", 0)
    return LeagueState.model_validate(load_state(week, _nonce=nonce))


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
        st.dataframe(lineup, use_container_width=True, hide_index=True)
        if bench := detail.get("bench"):
            with st.expander("Bench"):
                st.dataframe(bench, use_container_width=True, hide_index=True)

    if ranked := detail.get("ranked"):
        st.markdown("##### All candidates evaluated")
        st.dataframe(ranked, use_container_width=True, hide_index=True)

    if players := detail.get("players"):
        st.markdown("##### Comparison")
        st.dataframe(players, use_container_width=True, hide_index=True)

    if lineup := detail.get("their_likely_lineup"):
        st.markdown("##### Their likely lineup")
        st.dataframe(lineup, use_container_width=True, hide_index=True)

    if standings := detail.get("standings"):
        st.markdown("##### Standings")
        st.dataframe(standings, use_container_width=True, hide_index=True)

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

    This is why a new tool needs no UI work: the schema drives the widgets.
    """
    schema = spec.params_model.model_json_schema()
    properties: dict[str, Any] = schema.get("properties", {})
    required = set(schema.get("required", []))

    values: dict[str, Any] = {}
    with st.form(key=f"form-{spec.name}"):
        st.caption(spec.description)

        for field_name, field_schema in properties.items():
            label = field_name.replace("_", " ").title()
            help_text = field_schema.get("description")
            widget_key = f"{spec.name}-{field_name}"

            value = _render_field(
                field_name, field_schema, label, help_text, widget_key, state, required
            )
            if value not in (None, "", []):
                values[field_name] = value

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


def _render_field(
    field_name: str,
    field_schema: dict,
    label: str,
    help_text: str | None,
    key: str,
    state: LeagueState,
    required: set[str],
) -> Any:
    """Map one JSON-schema property to a Streamlit widget."""
    # Enums become selectboxes.
    enum_values = field_schema.get("enum")
    if not enum_values:
        for variant in field_schema.get("anyOf", []):
            if "enum" in variant:
                enum_values = variant["enum"]
                break
    if enum_values:
        options = list(enum_values)
        if field_name not in required:
            options = ["(default)", *options]
        chosen = st.selectbox(label, options, help=help_text, key=key)
        return None if chosen == "(default)" else chosen

    schema_type = field_schema.get("type")
    if schema_type is None:
        # Optional fields arrive as anyOf[type, null].
        types = [v.get("type") for v in field_schema.get("anyOf", []) if v.get("type")]
        schema_type = next((t for t in types if t != "null"), "string")

    if schema_type == "boolean":
        return st.checkbox(
            label,
            value=bool(field_schema.get("default", True)),
            help=help_text,
            key=key,
        )

    if schema_type == "integer":
        default = field_schema.get("default")
        return st.number_input(
            label,
            min_value=field_schema.get("minimum", 0),
            max_value=field_schema.get("maximum", 25) if field_name != "week" else 18,
            value=(
                default
                if default is not None
                else (state.current_week if field_name == "week" else 1)
            ),
            step=1,
            help=help_text,
            key=key,
        )

    if schema_type == "number":
        return st.number_input(
            label, value=float(field_schema.get("default", 0.0)), help=help_text, key=key
        )

    if schema_type == "array":
        # The player-list case: a multiselect over everyone we know about beats
        # free text, because it removes the name-matching failure mode entirely.
        roster_names = sorted(
            {p.name for t in state.teams for p in t.players}
            | {p.name for p in state.free_agents}
        )
        return st.multiselect(label, roster_names, help=help_text, key=key)

    return st.text_input(label, value=str(field_schema.get("default", "")), help=help_text, key=key)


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
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("🏈 Fantasy Football Advisor")

    secrets = get_secrets()
    if not secrets.yahoo_ready:
        st.error(
            "**Yahoo credentials are not configured.**\n\n"
            "Locally: copy `.env.example` to `.env` and run "
            "`python scripts/yahoo_auth.py`.\n\n"
            "On Union: create the secrets `ff-yahoo-client-id`, "
            "`ff-yahoo-client-secret`, and `ff-yahoo-refresh-token`."
        )
        st.stop()

    # Fail here with a clear message rather than deep inside a tool call.
    try:
        get_league_config()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load `config/league.yaml`: {exc}")
        st.stop()

    # -- sidebar ------------------------------------------------------------
    with st.sidebar:
        st.markdown("### Advisory only")
        st.caption(
            "This agent reads your league and recommends. It cannot set lineups, "
            "make claims, or accept trades — every action stays with you."
        )
        st.divider()

        if st.button("🔄 Refresh league data", use_container_width=True):
            st.session_state["refresh_nonce"] = st.session_state.get("refresh_nonce", 0) + 1
            reset_caches()
            st.cache_data.clear()
            st.rerun()

        st.checkbox(
            "Write explanations with Claude",
            value=True,
            key="use_llm",
            help="Off: numbers only, no LLM calls.",
        )

    try:
        state = get_state()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load league data: {exc}")
        st.exception(exc)
        st.stop()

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

    tab_labels = ["💬 Chat", *[c.title() for c in ordered], "📄 Reports"]
    tabs = st.tabs(tab_labels)

    with tabs[0]:
        render_chat(state)

    for offset, category in enumerate(ordered, start=1):
        with tabs[offset]:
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

    with tabs[-1]:
        render_reports()


main()
