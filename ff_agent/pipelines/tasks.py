"""Flyte 2 tasks and schedules.

Task graph, deliberately decomposed so each piece is independently runnable and
debuggable:

    sync_league_state ──┬─→ run_tool ──→ (any single analysis)
                        └─→ weekly_report ──→ narrated digest

The triggers below match when fantasy decisions actually get made, not an
arbitrary daily tick:

| Trigger          | When (ET)        | Why then                                    |
|------------------|------------------|---------------------------------------------|
| `nightly_sync`   | 5:00am daily     | Warm the cache; catch overnight injury news  |
| `waiver_report`  | 7:00am Tuesday   | MNF is settled and the wire has processed    |
| `lineup_check`   | 4:00pm Thursday  | Before TNF locks those players               |
| `final_lineup`   | 11:00am Sunday   | After inactives, before the 1pm kickoffs     |

All crons are declared in `America/New_York` rather than UTC on purpose: a UTC
cron drifts an hour relative to Eastern when DST ends in November — which lands
squarely in the fantasy playoffs, exactly when a mistimed lineup check hurts most.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

import flyte
import flyte.report

from ff_agent.attribution import attribution_html
from ff_agent.config import get_league_config
from ff_agent.models import LeagueState, Report, ToolResult
from ff_agent.pipelines.environments import analysis_env, sync_env
from ff_agent.pipelines.reports import build_report, save_report

logger = logging.getLogger(__name__)

TIMEZONE = "America/New_York"


# ---------------------------------------------------------------------------
# Data sync
# ---------------------------------------------------------------------------
@sync_env.task(
    # Yahoo throttles with a nonstandard 999; backing off well past the first
    # retry is what actually gets the sync through.
    retries=flyte.RetryStrategy(
        count=3,
        backoff=flyte.Backoff(base=timedelta(seconds=5), factor=2.0, cap=timedelta(minutes=2)),
    ),
    timeout=600,
    cache=flyte.Cache(behavior="auto", version_override="v1", ignored_inputs=("as_of",)),
)
async def sync_league_state(
    week: int | None = None,
    include_free_agents: bool = True,
    as_of: datetime | None = None,
) -> LeagueState:
    """Fetch Yahoo league state and enrich it with every enabled provider.

    Cached, so downstream analysis in the same hour reuses one snapshot rather
    than hammering Yahoo. `as_of` is ignored for caching purposes — it is only
    there so triggers can record their scheduled fire time without busting the
    cache on every run.
    """
    from ff_agent.data.providers import enrich_league_state
    from ff_agent.data.yahoo import fetch_league_state

    config = get_league_config()
    logger.info("Syncing %s (week=%s)", config.league.league_key, week or "current")

    state = await fetch_league_state(
        config, week=week, include_free_agents=include_free_agents
    )
    state = await enrich_league_state(state, config)

    logger.info(
        "Synced week %s: %d teams, %d free agents, providers=%s",
        state.current_week,
        len(state.teams),
        len(state.free_agents),
        state.providers_used,
    )
    for warning in state.provider_warnings:
        logger.warning("Provider warning: %s", warning)

    return state


# ---------------------------------------------------------------------------
# Single-tool execution
# ---------------------------------------------------------------------------
@analysis_env.task(retries=2, timeout=600)
async def run_tool(
    tool_name: str,
    params: dict[str, Any] | None = None,
    week: int | None = None,
    narrate: bool = True,
) -> ToolResult:
    """Run one tool end to end, optionally with LLM narration.

    This is what the app calls for on-demand analysis, and it is also the easiest
    thing to invoke by hand when debugging a single tool:

        flyte run ff_agent/pipelines/tasks.py run_tool \\
            --tool_name recommend_lineup --narrate false
    """
    from ff_agent.tools import registry

    state = await sync_league_state(week=week)
    result = await registry.invoke(tool_name, state, params or {})

    if narrate:
        result.narrative = await _narrate(result)

    return result


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
#: Which tools each report kind runs. Adding a tool to a report is a one-line
#: change here — the reason the tool registry exists.
REPORT_RECIPES: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "nightly_sync": [
        ("season_outlook", {}),
    ],
    "waiver_report": [
        ("recommend_waivers", {"limit": 8}),
        ("season_outlook", {}),
        ("explore_trades", {"limit": 3}),
    ],
    "lineup_check": [
        ("recommend_lineup", {}),
        ("analyze_opponent", {}),
    ],
    "final_lineup": [
        ("recommend_lineup", {}),
        ("analyze_opponent", {}),
        ("recommend_waivers", {"limit": 3}),
    ],
    "full": [
        ("recommend_lineup", {}),
        ("analyze_opponent", {}),
        ("recommend_waivers", {"limit": 6}),
        ("explore_trades", {"limit": 3}),
        ("season_outlook", {}),
    ],
}


@analysis_env.task(
    retries=2,
    timeout=1800,
    report=True,  # renders the narrative in the Union run UI
    triggers=(
        # Nightly: keep the data warm and surface overnight injury news.
        flyte.Trigger(
            name="nightly_sync",
            automation=flyte.Cron("0 5 * * *", timezone=TIMEZONE),
            description="Nightly data sync and season check (5:00am ET)",
            inputs={"kind": "nightly_sync", "as_of": flyte.TriggerTime},
        ),
        # Tuesday morning: Monday night is settled, waivers have processed.
        flyte.Trigger(
            name="waiver_report",
            automation=flyte.Cron("0 7 * * 2", timezone=TIMEZONE),
            description="Waiver wire targets and FAAB bids (7:00am ET Tuesday)",
            inputs={"kind": "waiver_report", "as_of": flyte.TriggerTime},
        ),
        # Thursday afternoon: before TNF locks those players.
        flyte.Trigger(
            name="lineup_check",
            automation=flyte.Cron("0 16 * * 4", timezone=TIMEZONE),
            description="Pre-Thursday-night lineup check (4:00pm ET Thursday)",
            inputs={"kind": "lineup_check", "as_of": flyte.TriggerTime},
        ),
        # Sunday late morning: inactives are out, 1pm games have not started.
        flyte.Trigger(
            name="final_lineup",
            automation=flyte.Cron("0 11 * * 0", timezone=TIMEZONE),
            description="Final lineup and opponent analysis (11:00am ET Sunday)",
            inputs={"kind": "final_lineup", "as_of": flyte.TriggerTime},
        ),
    ),
)
async def weekly_report(
    kind: str = "full",
    week: int | None = None,
    as_of: datetime | None = None,
) -> Report:
    """Run a report recipe and write the narrated digest.

    Every trigger points at this one task with a different `kind`, so the
    schedule is data rather than four near-identical task definitions.
    """
    recipe = REPORT_RECIPES.get(kind)
    if recipe is None:
        raise ValueError(
            f"Unknown report kind '{kind}'. Available: {', '.join(sorted(REPORT_RECIPES))}"
        )

    from ff_agent.tools import registry

    state = await sync_league_state(week=week)
    target_week = state.current_week

    results: list[ToolResult] = []
    with flyte.group(f"{kind}-tools"):
        for tool_name, params in recipe:
            try:
                results.append(await registry.invoke(tool_name, state, params))
            except Exception as exc:  # noqa: BLE001 — one bad tool must not lose the report
                logger.exception("Tool %s failed during %s report", tool_name, kind)
                results.append(
                    ToolResult(
                        tool=tool_name,
                        summary=f"{tool_name} failed: {exc}",
                        week=target_week,
                        warnings=[str(exc)],
                    )
                )

    report = build_report(kind, target_week, results)
    report.headline = await _write_report_narrative(results, target_week, kind) or report.headline

    # Surface the digest in the Union UI so the run itself is readable.
    try:
        await flyte.report.log.aio(_render_html(report), do_flush=True)
    except Exception:  # noqa: BLE001 — reporting is a nicety, never load-bearing
        logger.debug("Union report rendering unavailable", exc_info=True)

    save_report(report)
    return report


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------
async def _narrate(result: ToolResult) -> str | None:
    """Narrate one result, tolerating a missing API key."""
    from ff_agent.llm import AdvisorLLM, LLMUnavailable

    llm = AdvisorLLM()
    if not llm.available:
        logger.info("Skipping narration: ANTHROPIC_API_KEY not set")
        return None
    try:
        return await llm.narrate(result)
    except LLMUnavailable:
        return None
    except Exception as exc:  # noqa: BLE001 — the numbers still stand without prose
        logger.warning("Narration failed: %s", exc)
        return None


async def _write_report_narrative(
    results: list[ToolResult], week: int, kind: str
) -> str | None:
    from ff_agent.llm import AdvisorLLM

    llm = AdvisorLLM()
    if not llm.available:
        return None
    try:
        narrative = await llm.write_report(results, week=week, kind=kind)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Report narration failed: %s", exc)
        return None

    # Attach to the first result so the app can render it alongside the numbers.
    if results:
        results[0].narrative = narrative
    # First line doubles as the headline.
    return narrative.strip().split("\n")[0][:200] if narrative else None


def _render_html(report: Report) -> str:
    """Minimal HTML for the Union run report tab."""
    narrative = next((r.narrative for r in report.results if r.narrative), "")
    sections = "".join(
        f"<h3>{r.tool}</h3><p><em>{r.summary}</em></p>"
        + "".join(
            f"<div style='margin:8px 0;padding:8px;border-left:3px solid #888'>"
            f"<strong>{rec.headline}</strong><br>{rec.action}<br>"
            f"<small>{rec.reasoning} (confidence: {rec.confidence.value})</small></div>"
            for rec in r.recommendations
        )
        for r in report.results
    )
    warnings = (
        "<h3>Data caveats</h3><ul>"
        + "".join(f"<li>{w}</li>" for w in report.warnings)
        + "</ul>"
        if report.warnings
        else ""
    )
    return (
        f"<h2>{report.kind.replace('_', ' ').title()} — Week {report.week}</h2>"
        f"<div style='white-space:pre-wrap'>{narrative}</div>"
        f"{sections}{warnings}"
        # Yahoo's terms require attribution in the footer of every page showing
        # their data, and the Union run report is such a page.
        f"{attribution_html()}"
    )


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Run against Union with the config in ~/.flyte/config.yaml:
    #     python ff_agent/pipelines/tasks.py
    # For a purely local run (no Union), see `python -m ff_agent.cli report`.
    flyte.init_from_config()
    run = flyte.with_runcontext(name="manual-full-report").run(weekly_report, kind="full")
    print(f"Run: {run.name}")
    print(f"URL: {run.url}")
