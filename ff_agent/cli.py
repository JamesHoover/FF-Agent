"""Local CLI, for setup verification and running tools without Union.

    python -m ff_agent.cli doctor              # check config and credentials
    python -m ff_agent.cli sync-league         # what Yahoo reports about the league
    python -m ff_agent.cli tools               # list registered tools
    python -m ff_agent.cli run recommend_lineup
    python -m ff_agent.cli report waiver_report

Everything here runs entirely locally — no Union connection required — which
makes it the fastest way to iterate on a tool.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from typing import Any

from ff_agent.attribution import attribution_text


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)-8s %(name)s: %(message)s",
    )


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------
def cmd_doctor(args: argparse.Namespace) -> int:
    from ff_agent.config import get_league_config, get_secrets

    ok = True
    print("Configuration")
    print("-" * 60)

    try:
        config = get_league_config()
        print(f"  league.yaml        OK  ({config.league.league_key})")
        key_note = (
            f" ({config.league.my_team_key})"
            if config.league.my_team_key
            else " (key not set)"
        )
        print(f"  my team            {config.league.my_team_name}{key_note}")
        if (
            config.league.my_team_key is None
            and config.league.my_team_name.strip().upper().startswith("REPLACE_ME")
        ):
            # Not fatal: the demo league sets ownership itself, and you cannot
            # look up your team_key until Yahoo access works. But every tool
            # needs it against a real league, so say so now rather than at
            # "Could not identify your team" time.
            print("                     ^ not set — tools cannot identify your team on a")
            print("                       real league. Run `sync-league` once Yahoo works.")
        print(f"  scoring            {len(config.roster.starter_slots)} starting slots, "
              f"{config.scoring.ppr} PPR")
        print(f"  providers enabled  {', '.join(config.providers.enabled_names())}")
    except Exception as exc:  # noqa: BLE001
        print(f"  league.yaml        FAILED: {exc}")
        ok = False

    print()
    print("Credentials")
    print("-" * 60)
    secrets = get_secrets()
    for label, ready, needed_for in (
        ("Yahoo", secrets.yahoo_ready, "everything — required"),
        ("Anthropic", secrets.llm_ready, "written explanations and chat"),
        ("Odds API", secrets.odds_ready, "Vegas lines (optional)"),
    ):
        status = "OK " if ready else "MISSING"
        print(f"  {label:<18} {status}  ({needed_for})")
        if not ready and label == "Yahoo":
            ok = False

    if not secrets.yahoo_ready:
        print()
        print("  Fix: cp .env.example .env && python scripts/yahoo_auth.py")

    print()
    print("Tools")
    print("-" * 60)
    from ff_agent.tools import registry

    for spec in registry.all():
        flag = " (experimental)" if spec.experimental else ""
        print(f"  {spec.name:<22} [{spec.category}]{flag}")

    print()
    print("READY" if ok else "NOT READY — see above")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# sync-league
# ---------------------------------------------------------------------------
def cmd_discover(args: argparse.Namespace) -> int:
    """List the user's leagues so config/league.yaml can be filled in.

    Requires credentials only — not a valid league_id — because this is the step
    that tells you what the league_id is.
    """
    from ff_agent.data.yahoo.service import discover_leagues

    leagues = asyncio.run(discover_leagues(args.game_key))

    if not leagues:
        print(
            f"No {args.game_key.upper()} leagues found for this Yahoo account.\n"
            f"If you play in a past season, try: --game-key nfl (current) or a "
            f"numeric game key such as 449.",
            file=sys.stderr,
        )
        return 1

    print(f"Found {len(leagues)} league(s):\n")
    for league in leagues:
        print(f"  {league.get('name')}")
        print(f"    league_id:    {league.get('league_id')}")
        print(f"    season:       {league.get('season')}  (week {league.get('current_week')})")
        print(f"    teams:        {league.get('num_teams')}")
        if league.get("team_key"):
            print(f"    my_team_key:  {league['team_key']}")
            print(f"    my_team_name: {league['team_name']}")
        print()

    # Emit a paste-ready block for the most likely choice.
    primary = leagues[0]
    print("Paste into config/league.yaml under `league:`\n")
    print(f"  game_key: {primary.get('game_key', 'nfl')}")
    print(f'  league_id: "{primary.get("league_id")}"')
    if primary.get("team_key"):
        print(f'  my_team_key: "{primary["team_key"]}"')
        print(f'  my_team_name: "{primary["team_name"]}"')
    if len(leagues) > 1:
        print("\n(Showing the first league — pick whichever is yours from the list above.)")
    return 0


def cmd_sync_league(args: argparse.Namespace) -> int:
    """Print what Yahoo reports, to confirm config/league.yaml matches."""
    from ff_agent.config import get_league_config
    from ff_agent.data.yahoo.service import describe_league

    # Bootstrap: without a real league_id there is nothing to describe, so fall
    # through to discovery rather than failing on a config the user cannot fill
    # in yet.
    try:
        get_league_config()
    except Exception as exc:  # noqa: BLE001
        print(f"config/league.yaml is not usable yet ({exc}).\n", file=sys.stderr)
        print("Running discovery instead to find your league:\n", file=sys.stderr)
        args.game_key = getattr(args, "game_key", "nfl")
        return cmd_discover(args)

    info = asyncio.run(describe_league())

    metadata = info["metadata"]
    settings = info["settings"]

    print(f"League:   {metadata.get('name')} ({metadata.get('league_key')})")
    print(f"Season:   {metadata.get('season')}, currently week {metadata.get('current_week')}")
    print(f"Teams:    {metadata.get('num_teams')}")
    print(f"Scoring:  {settings.get('scoring_type')}")
    print(f"Waivers:  {settings.get('waiver_type')}, FAAB={settings.get('uses_faab')}")
    print(f"Playoffs: start week {settings.get('playoff_start_week')}, "
          f"{settings.get('num_playoff_teams')} teams")
    print(f"Trade deadline: {settings.get('trade_end_date')}")
    print()
    print("Roster positions (compare against roster.starters in league.yaml):")
    for rp in settings.get("roster_positions", []):
        print(f"  {rp['position']:<10} x{rp['count']}")
    print()
    print("Teams (set league.my_team_key to yours):")
    for team in info["teams"]:
        marker = " <-- detected as yours" if team["is_mine"] else ""
        print(f"  {team['team_key']:<24} {team['name']}"
              f"{f' ({team['manager']})' if team['manager'] else ''}{marker}")

    if not any(t["is_mine"] for t in info["teams"]):
        print()
        print("WARNING: could not detect your team. Set league.my_team_key above.")

    return 0


# ---------------------------------------------------------------------------
# tools / run
# ---------------------------------------------------------------------------
def cmd_tools(args: argparse.Namespace) -> int:
    from ff_agent.tools import registry

    for spec in registry.all():
        print(f"{spec.name}  [{spec.category}]"
              f"{'  (experimental)' if spec.experimental else ''}")
        print(f"  {spec.description}")
        schema = spec.params_model.model_json_schema()
        if properties := schema.get("properties"):
            print(f"  params: {', '.join(properties)}")
        print()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from ff_agent.tools import registry

    params: dict[str, Any] = json.loads(args.params) if args.params else {}

    async def _run():
        state = await _load_state(week=args.week, demo=args.demo)
        result = await registry.invoke(args.tool, state, params)
        if args.narrate:
            from ff_agent.llm import AdvisorLLM

            llm = AdvisorLLM()
            if llm.available:
                result.narrative = await llm.narrate(result)
            else:
                print("(skipping narration: ANTHROPIC_API_KEY not set)", file=sys.stderr)
        return result

    result = asyncio.run(_run())

    if args.json:
        print(result.model_dump_json(indent=2))
        return 0

    _print_result(result)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Run a full report recipe locally, without Union."""
    from ff_agent.pipelines.reports import build_report, save_report
    from ff_agent.pipelines.tasks import REPORT_RECIPES
    from ff_agent.tools import registry

    recipe = REPORT_RECIPES.get(args.kind)
    if recipe is None:
        print(f"Unknown kind '{args.kind}'. Available: {', '.join(sorted(REPORT_RECIPES))}",
              file=sys.stderr)
        return 1

    async def _run():
        state = await _load_state(week=args.week, demo=args.demo)
        results = []
        for tool_name, params in recipe:
            print(f"Running {tool_name}…", file=sys.stderr)
            try:
                results.append(await registry.invoke(tool_name, state, params))
            except Exception as exc:  # noqa: BLE001
                print(f"  {tool_name} failed: {exc}", file=sys.stderr)

        report = build_report(args.kind, state.current_week, results)

        if args.narrate:
            from ff_agent.llm import AdvisorLLM

            llm = AdvisorLLM()
            if llm.available:
                print("Writing narrative…", file=sys.stderr)
                narrative = await llm.write_report(
                    results, week=state.current_week, kind=args.kind
                )
                if results:
                    results[0].narrative = narrative
        return report

    report = asyncio.run(_run())
    path = save_report(report)

    print()
    print("=" * 70)
    print(f"{report.kind.replace('_', ' ').title()} — Week {report.week}")
    print("=" * 70)
    for result in report.results:
        if result.narrative:
            print()
            print(result.narrative)
        print()
        _print_result(result)

    print()
    print(attribution_text(demo=args.demo))
    print(f"\nSaved to {path}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------------------
# shared
# ---------------------------------------------------------------------------
async def _load_state(week: int | None = None, demo: bool = False):
    """Fetch league state, or build the synthetic one.

    Demo mode short-circuits every provider: the point is to run with no
    credentials at all, so enrichment is skipped rather than attempted and
    warned about.
    """
    from ff_agent.config import get_league_config

    if demo:
        from ff_agent.data.demo import build_demo_state

        # Deliberately no `config=` — see the note in app/streamlit_app.py.
        # Demo mode has to work with nothing configured, and `get_league_config`
        # requires a real FF_LEAGUE_ID.
        return build_demo_state(week=week or 9)

    from ff_agent.data.providers import enrich_league_state
    from ff_agent.data.yahoo import fetch_league_state

    config = get_league_config()
    state = await fetch_league_state(config, week=week)
    return await enrich_league_state(state, config)


def _print_result(result) -> None:
    print(f"--- {result.tool} ---")
    print(result.summary)
    for rec in result.recommendations:
        print()
        print(f"  {rec.headline}")
        print(f"  -> {rec.action}")
        if rec.reasoning:
            print(f"     {rec.reasoning}")
        print(f"     confidence: {rec.confidence.value}", end="")
        if rec.expected_value is not None:
            print(f", EV: {rec.expected_value:+.1f}")
        else:
            print()
        for risk in rec.risks:
            print(f"     risk: {risk}")
    if result.warnings:
        print()
        for warning in result.warnings:
            print(f"  ! {warning}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ff_agent.cli", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="check config and credentials").set_defaults(func=cmd_doctor)

    discover_parser = sub.add_parser(
        "discover", help="list your Yahoo leagues (needs credentials only)"
    )
    discover_parser.add_argument("--game-key", default="nfl")
    discover_parser.set_defaults(func=cmd_discover)

    sync_parser = sub.add_parser("sync-league", help="print what Yahoo reports")
    sync_parser.add_argument("--game-key", default="nfl")
    sync_parser.set_defaults(func=cmd_sync_league)
    sub.add_parser("tools", help="list registered tools").set_defaults(func=cmd_tools)

    run_parser = sub.add_parser("run", help="run one tool")
    run_parser.add_argument("tool")
    run_parser.add_argument("--params", help="JSON object of tool params")
    run_parser.add_argument("--week", type=int)
    run_parser.add_argument(
        "--demo", action="store_true",
        help="Use the synthetic demo league instead of Yahoo (no credentials needed)",
    )
    run_parser.add_argument("--narrate", action="store_true", help="add LLM explanation")
    run_parser.add_argument("--json", action="store_true", help="raw JSON output")
    run_parser.set_defaults(func=cmd_run)

    report_parser = sub.add_parser("report", help="run a report recipe locally")
    report_parser.add_argument(
        "kind", nargs="?", default="full",
        help="nightly_sync | waiver_report | lineup_check | final_lineup | full",
    )
    report_parser.add_argument("--week", type=int)
    report_parser.add_argument(
        "--demo", action="store_true",
        help="Use the synthetic demo league instead of Yahoo (no credentials needed)",
    )
    report_parser.add_argument("--narrate", action="store_true")
    report_parser.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
