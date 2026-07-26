"""Report persistence.

Scheduled runs produce reports; the app reads them. Flyte task outputs are
already durable and addressable, so the app's normal path is to list recent runs
of `weekly_report` and read their outputs — no separate database.

This module holds the report-construction helper and a small local-file store
used for development and as a convenience index.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from ff_agent.config import cache_dir, get_league_config
from ff_agent.models import Report, ToolResult

logger = logging.getLogger(__name__)


def build_report(
    kind: str,
    week: int,
    results: list[ToolResult],
    *,
    headline: str = "",
) -> Report:
    """Assemble a `Report` from tool results."""
    now = datetime.now(UTC)
    return Report(
        report_id=f"{kind}-{week:02d}-{now:%Y%m%d-%H%M%S}",
        kind=kind,
        week=week,
        generated_at=now,
        headline=headline or _derive_headline(results),
        results=results,
        # Deduplicate: the same provider warning surfaces in every tool result.
        warnings=sorted({w for r in results for w in r.warnings}),
    )


def _derive_headline(results: list[ToolResult]) -> str:
    """Use the first result that has something actionable to say."""
    for result in results:
        if result.recommendations:
            return result.recommendations[0].headline
    return results[0].summary if results else "No analysis produced"


# ---------------------------------------------------------------------------
# Local store
# ---------------------------------------------------------------------------
def _store_dir() -> Path:
    d = cache_dir() / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_report(report: Report) -> Path:
    """Write a report to the local store and prune old ones."""
    path = _store_dir() / f"{report.report_id}.json"
    path.write_text(report.model_dump_json(indent=2))
    _prune()
    logger.info("Saved report %s", report.report_id)
    return path


def load_report(report_id: str) -> Report | None:
    path = _store_dir() / f"{report_id}.json"
    if not path.exists():
        return None
    try:
        return Report.model_validate_json(path.read_text())
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("Could not read report %s: %s", report_id, exc)
        return None


def list_reports(limit: int = 20) -> list[Report]:
    """Recent reports, newest first."""
    paths = sorted(_store_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    reports = []
    for path in paths[:limit]:
        try:
            reports.append(Report.model_validate_json(path.read_text()))
        except (json.JSONDecodeError, ValueError):
            continue
    return reports


def latest_report(kind: str | None = None) -> Report | None:
    for report in list_reports(limit=40):
        if kind is None or report.kind == kind:
            return report
    return None


def _prune() -> None:
    """Keep only the configured number of reports."""
    try:
        retain = get_league_config().reporting.retain_reports
    except Exception:  # noqa: BLE001 — pruning must never break a run
        retain = 40
    paths = sorted(_store_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in paths[retain:]:
        stale.unlink(missing_ok=True)
