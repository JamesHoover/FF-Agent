"""Deterministic analysis.

Everything in this package is pure Python math over `ff_agent.models` — no
network, no LLM, no I/O. That is the point: projections, optimal lineups, and
win probability must be reproducible and testable, and an LLM doing arithmetic
over 15 players is how you get confidently wrong advice.

The LLM's job (in `ff_agent/llm/`) is to explain what these functions compute.
"""

from ff_agent.analysis.optimizer import OptimalLineup, optimize_lineup
from ff_agent.analysis.projections import project_player, project_roster
from ff_agent.analysis.scoring import ScoringEngine
from ff_agent.analysis.strategy import current_phase, upside_weight

__all__ = [
    "OptimalLineup",
    "ScoringEngine",
    "current_phase",
    "optimize_lineup",
    "project_player",
    "project_roster",
    "upside_weight",
]
