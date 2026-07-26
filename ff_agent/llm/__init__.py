"""The reasoning layer.

Division of labor, which is the important design decision here:

* **Python computes.** Projections, optimal lineups, marginal waiver value, win
  probability — all deterministic, tested, reproducible. An LLM doing arithmetic
  over fifteen players is how you get confidently wrong advice.
* **Claude explains and routes.** It turns computed numbers into the reasoning,
  confidence, and tradeoff language the spec asks for, and in chat it decides
  which tool answers the question and calls it.

So Claude never invents a projection. It receives them.
"""

from ff_agent.llm.client import AdvisorLLM, LLMUnavailable

__all__ = ["AdvisorLLM", "LLMUnavailable"]
