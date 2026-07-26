"""The tool registry.

This is the extension point for the whole project. A tool is a plain function
that takes a `LeagueState` plus a typed params model and returns a `ToolResult`.
Register it with `@tool` and it is immediately available to:

* the Streamlit app (rendered from `spec.params_model`'s JSON schema),
* Claude (exposed as an Anthropic tool definition via `spec.to_anthropic()`),
* the scheduled Flyte tasks,
* the CLI.

Adding a tool means writing one file and importing it in `__init__.py`. Nothing
else changes. That property is the thing to protect as this grows through the
season.

Tools must be pure: they receive state, they do not fetch it. That is what keeps
them testable against a fixture and cheap to call repeatedly in the app.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel

from ff_agent.models import LeagueState, ToolResult
from ff_agent.safety import assert_intent_allowed

logger = logging.getLogger(__name__)

P = TypeVar("P", bound=BaseModel)

#: A tool handler. Sync or async; the registry normalizes.
ToolHandler = Callable[..., ToolResult | Awaitable[ToolResult]]


class NoParams(BaseModel):
    """For tools that need nothing beyond league state."""


@dataclass(frozen=True)
class ToolSpec:
    """Everything the app and the LLM need to know about a tool."""

    name: str
    description: str
    params_model: type[BaseModel]
    handler: ToolHandler
    #: Grouping for the app sidebar.
    category: str = "analysis"
    #: Whether this tool benefits from LLM narration. Comparison and trade tools
    #: do; a raw standings dump does not.
    supports_narrative: bool = True
    #: Shown in the UI when a tool is scaffolded but not yet fully built.
    experimental: bool = False

    def to_anthropic(self) -> dict[str, Any]:
        """Render as an Anthropic tool definition.

        The description is prescriptive about *when* to call the tool, not just
        what it does — that materially improves whether Claude reaches for it at
        the right moment.
        """
        schema = self.params_model.model_json_schema()
        # Anthropic's strict mode requires this and Pydantic does not emit it.
        schema.setdefault("additionalProperties", False)
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": schema,
        }


class ToolRegistry:
    """Ordered collection of tools, keyed by name."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered")
        assert_intent_allowed(spec.name)  # refuse any write-implying tool name
        self._tools[spec.name] = spec
        logger.debug("Registered tool %s", spec.name)

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise KeyError(
                f"Unknown tool '{name}'. Available: {', '.join(sorted(self._tools))}"
            ) from None

    def all(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def by_category(self) -> dict[str, list[ToolSpec]]:
        grouped: dict[str, list[ToolSpec]] = {}
        for spec in self._tools.values():
            grouped.setdefault(spec.category, []).append(spec)
        return grouped

    def anthropic_definitions(self) -> list[dict[str, Any]]:
        return [spec.to_anthropic() for spec in self._tools.values()]

    async def invoke(
        self,
        name: str,
        state: LeagueState,
        params: dict[str, Any] | BaseModel | None = None,
    ) -> ToolResult:
        """Run a tool by name.

        This is the single dispatch point — the app, the LLM tool loop, and the
        scheduled tasks all come through here, so validation and the safety check
        happen exactly once.
        """
        assert_intent_allowed(name)
        spec = self.get(name)

        if isinstance(params, BaseModel):
            validated = params
        else:
            validated = spec.params_model.model_validate(params or {})

        result = spec.handler(state, validated)
        if inspect.isawaitable(result):
            result = await result

        if not isinstance(result, ToolResult):
            raise TypeError(
                f"Tool '{name}' returned {type(result).__name__}, expected ToolResult"
            )
        return result


#: The process-wide registry.
registry = ToolRegistry()


def tool(
    name: str,
    description: str,
    *,
    params: type[BaseModel] = NoParams,
    category: str = "analysis",
    supports_narrative: bool = True,
    experimental: bool = False,
) -> Callable[[ToolHandler], ToolHandler]:
    """Register a function as a tool.

    Usage::

        class CompareParams(BaseModel):
            player_a: str
            player_b: str

        @tool("compare_players",
              "Compare two players. Call this when the user names two players "
              "and asks which to start, trade, or keep.",
              params=CompareParams)
        def compare_players(state: LeagueState, params: CompareParams) -> ToolResult:
            ...
    """

    def decorator(handler: ToolHandler) -> ToolHandler:
        registry.register(
            ToolSpec(
                name=name,
                description=description,
                params_model=params,
                handler=handler,
                category=category,
                supports_narrative=supports_narrative,
                experimental=experimental,
            )
        )
        return handler

    return decorator
