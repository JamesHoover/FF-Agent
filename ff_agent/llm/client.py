"""Claude client for narration and tool-driven chat.

Three entry points:

* `narrate(result)` — turn one computed `ToolResult` into manager-facing prose.
* `write_report(results)` — turn several into a scheduled digest.
* `chat(history, state)` — interactive Q&A where Claude calls the real tools.

`chat` runs a manual tool loop rather than the SDK's tool runner, because our
tool handlers need a `LeagueState` injected and dispatch goes through
`ff_agent.tools.registry` — which is also where the read-only safety check
lives. Routing every model-initiated call through that one door is worth more
here than the runner's convenience.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ff_agent.config import Secrets, get_secrets
from ff_agent.llm.prompts import (
    CHAT_EXTRA,
    NARRATE_EXTRA,
    REPORT_EXTRA,
    system_prompt,
)
from ff_agent.models import LeagueState, ToolResult
from ff_agent.tools import registry

logger = logging.getLogger(__name__)

#: Default model. Opus for the reasoning quality on genuinely ambiguous
#: start/sit and trade questions, which is where the value is.
DEFAULT_MODEL = "claude-opus-5"

#: Streaming is used everywhere, so these can be generous without risking an
#: HTTP timeout on a long report.
MAX_TOKENS = 16_000

#: Cap the tool loop. A fantasy question should never need more than a handful of
#: tool calls; more than this means something is looping.
MAX_TOOL_ITERATIONS = 6


class LLMUnavailable(RuntimeError):
    """Raised when the LLM cannot be used — usually a missing API key."""


@dataclass
class ChatTurn:
    """One exchange, plus which tools ran. The app renders both."""

    text: str
    tools_called: list[str] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    refused: bool = False


class AdvisorLLM:
    """Wraps the Anthropic client with this project's prompts and tools."""

    def __init__(
        self,
        secrets: Secrets | None = None,
        *,
        model: str = DEFAULT_MODEL,
        effort: str = "high",
    ) -> None:
        self._secrets = secrets or get_secrets()
        self.model = model
        self.effort = effort
        self._client: Any | None = None
        #: Set to False once we learn the API rejects the fallback beta, so we
        #: stop paying a failed round trip on every call.
        self._use_fallbacks = True

    # -- availability -------------------------------------------------------
    @property
    def available(self) -> bool:
        return self._secrets.llm_ready

    def _require(self) -> Any:
        if not self.available:
            raise LLMUnavailable(
                "ANTHROPIC_API_KEY is not set. Add it to .env locally, or create the "
                "Union secret `ff-anthropic-api-key`. Deterministic analysis works "
                "without it; only the written explanations and chat need it."
            )
        if self._client is None:
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic(
                api_key=self._secrets.anthropic_api_key.get_secret_value()
            )
        return self._client

    # -- narration ----------------------------------------------------------
    async def narrate(self, result: ToolResult, *, extra_context: str | None = None) -> str:
        """Write the manager-facing explanation of one computed analysis."""
        payload = result.model_dump(mode="json", exclude={"narrative"})
        user_content = (
            f"Analysis to explain:\n\n```json\n{json.dumps(payload, indent=2, default=str)}\n```"
        )
        if extra_context:
            user_content += f"\n\nAdditional context:\n{extra_context}"

        return await self._complete(
            system=system_prompt(NARRATE_EXTRA),
            messages=[{"role": "user", "content": user_content}],
        )

    async def write_report(
        self, results: list[ToolResult], *, week: int, kind: str
    ) -> str:
        """Write a scheduled digest across several analyses."""
        payload = [r.model_dump(mode="json", exclude={"narrative"}) for r in results]
        user_content = (
            f"Write the {kind.replace('_', ' ')} report for week {week}.\n\n"
            f"```json\n{json.dumps(payload, indent=2, default=str)}\n```"
        )
        return await self._complete(
            system=system_prompt(REPORT_EXTRA),
            messages=[{"role": "user", "content": user_content}],
        )

    # -- chat ---------------------------------------------------------------
    async def chat(
        self,
        history: list[dict[str, Any]],
        state: LeagueState,
        *,
        max_iterations: int = MAX_TOOL_ITERATIONS,
    ) -> ChatTurn:
        """Answer a question, calling tools as needed.

        `history` is the running conversation in Anthropic message format. It is
        extended in place so the caller keeps the full transcript, including tool
        calls, for the next turn.
        """
        client = self._require()
        tools = registry.anthropic_definitions()

        context = (
            f"League: {state.league_name}. Week {state.current_week} of the "
            f"{state.season} season. Data fetched {state.fetched_at:%Y-%m-%d %H:%M} UTC "
            f"from: {', '.join(state.providers_used) or 'yahoo'}."
        )
        if state.provider_warnings:
            context += (
                "\n\nData caveats you should factor into confidence:\n"
                + "\n".join(f"- {w}" for w in state.provider_warnings[:6])
            )

        turn = ChatTurn(text="")

        for _ in range(max_iterations):
            response = await self._stream(
                client,
                system=system_prompt(f"{CHAT_EXTRA}\n\n## Current data\n\n{context}"),
                messages=history,
                tools=tools,
            )

            if response.stop_reason == "refusal":
                turn.refused = True
                turn.text = (
                    "That request was declined by the model's safety system. Rephrasing "
                    "it usually resolves it — this is unrelated to your league data."
                )
                return turn

            # Preserve the full content, including thinking blocks, so a
            # continuation on the same model stays valid.
            history.append({"role": "assistant", "content": response.content})

            tool_uses = [b for b in response.content if b.type == "tool_use"]
            text_blocks = [b.text for b in response.content if b.type == "text"]
            if text_blocks:
                turn.text = "\n\n".join(t for t in text_blocks if t.strip())

            if not tool_uses:
                return turn

            # Execute every requested tool, then return all results in one user
            # message — splitting them teaches the model to stop parallelizing.
            tool_results_content = []
            for block in tool_uses:
                turn.tools_called.append(block.name)
                try:
                    result = await registry.invoke(block.name, state, block.input)
                    turn.tool_results.append(result)
                    payload = json.dumps(
                        result.model_dump(mode="json", exclude={"narrative"}), default=str
                    )
                    tool_results_content.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": payload,
                        }
                    )
                except Exception as exc:  # noqa: BLE001 — reported back to the model
                    logger.warning("Tool %s failed during chat: %s", block.name, exc)
                    tool_results_content.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": f"Tool failed: {exc}",
                            "is_error": True,
                        }
                    )

            history.append({"role": "user", "content": tool_results_content})

        turn.text = turn.text or (
            "I ran out of tool-call budget working on that. Try asking about one thing "
            "at a time."
        )
        return turn

    # -- transport ----------------------------------------------------------
    async def _complete(self, *, system: str, messages: list[dict[str, Any]]) -> str:
        client = self._require()
        response = await self._stream(client, system=system, messages=messages)

        if response.stop_reason == "refusal":
            return (
                "The model declined to answer this one. This is a safety-classifier "
                "decision unrelated to your league data — rephrasing usually resolves it."
            )
        return "\n\n".join(b.text for b in response.content if b.type == "text").strip()

    async def _stream(
        self,
        client: Any,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        """One streamed request.

        Streaming throughout: reports and multi-tool chat turns can be long, and
        a non-streaming request at this `max_tokens` risks an HTTP timeout.
        `get_final_message()` gives back the assembled message, so callers do not
        deal with events.
        """
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": [
                # The system prompt is stable across a conversation, so caching it
                # makes multi-turn chat meaningfully cheaper.
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": messages,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
        }
        if tools:
            kwargs["tools"] = tools

        if self._use_fallbacks:
            # Opus 5's safety classifiers can decline a request. Server-side
            # fallback re-runs it on the recommended model in the same call
            # instead of handing us a refusal.
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["extra_body"] = {"fallbacks": "default"}

        try:
            async with client.beta.messages.stream(**kwargs) as stream:
                return await stream.get_final_message()
        except Exception as exc:  # noqa: BLE001 — narrowed immediately below
            from anthropic import BadRequestError

            # If this deployment does not support the fallback beta, drop it once
            # and remember, rather than failing the user's request over it.
            if isinstance(exc, BadRequestError) and self._use_fallbacks:
                logger.info("Server-side fallbacks unavailable; continuing without: %s", exc)
                self._use_fallbacks = False
                kwargs.pop("betas", None)
                kwargs.pop("extra_body", None)
                async with client.beta.messages.stream(**kwargs) as stream:
                    return await stream.get_final_message()
            raise
