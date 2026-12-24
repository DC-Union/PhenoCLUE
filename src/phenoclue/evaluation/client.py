"""Async OpenAI-compatible chat client used by the PhenoCLUE runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from openai import AsyncOpenAI

from phenoclue.evaluation.models import ResolvedModel


@dataclass(frozen=True)
class ModelResponse:
    """Content and optional reasoning returned by a chat completion."""

    content: str
    reasoning: str | None = None
    finish_reason: str | None = None


class PromptClient(Protocol):
    """Minimal async interface required by the evaluation runner.

    Tests can supply a fake implementation without any network access.
    """

    async def complete(self, prompt: str) -> ModelResponse:
        """Return the model response for a single prompt."""
        ...

    async def close(self) -> None:
        """Release underlying network resources."""
        ...


class AsyncChatClient:
    """Thin wrapper around :class:`openai.AsyncOpenAI` for one model config.

    The client performs a single chat-completion request per ``complete`` call.
    Retries, timeouts and concurrency are handled by the runner so all model
    choices share identical retry semantics.
    """

    def __init__(self, resolved: ResolvedModel) -> None:
        self.resolved = resolved
        client_kwargs: dict[str, Any] = {
            "api_key": resolved.api_key,
            "max_retries": 0,
        }
        if resolved.base_url:
            client_kwargs["base_url"] = resolved.base_url
        self._client = AsyncOpenAI(**client_kwargs)

    async def complete(self, prompt: str) -> ModelResponse:
        """Send one user message and return content + optional reasoning."""
        request_kwargs: dict[str, Any] = {
            "model": self.resolved.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        request_kwargs.update(self.resolved.completion_kwargs)
        response = await self._client.chat.completions.create(**request_kwargs)  # type: ignore[arg-type]
        if not response.choices:
            raise RuntimeError("Chat completion returned no choices")
        choice = response.choices[0]
        message = choice.message
        content = _coerce_content(getattr(message, "content", None))
        reasoning = _extract_reasoning(message)
        finish_reason = getattr(choice, "finish_reason", None)
        return ModelResponse(
            content=content,
            reasoning=reasoning,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()


def _coerce_content(raw: Any) -> str:
    """Convert message content (string, list of parts or ``None``) to text."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for part in raw:
            if isinstance(part, dict):
                text = part.get("text")
                parts.append(str(text) if text is not None else "")
            else:
                parts.append(str(part))
        return "".join(parts)
    return str(raw)


def _extract_reasoning(message: Any) -> str | None:
    """Read reasoning content from provider-specific message attributes.

    Different gateways expose reasoning as ``reasoning_content``, ``reasoning``
    or an extra model field.  Missing reasoning is normal for non-thinking
    models and returns ``None``.
    """
    for attribute in ("reasoning_content", "reasoning"):
        value = getattr(message, attribute, None)
        if value:
            return str(value)
    model_extra = getattr(message, "model_extra", None)
    if isinstance(model_extra, dict):
        for key in ("reasoning_content", "reasoning"):
            value = model_extra.get(key)
            if value:
                return str(value)
    return None
