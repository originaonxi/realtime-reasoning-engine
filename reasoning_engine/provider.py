"""
LLM Provider Abstraction Layer.

Configurable interface for LLM calls. Defaults to Claude (Anthropic),
swappable to OpenAI. Every LLM interaction in the engine goes through
this layer — no direct SDK calls elsewhere.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()


class LLMProvider(ABC):
    """Abstract base for LLM providers. All engine components depend on this interface."""

    name: str
    model: str

    @abstractmethod
    async def complete(
        self,
        *,
        system: str,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> str:
        """Send a prompt and get a complete response."""
        ...

    @abstractmethod
    async def stream(
        self,
        *,
        system: str,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        """Stream a response token by token."""
        ...

    async def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        """Complete and parse the response as JSON. Handles markdown code fences."""
        raw = await self.complete(
            system=system,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return extract_json(raw)


class ClaudeProvider(LLMProvider):
    """Anthropic Claude provider."""

    name = "claude"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        import anthropic

        self.model = model or os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError(
                "ANTHROPIC_API_KEY not set. Add it to .env or pass api_key parameter."
            )
        self._client = anthropic.AsyncAnthropic(api_key=key)

    async def complete(
        self,
        *,
        system: str,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> str:
        message = await self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    async def stream(
        self,
        *,
        system: str,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        async with self._client.messages.stream(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            async for text in stream.text_stream:
                yield text


class OpenAIProvider(LLMProvider):
    """OpenAI GPT provider."""

    name = "openai"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        import openai

        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "OPENAI_API_KEY not set. Add it to .env or pass api_key parameter."
            )
        self._client = openai.AsyncOpenAI(api_key=key)

    async def complete(
        self,
        *,
        system: str,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> str:
        response = await self._client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content or ""

    async def stream(
        self,
        *,
        system: str,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        response = await self._client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


def get_provider(name: Optional[str] = None, **kwargs: Any) -> LLMProvider:
    """
    Factory function for LLM providers.

    Args:
        name: "claude" or "openai". Defaults to LLM_PROVIDER env var or "claude".
        **kwargs: Passed to the provider constructor (model, api_key, etc.)
    """
    provider_name = name or os.getenv("LLM_PROVIDER", "claude")

    providers: dict[str, type[LLMProvider]] = {
        "claude": ClaudeProvider,
        "openai": OpenAIProvider,
    }

    if provider_name not in providers:
        raise ValueError(
            f"Unknown provider '{provider_name}'. Available: {list(providers.keys())}"
        )

    return providers[provider_name](**kwargs)


def extract_json(text: str) -> dict[str, Any]:
    """
    Robustly extract JSON from LLM output.

    Handles:
    - Pure JSON
    - JSON wrapped in ```json ... ``` code fences
    - JSON with leading/trailing text
    """
    # Try direct parse first
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting from code fences
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try finding JSON object in text
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        try:
            return json.loads(text[brace_start : brace_end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract valid JSON from LLM response:\n{text[:500]}")
