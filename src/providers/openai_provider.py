"""
OpenAI provider implementation.

Connects to the OpenAI API (or compatible endpoints) for generating
LLM completions. Supports chat completions with configurable parameters.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

from src.providers.base import BaseProvider, ProviderResponse, TokenUsage

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseProvider):
    """Provider for OpenAI API and compatible endpoints.

    Supports the OpenAI Chat Completions API with configurable model,
    temperature, max_tokens, and other parameters.

    Environment Variables:
        OPENAI_API_KEY: API key for authentication.
        OPENAI_BASE_URL: Custom base URL for API-compatible services.

    Config Options:
        temperature: Sampling temperature (0.0 to 2.0).
        max_tokens: Maximum tokens in the response.
        top_p: Nucleus sampling parameter.
        frequency_penalty: Penalty for token frequency.
        presence_penalty: Penalty for token presence.
        stop: Stop sequences.
        response_format: Response format specification.
    """

    def __init__(
        self,
        provider_id: str,
        model: str = "gpt-4o-mini",
        config: Optional[dict[str, Any]] = None,
        env: Optional[dict[str, str]] = None,
        label: Optional[str] = None,
    ):
        super().__init__(
            provider_id=provider_id,
            config=config or {},
            env=env or {},
            label=label,
        )
        self._model = model
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazily initialize the OpenAI client."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError:
                raise ImportError(
                    "The 'openai' package is required for the OpenAI provider. "
                    "Install it with: pip install openai"
                )

            api_key = (
                self._env.get("OPENAI_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
            )
            base_url = (
                self._config.get("base_url")
                or self._env.get("OPENAI_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
            )

            kwargs: dict[str, Any] = {}
            if api_key:
                kwargs["api_key"] = api_key
            if base_url:
                kwargs["base_url"] = base_url

            self._client = AsyncOpenAI(**kwargs)

        return self._client

    async def call_api(
        self,
        prompt: str,
        context: Optional[dict[str, Any]] = None,
    ) -> ProviderResponse:
        """Send a prompt to the OpenAI API and return the response.

        Args:
            prompt: The prompt text. Sent as a user message in chat format.
            context: Optional evaluation context.

        Returns:
            ProviderResponse with the generated text and usage statistics.
        """
        client = self._get_client()
        start_time = time.monotonic()

        # Build messages
        messages = [{"role": "user", "content": prompt}]

        # Check if there's a system message in config
        system_message = self._config.get("system_message") or self._config.get(
            "systemMessage"
        )
        if system_message:
            messages.insert(0, {"role": "system", "content": system_message})

        # Build request parameters
        request_params: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
        }

        # Apply config parameters
        for param in [
            "temperature",
            "max_tokens",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "response_format",
            "seed",
        ]:
            if param in self._config:
                request_params[param] = self._config[param]

        try:
            response = await client.chat.completions.create(**request_params)
            elapsed_ms = (time.monotonic() - start_time) * 1000

            # Extract response content
            choice = response.choices[0]
            output = choice.message.content or ""

            # Extract token usage
            usage = response.usage
            token_usage = None
            if usage:
                token_usage = TokenUsage(
                    prompt_tokens=usage.prompt_tokens or 0,
                    completion_tokens=usage.completion_tokens or 0,
                    total_tokens=usage.total_tokens or 0,
                )

            return ProviderResponse(
                output=output,
                token_usage=token_usage,
                latency_ms=elapsed_ms,
                metadata={
                    "model": response.model,
                    "finish_reason": choice.finish_reason,
                    "response_id": response.id,
                },
            )

        except Exception as e:
            elapsed_ms = (time.monotonic() - start_time) * 1000
            logger.error("OpenAI API call failed: %s", e)
            return ProviderResponse(
                error=str(e),
                latency_ms=elapsed_ms,
            )

    async def cleanup(self) -> None:
        """Close the OpenAI client."""
        if self._client is not None:
            await self._client.close()
            self._client = None
