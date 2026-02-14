"""
Base provider interface and response types.

Defines the abstract base class that all LLM providers must implement,
along with the standard response format. Mirrors the ApiProvider interface
and ProviderResponse type from Promptfoo's TypeScript implementation.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TokenUsage:
    """Token usage statistics from a provider call.

    Attributes:
        prompt_tokens: Tokens in the input prompt.
        completion_tokens: Tokens in the generated output.
        total_tokens: Total tokens used.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ProviderResponse:
    """Standard response from an LLM provider call.

    Attributes:
        output: The generated text or structured output.
        error: Error message if the call failed.
        token_usage: Token consumption statistics.
        cost: Estimated cost in USD for this call.
        latency_ms: Response time in milliseconds.
        cached: Whether this response came from cache.
        metadata: Additional provider-specific metadata.
    """

    output: Optional[str] = None
    error: Optional[str] = None
    token_usage: Optional[TokenUsage] = None
    cost: Optional[float] = None
    latency_ms: float = 0.0
    cached: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        """Whether the provider call was successful."""
        return self.error is None and self.output is not None


class BaseProvider(ABC):
    """Abstract base class for LLM providers.

    All provider implementations must inherit from this class and implement
    the `call_api` method. Providers are identified by their `id()` method
    and can optionally implement `cleanup()` for resource management.

    Example:
        class MyProvider(BaseProvider):
            def id(self) -> str:
                return "my-provider:model-v1"

            async def call_api(self, prompt, context=None):
                response = await my_api.generate(prompt)
                return ProviderResponse(output=response.text)
    """

    def __init__(
        self,
        provider_id: str,
        config: Optional[dict[str, Any]] = None,
        env: Optional[dict[str, str]] = None,
        label: Optional[str] = None,
    ):
        self._id = provider_id
        self._config = config or {}
        self._env = env or {}
        self._label = label

    def id(self) -> str:
        """Return the unique identifier for this provider."""
        return self._id

    @property
    def label(self) -> Optional[str]:
        """Human-readable label for this provider."""
        return self._label or self._id

    @property
    def config(self) -> dict[str, Any]:
        """Provider-specific configuration."""
        return self._config

    @abstractmethod
    async def call_api(
        self,
        prompt: str,
        context: Optional[dict[str, Any]] = None,
    ) -> ProviderResponse:
        """Send a prompt to the LLM and return the response.

        Args:
            prompt: The rendered prompt string to send.
            context: Optional context including vars, test case info, etc.

        Returns:
            ProviderResponse with the generated output or error.
        """
        ...

    async def cleanup(self) -> None:
        """Release any resources held by this provider.

        Called after evaluation is complete. Override to close HTTP clients,
        stop worker processes, etc.
        """
        pass

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} id={self._id!r}>"
