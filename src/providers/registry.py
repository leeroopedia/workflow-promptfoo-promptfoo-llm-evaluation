"""
Provider registry and loader.

Maps provider ID strings (e.g., 'openai:gpt-4') to provider class instances.
Supports built-in providers (OpenAI, Anthropic, Ollama) and custom providers
loaded from Python files.

Mirrors the loadApiProvider() and loadApiProviders() functions from Promptfoo.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from typing import Any, Optional

from src.config.schema import ProviderConfig
from src.providers.base import BaseProvider, ProviderResponse, TokenUsage
from src.providers.openai_provider import OpenAIProvider

logger = logging.getLogger(__name__)

# Registry of built-in provider prefixes and their factory functions
_PROVIDER_REGISTRY: dict[str, type[BaseProvider]] = {}


def register_provider(prefix: str, provider_class: type[BaseProvider]) -> None:
    """Register a provider class for a given prefix.

    Args:
        prefix: The provider prefix (e.g., 'openai', 'anthropic').
        provider_class: The provider class to instantiate.
    """
    _PROVIDER_REGISTRY[prefix] = provider_class


def _resolve_prefix(provider_id: str) -> tuple[str, str]:
    """Split a provider ID into prefix and model name.

    Args:
        provider_id: Full provider ID (e.g., 'openai:gpt-4').

    Returns:
        Tuple of (prefix, model_name). If no colon, prefix is the full ID.
    """
    if ":" in provider_id:
        prefix, _, model = provider_id.partition(":")
        return prefix, model
    return provider_id, ""


def _load_custom_provider(file_path: str, config: dict[str, Any]) -> BaseProvider:
    """Load a custom provider from a Python file.

    The file must define a class that inherits from BaseProvider,
    or a `call_api(prompt, options, context)` function.

    Args:
        file_path: Path to the Python file.
        config: Provider configuration dict.

    Returns:
        Instantiated provider.

    Raises:
        ValueError: If the file does not contain a valid provider.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Custom provider file not found: {path}")

    spec = importlib.util.spec_from_file_location("custom_provider", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load module from: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Look for a BaseProvider subclass
    for attr_name in dir(module):
        attr = getattr(module, attr_name)
        if (
            isinstance(attr, type)
            and issubclass(attr, BaseProvider)
            and attr is not BaseProvider
        ):
            return attr(provider_id=f"custom:{path.stem}", config=config)

    # Look for a call_api function
    if hasattr(module, "call_api"):
        return _FunctionProvider(
            provider_id=f"custom:{path.stem}",
            call_fn=module.call_api,
            config=config,
        )

    raise ValueError(
        f"Custom provider file {path} must define a BaseProvider subclass "
        f"or a call_api(prompt, options, context) function."
    )


class _FunctionProvider(BaseProvider):
    """Wraps a standalone call_api function as a BaseProvider."""

    def __init__(self, provider_id: str, call_fn: Any, config: dict[str, Any]):
        super().__init__(provider_id=provider_id, config=config)
        self._call_fn = call_fn

    async def call_api(
        self, prompt: str, context: Optional[dict[str, Any]] = None
    ) -> ProviderResponse:
        import asyncio
        import inspect

        if inspect.iscoroutinefunction(self._call_fn):
            result = await self._call_fn(prompt, self._config, context or {})
        else:
            result = await asyncio.to_thread(
                self._call_fn, prompt, self._config, context or {}
            )

        if isinstance(result, ProviderResponse):
            return result
        if isinstance(result, dict):
            return ProviderResponse(
                output=result.get("output"),
                error=result.get("error"),
                cost=result.get("cost"),
            )
        return ProviderResponse(output=str(result))


class EchoProvider(BaseProvider):
    """A simple provider that echoes back the prompt. Useful for testing."""

    async def call_api(
        self, prompt: str, context: Optional[dict[str, Any]] = None
    ) -> ProviderResponse:
        return ProviderResponse(
            output=f"[Echo] {prompt}",
            token_usage=TokenUsage(
                prompt_tokens=len(prompt.split()),
                completion_tokens=len(prompt.split()),
                total_tokens=len(prompt.split()) * 2,
            ),
            cost=0.0,
        )


# Register built-in providers
register_provider("echo", EchoProvider)


def load_provider(
    provider_config: ProviderConfig,
    *,
    base_path: Optional[str] = None,
) -> BaseProvider:
    """Load and instantiate a single LLM provider from its configuration.

    Resolves the provider ID through the registry for built-in providers,
    or loads from a file for custom providers using 'python:' or 'file://'
    prefixes.

    Args:
        provider_config: The provider configuration to load.
        base_path: Base directory for resolving relative file paths.

    Returns:
        Instantiated BaseProvider ready for API calls.

    Raises:
        ValueError: If the provider ID is unknown.
    """
    provider_id = provider_config.id
    config = provider_config.config
    env = provider_config.env

    # Set provider-specific env vars
    for key, value in env.items():
        os.environ.setdefault(key, value)

    # Custom file-based providers
    if provider_id.startswith("python:") or provider_id.startswith("file://"):
        file_path = provider_id.split(":", 1)[1] if ":" in provider_id else provider_id[7:]
        if file_path.startswith("//"):
            file_path = file_path[2:]
        if base_path:
            file_path = str(Path(base_path) / file_path)
        return _load_custom_provider(file_path, config)

    # Built-in providers via registry
    prefix, model = _resolve_prefix(provider_id)

    # OpenAI provider
    if prefix == "openai":
        return OpenAIProvider(
            provider_id=provider_id,
            model=model or "gpt-4o-mini",
            config=config,
            env=env,
            label=provider_config.label,
        )

    # Check registry for other providers
    if prefix in _PROVIDER_REGISTRY:
        provider_class = _PROVIDER_REGISTRY[prefix]
        return provider_class(
            provider_id=provider_id,
            config={**config, "model": model} if model else config,
            env=env,
            label=provider_config.label,
        )

    raise ValueError(
        f"Unknown provider: {provider_id!r}. "
        f"Available prefixes: {sorted(_PROVIDER_REGISTRY.keys())}. "
        f"Use 'python:path/to/file.py' for custom providers."
    )


def load_providers(
    provider_configs: list[ProviderConfig],
    *,
    base_path: Optional[str] = None,
) -> list[BaseProvider]:
    """Load and instantiate multiple LLM providers.

    Args:
        provider_configs: List of provider configurations.
        base_path: Base directory for resolving relative file paths.

    Returns:
        List of instantiated BaseProvider instances.
    """
    providers = []
    for config in provider_configs:
        try:
            provider = load_provider(config, base_path=base_path)
            providers.append(provider)
            logger.info("Loaded provider: %s", provider.id())
        except Exception:
            logger.exception("Failed to load provider: %s", config.id)
            raise
    return providers
