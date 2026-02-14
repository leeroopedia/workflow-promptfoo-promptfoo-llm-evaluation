"""
Template rendering utilities.

Provides Jinja2-based template rendering for prompt templates with
variable substitution. Mirrors the Nunjucks template rendering used
in Promptfoo's TypeScript implementation.
"""

from __future__ import annotations

import logging
from typing import Any

from jinja2 import BaseLoader, Environment, TemplateSyntaxError, Undefined

logger = logging.getLogger(__name__)

_env: Environment | None = None


class _SilentUndefined(Undefined):
    """Custom undefined that renders as empty string instead of raising."""

    def __str__(self) -> str:
        return ""

    def __iter__(self):
        return iter([])

    def __bool__(self) -> bool:
        return False


def _get_template_env() -> Environment:
    """Get or create the Jinja2 template environment."""
    global _env
    if _env is None:
        _env = Environment(
            loader=BaseLoader(),
            autoescape=False,
            undefined=_SilentUndefined,
            keep_trailing_newline=True,
        )
    return _env


def render_prompt(template: str, variables: dict[str, Any]) -> str:
    """Render a prompt template with the given variables.

    Uses Jinja2 syntax ({{ variable }}) for variable substitution.
    Undefined variables are rendered as empty strings.

    Args:
        template: The prompt template string.
        variables: Dictionary of variable names to values.

    Returns:
        The rendered prompt string.
    """
    env = _get_template_env()
    try:
        tmpl = env.from_string(template)
        return tmpl.render(**variables)
    except TemplateSyntaxError:
        logger.warning("Template syntax error, returning raw template")
        return template
    except Exception:
        logger.warning("Template render error, returning raw template")
        return template
