"""
Data classes for evaluation configuration schema.

Defines the structure of evaluation configs including providers, prompts,
test cases, and assertions. Mirrors the Promptfoo UnifiedConfig / TestSuiteConfig
types from the TypeScript implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


class AssertionType(str, Enum):
    """Built-in assertion types for grading LLM outputs."""

    EQUALS = "equals"
    CONTAINS = "contains"
    ICONTAINS = "icontains"
    NOT_CONTAINS = "not-contains"
    REGEX = "regex"
    NOT_REGEX = "not-regex"
    STARTS_WITH = "starts-with"
    CONTAINS_JSON = "contains-json"
    IS_JSON = "is-json"
    JSON_SCHEMA = "json-schema"
    COST = "cost"
    LATENCY = "latency"
    JAVASCRIPT = "javascript"
    PYTHON = "python"
    SIMILAR = "similar"
    LLM_RUBRIC = "llm-rubric"
    MODEL_GRADED_CLOSEDQA = "model-graded-closedqa"
    MODEL_GRADED_FACTUALITY = "model-graded-factuality"
    WEBHOOK = "webhook"
    NOT_EQUALS = "not-equals"
    LEVENSHTEIN = "levenshtein"
    PERPLEXITY = "perplexity"
    ROUGE_N = "rouge-n"


@dataclass
class Assertion:
    """A single assertion to evaluate against an LLM output.

    Attributes:
        type: The assertion type (e.g., 'contains', 'llm-rubric').
        value: The expected value or rubric for comparison.
        threshold: Minimum score to pass (0.0 to 1.0 for most types).
        weight: Importance weight when combining multiple assertions.
        provider: Provider ID for model-graded assertions.
        metric: Named metric for tracking this assertion's score.
    """

    type: str
    value: Optional[Any] = None
    threshold: Optional[float] = None
    weight: float = 1.0
    provider: Optional[str] = None
    metric: Optional[str] = None


@dataclass
class ProviderConfig:
    """Configuration for an LLM provider.

    Attributes:
        id: Provider identifier (e.g., 'openai:gpt-4', 'anthropic:claude-sonnet-4-20250514').
        label: Human-readable label for display in results.
        config: Provider-specific configuration (temperature, max_tokens, etc.).
        env: Environment variable overrides for this provider.
        transform: Output transform expression applied before assertions.
        delay: Milliseconds to wait between API calls.
    """

    id: str
    label: Optional[str] = None
    config: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    transform: Optional[str] = None
    delay: Optional[int] = None


@dataclass
class TestCase:
    """A single test case with variables and assertions.

    Attributes:
        description: Human-readable description of the test case.
        vars: Template variables to substitute into prompts.
        assert_: List of assertions to evaluate against the output.
        options: Additional options (provider overrides, transforms, etc.).
        metadata: Custom metadata for tracking and filtering.
        threshold: Minimum fraction of assertions that must pass.
    """

    description: Optional[str] = None
    vars: dict[str, Any] = field(default_factory=dict)
    assert_: list[Assertion] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    threshold: Optional[float] = None


@dataclass
class EvaluateOptions:
    """Runtime options for evaluation execution.

    Attributes:
        max_concurrency: Maximum parallel provider calls.
        repeat: Number of times to repeat each test case.
        delay: Milliseconds between API calls.
        cache: Whether to cache provider responses.
        timeout_ms: Per-test timeout in milliseconds.
        show_progress: Whether to display a progress bar.
    """

    max_concurrency: int = 4
    repeat: int = 1
    delay: int = 0
    cache: bool = True
    timeout_ms: Optional[int] = None
    show_progress: bool = True


@dataclass
class EvalConfig:
    """Top-level evaluation configuration.

    This is the Python equivalent of Promptfoo's UnifiedConfig. It contains
    everything needed to run an evaluation: prompts, providers, test cases,
    and execution options.

    Attributes:
        description: Description of the evaluation.
        prompts: List of prompt templates (strings or file paths).
        providers: List of provider configurations.
        tests: List of test cases.
        default_test: Default assertions/options applied to all tests.
        evaluate_options: Runtime execution options.
        output_path: Path(s) for writing results.
        env: Global environment variables.
        metadata: Custom metadata for the evaluation.
    """

    description: Optional[str] = None
    prompts: list[str] = field(default_factory=list)
    providers: list[ProviderConfig] = field(default_factory=list)
    tests: list[TestCase] = field(default_factory=list)
    default_test: Optional[TestCase] = None
    evaluate_options: EvaluateOptions = field(default_factory=EvaluateOptions)
    output_path: Optional[str | list[str]] = None
    env: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
