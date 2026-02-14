"""
Assertion result types.

Defines the GradingResult dataclass returned by assertion runners,
including per-assertion component results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ComponentResult:
    """Result of a single assertion within a test case.

    Attributes:
        assertion_type: The type of assertion that was evaluated.
        pass_: Whether this assertion passed.
        score: Numeric score (0.0 to 1.0).
        reason: Human-readable explanation of the result.
        metric: Named metric for this assertion (if any).
    """

    assertion_type: str
    pass_: bool
    score: float
    reason: str
    metric: Optional[str] = None


@dataclass
class GradingResult:
    """Aggregate result of all assertions for a single test case.

    Attributes:
        pass_: Whether the test case passed overall.
        score: Aggregate score (0.0 to 1.0).
        reason: Summary explanation.
        named_scores: Per-metric scores for tracking.
        component_results: Individual assertion results.
    """

    pass_: bool
    score: float
    reason: str
    named_scores: dict[str, float] = field(default_factory=dict)
    component_results: list[ComponentResult] = field(default_factory=list)
