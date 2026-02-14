"""
Core evaluation engine.

Orchestrates the end-to-end evaluation process: builds the test matrix
(prompts x providers x tests), executes tests concurrently, grades
results, and aggregates metrics.

Mirrors the Evaluator class and evaluate() function from Promptfoo's
evaluator.ts.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from src.assertions.runner import run_assertions
from src.assertions.types import GradingResult
from src.config.schema import EvalConfig, EvaluateOptions, TestCase
from src.providers.base import BaseProvider, ProviderResponse
from src.utils.template import render_prompt

logger = logging.getLogger(__name__)


@dataclass
class EvaluateResult:
    """Result of a single prompt-provider-test evaluation.

    Attributes:
        prompt_idx: Index of the prompt in the evaluation matrix.
        test_idx: Index of the test case.
        provider_id: Identifier of the provider used.
        provider_label: Display label of the provider.
        prompt: The rendered prompt that was sent.
        raw_prompt: The unrendered prompt template.
        test_case: The test case that was evaluated.
        vars: The variables used for rendering.
        response: The provider response.
        grading_result: The assertion grading result.
        success: Whether the test passed.
        score: Numeric score (0.0 to 1.0).
        latency_ms: Provider response time.
        cost: API call cost in USD.
        error: Error message if something went wrong.
        named_scores: Per-metric scores.
    """

    prompt_idx: int
    test_idx: int
    provider_id: str
    provider_label: str
    prompt: str
    raw_prompt: str
    test_case: TestCase
    vars: dict[str, Any]
    response: Optional[ProviderResponse] = None
    grading_result: Optional[GradingResult] = None
    success: bool = False
    score: float = 0.0
    latency_ms: float = 0.0
    cost: Optional[float] = None
    error: Optional[str] = None
    named_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class PromptMetrics:
    """Aggregate metrics for a single prompt across all tests.

    Attributes:
        prompt_idx: Index of the prompt.
        provider_id: Provider identifier.
        total_score: Sum of all test scores.
        pass_count: Number of passing tests.
        fail_count: Number of failing tests.
        error_count: Number of errored tests.
        total_latency_ms: Sum of all response latencies.
        total_cost: Sum of all API costs.
        named_scores: Per-metric aggregated scores.
    """

    prompt_idx: int
    provider_id: str
    total_score: float = 0.0
    pass_count: int = 0
    fail_count: int = 0
    error_count: int = 0
    total_latency_ms: float = 0.0
    total_cost: float = 0.0
    named_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class EvalRecord:
    """Complete evaluation record with all results and metrics.

    Attributes:
        config: The evaluation configuration used.
        results: All individual test results.
        metrics: Per-prompt aggregate metrics.
        timestamp: When the evaluation was started.
        duration_ms: Total evaluation time.
    """

    config: EvalConfig
    results: list[EvaluateResult] = field(default_factory=list)
    metrics: list[PromptMetrics] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    duration_ms: float = 0.0


class Evaluator:
    """Orchestrates the evaluation of test suites against LLM providers.

    Builds the cartesian product of prompts x providers x test cases,
    executes them concurrently with bounded parallelism, grades each
    response, and aggregates metrics.

    Args:
        config: The resolved evaluation configuration.
        providers: List of loaded LLM providers.
        options: Runtime evaluation options.
        progress_callback: Optional callback for progress updates.
    """

    def __init__(
        self,
        config: EvalConfig,
        providers: list[BaseProvider],
        options: Optional[EvaluateOptions] = None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ):
        self._config = config
        self._providers = providers
        self._options = options or config.evaluate_options
        self._progress_callback = progress_callback

    async def evaluate(self) -> EvalRecord:
        """Run the full evaluation and return the complete record.

        Returns:
            EvalRecord containing all results and aggregate metrics.
        """
        start_time = time.monotonic()
        record = EvalRecord(config=self._config)

        # Build work items: cartesian product of prompts x providers x tests
        work_items = self._build_work_items()
        total_items = len(work_items)

        if total_items == 0:
            logger.warning("No work items to evaluate")
            return record

        logger.info(
            "Starting evaluation: %d prompts x %d providers x %d tests = %d items",
            len(self._config.prompts),
            len(self._providers),
            len(self._config.tests),
            total_items,
        )

        # Execute with bounded concurrency
        semaphore = asyncio.Semaphore(self._options.max_concurrency)
        completed = 0

        async def run_item(item: dict[str, Any]) -> EvaluateResult:
            nonlocal completed
            async with semaphore:
                result = await self._run_single_eval(item)
                completed += 1
                if self._progress_callback:
                    self._progress_callback(completed, total_items)
                elif self._options.show_progress and completed % 10 == 0:
                    logger.info("Progress: %d/%d completed", completed, total_items)

                # Apply delay between calls if configured
                if self._options.delay > 0:
                    await asyncio.sleep(self._options.delay / 1000.0)

                return result

        # Run all items concurrently (bounded by semaphore)
        results = await asyncio.gather(
            *[run_item(item) for item in work_items],
            return_exceptions=True,
        )

        # Process results
        for r in results:
            if isinstance(r, Exception):
                logger.error("Evaluation item failed: %s", r)
                continue
            record.results.append(r)

        # Aggregate metrics
        record.metrics = self._aggregate_metrics(record.results)
        record.duration_ms = (time.monotonic() - start_time) * 1000

        # Log summary
        pass_count = sum(1 for r in record.results if r.success)
        fail_count = sum(1 for r in record.results if not r.success and r.error is None)
        error_count = sum(1 for r in record.results if r.error is not None)
        logger.info(
            "Evaluation complete: %d passed, %d failed, %d errors (%.1fs)",
            pass_count,
            fail_count,
            error_count,
            record.duration_ms / 1000,
        )

        return record

    def _build_work_items(self) -> list[dict[str, Any]]:
        """Build the list of all prompt-provider-test combinations."""
        items = []
        for prompt_idx, prompt in enumerate(self._config.prompts):
            for provider in self._providers:
                for test_idx, test in enumerate(self._config.tests):
                    for repeat in range(self._options.repeat):
                        items.append(
                            {
                                "prompt_idx": prompt_idx,
                                "prompt": prompt,
                                "provider": provider,
                                "test_idx": test_idx,
                                "test": test,
                                "repeat": repeat,
                            }
                        )
        return items

    async def _run_single_eval(self, item: dict[str, Any]) -> EvaluateResult:
        """Execute a single prompt-provider-test combination.

        Renders the prompt, calls the provider, grades the response,
        and returns the result.
        """
        prompt_template: str = item["prompt"]
        provider: BaseProvider = item["provider"]
        test: TestCase = item["test"]
        prompt_idx: int = item["prompt_idx"]
        test_idx: int = item["test_idx"]

        # Deep copy vars to prevent mutation across tests
        test_vars = copy.deepcopy(test.vars)

        # Render the prompt template with test variables
        rendered_prompt = render_prompt(prompt_template, test_vars)

        # Call the provider
        response: Optional[ProviderResponse] = None
        error: Optional[str] = None

        try:
            response = await provider.call_api(
                rendered_prompt,
                context={
                    "vars": test_vars,
                    "prompt_idx": prompt_idx,
                    "test_idx": test_idx,
                },
            )

            if response.error:
                error = response.error

        except Exception as e:
            error = str(e)
            logger.error(
                "Provider %s failed for test %d: %s",
                provider.id(),
                test_idx,
                e,
            )

        # Grade the response
        grading_result: Optional[GradingResult] = None
        output = response.output if response else ""

        if output and test.assert_:
            grading_result = run_assertions(
                test.assert_,
                str(output),
                latency_ms=response.latency_ms if response else 0.0,
                cost=response.cost if response else None,
                context={"vars": test_vars, "prompt": rendered_prompt},
                threshold=test.threshold,
            )

        success = (
            grading_result.pass_ if grading_result else (error is None and output is not None)
        )
        score = grading_result.score if grading_result else (1.0 if success else 0.0)
        named_scores = grading_result.named_scores if grading_result else {}

        return EvaluateResult(
            prompt_idx=prompt_idx,
            test_idx=test_idx,
            provider_id=provider.id(),
            provider_label=provider.label or provider.id(),
            prompt=rendered_prompt,
            raw_prompt=prompt_template,
            test_case=test,
            vars=test_vars,
            response=response,
            grading_result=grading_result,
            success=success,
            score=score,
            latency_ms=response.latency_ms if response else 0.0,
            cost=response.cost if response else None,
            error=error,
            named_scores=named_scores,
        )

    def _aggregate_metrics(self, results: list[EvaluateResult]) -> list[PromptMetrics]:
        """Aggregate per-prompt metrics from individual results."""
        metrics_map: dict[tuple[int, str], PromptMetrics] = {}

        for result in results:
            key = (result.prompt_idx, result.provider_id)
            if key not in metrics_map:
                metrics_map[key] = PromptMetrics(
                    prompt_idx=result.prompt_idx,
                    provider_id=result.provider_id,
                )
            m = metrics_map[key]

            m.total_score += result.score
            m.total_latency_ms += result.latency_ms
            if result.cost:
                m.total_cost += result.cost

            if result.error:
                m.error_count += 1
            elif result.success:
                m.pass_count += 1
            else:
                m.fail_count += 1

            for name, score in result.named_scores.items():
                m.named_scores[name] = m.named_scores.get(name, 0.0) + score

        return list(metrics_map.values())


async def evaluate(
    config: EvalConfig,
    providers: list[BaseProvider],
    options: Optional[EvaluateOptions] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> EvalRecord:
    """Main entry point for running an LLM evaluation.

    This is the top-level function that orchestrates the complete evaluation
    workflow. It creates an Evaluator instance, runs the evaluation, and
    cleans up providers.

    Args:
        config: Resolved evaluation configuration.
        providers: Loaded LLM providers.
        options: Runtime evaluation options (overrides config.evaluate_options).
        progress_callback: Optional callback(completed, total) for progress.

    Returns:
        EvalRecord with all results and metrics.
    """
    evaluator = Evaluator(
        config=config,
        providers=providers,
        options=options,
        progress_callback=progress_callback,
    )

    try:
        record = await evaluator.evaluate()
    finally:
        # Cleanup all providers
        for provider in providers:
            try:
                await provider.cleanup()
            except Exception:
                logger.warning("Failed to cleanup provider %s", provider.id())

    return record
