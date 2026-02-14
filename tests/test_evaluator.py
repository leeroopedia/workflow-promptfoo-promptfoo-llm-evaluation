"""Tests for the evaluation engine."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.schema import Assertion, EvalConfig, EvaluateOptions, ProviderConfig, TestCase
from src.evaluation.evaluator import evaluate
from src.providers.registry import EchoProvider


def _make_config(
    prompts: list[str],
    tests: list[TestCase],
    num_providers: int = 1,
) -> EvalConfig:
    """Helper to create a simple eval config."""
    return EvalConfig(
        description="Test evaluation",
        prompts=prompts,
        providers=[ProviderConfig(id="echo") for _ in range(num_providers)],
        tests=tests,
        evaluate_options=EvaluateOptions(max_concurrency=2, show_progress=False),
    )


def test_basic_evaluation():
    config = _make_config(
        prompts=["Answer: {{ question }}"],
        tests=[
            TestCase(
                description="Test 1",
                vars={"question": "hello"},
                assert_=[Assertion(type="contains", value="hello")],
            ),
        ],
    )

    providers = [EchoProvider(provider_id="echo")]
    record = asyncio.run(evaluate(config, providers))

    assert len(record.results) == 1
    assert record.results[0].success is True
    assert record.results[0].score == 1.0


def test_multiple_tests():
    config = _make_config(
        prompts=["{{ input }}"],
        tests=[
            TestCase(
                vars={"input": "hello"},
                assert_=[Assertion(type="contains", value="hello")],
            ),
            TestCase(
                vars={"input": "world"},
                assert_=[Assertion(type="contains", value="world")],
            ),
            TestCase(
                vars={"input": "foo"},
                assert_=[Assertion(type="contains", value="bar")],  # Will fail
            ),
        ],
    )

    providers = [EchoProvider(provider_id="echo")]
    record = asyncio.run(evaluate(config, providers))

    assert len(record.results) == 3
    assert record.results[0].success is True
    assert record.results[1].success is True
    assert record.results[2].success is False


def test_multiple_providers():
    config = _make_config(
        prompts=["{{ input }}"],
        tests=[
            TestCase(
                vars={"input": "test"},
                assert_=[Assertion(type="contains", value="test")],
            ),
        ],
        num_providers=3,
    )

    providers = [EchoProvider(provider_id=f"echo-{i}") for i in range(3)]
    record = asyncio.run(evaluate(config, providers))

    assert len(record.results) == 3  # 1 test x 3 providers
    assert all(r.success for r in record.results)


def test_multiple_prompts():
    config = EvalConfig(
        prompts=["Prompt A: {{ input }}", "Prompt B: {{ input }}"],
        providers=[ProviderConfig(id="echo")],
        tests=[
            TestCase(
                vars={"input": "test"},
                assert_=[Assertion(type="contains", value="test")],
            ),
        ],
        evaluate_options=EvaluateOptions(show_progress=False),
    )

    providers = [EchoProvider(provider_id="echo")]
    record = asyncio.run(evaluate(config, providers))

    assert len(record.results) == 2  # 2 prompts x 1 provider x 1 test


def test_metrics_aggregation():
    config = _make_config(
        prompts=["{{ input }}"],
        tests=[
            TestCase(vars={"input": "a"}, assert_=[Assertion(type="contains", value="a")]),
            TestCase(vars={"input": "b"}, assert_=[Assertion(type="contains", value="b")]),
            TestCase(vars={"input": "c"}, assert_=[Assertion(type="contains", value="x")]),
        ],
    )

    providers = [EchoProvider(provider_id="echo")]
    record = asyncio.run(evaluate(config, providers))

    assert len(record.metrics) == 1
    metric = record.metrics[0]
    assert metric.pass_count == 2
    assert metric.fail_count == 1


def test_repeat_option():
    config = EvalConfig(
        prompts=["{{ input }}"],
        providers=[ProviderConfig(id="echo")],
        tests=[TestCase(vars={"input": "test"})],
        evaluate_options=EvaluateOptions(repeat=3, show_progress=False),
    )

    providers = [EchoProvider(provider_id="echo")]
    record = asyncio.run(evaluate(config, providers))

    assert len(record.results) == 3  # 1 test repeated 3 times
