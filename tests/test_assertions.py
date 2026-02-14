"""Tests for the assertion runner."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.assertions.runner import run_assertions
from src.config.schema import Assertion


def test_contains_pass():
    result = run_assertions(
        [Assertion(type="contains", value="hello")],
        "hello world",
    )
    assert result.pass_ is True
    assert result.score == 1.0


def test_contains_fail():
    result = run_assertions(
        [Assertion(type="contains", value="goodbye")],
        "hello world",
    )
    assert result.pass_ is False
    assert result.score == 0.0


def test_icontains_pass():
    result = run_assertions(
        [Assertion(type="icontains", value="HELLO")],
        "hello world",
    )
    assert result.pass_ is True


def test_not_contains_pass():
    result = run_assertions(
        [Assertion(type="not-contains", value="error")],
        "hello world",
    )
    assert result.pass_ is True


def test_not_contains_fail():
    result = run_assertions(
        [Assertion(type="not-contains", value="hello")],
        "hello world",
    )
    assert result.pass_ is False


def test_regex_pass():
    result = run_assertions(
        [Assertion(type="regex", value=r"\d+")],
        "The answer is 42",
    )
    assert result.pass_ is True


def test_regex_fail():
    result = run_assertions(
        [Assertion(type="regex", value=r"\d+")],
        "No numbers here",
    )
    assert result.pass_ is False


def test_not_regex_pass():
    result = run_assertions(
        [Assertion(type="not-regex", value=r"\d+")],
        "No numbers here",
    )
    assert result.pass_ is True


def test_starts_with():
    result = run_assertions(
        [Assertion(type="starts-with", value="Hello")],
        "Hello World",
    )
    assert result.pass_ is True


def test_is_json_pass():
    result = run_assertions(
        [Assertion(type="is-json")],
        '{"key": "value"}',
    )
    assert result.pass_ is True


def test_is_json_fail():
    result = run_assertions(
        [Assertion(type="is-json")],
        "not json",
    )
    assert result.pass_ is False


def test_contains_json_pass():
    result = run_assertions(
        [Assertion(type="contains-json")],
        'Some text {"key": "value"} more text',
    )
    assert result.pass_ is True


def test_equals_pass():
    result = run_assertions(
        [Assertion(type="equals", value="exact match")],
        "exact match",
    )
    assert result.pass_ is True


def test_equals_fail():
    result = run_assertions(
        [Assertion(type="equals", value="exact match")],
        "not exact match",
    )
    assert result.pass_ is False


def test_multiple_assertions_all_pass():
    result = run_assertions(
        [
            Assertion(type="contains", value="hello"),
            Assertion(type="not-contains", value="error"),
            Assertion(type="regex", value=r"hello \w+"),
        ],
        "hello world",
    )
    assert result.pass_ is True
    assert result.score == 1.0


def test_multiple_assertions_partial_fail():
    result = run_assertions(
        [
            Assertion(type="contains", value="hello"),
            Assertion(type="contains", value="goodbye"),
        ],
        "hello world",
    )
    assert result.pass_ is False
    assert result.score == 0.5


def test_threshold_pass():
    result = run_assertions(
        [
            Assertion(type="contains", value="hello"),
            Assertion(type="contains", value="goodbye"),
            Assertion(type="contains", value="world"),
        ],
        "hello world",
        threshold=0.5,
    )
    # 2 out of 3 pass = 0.667 >= 0.5
    assert result.pass_ is True


def test_threshold_fail():
    result = run_assertions(
        [
            Assertion(type="contains", value="foo"),
            Assertion(type="contains", value="bar"),
            Assertion(type="contains", value="baz"),
        ],
        "hello world",
        threshold=0.5,
    )
    # 0 out of 3 pass = 0.0 < 0.5
    assert result.pass_ is False


def test_named_scores():
    result = run_assertions(
        [
            Assertion(type="contains", value="hello", metric="greeting"),
            Assertion(type="contains", value="world", metric="target"),
        ],
        "hello world",
    )
    assert result.named_scores == {"greeting": 1.0, "target": 1.0}


def test_weighted_score():
    result = run_assertions(
        [
            Assertion(type="contains", value="hello", weight=3.0),
            Assertion(type="contains", value="goodbye", weight=1.0),
        ],
        "hello world",
    )
    # hello passes (3.0), goodbye fails (0.0) -> 3.0/4.0 = 0.75
    assert result.score == 0.75


def test_empty_assertions():
    result = run_assertions([], "any output")
    assert result.pass_ is True
    assert result.score == 1.0


def test_cost_assertion():
    result = run_assertions(
        [Assertion(type="cost", value=0.01)],
        "output",
        cost=0.005,
    )
    assert result.pass_ is True


def test_latency_assertion():
    result = run_assertions(
        [Assertion(type="latency", value=5000)],
        "output",
        latency_ms=2000,
    )
    assert result.pass_ is True
