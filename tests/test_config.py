"""Tests for configuration loading."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.config.loader import load_config, resolve_config
from src.config.schema import EvalConfig


def _write_yaml_config(tmp_dir: Path, config: dict) -> str:
    """Helper to write a YAML config to a temp file."""
    path = tmp_dir / "evalconfig.yaml"
    path.write_text(yaml.dump(config), encoding="utf-8")
    return str(path)


def test_load_basic_config():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        config_path = _write_yaml_config(
            tmp_dir,
            {
                "description": "Test config",
                "providers": ["echo"],
                "prompts": ["Hello {{ name }}"],
                "tests": [
                    {
                        "description": "Test 1",
                        "vars": {"name": "World"},
                        "assert": [{"type": "contains", "value": "World"}],
                    }
                ],
            },
        )

        config = load_config(config_path)

        assert config.description == "Test config"
        assert len(config.providers) == 1
        assert config.providers[0].id == "echo"
        assert len(config.prompts) == 1
        assert len(config.tests) == 1
        assert config.tests[0].vars == {"name": "World"}
        assert len(config.tests[0].assert_) == 1


def test_load_config_with_defaults():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        config_path = _write_yaml_config(
            tmp_dir,
            {
                "providers": ["echo"],
                "prompts": ["{{ input }}"],
                "defaultTest": {
                    "assert": [{"type": "not-contains", "value": "ERROR"}],
                },
                "tests": [
                    {"vars": {"input": "hello"}},
                    {
                        "vars": {"input": "world"},
                        "assert": [{"type": "contains", "value": "world"}],
                    },
                ],
            },
        )

        config = load_config(config_path)
        config = resolve_config(config)

        # Default assertion should be merged into all tests
        assert len(config.tests[0].assert_) == 1  # only default
        assert config.tests[0].assert_[0].type == "not-contains"
        assert len(config.tests[1].assert_) == 2  # default + test-specific


def test_load_provider_config():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        config_path = _write_yaml_config(
            tmp_dir,
            {
                "providers": [
                    {
                        "id": "openai:gpt-4o-mini",
                        "label": "GPT-4o Mini",
                        "config": {"temperature": 0.0, "max_tokens": 100},
                    }
                ],
                "prompts": ["test"],
                "tests": [{"vars": {}}],
            },
        )

        config = load_config(config_path)

        assert config.providers[0].id == "openai:gpt-4o-mini"
        assert config.providers[0].label == "GPT-4o Mini"
        assert config.providers[0].config["temperature"] == 0.0


def test_load_evaluate_options():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        config_path = _write_yaml_config(
            tmp_dir,
            {
                "providers": ["echo"],
                "prompts": ["test"],
                "tests": [{"vars": {}}],
                "evaluateOptions": {
                    "maxConcurrency": 8,
                    "repeat": 3,
                    "delay": 500,
                },
            },
        )

        config = load_config(config_path)

        assert config.evaluate_options.max_concurrency == 8
        assert config.evaluate_options.repeat == 3
        assert config.evaluate_options.delay == 500


def test_load_csv_tests():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # Write CSV test file
        csv_path = tmp_dir / "tests.csv"
        csv_path.write_text("question,expected\nWhat is 1+1?,2\nCapital of France?,Paris\n")

        config_path = _write_yaml_config(
            tmp_dir,
            {
                "providers": ["echo"],
                "prompts": ["{{ question }}"],
                "tests": ["tests.csv"],
            },
        )

        config = load_config(config_path)

        assert len(config.tests) == 2
        assert config.tests[0].vars["question"] == "What is 1+1?"
        assert config.tests[1].vars["expected"] == "Paris"
