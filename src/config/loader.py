"""
Configuration loading and resolution.

Handles loading YAML/JSON configuration files, resolving file references,
merging default test settings, and producing a fully resolved EvalConfig
ready for evaluation execution.

Mirrors the resolveConfigs() and loadDefaultConfig() functions from the
Promptfoo TypeScript implementation.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

import yaml

from src.config.schema import (
    Assertion,
    EvalConfig,
    EvaluateOptions,
    ProviderConfig,
    TestCase,
)

logger = logging.getLogger(__name__)

# Default config file names to search for (in priority order)
DEFAULT_CONFIG_NAMES = [
    "promptfooconfig.yaml",
    "promptfooconfig.yml",
    "promptfooconfig.json",
    "evalconfig.yaml",
    "evalconfig.yml",
    "evalconfig.json",
]


def find_default_config(directory: Optional[str] = None) -> Optional[Path]:
    """Search for a default configuration file in the given directory.

    Args:
        directory: Directory to search. Defaults to current working directory.

    Returns:
        Path to the first matching config file found, or None.
    """
    search_dir = Path(directory) if directory else Path.cwd()
    for name in DEFAULT_CONFIG_NAMES:
        config_path = search_dir / name
        if config_path.is_file():
            logger.info("Found default config: %s", config_path)
            return config_path
    return None


def _load_raw_config(config_path: str | Path) -> dict[str, Any]:
    """Load a raw configuration dictionary from a YAML or JSON file.

    Args:
        config_path: Path to the configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the file format is not supported.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    content = path.read_text(encoding="utf-8")

    if path.suffix in (".yaml", ".yml"):
        raw = yaml.safe_load(content)
    elif path.suffix == ".json":
        raw = json.loads(content)
    else:
        raise ValueError(
            f"Unsupported config format: {path.suffix}. Use .yaml, .yml, or .json"
        )

    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file must contain a mapping, got {type(raw).__name__}")

    return raw


def _parse_assertion(raw: dict[str, Any] | str) -> Assertion:
    """Parse a raw assertion definition into an Assertion object.

    Args:
        raw: Assertion dict or shorthand string (e.g., 'contains: hello').

    Returns:
        Parsed Assertion instance.
    """
    if isinstance(raw, str):
        # Shorthand: "type: value"
        if ": " in raw:
            atype, value = raw.split(": ", 1)
            return Assertion(type=atype.strip(), value=value.strip())
        return Assertion(type=raw)

    return Assertion(
        type=raw.get("type", "equals"),
        value=raw.get("value"),
        threshold=raw.get("threshold"),
        weight=raw.get("weight", 1.0),
        provider=raw.get("provider"),
        metric=raw.get("metric"),
    )


def _parse_provider(raw: dict[str, Any] | str) -> ProviderConfig:
    """Parse a raw provider definition into a ProviderConfig.

    Args:
        raw: Provider dict or string ID (e.g., 'openai:gpt-4').

    Returns:
        Parsed ProviderConfig instance.
    """
    if isinstance(raw, str):
        return ProviderConfig(id=raw)

    return ProviderConfig(
        id=raw.get("id", ""),
        label=raw.get("label"),
        config=raw.get("config", {}),
        env=raw.get("env", {}),
        transform=raw.get("transform"),
        delay=raw.get("delay"),
    )


def _parse_test_case(raw: dict[str, Any]) -> TestCase:
    """Parse a raw test case definition into a TestCase.

    Args:
        raw: Test case dictionary.

    Returns:
        Parsed TestCase instance.
    """
    assertions = [_parse_assertion(a) for a in raw.get("assert", [])]

    return TestCase(
        description=raw.get("description"),
        vars=raw.get("vars", {}),
        assert_=assertions,
        options=raw.get("options", {}),
        metadata=raw.get("metadata", {}),
        threshold=raw.get("threshold"),
    )


def _load_tests_from_file(tests_path: str, base_path: Path) -> list[TestCase]:
    """Load test cases from an external file (CSV, YAML, JSON).

    Args:
        tests_path: Path to the test file (relative to base_path).
        base_path: Base directory for resolving relative paths.

    Returns:
        List of parsed TestCase instances.
    """
    full_path = base_path / tests_path
    if not full_path.is_file():
        raise FileNotFoundError(f"Test file not found: {full_path}")

    if full_path.suffix == ".csv":
        import csv

        test_cases = []
        with open(full_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                test_cases.append(TestCase(vars=dict(row)))
        return test_cases

    elif full_path.suffix in (".yaml", ".yml"):
        raw = yaml.safe_load(full_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [_parse_test_case(t) if isinstance(t, dict) else TestCase(vars=t) for t in raw]
        return []

    elif full_path.suffix == ".json":
        raw = json.loads(full_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [_parse_test_case(t) if isinstance(t, dict) else TestCase(vars=t) for t in raw]
        return []

    else:
        raise ValueError(f"Unsupported test file format: {full_path.suffix}")


def _resolve_prompts(prompts: list[Any], base_path: Path) -> list[str]:
    """Resolve prompt templates, loading from files if needed.

    Args:
        prompts: List of prompt strings or file path references.
        base_path: Base directory for resolving file paths.

    Returns:
        List of resolved prompt template strings.
    """
    resolved = []
    for prompt in prompts:
        if isinstance(prompt, str) and prompt.startswith("file://"):
            file_path = base_path / prompt[7:]
            if not file_path.is_file():
                raise FileNotFoundError(f"Prompt file not found: {file_path}")
            resolved.append(file_path.read_text(encoding="utf-8"))
        elif isinstance(prompt, str):
            resolved.append(prompt)
        elif isinstance(prompt, dict):
            # Prompt object with raw/label fields
            raw = prompt.get("raw", prompt.get("content", str(prompt)))
            if isinstance(raw, str) and raw.startswith("file://"):
                file_path = base_path / raw[7:]
                resolved.append(file_path.read_text(encoding="utf-8"))
            else:
                resolved.append(str(raw))
        else:
            resolved.append(str(prompt))
    return resolved


def _merge_default_test(tests: list[TestCase], default_test: Optional[TestCase]) -> list[TestCase]:
    """Apply default test settings to all test cases.

    Merges default assertions, variables, and options into each test case.
    Test-specific values take precedence over defaults.

    Args:
        tests: List of test cases.
        default_test: Default test case with shared settings.

    Returns:
        List of test cases with defaults merged in.
    """
    if default_test is None:
        return tests

    merged = []
    for test in tests:
        # Merge vars: defaults first, test-specific override
        merged_vars = {**default_test.vars, **test.vars}

        # Merge assertions: default assertions + test assertions
        merged_assertions = list(default_test.assert_) + list(test.assert_)

        # Merge options: defaults first, test-specific override
        merged_options = {**default_test.options, **test.options}

        merged.append(
            TestCase(
                description=test.description or default_test.description,
                vars=merged_vars,
                assert_=merged_assertions,
                options=merged_options,
                metadata={**default_test.metadata, **test.metadata},
                threshold=test.threshold or default_test.threshold,
            )
        )

    return merged


def load_config(
    config_path: Optional[str] = None,
    *,
    overrides: Optional[dict[str, Any]] = None,
) -> EvalConfig:
    """Load and parse an evaluation configuration file.

    Searches for a default config if no path is provided. Supports
    YAML and JSON formats. File references in prompts and tests are
    resolved relative to the config file's directory.

    Args:
        config_path: Path to the configuration file. If None, searches
            for a default config in the current directory.
        overrides: Optional dictionary of values to override in the config.

    Returns:
        Parsed EvalConfig instance.

    Raises:
        FileNotFoundError: If no config file is found.
        ValueError: If the config file is invalid.
    """
    if config_path is None:
        found = find_default_config()
        if found is None:
            raise FileNotFoundError(
                "No configuration file found. Create a promptfooconfig.yaml "
                "or specify a config path with --config."
            )
        config_path = str(found)

    raw = _load_raw_config(config_path)
    base_path = Path(config_path).parent

    if overrides:
        raw.update(overrides)

    # Parse providers
    raw_providers = raw.get("providers", [])
    if isinstance(raw_providers, str):
        raw_providers = [raw_providers]
    providers = [_parse_provider(p) for p in raw_providers]

    # Parse and resolve prompts
    raw_prompts = raw.get("prompts", [])
    if isinstance(raw_prompts, str):
        raw_prompts = [raw_prompts]
    prompts = _resolve_prompts(raw_prompts, base_path)

    # Parse test cases (inline or from file)
    raw_tests = raw.get("tests", [])
    tests: list[TestCase] = []
    if isinstance(raw_tests, str):
        tests = _load_tests_from_file(raw_tests, base_path)
    elif isinstance(raw_tests, list):
        for t in raw_tests:
            if isinstance(t, str):
                tests.extend(_load_tests_from_file(t, base_path))
            elif isinstance(t, dict):
                tests.append(_parse_test_case(t))

    # Parse default test
    default_test = None
    if "defaultTest" in raw:
        default_test = _parse_test_case(raw["defaultTest"])

    # Parse evaluate options
    raw_opts = raw.get("evaluateOptions", {})
    eval_options = EvaluateOptions(
        max_concurrency=raw_opts.get("maxConcurrency", 4),
        repeat=raw_opts.get("repeat", 1),
        delay=raw_opts.get("delay", 0),
        cache=raw_opts.get("cache", True),
        timeout_ms=raw_opts.get("timeoutMs"),
        show_progress=raw_opts.get("showProgressBar", True),
    )

    # Load environment variables
    env = raw.get("env", {})
    env_file = raw.get("envFile")
    if env_file:
        env_path = base_path / env_file
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    env[key.strip()] = value.strip()

    config = EvalConfig(
        description=raw.get("description"),
        prompts=prompts,
        providers=providers,
        tests=tests,
        default_test=default_test,
        evaluate_options=eval_options,
        output_path=raw.get("outputPath"),
        env=env,
        metadata=raw.get("metadata", {}),
    )

    logger.info(
        "Loaded config: %d prompts, %d providers, %d tests",
        len(config.prompts),
        len(config.providers),
        len(config.tests),
    )

    return config


def resolve_config(config: EvalConfig) -> EvalConfig:
    """Resolve a loaded config by merging defaults and expanding references.

    Applies default test settings to all test cases and sets environment
    variables from the config's env block.

    Args:
        config: Loaded evaluation configuration.

    Returns:
        Fully resolved EvalConfig ready for evaluation.
    """
    # Set environment variables
    for key, value in config.env.items():
        os.environ.setdefault(key, value)

    # Merge default test into all test cases
    resolved_tests = _merge_default_test(config.tests, config.default_test)

    return EvalConfig(
        description=config.description,
        prompts=config.prompts,
        providers=config.providers,
        tests=resolved_tests,
        default_test=None,  # Already merged
        evaluate_options=config.evaluate_options,
        output_path=config.output_path,
        env=config.env,
        metadata=config.metadata,
    )
