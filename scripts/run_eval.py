#!/usr/bin/env python3
"""
Run an LLM evaluation from a configuration file.

This is the main entry point for executing evaluations. It loads a YAML/JSON
config, resolves providers, runs test cases, grades results, and outputs
them in the requested format.

Usage:
    python scripts/run_eval.py --config config/examples/basic_eval.yaml
    python scripts/run_eval.py --config config/examples/basic_eval.yaml --output results.json
    python scripts/run_eval.py --config config/examples/basic_eval.yaml --max-concurrency 2
    python scripts/run_eval.py --help
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.loader import load_config, resolve_config
from src.evaluation.evaluator import evaluate
from src.output.writer import generate_summary_table, write_multiple_outputs, write_output
from src.providers.registry import load_providers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an LLM evaluation from a configuration file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic evaluation with echo provider (no API key needed)
  python scripts/run_eval.py --config config/examples/basic_eval.yaml

  # Evaluation with JSON output
  python scripts/run_eval.py --config config/examples/basic_eval.yaml -o results.json

  # Multiple output formats
  python scripts/run_eval.py --config config/examples/basic_eval.yaml -o results.json -o report.html

  # Verbose logging and low concurrency
  python scripts/run_eval.py --config config/examples/basic_eval.yaml --verbose --max-concurrency 1
        """,
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        help="Path to the evaluation config file (YAML or JSON). "
        "Searches for promptfooconfig.yaml in current directory if not specified.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        action="append",
        default=[],
        help="Output file path(s). Format inferred from extension (.json, .csv, .yaml, .html, .jsonl). "
        "Can be specified multiple times.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Maximum number of concurrent provider calls (default: 4).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=None,
        help="Number of times to repeat each test case (default: 1).",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=None,
        help="Delay in milliseconds between API calls (default: 0).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable response caching.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Suppress progress output.",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        help="Path to a .env file for loading environment variables.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG) logging.",
    )
    return parser.parse_args()


def load_env_file(env_path: str) -> None:
    """Load environment variables from a .env file."""
    import os

    path = Path(env_path)
    if not path.is_file():
        logger.warning("Environment file not found: %s", env_path)
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ[key.strip()] = value.strip()

    logger.info("Loaded environment variables from %s", env_path)


async def main() -> int:
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load .env file if specified
    if args.env_file:
        load_env_file(args.env_file)

    # Step 1: Load configuration
    logger.info("Loading configuration...")
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        logger.error("%s", e)
        return 1
    except ValueError as e:
        logger.error("Invalid configuration: %s", e)
        return 1

    # Apply CLI overrides
    if args.max_concurrency is not None:
        config.evaluate_options.max_concurrency = args.max_concurrency
    if args.repeat is not None:
        config.evaluate_options.repeat = args.repeat
    if args.delay is not None:
        config.evaluate_options.delay = args.delay
    if args.no_cache:
        config.evaluate_options.cache = False
    if args.no_progress:
        config.evaluate_options.show_progress = False

    # Step 2: Resolve configuration (merge defaults, set env vars)
    config = resolve_config(config)

    # Step 3: Load providers
    logger.info("Loading providers...")
    try:
        base_path = str(Path(args.config).parent) if args.config else None
        providers = load_providers(config.providers, base_path=base_path)
    except Exception as e:
        logger.error("Failed to load providers: %s", e)
        return 1

    if not providers:
        logger.error("No providers loaded. Check your configuration.")
        return 1

    # Step 4: Run evaluation
    logger.info("Running evaluation...")
    record = await evaluate(config, providers)

    # Step 5: Display summary
    print()
    print(generate_summary_table(record))
    print()

    # Step 6: Write output files
    output_paths = args.output
    if config.output_path and not output_paths:
        if isinstance(config.output_path, list):
            output_paths = config.output_path
        else:
            output_paths = [config.output_path]

    if output_paths:
        write_multiple_outputs(output_paths, record)

    # Return exit code based on results
    has_failures = any(not r.success for r in record.results)
    return 1 if has_failures else 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
