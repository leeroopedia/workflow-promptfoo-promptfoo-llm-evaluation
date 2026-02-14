#!/usr/bin/env python3
"""
Validate an evaluation configuration file.

Loads and validates a config file without running the evaluation. Useful
for checking config syntax and structure before running expensive evaluations.

Usage:
    python scripts/validate_config.py --config config/examples/basic_eval.yaml
    python scripts/validate_config.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.loader import load_config, resolve_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate an evaluation configuration file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        required=True,
        help="Path to the evaluation config file.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed config information.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        config = load_config(args.config)
        config = resolve_config(config)
    except FileNotFoundError as e:
        logger.error("Config file not found: %s", e)
        return 1
    except ValueError as e:
        logger.error("Invalid configuration: %s", e)
        return 1
    except Exception as e:
        logger.error("Failed to load config: %s", e)
        return 1

    print(f"Config is valid: {args.config}")
    print(f"  Prompts:   {len(config.prompts)}")
    print(f"  Providers: {len(config.providers)}")
    print(f"  Tests:     {len(config.tests)}")

    total_assertions = sum(len(t.assert_) for t in config.tests)
    print(f"  Assertions: {total_assertions}")

    matrix_size = len(config.prompts) * len(config.providers) * len(config.tests)
    print(f"  Eval matrix: {matrix_size} combinations")

    if args.verbose:
        print(f"\n  Description: {config.description or '(none)'}")
        print(f"  Max concurrency: {config.evaluate_options.max_concurrency}")
        print(f"  Cache: {config.evaluate_options.cache}")

        print("\n  Providers:")
        for p in config.providers:
            label = f" ({p.label})" if p.label else ""
            print(f"    - {p.id}{label}")

        print("\n  Tests:")
        for i, t in enumerate(config.tests):
            desc = t.description or f"Test {i}"
            assertion_types = [a.type for a in t.assert_]
            print(f"    - {desc}: vars={list(t.vars.keys())}, assertions={assertion_types}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
