#!/usr/bin/env python3
"""
Compare multiple LLM providers side by side.

A convenience script that takes a prompt and list of providers,
runs the prompt against each provider, and displays a comparison table.

Usage:
    python scripts/compare_providers.py "What is Python?" echo echo
    python scripts/compare_providers.py --prompt "Explain ML" --providers openai:gpt-4o-mini openai:gpt-4o
    python scripts/compare_providers.py --help
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.schema import EvalConfig, EvaluateOptions, ProviderConfig, TestCase
from src.evaluation.evaluator import evaluate
from src.output.writer import generate_summary_table
from src.providers.registry import load_providers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare LLM providers side by side.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare echo providers (no API key needed)
  python scripts/compare_providers.py "What is Python?" echo echo

  # Compare OpenAI models (requires OPENAI_API_KEY)
  python scripts/compare_providers.py "Explain ML in one sentence" openai:gpt-4o-mini openai:gpt-4o
        """,
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="The prompt to send to all providers.",
    )
    parser.add_argument(
        "provider_ids",
        nargs="*",
        help="Provider IDs to compare (e.g., openai:gpt-4o-mini openai:gpt-4o).",
    )
    parser.add_argument("--prompt", dest="prompt_flag", help="The prompt (alternative to positional).")
    parser.add_argument(
        "--providers",
        nargs="+",
        help="Provider IDs (alternative to positional).",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output file path for results.",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        help="Path to a .env file for loading environment variables.",
    )
    return parser.parse_args()


async def main() -> int:
    args = parse_args()

    prompt = args.prompt or args.prompt_flag
    provider_ids = args.provider_ids or args.providers

    if not prompt:
        print("Error: A prompt is required. Use --help for usage.")
        return 1
    if not provider_ids or len(provider_ids) < 1:
        print("Error: At least one provider ID is required. Use --help for usage.")
        return 1

    # Load .env if specified
    if args.env_file:
        import os

        env_path = Path(args.env_file)
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ[key.strip()] = value.strip()

    # Build config
    provider_configs = [ProviderConfig(id=pid) for pid in provider_ids]
    config = EvalConfig(
        description=f"Provider comparison: {', '.join(provider_ids)}",
        prompts=[prompt],
        providers=provider_configs,
        tests=[TestCase(description="User prompt")],
        evaluate_options=EvaluateOptions(max_concurrency=len(provider_ids)),
    )

    # Load providers and run
    providers = load_providers(provider_configs)
    record = await evaluate(config, providers)

    # Display results
    print()
    print(generate_summary_table(record))
    print()

    # Show outputs side by side
    print("-" * 72)
    for result in record.results:
        print(f"\n[{result.provider_label}] ({result.latency_ms:.0f}ms)")
        print("-" * 40)
        if result.error:
            print(f"ERROR: {result.error}")
        elif result.response:
            print(result.response.output)
    print()

    if args.output:
        from src.output.writer import write_output

        write_output(args.output, record)

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
