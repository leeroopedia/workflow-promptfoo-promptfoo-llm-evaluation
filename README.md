# LLM Evaluation Framework

> Evaluate and compare LLM outputs across providers using configurable test suites and assertions.

## Overview

### What is this?

A Python framework for systematically evaluating LLM (Large Language Model) applications. Define prompts, providers, and test cases in a YAML config file, then run them to get scored results comparing how different models perform on the same inputs. Think of it as unit testing for LLM outputs.

### Why use this?

When building with LLMs, you need to answer questions like: "Does GPT-4 give better answers than GPT-4o-mini for my use case?" or "Did my prompt change break anything?" Running manual tests is slow and inconsistent. This framework automates the process by running your prompts against multiple models, applying assertions (contains, regex, JSON validation, etc.), and producing scored comparison reports.

### When to use this?

- **Model selection**: Compare output quality across providers (OpenAI, Anthropic, Ollama, etc.) on your specific prompts
- **Prompt regression testing**: Validate that prompt changes maintain or improve response quality
- **Quality gates in CI/CD**: Fail a build if LLM outputs don't meet assertion thresholds
- **Benchmarking**: Measure latency, cost, and accuracy across models

**Example use cases:**
- Compare GPT-4o vs GPT-4o-mini on customer support response quality
- Validate that a RAG pipeline always returns grounded answers (no hallucination)
- Test that code generation outputs are valid JSON and contain required fields
- Track model performance over time as providers update their models

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-promptfoo-promptfoo-llm-evaluation.git
cd workflow-promptfoo-promptfoo-llm-evaluation
pip install -r requirements.txt
```

### Basic Usage

Run the included demo evaluation (uses the built-in `echo` provider, no API key needed):

```bash
python scripts/run_eval.py --config config/examples/basic_eval.yaml
```

This loads the config, runs 3 test cases against the echo provider, and prints a results summary.

To evaluate with a real LLM provider:

```bash
OPENAI_API_KEY=sk-... python scripts/run_eval.py --config config/examples/provider_comparison.yaml
```

---

## Project Structure

```
workflow-promptfoo-promptfoo-llm-evaluation/
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
├── config/
│   └── examples/
│       ├── basic_eval.yaml          # Demo config (echo provider)
│       ├── provider_comparison.yaml # Multi-model comparison
│       └── assertion_types.yaml     # Assertion type showcase
├── src/
│   ├── __init__.py
│   ├── config/                      # Step 1: Configuration loading
│   │   ├── __init__.py
│   │   ├── schema.py                # Data classes (EvalConfig, TestCase, etc.)
│   │   └── loader.py                # YAML/JSON config loading & resolution
│   ├── providers/                   # Step 2: Provider resolution
│   │   ├── __init__.py
│   │   ├── base.py                  # BaseProvider ABC & ProviderResponse
│   │   ├── registry.py              # Provider registry & loader
│   │   └── openai_provider.py       # OpenAI API provider
│   ├── evaluation/                  # Steps 3-4: Test suite & execution
│   │   ├── __init__.py
│   │   └── evaluator.py             # Evaluator class & evaluate() entry point
│   ├── assertions/                  # Step 5: Assertion grading
│   │   ├── __init__.py
│   │   ├── types.py                 # GradingResult data classes
│   │   └── runner.py                # Assertion runner (15+ assertion types)
│   ├── output/                      # Step 6: Result output
│   │   ├── __init__.py
│   │   └── writer.py                # JSON/CSV/YAML/HTML output writers
│   └── utils/
│       ├── __init__.py
│       └── template.py              # Jinja2 prompt rendering
├── scripts/
│   ├── run_eval.py                  # Main entry point
│   ├── compare_providers.py         # Quick provider comparison
│   └── validate_config.py           # Config validation
└── tests/
    ├── __init__.py
    ├── test_assertions.py           # Assertion runner tests
    ├── test_config.py               # Config loading tests
    ├── test_evaluator.py            # Evaluation engine tests
    └── test_template.py             # Template rendering tests
```

**Why this structure?** The directories map directly to the six steps of the evaluation workflow: config loading, provider resolution, test suite construction, evaluation execution, assertion grading, and result output. Each step is independently testable and extensible.

---

## Configuration

Evaluations are defined in YAML config files. Here's a minimal example:

```yaml
description: "My evaluation"

providers:
  - openai:gpt-4o-mini

prompts:
  - "Answer concisely: {{ question }}"

tests:
  - vars:
      question: "What is the capital of France?"
    assert:
      - type: contains
        value: "Paris"
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `providers` | List of LLM provider IDs or config objects | (required) |
| `prompts` | List of prompt templates with `{{ var }}` placeholders | (required) |
| `tests` | List of test cases with `vars` and `assert` | (required) |
| `defaultTest` | Default assertions applied to all tests | `null` |
| `evaluateOptions.maxConcurrency` | Max parallel API calls | `4` |
| `evaluateOptions.repeat` | Times to repeat each test | `1` |
| `evaluateOptions.delay` | ms between API calls | `0` |
| `outputPath` | File path(s) for results output | `null` |

### Supported Providers

| Provider | ID Format | Requires |
|----------|-----------|----------|
| OpenAI | `openai:gpt-4o-mini`, `openai:gpt-4o` | `OPENAI_API_KEY` |
| Echo (testing) | `echo` | Nothing |
| Custom Python | `python:path/to/provider.py` | Python file |

### Assertion Types

| Type | Description | Example Value |
|------|-------------|---------------|
| `equals` | Exact string match | `"Paris"` |
| `contains` | Substring match | `"capital"` |
| `icontains` | Case-insensitive substring | `"PARIS"` |
| `not-contains` | Must not contain | `"ERROR"` |
| `regex` | Regex pattern match | `"\\d{4}"` |
| `not-regex` | Must not match regex | `"error|fail"` |
| `starts-with` | Prefix match | `"The answer"` |
| `is-json` | Valid JSON output | - |
| `contains-json` | Contains JSON substring | - |
| `json-schema` | Validates against schema | `{schema object}` |
| `cost` | Max cost in USD | `0.01` |
| `latency` | Max response time (ms) | `5000` |
| `levenshtein` | Edit distance similarity | `"expected text"` |

---

## Detailed Usage

### Step-by-Step Guide

1. **Create a config file** defining your prompts, providers, and test cases
2. **Run the evaluation** with `python scripts/run_eval.py --config your_config.yaml`
3. **Review results** in the terminal summary or output files

### Advanced Options

```bash
# Output to multiple formats
python scripts/run_eval.py -c config.yaml -o results.json -o report.html -o data.csv

# Low concurrency for rate-limited APIs
python scripts/run_eval.py -c config.yaml --max-concurrency 1 --delay 1000

# Repeat tests for statistical significance
python scripts/run_eval.py -c config.yaml --repeat 5

# Load API keys from .env file
python scripts/run_eval.py -c config.yaml --env-file .env

# Validate config without running
python scripts/validate_config.py -c config.yaml --verbose

# Quick provider comparison (one-liner)
python scripts/compare_providers.py "Explain quantum computing" echo echo
```

### Custom Providers

Create a Python file that implements `call_api`:

```python
# my_provider.py
async def call_api(prompt, config, context):
    # Call your LLM endpoint
    response = await my_api.generate(prompt)
    return {"output": response.text}
```

Reference it in your config:

```yaml
providers:
  - python:my_provider.py
```

### Using as a Library

```python
import asyncio
from src.config.loader import load_config, resolve_config
from src.providers.registry import load_providers
from src.evaluation.evaluator import evaluate

async def run():
    config = load_config("config.yaml")
    config = resolve_config(config)
    providers = load_providers(config.providers)
    record = await evaluate(config, providers)

    for result in record.results:
        print(f"{result.provider_id}: {result.success} (score={result.score})")

asyncio.run(run())
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures. Modules include docstrings explaining their purpose and relationship to the evaluation workflow.

---

## Workflow Steps

This framework implements a 6-step evaluation pipeline based on the [Promptfoo](https://github.com/promptfoo/promptfoo) TypeScript framework:

1. **Configuration Loading** - Parse YAML/JSON config, resolve file references, merge defaults
2. **Provider Resolution** - Instantiate LLM providers from the registry or custom files
3. **Test Suite Construction** - Build the cartesian product of prompts x providers x test cases
4. **Evaluation Execution** - Run each combination concurrently with bounded parallelism
5. **Assertion Grading** - Grade each output against deterministic and model-graded assertions
6. **Result Output** - Write results to JSON, CSV, YAML, or HTML formats

---

## References

- [Promptfoo](https://github.com/promptfoo/promptfoo) - The TypeScript evaluation framework this project is based on
- [Promptfoo Documentation](https://www.promptfoo.dev/docs) - Configuration reference and guides
- [OpenAI API](https://platform.openai.com/docs) - OpenAI provider documentation

---

## License

MIT
