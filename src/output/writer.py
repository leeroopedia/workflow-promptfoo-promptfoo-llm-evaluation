"""
Result output and export.

Writes evaluation results to files in multiple formats (JSON, CSV, YAML, HTML).
Mirrors the writeOutput() and writeMultipleOutputs() functions from Promptfoo.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Optional

import yaml

from src.evaluation.evaluator import EvalRecord, EvaluateResult

logger = logging.getLogger(__name__)


def _result_to_dict(result: EvaluateResult) -> dict[str, Any]:
    """Convert an EvaluateResult to a serializable dictionary."""
    d: dict[str, Any] = {
        "prompt_idx": result.prompt_idx,
        "test_idx": result.test_idx,
        "provider": result.provider_id,
        "provider_label": result.provider_label,
        "prompt": result.prompt,
        "vars": result.vars,
        "output": result.response.output if result.response else None,
        "success": result.success,
        "score": result.score,
        "latency_ms": result.latency_ms,
        "cost": result.cost,
        "error": result.error,
        "named_scores": result.named_scores,
    }

    if result.test_case.description:
        d["test_description"] = result.test_case.description

    if result.grading_result:
        d["grading"] = {
            "pass": result.grading_result.pass_,
            "score": result.grading_result.score,
            "reason": result.grading_result.reason,
            "components": [
                {
                    "type": c.assertion_type,
                    "pass": c.pass_,
                    "score": c.score,
                    "reason": c.reason,
                }
                for c in result.grading_result.component_results
            ],
        }

    if result.response and result.response.token_usage:
        d["token_usage"] = {
            "prompt_tokens": result.response.token_usage.prompt_tokens,
            "completion_tokens": result.response.token_usage.completion_tokens,
            "total_tokens": result.response.token_usage.total_tokens,
        }

    return d


def _record_to_dict(record: EvalRecord) -> dict[str, Any]:
    """Convert an EvalRecord to a serializable dictionary."""
    return {
        "timestamp": record.timestamp,
        "duration_ms": record.duration_ms,
        "config": {
            "description": record.config.description,
            "prompts_count": len(record.config.prompts),
            "providers_count": len(record.config.providers),
            "tests_count": len(record.config.tests),
        },
        "summary": {
            "total": len(record.results),
            "passed": sum(1 for r in record.results if r.success),
            "failed": sum(1 for r in record.results if not r.success and r.error is None),
            "errors": sum(1 for r in record.results if r.error is not None),
        },
        "metrics": [
            {
                "prompt_idx": m.prompt_idx,
                "provider": m.provider_id,
                "score": m.total_score,
                "pass_count": m.pass_count,
                "fail_count": m.fail_count,
                "error_count": m.error_count,
                "total_latency_ms": m.total_latency_ms,
                "total_cost": m.total_cost,
                "named_scores": m.named_scores,
            }
            for m in record.metrics
        ],
        "results": [_result_to_dict(r) for r in record.results],
    }


def _write_json(record: EvalRecord, path: Path) -> None:
    """Write evaluation results as JSON."""
    data = _record_to_dict(record)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _write_jsonl(record: EvalRecord, path: Path) -> None:
    """Write evaluation results as JSON Lines (one result per line)."""
    with open(path, "w", encoding="utf-8") as f:
        for result in record.results:
            f.write(json.dumps(_result_to_dict(result), default=str) + "\n")


def _write_yaml(record: EvalRecord, path: Path) -> None:
    """Write evaluation results as YAML."""
    data = _record_to_dict(record)
    path.write_text(yaml.dump(data, default_flow_style=False, sort_keys=False), encoding="utf-8")


def _write_csv(record: EvalRecord, path: Path) -> None:
    """Write evaluation results as CSV."""
    if not record.results:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = [
        "test_idx",
        "provider",
        "prompt",
        "output",
        "success",
        "score",
        "latency_ms",
        "cost",
        "error",
        "test_description",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for result in record.results:
            writer.writerow(
                {
                    "test_idx": result.test_idx,
                    "provider": result.provider_id,
                    "prompt": result.prompt,
                    "output": result.response.output if result.response else "",
                    "success": result.success,
                    "score": result.score,
                    "latency_ms": result.latency_ms,
                    "cost": result.cost or "",
                    "error": result.error or "",
                    "test_description": result.test_case.description or "",
                }
            )


def _write_html(record: EvalRecord, path: Path) -> None:
    """Write evaluation results as an HTML report."""
    # Group results by test_idx for a matrix view
    providers = sorted(set(r.provider_label for r in record.results))
    test_indices = sorted(set(r.test_idx for r in record.results))

    # Build lookup
    results_map: dict[tuple[int, str], EvaluateResult] = {}
    for r in record.results:
        results_map[(r.test_idx, r.provider_label)] = r

    passed = sum(1 for r in record.results if r.success)
    failed = len(record.results) - passed

    html_parts = [
        "<!DOCTYPE html>",
        "<html><head>",
        "<meta charset='utf-8'>",
        f"<title>LLM Evaluation Results{' - ' + record.config.description if record.config.description else ''}</title>",
        "<style>",
        "body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 2em; }",
        "table { border-collapse: collapse; width: 100%; margin: 1em 0; }",
        "th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }",
        "th { background: #f5f5f5; }",
        ".pass { background: #e6ffe6; } .fail { background: #ffe6e6; }",
        ".error { background: #fff3e6; }",
        ".score { font-weight: bold; }",
        ".summary { display: flex; gap: 2em; margin: 1em 0; }",
        ".stat { padding: 1em; border-radius: 8px; background: #f5f5f5; }",
        ".stat-pass { background: #e6ffe6; } .stat-fail { background: #ffe6e6; }",
        "</style>",
        "</head><body>",
        f"<h1>LLM Evaluation Results</h1>",
    ]

    if record.config.description:
        html_parts.append(f"<p>{record.config.description}</p>")

    html_parts.extend([
        "<div class='summary'>",
        f"<div class='stat stat-pass'><strong>Passed:</strong> {passed}</div>",
        f"<div class='stat stat-fail'><strong>Failed:</strong> {failed}</div>",
        f"<div class='stat'><strong>Duration:</strong> {record.duration_ms:.0f}ms</div>",
        "</div>",
        "<h2>Results Matrix</h2>",
        "<table>",
        "<tr><th>Test</th>",
    ])

    for provider in providers:
        html_parts.append(f"<th>{provider}</th>")
    html_parts.append("</tr>")

    for test_idx in test_indices:
        test_desc = ""
        for r in record.results:
            if r.test_idx == test_idx and r.test_case.description:
                test_desc = r.test_case.description
                break
        html_parts.append(f"<tr><td>{test_desc or f'Test {test_idx}'}</td>")

        for provider in providers:
            result = results_map.get((test_idx, provider))
            if result:
                css_class = "error" if result.error else ("pass" if result.success else "fail")
                output = result.error or (result.response.output if result.response else "N/A")
                if isinstance(output, str) and len(output) > 200:
                    output = output[:200] + "..."
                html_parts.append(
                    f"<td class='{css_class}'>"
                    f"<span class='score'>{result.score:.2f}</span><br>"
                    f"{output}"
                    f"</td>"
                )
            else:
                html_parts.append("<td>-</td>")

        html_parts.append("</tr>")

    html_parts.extend(["</table>", "</body></html>"])
    path.write_text("\n".join(html_parts), encoding="utf-8")


# Format handler mapping
_FORMAT_HANDLERS = {
    ".json": _write_json,
    ".jsonl": _write_jsonl,
    ".yaml": _write_yaml,
    ".yml": _write_yaml,
    ".csv": _write_csv,
    ".html": _write_html,
}


def write_output(output_path: str, record: EvalRecord) -> None:
    """Write evaluation results to a file.

    The output format is determined by the file extension:
    - .json: Full results as JSON
    - .jsonl: One result per line as JSON Lines
    - .yaml/.yml: Full results as YAML
    - .csv: Flat results as CSV
    - .html: Interactive HTML report

    Args:
        output_path: Path for the output file.
        record: The evaluation record to write.

    Raises:
        ValueError: If the file extension is not supported.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()
    handler = _FORMAT_HANDLERS.get(suffix)

    if handler is None:
        raise ValueError(
            f"Unsupported output format: {suffix}. "
            f"Supported formats: {', '.join(_FORMAT_HANDLERS.keys())}"
        )

    handler(record, path)
    logger.info("Results written to %s", path)


def write_multiple_outputs(output_paths: list[str], record: EvalRecord) -> None:
    """Write evaluation results to multiple output files.

    Args:
        output_paths: List of file paths for output.
        record: The evaluation record to write.
    """
    for output_path in output_paths:
        try:
            write_output(output_path, record)
        except Exception:
            logger.exception("Failed to write output to %s", output_path)


def generate_summary_table(record: EvalRecord) -> str:
    """Generate a text-based summary table of evaluation results.

    Args:
        record: The evaluation record to summarize.

    Returns:
        Formatted text table summarizing results per provider.
    """
    if not record.results:
        return "No results to display."

    lines = []
    lines.append("=" * 72)
    lines.append("EVALUATION SUMMARY")
    lines.append("=" * 72)

    if record.config.description:
        lines.append(f"Description: {record.config.description}")

    total = len(record.results)
    passed = sum(1 for r in record.results if r.success)
    failed = total - passed

    lines.append(f"Total tests: {total} | Passed: {passed} | Failed: {failed}")
    lines.append(f"Duration: {record.duration_ms:.0f}ms")
    lines.append("-" * 72)

    # Per-provider summary
    lines.append(f"{'Provider':<30} {'Pass':>6} {'Fail':>6} {'Score':>8} {'Avg Latency':>12}")
    lines.append("-" * 72)

    for metric in record.metrics:
        total_tests = metric.pass_count + metric.fail_count + metric.error_count
        avg_latency = metric.total_latency_ms / total_tests if total_tests > 0 else 0
        lines.append(
            f"{metric.provider_id:<30} "
            f"{metric.pass_count:>6} "
            f"{metric.fail_count:>6} "
            f"{metric.total_score:>8.2f} "
            f"{avg_latency:>10.0f}ms"
        )

    lines.append("=" * 72)
    return "\n".join(lines)
