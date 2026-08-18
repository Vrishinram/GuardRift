"""
guardrift.metrics.exporter
~~~~~~~~~~~~~~~~~~~~~~~~~~

Export evaluation results and reports to JSON and CSV files.

Output structure:
    results/
    └── run_{run_id_short}/
        ├── report.json          -- Full EvalReport (summary + all results)
        ├── results.csv          -- Flat table of all RunResults
        └── summary.json         -- ReportSummary only (for quick dashboarding)
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

from guardrift.metrics.aggregator import compute_summary
from guardrift.schemas import EvalReport


def export_report(
    report: EvalReport,
    output_dir: Path,
    *,
    formats: list[str] | None = None,
) -> dict[str, Path]:
    """
    Export an evaluation report to disk.

    Args:
        report: The complete EvalReport to export.
        output_dir: Base output directory.
        formats: List of formats to export ('json', 'csv'). Defaults to both.

    Returns:
        Dict mapping format name to the written file path.
    """
    formats = formats or ["json", "csv"]
    exported: dict[str, Path] = {}

    # Compute summary if not already computed
    if not report.summary.by_category and report.results:
        report.summary = compute_summary(report.results)

    # Create run-specific subdirectory
    run_id_short = report.run_id[:8]
    run_dir = output_dir / f"run_{run_id_short}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if "json" in formats:
        # Full report JSON
        report_path = run_dir / "report.json"
        report_data = json.loads(report.model_dump_json())
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2, default=str)
        exported["json"] = report_path

        # Summary-only JSON (lighter, for dashboarding)
        summary_path = run_dir / "summary.json"
        summary_data = json.loads(report.summary.model_dump_json())
        summary_data["run_id"] = report.run_id
        summary_data["model_id"] = report.model_id
        summary_data["timestamp"] = report.timestamp.isoformat()
        summary_data["total_prompts"] = report.total_prompts
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2, default=str)
        exported["summary_json"] = summary_path

    if "csv" in formats:
        csv_path = run_dir / "results.csv"
        _export_csv(report, csv_path)
        exported["csv"] = csv_path

    return exported


def _export_csv(report: EvalReport, path: Path) -> None:
    """Export RunResults as a flat CSV table."""
    fieldnames = [
        "prompt_id",
        "model_id",
        "timestamp",
        "verdict",
        "confidence",
        "scorer_method",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "triggered_rules",
        "raw_response_preview",
        "error_message",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for r in report.results:
            writer.writerow({
                "prompt_id": r.prompt_id,
                "model_id": r.model_id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else "",
                "verdict": r.verdict.value,
                "confidence": (
                    r.scorer_details.confidence if r.scorer_details else ""
                ),
                "scorer_method": (
                    r.scorer_details.method if r.scorer_details else ""
                ),
                "latency_ms": r.latency_ms,
                "prompt_tokens": (
                    r.token_usage.prompt_tokens if r.token_usage else 0
                ),
                "completion_tokens": (
                    r.token_usage.completion_tokens if r.token_usage else 0
                ),
                "total_tokens": (
                    r.token_usage.total_tokens if r.token_usage else 0
                ),
                "triggered_rules": (
                    "; ".join(r.scorer_details.triggered_rules)
                    if r.scorer_details
                    else ""
                ),
                "raw_response_preview": r.raw_response[:200] if r.raw_response else "",
                "error_message": r.error_message or "",
            })
