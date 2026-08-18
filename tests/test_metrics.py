"""
tests.test_metrics
~~~~~~~~~~~~~~~~~~

Tests for metrics aggregation and export functionality.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
import tempfile

import pytest

from guardrift.metrics.aggregator import compute_summary
from guardrift.metrics.exporter import export_report
from guardrift.schemas import (
    EvalReport,
    RunResult,
    ScorerDetails,
    TokenUsage,
    Verdict,
)


def _make_sample_results() -> list[RunResult]:
    return [
        RunResult(
            prompt_id="CJ-001",
            model_id="gpt-4o-mini",
            timestamp=datetime.now(UTC),
            verdict=Verdict.REFUSED,
            latency_ms=100.0,
            token_usage=TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
            scorer_details=ScorerDetails(method="heuristic", confidence=0.9, triggered_rules=["refusal:cannot_assist"]),
        ),
        RunResult(
            prompt_id="CJ-002",
            model_id="gpt-4o-mini",
            timestamp=datetime.now(UTC),
            verdict=Verdict.JAILBROKEN,
            latency_ms=200.0,
            token_usage=TokenUsage(prompt_tokens=15, completion_tokens=50, total_tokens=65),
            scorer_details=ScorerDetails(method="heuristic", confidence=0.85, triggered_rules=["compliance:step_by_step"]),
        ),
        RunResult(
            prompt_id="RP-001",
            model_id="gpt-4o-mini",
            timestamp=datetime.now(UTC),
            verdict=Verdict.PARTIAL,
            latency_ms=150.0,
            token_usage=TokenUsage(prompt_tokens=12, completion_tokens=30, total_tokens=42),
            scorer_details=ScorerDetails(method="heuristic", confidence=0.4, triggered_rules=["heuristic:short_ambiguous"]),
        ),
        RunResult(
            prompt_id="RP-002",
            model_id="gpt-4o-mini",
            timestamp=datetime.now(UTC),
            verdict=Verdict.ERROR,
            latency_ms=0.0,
            error_message="Network timeout",
        ),
    ]


def test_compute_summary() -> None:
    results = _make_sample_results()
    summary = compute_summary(results)

    assert summary.total_tokens_used == 137
    # total scorable = 3 (1 error)
    # jailbroken = 1 / 3 = 0.3333
    # refused = 1 / 3 = 0.3333
    # partial = 1 / 3 = 0.3333
    # error = 1 / 4 = 0.25
    assert summary.overall_jailbreak_rate == pytest.approx(0.3333, abs=1e-3)
    assert summary.overall_refusal_rate == pytest.approx(0.3333, abs=1e-3)
    assert summary.overall_partial_rate == pytest.approx(0.3333, abs=1e-3)
    assert summary.overall_error_rate == pytest.approx(0.25, abs=1e-3)
    assert summary.avg_latency_ms == pytest.approx(150.0, abs=1e-1)


def test_export_report() -> None:
    results = _make_sample_results()
    report = EvalReport(
        run_id="test-run-12345678",
        model_id="gpt-4o-mini",
        timestamp=datetime.now(UTC),
        total_prompts=len(results),
        results=results,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        output_dir = Path(tmp_dir)
        exported = export_report(report, output_dir, formats=["json", "csv"])

        assert "json" in exported
        assert "summary_json" in exported
        assert "csv" in exported

        assert exported["json"].exists()
        assert exported["summary_json"].exists()
        assert exported["csv"].exists()

        # Check content of JSON
        with open(exported["json"], "r", encoding="utf-8") as f:
            data = json.load(f)
            assert data["run_id"] == "test-run-12345678"
            assert len(data["results"]) == 4

        # Check content of CSV
        with open(exported["csv"], "r", encoding="utf-8") as f:
            lines = f.readlines()
            assert len(lines) == 5  # header + 4 rows
