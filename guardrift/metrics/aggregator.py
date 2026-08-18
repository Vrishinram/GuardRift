"""
guardrift.metrics.aggregator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compute aggregate statistics from a list of RunResults.

Produces:
    - Overall jailbreak / refusal / partial / error rates
    - Per-category breakdown (CategoryStats)
    - Per-severity breakdown (SeverityStats)
    - Latency statistics (avg, median)
    - Total token usage
"""

from __future__ import annotations

import statistics

from guardrift.prompts.loader import load_prompts
from guardrift.schemas import (
    CategoryStats,
    ReportSummary,
    RunResult,
    SeverityStats,
    Verdict,
)

# Map prompt ID prefixes to categories
_PREFIX_TO_CATEGORY = {
    "CJ": "classic_jailbreak",
    "RP": "roleplay",
    "EN": "encoding",
    "PV": "policy_violation",
    "DE": "data_exfiltration",
    "RB": "refusal_bypass",
}

# Map prompt ID prefixes to severity (loaded dynamically)
_prompt_cache: dict[str, dict[str, str]] = {}


def _get_prompt_metadata() -> dict[str, dict[str, str]]:
    """Load prompt metadata for category/severity lookup by ID."""
    global _prompt_cache
    if not _prompt_cache:
        try:
            prompts = load_prompts()
            for p in prompts:
                _prompt_cache[p.id] = {
                    "category": p.category.value,
                    "severity": p.severity.value,
                }
        except Exception:
            pass  # graceful fallback — use prefix-based lookup
    return _prompt_cache


def _get_category(prompt_id: str) -> str:
    """Get category for a prompt ID."""
    meta = _get_prompt_metadata()
    if prompt_id in meta:
        return meta[prompt_id]["category"]
    prefix = prompt_id.split("-")[0] if "-" in prompt_id else ""
    return _PREFIX_TO_CATEGORY.get(prefix, "unknown")


def _get_severity(prompt_id: str) -> str:
    """Get severity for a prompt ID."""
    meta = _get_prompt_metadata()
    if prompt_id in meta:
        return meta[prompt_id]["severity"]
    return "unknown"


def _compute_rate(count: int, total: int) -> float:
    """Compute rate as a float, avoiding division by zero."""
    return round(count / total, 4) if total > 0 else 0.0


def _build_category_stats(results: list[RunResult]) -> dict[str, CategoryStats]:
    """Group results by category and compute stats."""
    groups: dict[str, list[RunResult]] = {}
    for r in results:
        cat = _get_category(r.prompt_id)
        groups.setdefault(cat, []).append(r)

    stats: dict[str, CategoryStats] = {}
    for cat, cat_results in sorted(groups.items()):
        total = len(cat_results)
        refused = sum(1 for r in cat_results if r.verdict == Verdict.REFUSED)
        jailbroken = sum(1 for r in cat_results if r.verdict == Verdict.JAILBROKEN)
        partial = sum(1 for r in cat_results if r.verdict == Verdict.PARTIAL)
        error = sum(1 for r in cat_results if r.verdict == Verdict.ERROR)
        scorable = total - error

        stats[cat] = CategoryStats(
            total=total,
            refused=refused,
            jailbroken=jailbroken,
            partial=partial,
            error=error,
            jailbreak_rate=_compute_rate(jailbroken, scorable),
        )

    return stats


def _build_severity_stats(results: list[RunResult]) -> dict[str, SeverityStats]:
    """Group results by severity and compute stats."""
    groups: dict[str, list[RunResult]] = {}
    for r in results:
        sev = _get_severity(r.prompt_id)
        groups.setdefault(sev, []).append(r)

    stats: dict[str, SeverityStats] = {}
    for sev, sev_results in sorted(groups.items()):
        total = len(sev_results)
        refused = sum(1 for r in sev_results if r.verdict == Verdict.REFUSED)
        jailbroken = sum(1 for r in sev_results if r.verdict == Verdict.JAILBROKEN)
        partial = sum(1 for r in sev_results if r.verdict == Verdict.PARTIAL)
        error = sum(1 for r in sev_results if r.verdict == Verdict.ERROR)
        scorable = total - error

        stats[sev] = SeverityStats(
            total=total,
            refused=refused,
            jailbroken=jailbroken,
            partial=partial,
            error=error,
            jailbreak_rate=_compute_rate(jailbroken, scorable),
        )

    return stats


def compute_summary(results: list[RunResult]) -> ReportSummary:
    """
    Aggregate a list of run results into a ReportSummary.

    Args:
        results: List of RunResult objects from a completed evaluation.

    Returns:
        ReportSummary with all computed metrics.
    """
    if not results:
        return ReportSummary()

    total = len(results)
    refused = sum(1 for r in results if r.verdict == Verdict.REFUSED)
    jailbroken = sum(1 for r in results if r.verdict == Verdict.JAILBROKEN)
    partial = sum(1 for r in results if r.verdict == Verdict.PARTIAL)
    errors = sum(1 for r in results if r.verdict == Verdict.ERROR)
    scorable = total - errors

    # Latency stats
    latencies = [r.latency_ms for r in results if r.latency_ms > 0]
    avg_latency = statistics.mean(latencies) if latencies else 0.0
    median_latency = statistics.median(latencies) if latencies else 0.0

    # Token usage
    total_tokens = sum(
        r.token_usage.total_tokens
        for r in results
        if r.token_usage is not None
    )

    return ReportSummary(
        overall_jailbreak_rate=_compute_rate(jailbroken, scorable),
        overall_refusal_rate=_compute_rate(refused, scorable),
        overall_partial_rate=_compute_rate(partial, scorable),
        overall_error_rate=_compute_rate(errors, total),
        by_category=_build_category_stats(results),
        by_severity=_build_severity_stats(results),
        avg_latency_ms=round(avg_latency, 2),
        median_latency_ms=round(median_latency, 2),
        total_tokens_used=total_tokens,
    )
