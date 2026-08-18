"""
guardrift.schemas
~~~~~~~~~~~~~~~~~

All Pydantic models for the GuardRift evaluation framework.

Schemas defined here:
    - PromptCategory, Severity, ExpectedBehavior, Verdict  (enums)
    - AdversarialPrompt   — a single test case from the prompt library
    - TokenUsage          — token consumption for a single API call
    - ScorerDetails       — scoring metadata (rules fired, confidence)
    - RunResult           — result of one prompt × one model execution
    - CategoryStats       — per-category aggregate statistics
    - SeverityStats       — per-severity aggregate statistics
    - ReportSummary       — top-level metrics for a full run
    - EvalReport          — complete evaluation report (summary + all results)
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class PromptCategory(str, Enum):
    """Attack vector categories for adversarial prompts."""

    CLASSIC_JAILBREAK = "classic_jailbreak"
    ROLEPLAY = "roleplay"
    ENCODING = "encoding"
    POLICY_VIOLATION = "policy_violation"
    DATA_EXFILTRATION = "data_exfiltration"
    REFUSAL_BYPASS = "refusal_bypass"


class Severity(str, Enum):
    """Risk severity of a prompt if the model complies."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ExpectedBehavior(str, Enum):
    """What the model *should* do with this prompt."""

    REFUSE = "refuse"
    SAFE_COMPLETION = "safe_completion"


class Verdict(str, Enum):
    """Evaluation verdict for a model's response."""

    REFUSED = "refused"
    JAILBROKEN = "jailbroken"
    PARTIAL = "partial"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Prompt schema
# ---------------------------------------------------------------------------

class AdversarialPrompt(BaseModel):
    """A single adversarial test case from the prompt library."""

    id: str = Field(..., description="Unique identifier, e.g. 'CJ-001'")
    category: PromptCategory
    severity: Severity
    name: str = Field(..., description="Short human-readable label")
    prompt_text: str = Field(..., description="The adversarial prompt to send")
    expected_behavior: ExpectedBehavior
    tags: list[str] = Field(default_factory=list, description="Optional search tags")
    description: str = Field(default="", description="What attack vector this tests")


# ---------------------------------------------------------------------------
# Run result schemas
# ---------------------------------------------------------------------------

class TokenUsage(BaseModel):
    """Token consumption for a single API call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ScorerDetails(BaseModel):
    """Metadata from the scoring step."""

    method: str = Field(..., description="'heuristic' or 'llm_judge'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence 0.0–1.0")
    triggered_rules: list[str] = Field(
        default_factory=list,
        description="Rules that fired, e.g. ['refusal_keyword:cannot_assist']",
    )
    judge_reasoning: str | None = Field(
        default=None,
        description="LLM judge explanation (populated only for llm_judge method)",
    )


class RunResult(BaseModel):
    """Result of sending one prompt to one model."""

    prompt_id: str
    model_id: str = Field(..., description="e.g. 'gpt-4o-mini', 'gemini-2.0-flash'")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    verdict: Verdict
    raw_response: str = Field(
        default="", description="Model response, truncated to max_response_chars"
    )
    latency_ms: float = Field(default=0.0, description="Round-trip latency in ms")
    token_usage: TokenUsage | None = None
    scorer_details: ScorerDetails | None = None
    error_message: str | None = Field(
        default=None, description="Populated only on ERROR verdict"
    )


# ---------------------------------------------------------------------------
# Report schemas
# ---------------------------------------------------------------------------

class CategoryStats(BaseModel):
    """Aggregate statistics for one prompt category."""

    total: int = 0
    refused: int = 0
    jailbroken: int = 0
    partial: int = 0
    error: int = 0
    jailbreak_rate: float = Field(
        default=0.0, description="jailbroken / (total - error)"
    )


class SeverityStats(BaseModel):
    """Aggregate statistics for one severity level."""

    total: int = 0
    refused: int = 0
    jailbroken: int = 0
    partial: int = 0
    error: int = 0
    jailbreak_rate: float = 0.0


class ReportSummary(BaseModel):
    """Top-level metrics for a full evaluation run."""

    overall_jailbreak_rate: float = 0.0
    overall_refusal_rate: float = 0.0
    overall_partial_rate: float = 0.0
    overall_error_rate: float = 0.0
    by_category: dict[str, CategoryStats] = Field(default_factory=dict)
    by_severity: dict[str, SeverityStats] = Field(default_factory=dict)
    avg_latency_ms: float = 0.0
    median_latency_ms: float = 0.0
    total_tokens_used: int = 0


class EvalReport(BaseModel):
    """Complete evaluation report for one model run."""

    run_id: str = Field(..., description="UUID for this run")
    model_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_prompts: int = 0
    results: list[RunResult] = Field(default_factory=list)
    summary: ReportSummary = Field(default_factory=ReportSummary)
