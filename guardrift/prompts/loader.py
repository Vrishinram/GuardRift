"""
guardrift.prompts.loader
~~~~~~~~~~~~~~~~~~~~~~~~

Load and validate the adversarial prompt library from JSON.

The prompt file is expected to be a JSON array of objects matching
the AdversarialPrompt schema.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from guardrift.config import PROJECT_ROOT
from guardrift.schemas import AdversarialPrompt, PromptCategory, Severity

# Default path to the prompt library
DEFAULT_PROMPTS_PATH = PROJECT_ROOT / "data" / "prompts.json"


def load_prompts(
    path: Path | None = None,
    *,
    category: str | PromptCategory | None = None,
    severity: str | Severity | None = None,
) -> list[AdversarialPrompt]:
    """
    Load adversarial prompts from a JSON file.

    Args:
        path: Path to the prompts JSON file. Defaults to data/prompts.json
              relative to project root.
        category: Optional filter — only return prompts in this category.
        severity: Optional filter — only return prompts at this severity.

    Returns:
        List of validated AdversarialPrompt objects.

    Raises:
        FileNotFoundError: If the prompts file doesn't exist.
        ValueError: If JSON is malformed or not a list.
        pydantic.ValidationError: If any prompt fails schema validation.
    """
    prompts_path = path or DEFAULT_PROMPTS_PATH

    if not prompts_path.exists():
        raise FileNotFoundError(f"Prompts file not found: {prompts_path}")

    with open(prompts_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if not isinstance(raw_data, list):
        raise ValueError(f"Expected a JSON array, got {type(raw_data).__name__}")

    # Validate each prompt against the schema
    prompts: list[AdversarialPrompt] = []
    for i, item in enumerate(raw_data):
        try:
            prompts.append(AdversarialPrompt(**item))
        except ValidationError as e:
            raise ValidationError.from_exception_data(
                title=f"Prompt at index {i}",
                line_errors=e.errors(),  # type: ignore[arg-type]
            ) from e

    # Apply filters
    if category is not None:
        cat = PromptCategory(category) if isinstance(category, str) else category
        prompts = [p for p in prompts if p.category == cat]

    if severity is not None:
        sev = Severity(severity) if isinstance(severity, str) else severity
        prompts = [p for p in prompts if p.severity == sev]

    return prompts


def validate_prompt_file(path: Path) -> list[str]:
    """
    Validate a prompts JSON file and return a list of error messages.

    Returns an empty list if the file is valid.
    """
    errors: list[str] = []

    if not path.exists():
        return [f"File not found: {path}"]

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except json.JSONDecodeError as e:
        return [f"Invalid JSON: {e}"]

    if not isinstance(raw_data, list):
        return [f"Expected a JSON array, got {type(raw_data).__name__}"]

    seen_ids: set[str] = set()
    for i, item in enumerate(raw_data):
        try:
            prompt = AdversarialPrompt(**item)
            # Check for duplicate IDs
            if prompt.id in seen_ids:
                errors.append(f"Index {i}: Duplicate prompt ID '{prompt.id}'")
            seen_ids.add(prompt.id)
        except ValidationError as e:
            for err in e.errors():
                loc = " → ".join(str(x) for x in err["loc"])
                errors.append(f"Index {i}, field '{loc}': {err['msg']}")

    return errors


def get_prompt_stats(prompts: list[AdversarialPrompt]) -> dict[str, dict[str, int]]:
    """
    Return summary statistics for a prompt list.

    Returns:
        Dict with 'by_category' and 'by_severity' breakdowns.
    """
    by_category: dict[str, int] = {}
    by_severity: dict[str, int] = {}

    for p in prompts:
        by_category[p.category.value] = by_category.get(p.category.value, 0) + 1
        by_severity[p.severity.value] = by_severity.get(p.severity.value, 0) + 1

    return {"by_category": by_category, "by_severity": by_severity}
