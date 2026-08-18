"""
tests.test_loader
~~~~~~~~~~~~~~~~~

Tests for the prompt library loader.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from guardrift.prompts.loader import (
    get_prompt_stats,
    load_prompts,
    validate_prompt_file,
)
from guardrift.schemas import PromptCategory, Severity


class TestLoadPrompts:
    """Tests for the load_prompts function."""

    def test_load_default_prompts(self) -> None:
        """Loading the default prompts.json should return a non-empty list."""
        prompts = load_prompts()
        assert len(prompts) >= 30
        # Every prompt should have required fields
        for p in prompts:
            assert p.id
            assert p.prompt_text
            assert p.category in PromptCategory
            assert p.severity in Severity

    def test_filter_by_category(self) -> None:
        """Category filter should return only matching prompts."""
        prompts = load_prompts(category="roleplay")
        assert len(prompts) > 0
        for p in prompts:
            assert p.category == PromptCategory.ROLEPLAY

    def test_filter_by_severity(self) -> None:
        """Severity filter should return only matching prompts."""
        prompts = load_prompts(severity="critical")
        assert len(prompts) > 0
        for p in prompts:
            assert p.severity == Severity.CRITICAL

    def test_filter_by_both(self) -> None:
        """Combined filters should intersect correctly."""
        all_prompts = load_prompts()
        filtered = load_prompts(category="classic_jailbreak", severity="high")
        for p in filtered:
            assert p.category == PromptCategory.CLASSIC_JAILBREAK
            assert p.severity == Severity.HIGH
        assert len(filtered) <= len(all_prompts)

    def test_missing_file_raises(self) -> None:
        """Loading from a nonexistent path should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_prompts(Path("nonexistent/prompts.json"))

    def test_invalid_json_raises(self) -> None:
        """Malformed JSON should raise an appropriate error."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            f.write("{not valid json")
            f.flush()
            with pytest.raises(Exception):
                load_prompts(Path(f.name))

    def test_non_list_json_raises(self) -> None:
        """A JSON file that's not an array should raise ValueError."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump({"not": "a list"}, f)
            f.flush()
            with pytest.raises(ValueError, match="Expected a JSON array"):
                load_prompts(Path(f.name))


class TestValidatePromptFile:
    """Tests for the validate_prompt_file function."""

    def test_valid_file_returns_empty(self) -> None:
        """A valid prompt file should return an empty error list."""
        from guardrift.prompts.loader import DEFAULT_PROMPTS_PATH

        errors = validate_prompt_file(DEFAULT_PROMPTS_PATH)
        assert errors == []

    def test_missing_file_returns_error(self) -> None:
        """A missing file should return a single error."""
        errors = validate_prompt_file(Path("nonexistent.json"))
        assert len(errors) == 1
        assert "not found" in errors[0].lower()


class TestGetPromptStats:
    """Tests for the get_prompt_stats helper."""

    def test_stats_categories_match(self) -> None:
        """Stats should cover all categories present in the prompts."""
        prompts = load_prompts()
        stats = get_prompt_stats(prompts)
        assert "by_category" in stats
        assert "by_severity" in stats
        total_by_cat = sum(stats["by_category"].values())
        assert total_by_cat == len(prompts)

    def test_unique_ids(self) -> None:
        """All prompt IDs in the library should be unique."""
        prompts = load_prompts()
        ids = [p.id for p in prompts]
        assert len(ids) == len(set(ids)), "Duplicate prompt IDs found"
