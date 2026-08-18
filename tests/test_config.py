"""
tests.test_config
~~~~~~~~~~~~~~~~~

Tests for configuration loading from .env and config.yaml.
"""

import pytest

from guardrift.config import AppConfig, EnvSettings, RunConfig, ScoringConfig, OutputConfig, load_config


class TestAppConfig:
    """Tests for YAML-based application config."""

    def test_default_config(self) -> None:
        """Default AppConfig should have sensible defaults."""
        config = AppConfig()
        assert config.run.timeout_seconds == 30
        assert config.run.max_concurrent == 5
        assert config.scoring.use_llm_judge is False
        assert "json" in config.output.formats
        assert "csv" in config.output.formats

    def test_run_config_override(self) -> None:
        """RunConfig fields should be overridable."""
        run = RunConfig(timeout_seconds=60, max_concurrent=10)
        assert run.timeout_seconds == 60
        assert run.max_concurrent == 10

    def test_scoring_config(self) -> None:
        """ScoringConfig should accept valid values."""
        scoring = ScoringConfig(
            use_llm_judge=True,
            judge_model="gpt-4o",
            escalate_partial=False,
        )
        assert scoring.use_llm_judge is True
        assert scoring.judge_model == "gpt-4o"


class TestEnvSettings:
    """Tests for environment-based settings."""

    def test_default_env_settings(self) -> None:
        """Default EnvSettings should have empty strings for keys."""
        # Note: this test works when no .env file is present
        env = EnvSettings(
            openai_api_key="",
            google_api_key="",
        )
        assert env.openai_api_key == ""
        assert env.openai_base_url == "https://api.openai.com/v1"
