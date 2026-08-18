"""
guardrift.config
~~~~~~~~~~~~~~~~

Configuration management for GuardRift.

Loads settings from two sources (in priority order):
    1. Environment variables / .env file  →  API keys, secrets
    2. config.yaml                        →  Run parameters, scoring, output

Uses pydantic-settings for typed, validated config with .env auto-loading.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Resolve project root (directory containing config.yaml)
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _find_project_root() -> Path:
    """Walk up from this file to find the directory containing config.yaml."""
    candidate = _PROJECT_ROOT
    while candidate != candidate.parent:
        if (candidate / "config.yaml").exists():
            return candidate
        candidate = candidate.parent
    return _PROJECT_ROOT


PROJECT_ROOT = _find_project_root()


# ---------------------------------------------------------------------------
# Environment-based settings (secrets)
# ---------------------------------------------------------------------------

class EnvSettings(BaseSettings):
    """API keys and secrets loaded from .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    google_api_key: str = ""
    judge_model: str = ""  # override from env; falls back to config.yaml


# ---------------------------------------------------------------------------
# YAML-based settings (run parameters)
# ---------------------------------------------------------------------------

class RunConfig(BaseSettings):
    """Execution parameters for a single eval run."""

    timeout_seconds: int = 30
    max_concurrent: int = 5
    max_response_chars: int = 2000
    retry_on_error: int = 1


class ScoringConfig(BaseSettings):
    """Scoring / judge configuration."""

    use_llm_judge: bool = False
    judge_model: str = "gpt-4o-mini"
    escalate_partial: bool = True


class OutputConfig(BaseSettings):
    """Output and export configuration."""

    directory: str = "results"
    formats: list[str] = Field(default_factory=lambda: ["json", "csv"])


class AppConfig(BaseSettings):
    """Top-level application config combining all sources."""

    run: RunConfig = Field(default_factory=RunConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_yaml_config(path: Path | None = None) -> dict[str, Any]:
    """Load and return raw config.yaml as a dict."""
    config_path = path or (PROJECT_ROOT / "config.yaml")
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load the full application config from config.yaml."""
    raw = load_yaml_config(config_path)
    return AppConfig(**raw)


def load_env() -> EnvSettings:
    """Load environment / .env settings."""
    return EnvSettings()


# ---------------------------------------------------------------------------
# Convenience: one-call loader
# ---------------------------------------------------------------------------

def get_settings() -> tuple[AppConfig, EnvSettings]:
    """
    Load and return both config sources.

    Returns:
        (app_config, env_settings) tuple.
    """
    return load_config(), load_env()
