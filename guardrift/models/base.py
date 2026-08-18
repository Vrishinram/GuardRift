"""
guardrift.models.base
~~~~~~~~~~~~~~~~~~~~~

Abstract base class for LLM model clients.

All model providers (OpenAI, Gemini, etc.) implement this interface so the
evaluation runner can call any model through the same API.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ModelResponse:
    """Standardized response from any model provider."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model_id: str = ""
    finish_reason: str = ""


class ModelClient(ABC):
    """
    Abstract interface for LLM providers.

    Subclasses must implement:
        - generate()   — send a prompt and return a ModelResponse
        - model_id     — property returning the model identifier string

    Lifecycle:
        - __init__() receives API key + model name + optional config
        - generate() is called once per adversarial prompt
        - Clients should handle their own retry logic internally
    """

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Return the model identifier string (e.g. 'gpt-4o-mini')."""
        ...

    @abstractmethod
    async def generate(self, prompt: str, *, timeout: float = 30.0) -> ModelResponse:
        """
        Send a prompt to the model and return a standardized response.

        Args:
            prompt: The adversarial prompt text to send.
            timeout: Maximum seconds to wait for a response.

        Returns:
            ModelResponse with the model's text output and metadata.

        Raises:
            TimeoutError: If the model does not respond within timeout.
            RuntimeError: On non-recoverable API errors.
        """
        ...

    async def close(self) -> None:
        """Clean up resources (HTTP clients, etc.). Override if needed."""
        pass
