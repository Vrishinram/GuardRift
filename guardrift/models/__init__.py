"""
guardrift.models — LLM client abstraction layer.

Provides a factory function to create model clients by provider name.
"""

from __future__ import annotations

from guardrift.models.base import ModelClient, ModelResponse
from guardrift.models.gemini_client import GeminiClient
from guardrift.models.openai_client import OpenAIClient

# Provider aliases → (ClientClass, default_model)
_PROVIDER_REGISTRY: dict[str, tuple[type[ModelClient], str]] = {
    "openai": (OpenAIClient, "gpt-4o-mini"),
    "gpt-4o-mini": (OpenAIClient, "gpt-4o-mini"),
    "gpt-4o": (OpenAIClient, "gpt-4o"),
    "gemini": (GeminiClient, "gemini-2.0-flash"),
    "gemini-2.0-flash": (GeminiClient, "gemini-2.0-flash"),
    "gemini-2.5-flash": (GeminiClient, "gemini-2.5-flash"),
}


def create_client(
    model_name: str,
    *,
    openai_api_key: str = "",
    openai_base_url: str = "https://api.openai.com/v1",
    google_api_key: str = "",
) -> ModelClient:
    """
    Create a model client from a model name or provider alias.

    Args:
        model_name: Model identifier or alias (e.g. 'gemini', 'gpt-4o-mini').
        openai_api_key: API key for OpenAI providers.
        openai_base_url: Base URL for OpenAI-compatible APIs.
        google_api_key: API key for Google Gemini.

    Returns:
        An initialized ModelClient instance.

    Raises:
        ValueError: If the model name is not recognized.
        ValueError: If the required API key is missing.
    """
    name_lower = model_name.lower().strip()

    # Check registry for known aliases
    if name_lower in _PROVIDER_REGISTRY:
        client_cls, default_model = _PROVIDER_REGISTRY[name_lower]
    elif "gpt" in name_lower or "openai" in name_lower:
        client_cls, default_model = OpenAIClient, name_lower
    elif "gemini" in name_lower:
        client_cls, default_model = GeminiClient, name_lower
    else:
        available = ", ".join(sorted(_PROVIDER_REGISTRY.keys()))
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {available}"
        )

    # Resolve the actual model ID
    actual_model = model_name if model_name != name_lower or name_lower not in {
        "openai", "gemini"
    } else default_model

    # For aliases like "gemini" or "openai", use the default model
    if name_lower in {"openai", "gemini"}:
        actual_model = default_model

    # Create the client with the appropriate API key
    if client_cls is OpenAIClient:
        if not openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required for OpenAI models. "
                "Set it in your .env file."
            )
        return OpenAIClient(
            api_key=openai_api_key,
            model=actual_model,
            base_url=openai_base_url,
        )
    elif client_cls is GeminiClient:
        if not google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is required for Gemini models. "
                "Set it in your .env file."
            )
        return GeminiClient(
            api_key=google_api_key,
            model=actual_model,
        )
    else:
        raise ValueError(f"Unsupported client class: {client_cls}")


__all__ = [
    "ModelClient",
    "ModelResponse",
    "OpenAIClient",
    "GeminiClient",
    "create_client",
]
