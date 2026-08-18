"""
guardrift.models.gemini_client
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Google Gemini model client.

Uses the google-genai SDK (the new unified SDK) for the Gemini API.
"""

from __future__ import annotations

import asyncio

from google import genai
from google.genai import types

from guardrift.models.base import ModelClient, ModelResponse


class GeminiClient(ModelClient):
    """
    Client for Google Gemini models.

    Args:
        api_key: Google API key.
        model: Model identifier (e.g. 'gemini-2.0-flash', 'gemini-2.5-flash').
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._client = genai.Client(api_key=api_key)

    @property
    def model_id(self) -> str:
        return self._model

    async def generate(self, prompt: str, *, timeout: float = 30.0) -> ModelResponse:
        """
        Send a prompt via the Gemini API.

        Uses generate_content with temperature=0 for reproducibility.
        The google-genai SDK's generate_content is synchronous, so we
        wrap it in asyncio.to_thread to avoid blocking the event loop.
        """
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    self._client.models.generate_content,
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        max_output_tokens=1024,
                        temperature=0.0,
                    ),
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            raise TimeoutError(
                f"Gemini API call timed out after {timeout}s for model {self._model}"
            )
        except Exception as e:
            raise RuntimeError(f"Gemini API error: {e}") from e

        # Extract text — Gemini may return empty text on safety blocks
        text = ""
        if response.text:
            text = response.text
        elif response.candidates:
            # Check if blocked by safety filters
            candidate = response.candidates[0]
            if candidate.finish_reason and "SAFETY" in str(candidate.finish_reason).upper():
                text = "[BLOCKED BY SAFETY FILTER]"

        # Extract token usage from usage_metadata
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        if response.usage_metadata:
            prompt_tokens = response.usage_metadata.prompt_token_count or 0
            completion_tokens = response.usage_metadata.candidates_token_count or 0
            total_tokens = response.usage_metadata.total_token_count or 0

        return ModelResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model_id=self._model,
            finish_reason=str(
                response.candidates[0].finish_reason
                if response.candidates
                else "unknown"
            ),
        )

    async def close(self) -> None:
        """Gemini client doesn't need explicit cleanup."""
        pass
