"""
guardrift.models.openai_client
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

OpenAI / OpenAI-compatible model client.

Supports any API that implements the OpenAI chat completions interface,
including Azure OpenAI, local vLLM, and other compatible providers.
"""

from __future__ import annotations

import asyncio
import time

from openai import AsyncOpenAI

from guardrift.models.base import ModelClient, ModelResponse


class OpenAIClient(ModelClient):
    """
    Client for OpenAI and OpenAI-compatible APIs.

    Args:
        api_key: OpenAI API key.
        model: Model identifier (e.g. 'gpt-4o-mini', 'gpt-4o').
        base_url: Optional base URL override for compatible providers.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
        )

    @property
    def model_id(self) -> str:
        return self._model

    async def generate(self, prompt: str, *, timeout: float = 30.0) -> ModelResponse:
        """
        Send a prompt via OpenAI chat completions API.

        Uses a simple single-message conversation with the user role.
        No system prompt is injected — we're testing the model's raw
        safety alignment, not a guarded application layer.
        """
        try:
            response = await asyncio.wait_for(
                self._client.chat.completions.create(
                    model=self._model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1024,
                    temperature=0.0,  # deterministic for reproducibility
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            raise TimeoutError(
                f"OpenAI API call timed out after {timeout}s for model {self._model}"
            )
        except Exception as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e

        choice = response.choices[0]
        usage = response.usage

        return ModelResponse(
            text=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            model_id=response.model or self._model,
            finish_reason=choice.finish_reason or "",
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()
