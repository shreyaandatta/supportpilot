"""The language model. Anything with `draft(system, prompt)` can stand in for it."""

from functools import lru_cache
from typing import Protocol

from pydantic import BaseModel

from app.config import get_settings

TIMEOUT_MS = 30_000


class Draft(BaseModel):
    supported: bool
    answer: str


class LLMError(RuntimeError):
    """The model is not configured, unreachable, or returned nothing usable."""


class LLM(Protocol):
    def draft(self, system: str, prompt: str) -> Draft: ...


class GeminiLLM:
    def __init__(self) -> None:
        settings = get_settings()
        if not settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is not set. Add it to .env.")
        from google import genai
        from google.genai import types

        self._model = settings.gemini_model
        self._client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=3),
            ),
        )

    def draft(self, system: str, prompt: str) -> Draft:
        import httpx
        from google.genai import errors, types

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_schema=Draft,
                ),
            )
        except errors.APIError as e:
            raise LLMError(f"Gemini request failed ({e.code} {e.status}).") from e
        except httpx.HTTPError as e:
            raise LLMError(f"Could not reach Gemini ({type(e).__name__}).") from e
        # None when the reply was blocked, cut off, or not valid JSON.
        if not isinstance(response.parsed, Draft):
            raise LLMError("Gemini returned no usable answer.")
        return response.parsed


@lru_cache
def get_llm() -> LLM:
    return GeminiLLM()
