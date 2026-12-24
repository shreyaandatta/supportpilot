"""The language model. Anything with `draft(system, prompt)` can stand in for it."""

import logging
import time
from collections.abc import Callable
from functools import lru_cache
from typing import Protocol

from pydantic import BaseModel

from app.config import get_settings
from app.limits import HOUR_LIMIT, LimitExceeded, reserve_gemini_call

log = logging.getLogger(__name__)

RETRY_CODES = {500, 502, 503, 504}
RETRY_DELAY_SECONDS = 1.0
QUOTA_RETRY_SECONDS = 60


class Draft(BaseModel):
    supported: bool
    answer: str


class LLMError(RuntimeError):
    """The model is not configured, unreachable, or returned nothing usable.

    The message is for the log, not for visitors.
    """

    def __init__(self, message: str, *, retry: bool = False) -> None:
        super().__init__(message)
        self.retry = retry


class LLM(Protocol):
    def draft(self, system: str, prompt: str) -> Draft: ...


class GeminiLLM:
    """Calls `reserve` before every request, so retries count towards the daily cap."""

    def __init__(self, reserve: Callable[[], None] = reserve_gemini_call) -> None:
        settings = get_settings()
        if not settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is not set. Add it to .env.")
        from google import genai
        from google.genai import types

        self._reserve = reserve
        self._model = settings.gemini_model
        self._max_output_tokens = settings.max_output_tokens
        self._client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=int(settings.gemini_timeout_seconds * 1000),
                # The SDK must not retry on its own: those calls would go uncounted.
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def draft(self, system: str, prompt: str) -> Draft:
        self._reserve()
        try:
            return self._request(system, prompt)
        except LLMError as e:
            if not e.retry:
                raise
            log.warning("Retrying once: %s", e)
            time.sleep(RETRY_DELAY_SECONDS)
            try:
                self._reserve()
            except LimitExceeded:
                raise e from None
            return self._request(system, prompt)

    def _request(self, system: str, prompt: str) -> Draft:
        import httpx
        import httpx2  # the SDK's default client; its errors are separate classes
        from google.genai import errors, types

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_schema=Draft,
                    max_output_tokens=self._max_output_tokens,
                ),
            )
        except errors.APIError as e:
            if e.code == 429:  # the key's own quota, which may be below our caps
                log.warning("Gemini refused the request: quota used up")
                raise LimitExceeded(HOUR_LIMIT, QUOTA_RETRY_SECONDS) from e
            raise LLMError(f"Gemini request failed ({e.code} {e.status}).", retry=e.code in RETRY_CODES) from e
        except (httpx.HTTPError, httpx2.HTTPError) as e:
            # Not after a timeout: that would double an already long wait.
            retry = not isinstance(e, (httpx.TimeoutException, httpx2.TimeoutException))
            raise LLMError(f"Could not reach Gemini ({type(e).__name__}).", retry=retry) from e
        # None when the reply was blocked, cut off, or not valid JSON.
        if not isinstance(response.parsed, Draft):
            raise LLMError("Gemini returned no usable answer.")
        return response.parsed


@lru_cache
def get_llm() -> LLM:
    return GeminiLLM()
