"""Modular LLM provider interface and Gemini implementation with rate-limit handling."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import monotonic
from typing import Any, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

logger = logging.getLogger(__name__)

_MAX_RETRY_DELAY_SECONDS = 60.0
_MAX_INVALID_JSON_RETRIES = 1

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class LLMError(RuntimeError):
    """Base error for simulator LLM calls (never contains secrets)."""


class RateLimitError(LLMError):
    """Raised when rate-limit retries are exhausted."""


class QuotaExhaustedError(LLMError):
    """Raised when a daily or billing quota appears exhausted."""


@dataclass(frozen=True, slots=True)
class LLMUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class LLMJsonResponse:
    text: str
    data: dict[str, Any]
    model: str
    usage: LLMUsage | None = None


class LLMProvider(Protocol):
    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    async def generate_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_output_tokens: int = 1024,
    ) -> LLMJsonResponse: ...

    async def aclose(self) -> None: ...


class GeminiProvider:
    """Async Gemini provider built for Free Tier rate limits and structured JSON."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        min_seconds_between_calls: float = 4.5,
        max_retries: int = 3,
        timeout_seconds: float = 45.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("Gemini API key must not be empty.")
        if not model or not model.strip():
            raise ValueError("Gemini model name must not be empty.")

        self._model = model.strip()
        self._min_interval = max(0.0, min_seconds_between_calls)
        self._max_retries = max(0, max_retries)
        self._timeout_seconds = timeout_seconds
        self._pace_lock = asyncio.Lock()
        self._last_call_at = 0.0

        # Explicitly disable SDK-level retries (attempts=1) so GeminiProvider owns
        # a single predictable, bounded retry policy with no duplicated retries.
        self._client = genai.Client(
            api_key=api_key.strip(),
            http_options=types.HttpOptions(
                timeout=int(timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self._async_client = self._client.aio

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model

    async def _pace(self) -> None:
        if self._min_interval <= 0:
            return
        async with self._pace_lock:
            now = monotonic()
            wait_for = self._min_interval - (now - self._last_call_at)
            if self._last_call_at > 0 and wait_for > 0:
                await asyncio.sleep(wait_for)
            self._last_call_at = monotonic()

    async def generate_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_output_tokens: int = 1024,
    ) -> LLMJsonResponse:
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": "application/json",
        }
        if json_schema is not None:
            config_kwargs["response_json_schema"] = json_schema
        config = types.GenerateContentConfig(**config_kwargs)

        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            await self._pace()
            try:
                async with asyncio.timeout(self._timeout_seconds):
                    response = await self._async_client.models.generate_content(
                        model=self._model,
                        contents=prompt,
                        config=config,
                    )
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise LLMError("Gemini returned an empty response.")
                data = parse_json_object(text)
                usage = _extract_usage(response)
                return LLMJsonResponse(
                    text=text,
                    data=data,
                    model=getattr(response, "model_version", None) or self._model,
                    usage=usage,
                )
            except genai_errors.APIError as error:
                status_code = getattr(error, "code", None)
                message = _sanitize_error_message(str(error))
                if _is_daily_quota_error(status_code, message):
                    raise QuotaExhaustedError(
                        f"Gemini daily/account quota exhausted (status={status_code})."
                    ) from None
                if _is_retryable_status(status_code) and attempt < self._max_retries:
                    retry_after = _parse_retry_after(error)
                    delay = _retry_delay(attempt, status_code, retry_after=retry_after)
                    logger.warning(
                        "Gemini transient error (status=%s); retrying in %.1fs "
                        "(attempt %d/%d)%s.",
                        status_code,
                        delay,
                        attempt + 1,
                        self._max_retries,
                        " [Retry-After]" if retry_after is not None else "",
                    )
                    await asyncio.sleep(delay)
                    last_error = error
                    continue
                if status_code == 429:
                    raise RateLimitError(
                        f"Gemini rate limit exceeded after {attempt + 1} attempt(s)."
                    ) from None
                raise LLMError(
                    f"Gemini request failed (status={status_code}, "
                    f"attempts={attempt + 1}): {message}"
                ) from None
            except TimeoutError:
                if attempt < self._max_retries:
                    delay = _retry_delay(attempt, None)
                    logger.warning(
                        "Gemini request timed out; retrying in %.1fs (attempt %d/%d).",
                        delay,
                        attempt + 1,
                        self._max_retries,
                    )
                    await asyncio.sleep(delay)
                    last_error = TimeoutError()
                    continue
                raise LLMError(
                    f"Gemini request timed out after {attempt + 1} attempt(s)."
                ) from None
            except ValueError as error:
                # JSON parse failure on model output: bounded single retry.
                max_json_retries = min(self._max_retries, _MAX_INVALID_JSON_RETRIES)
                if attempt < max_json_retries:
                    delay = 1.0
                    logger.warning(
                        "Gemini returned invalid JSON; retrying (attempt %d/%d).",
                        attempt + 1,
                        max_json_retries,
                    )
                    await asyncio.sleep(delay)
                    last_error = error
                    continue
                raise LLMError(
                    f"Gemini returned invalid JSON after {attempt + 1} attempt(s): {error}"
                ) from None

        raise LLMError(
            f"Gemini call failed after retries ({type(last_error).__name__})."
        )

    async def aclose(self) -> None:
        try:
            await self._async_client.aclose()
        finally:
            self._client.close()


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, stripping optional Markdown code fences."""
    cleaned = text.strip()
    match = _CODE_FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from model.")
    return parsed


def _is_retryable_status(status_code: int | None) -> bool:
    return status_code in {408, 429, 500, 502, 503, 504}


def _parse_retry_after(error: Any) -> float | None:
    """Extract Retry-After delay in seconds from an APIError response, if present."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw: str | None = None
    if hasattr(headers, "get"):
        raw = headers.get("retry-after")
        if raw is None:
            raw = headers.get("Retry-After")
        if raw is None and hasattr(headers, "items"):
            for key, value in headers.items():
                if str(key).casefold() == "retry-after":
                    raw = value
                    break
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        seconds = float(text)
        return max(0.0, min(seconds, _MAX_RETRY_DELAY_SECONDS))
    except ValueError:
        pass
    try:
        target = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if target.tzinfo is None:
        target = target.replace(tzinfo=UTC)
    delta = (target - datetime.now(UTC)).total_seconds()
    return max(0.0, min(delta, _MAX_RETRY_DELAY_SECONDS))


def _is_daily_quota_error(status_code: int | None, message: str) -> bool:
    if status_code != 429:
        return False
    lowered = message.casefold()
    return (
        "perday" in lowered
        or "per day" in lowered
        or "daily quota" in lowered
        or "billing" in lowered
    )


def _retry_delay(
    attempt: int,
    status_code: int | None,
    *,
    retry_after: float | None = None,
) -> float:
    if retry_after is not None:
        return max(0.0, min(retry_after, _MAX_RETRY_DELAY_SECONDS))
    base = 12.0 if status_code == 429 else 2.0
    jitter = random.uniform(0.0, 1.0)
    return min(base * (2**attempt) + jitter, _MAX_RETRY_DELAY_SECONDS)


def _sanitize_error_message(message: str) -> str:
    # Keep concise diagnostic context without risking secret reflection.
    cleaned = re.sub(r"AIza[0-9A-Za-z\-_]+", "[REDACTED]", message)
    return cleaned[:240]


def _extract_usage(response: Any) -> LLMUsage | None:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return None
    input_tokens = getattr(meta, "prompt_token_count", None)
    output_tokens = getattr(meta, "candidates_token_count", None)
    total_tokens = getattr(meta, "total_token_count", None)
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    return LLMUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )
