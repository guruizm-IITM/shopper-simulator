import asyncio
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors

from simulator.llm import (
    GeminiProvider,
    LLMError,
    _parse_retry_after,
    _retry_delay,
)


def _make_api_error(
    code: int,
    message: str,
    *,
    headers: dict[str, str] | None = None,
) -> genai_errors.APIError:
    response = SimpleNamespace(headers=headers or {})
    return genai_errors.APIError(
        code,
        {"error": {"code": code, "message": message, "status": "ERROR"}},
        response=response,
    )


def _make_ok_response(payload: str = '{"ok": true}') -> SimpleNamespace:
    return SimpleNamespace(
        text=payload,
        model_version="mock-gemini",
        usage_metadata=None,
    )


class _StubModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _build_provider(outcomes: list[Any], *, max_retries: int = 3) -> tuple[GeminiProvider, _StubModels]:
    provider = GeminiProvider(
        api_key="dummy-test-key",
        model="gemini-2.5-flash",
        min_seconds_between_calls=0.0,
        max_retries=max_retries,
        timeout_seconds=10.0,
    )
    stub = _StubModels(outcomes)
    provider._async_client = SimpleNamespace(models=stub, aclose=provider._async_client.aclose)
    return provider, stub


def test_gemini_provider_disables_sdk_level_retries() -> None:
    provider, _ = _build_provider([])
    try:
        retry_opts = provider._client._api_client._http_options.retry_options
        assert retry_opts is not None
        assert retry_opts.attempts == 1
        assert provider._client._api_client._async_retry.stop.max_attempt_number == 1
    finally:
        asyncio.run(provider.aclose())


def test_503_followed_by_success_recovers_in_two_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("simulator.llm.asyncio.sleep", fake_sleep)
    provider, stub = _build_provider(
        [
            _make_api_error(503, "Service temporarily unavailable"),
            _make_ok_response('{"hello": "world"}'),
        ],
        max_retries=3,
    )
    try:
        res = asyncio.run(
            provider.generate_json(system_instruction="sys", prompt="prompt")
        )
    finally:
        asyncio.run(provider.aclose())

    assert res.data == {"hello": "world"}
    assert stub.calls == 2
    assert len(sleeps) == 1
    assert sleeps[0] >= 2.0


def test_repeated_503_exhausts_bounded_retries_and_raises_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("simulator.llm.asyncio.sleep", fake_sleep)
    provider, stub = _build_provider(
        [_make_api_error(503, "Unavailable")] * 5,
        max_retries=2,
    )
    try:
        with pytest.raises(LLMError, match=r"status=503.*attempts=3"):
            asyncio.run(
                provider.generate_json(system_instruction="sys", prompt="prompt")
            )
    finally:
        asyncio.run(provider.aclose())

    assert stub.calls == 3
    assert len(sleeps) == 2


def test_retry_after_header_seconds_and_http_date_are_respected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("simulator.llm.asyncio.sleep", fake_sleep)
    provider, stub = _build_provider(
        [
            _make_api_error(503, "Busy", headers={"Retry-After": "7.5"}),
            _make_ok_response('{"ok": true}'),
        ],
        max_retries=2,
    )
    try:
        res = asyncio.run(
            provider.generate_json(system_instruction="sys", prompt="prompt")
        )
    finally:
        asyncio.run(provider.aclose())

    assert res.data == {"ok": True}
    assert stub.calls == 2
    assert sleeps == [7.5]

    future_dt = datetime.now(UTC) + timedelta(seconds=12)
    err_date = _make_api_error(
        503, "Busy", headers={"retry-after": format_datetime(future_dt, usegmt=True)}
    )
    parsed = _parse_retry_after(err_date)
    assert parsed is not None
    assert 5.0 <= parsed <= 13.0

    # Large Retry-After values are capped at 60 seconds.
    assert _retry_delay(0, 503, retry_after=999.0) == 60.0


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_non_retryable_errors_fail_immediately_without_retry(
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("simulator.llm.asyncio.sleep", fake_sleep)
    provider, stub = _build_provider(
        [_make_api_error(status_code, "Permanent error")],
        max_retries=3,
    )
    try:
        with pytest.raises(LLMError, match=rf"status={status_code}.*attempts=1"):
            asyncio.run(
                provider.generate_json(system_instruction="sys", prompt="prompt")
            )
    finally:
        asyncio.run(provider.aclose())

    assert stub.calls == 1
    assert sleeps == []


def test_invalid_json_retries_are_capped_at_one(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("simulator.llm.asyncio.sleep", fake_sleep)
    provider, stub = _build_provider(
        [
            _make_ok_response("{not valid json"),
            _make_ok_response("still not json"),
            _make_ok_response('{"would_never_be_reached": true}'),
        ],
        max_retries=3,
    )
    try:
        with pytest.raises(LLMError, match=r"invalid JSON after 2 attempt\(s\)"):
            asyncio.run(
                provider.generate_json(system_instruction="sys", prompt="prompt")
            )
    finally:
        asyncio.run(provider.aclose())

    assert stub.calls == 2
    assert len(sleeps) == 1
