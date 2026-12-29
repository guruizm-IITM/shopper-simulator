"""Black-box async HTTP client for Rhaena's public POST /api/v1/chat endpoint."""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic

import httpx

from simulator.state import ProductCardRecord


@dataclass(frozen=True, slots=True)
class RhaenaChatReply:
    ok: bool
    http_status: int | None
    latency_ms: float
    conversation_id: str | None = None
    response_text: str | None = None
    product_cards: tuple[ProductCardRecord, ...] = ()
    error: str | None = None


class RhaenaApiClient:
    """Communicates exclusively with Rhaena's public chat API."""

    def __init__(
        self,
        *,
        base_url: str,
        chat_path: str = "/api/v1/chat",
        timeout_seconds: float = 45.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        normalized_base = base_url.rstrip("/")
        normalized_path = "/" + chat_path.lstrip("/")
        self._endpoint = f"{normalized_base}{normalized_path}"
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
        )

    async def send_message(
        self,
        *,
        message: str,
        conversation_id: str | None = None,
    ) -> RhaenaChatReply:
        payload: dict[str, object] = {"message": message}
        if conversation_id is not None:
            payload["conversation_id"] = conversation_id

        started = monotonic()
        try:
            response = await self._client.post(self._endpoint, json=payload)
        except httpx.TimeoutException:
            return RhaenaChatReply(
                ok=False,
                http_status=None,
                latency_ms=round((monotonic() - started) * 1000, 1),
                error="Request to Rhaena timed out.",
            )
        except httpx.RequestError as error:
            return RhaenaChatReply(
                ok=False,
                http_status=None,
                latency_ms=round((monotonic() - started) * 1000, 1),
                error=f"Network error contacting Rhaena: {type(error).__name__}",
            )

        latency_ms = round((monotonic() - started) * 1000, 1)
        if response.is_error:
            detail = _extract_error_detail(response)
            return RhaenaChatReply(
                ok=False,
                http_status=response.status_code,
                latency_ms=latency_ms,
                error=f"HTTP {response.status_code}: {detail}",
            )

        try:
            data = response.json()
            returned_conversation_id = data["conversation_id"]
            response_text = data["response"]
            raw_cards = data.get("product_cards") or []
            cards = tuple(ProductCardRecord.model_validate(card) for card in raw_cards)
        except Exception as error:
            return RhaenaChatReply(
                ok=False,
                http_status=response.status_code,
                latency_ms=latency_ms,
                error=f"Malformed chat response: {type(error).__name__}",
            )

        return RhaenaChatReply(
            ok=True,
            http_status=response.status_code,
            latency_ms=latency_ms,
            conversation_id=returned_conversation_id,
            response_text=response_text,
            product_cards=cards,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:160].strip() or "Unexpected error"
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])[:200]
    return str(body)[:200]
