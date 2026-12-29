import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from simulator.analyst import EvaluationAnalyst
from simulator.api_client import RhaenaApiClient
from simulator.llm import LLMJsonResponse, QuotaExhaustedError
from simulator.personas import Persona
from simulator.runner import ConversationRunner
from simulator.shopper import ShopperAgent
from simulator.state import TerminationReason
from simulator.storage import load_runs, save_batch_summary, save_run


class SequenceLLM:
    provider_name = "mock"
    model_name = "mock-model"

    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    async def generate_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_output_tokens: int = 1024,
    ) -> LLMJsonResponse:
        self.prompts.append(prompt)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMJsonResponse(text="{}", data=item, model=self.model_name)

    async def aclose(self) -> None:
        return None


def make_persona() -> Persona:
    return Persona(
        id="strict_budget_shopper",
        name="Strict-Budget Shopper",
        summary="Strict INR 2000 ceiling.",
        personality="Practical and polite.",
        communication_style="Direct.",
        shopping_objective="Find a set under INR 2000.",
        initial_preferences=["temple jewellery"],
        initial_budget_inr=2000,
    )


def test_runner_full_multi_turn_mock_conversation_and_persistence(tmp_path: Path) -> None:
    seen_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v1/chat"
        payload = json.loads(request.content.decode("utf-8"))
        seen_requests.append(payload)
        if len(seen_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "conversation_id": "conv-abc",
                    "response": "Here is a Temple set within your ₹2,000 budget!",
                    "product_cards": [
                        {
                            "title": "Kaveri Temple Set",
                            "price_range": {
                                "minimum": {"amount": "1799.00", "currency_code": "INR"},
                                "maximum": {"amount": "1799.00", "currency_code": "INR"},
                            },
                            "product_availability": True,
                            "variants": [],
                            "variants_complete": True,
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "conversation_id": "conv-abc",
                "response": "Yes, Kaveri Temple Set is in stock at ₹1,799!",
                "product_cards": [],
            },
        )

    shopper_llm = SequenceLLM(
        [
            {
                "internal_thought": "Ask for temple sets under 2000.",
                "action": "continue",
                "termination_reason": None,
                "message": "Show me temple sets under 2000.",
                "updated_preferences": ["temple jewellery"],
                "updated_budget_inr": 2000,
                "updated_objective": "Find a temple set under INR 2000.",
                "newly_rejected_products": [],
                "trust": 0.65,
                "patience": 0.75,
                "frustration": 0.0,
                "satisfaction": 0.6,
                "notes": "Turn 1.",
            },
            {
                "internal_thought": "Verify stock and wrap up happy.",
                "action": "end_satisfied",
                "termination_reason": "goal_achieved",
                "message": "Nice, is Kaveri Temple Set in stock?",
                "updated_preferences": ["temple jewellery"],
                "updated_budget_inr": 2000,
                "updated_objective": "Confirm stock for Kaveri Temple Set.",
                "newly_rejected_products": [],
                "trust": 0.85,
                "patience": 0.85,
                "frustration": 0.0,
                "satisfaction": 0.88,
                "notes": "Satisfied.",
            },
            {
                "rating": 8.6,
                "explanation": "Fast, helpful, stayed strictly under my ₹2,000 budget.",
                "would_continue_shopping": True,
                "would_recommend_rhaena": True,
                "main_reason": "Budget respected and warm reply.",
            },
        ]
    )
    analyst_llm = SequenceLLM(
        [
            {
                "overall_summary": "Smooth, budget-accurate conversation.",
                "findings": [],
                "positive_highlights": ["Respected INR 2,000 ceiling."],
                "personality_and_warmth_notes": "Warm and concise.",
            }
        ]
    )

    async def run() -> object:
        client = RhaenaApiClient(
            base_url="http://127.0.0.1:8001",
            transport=httpx.MockTransport(handler),
        )
        runner = ConversationRunner(
            shopper=ShopperAgent(provider=shopper_llm),
            analyst=EvaluationAnalyst(provider=analyst_llm),
            api_client=client,
            rhaena_base_url="http://127.0.0.1:8001",
            simulator_model="mock-model",
            max_turns=6,
            is_mock=True,
        )
        try:
            return await runner.run_conversation(persona=make_persona())
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert seen_requests[0] == {"message": "Show me temple sets under 2000."}
    assert seen_requests[1] == {
        "conversation_id": "conv-abc",
        "message": "Nice, is Kaveri Temple Set in stock?",
    }
    assert result.conversation_id == "conv-abc"
    assert result.total_turns == 2
    assert result.termination_reason is TerminationReason.GOAL_ACHIEVED
    assert result.api_errors == []
    assert len(result.products_shown) == 1
    assert result.transcript[0].http_status == 200
    assert result.transcript[0].latency_ms is not None
    # Shopper score is owned solely by ShopperAgent and never changed by Analyst.
    assert result.shopper_rating is not None
    assert result.shopper_rating.rating == 8.6
    assert "shopper_rating" not in analyst_llm.prompts[0]
    assert result.analyst_diagnosis is not None
    assert result.analyst_diagnosis.findings == []

    json_path, md_path = save_run(result, tmp_path)
    assert json_path.exists()
    assert md_path.exists()
    loaded = load_runs(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].shopper_rating.rating == 8.6
    summary_path = save_batch_summary(loaded, tmp_path)
    assert "Strict-Budget Shopper" in summary_path.read_text(encoding="utf-8")


def test_runner_captures_http_503_and_allows_shopper_to_abandon() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"detail": "Rhaena is temporarily unavailable."},
        )

    shopper_llm = SequenceLLM(
        [
            {
                "internal_thought": "Ask for budget options.",
                "action": "continue",
                "termination_reason": None,
                "message": "Show me under 2000",
                "updated_preferences": ["budget"],
                "updated_budget_inr": 2000,
                "updated_objective": "Find jewellery under 2000.",
                "newly_rejected_products": [],
                "trust": 0.6,
                "patience": 0.5,
                "frustration": 0.0,
                "satisfaction": 0.5,
                "notes": "First ask.",
            },
            {
                "internal_thought": "Got a 503 error—leaving annoyed.",
                "action": "abandon",
                "termination_reason": "abandoned_api_error",
                "message": "",
                "updated_preferences": ["budget"],
                "updated_budget_inr": 2000,
                "updated_objective": "Find jewellery under 2000.",
                "newly_rejected_products": [],
                "trust": 0.2,
                "patience": 0.0,
                "frustration": 0.9,
                "satisfaction": 0.1,
                "notes": "Service error.",
            },
            {
                "rating": 1.8,
                "explanation": "The chat errored out on my very first message.",
                "would_continue_shopping": False,
                "would_recommend_rhaena": False,
                "main_reason": "API error on turn 1.",
            },
        ]
    )
    analyst_llm = SequenceLLM(
        [
            {
                "overall_summary": "Aborted due to HTTP 503.",
                "findings": [
                    {
                        "category": "frustration_and_abandonment",
                        "severity": "high",
                        "turn_numbers": [1],
                        "evidence": "HTTP 503: Rhaena is temporarily unavailable.",
                        "note": "Service error triggered immediate abandonment.",
                    }
                ],
                "positive_highlights": [],
                "personality_and_warmth_notes": "Could not evaluate due to error.",
            }
        ]
    )

    async def run() -> object:
        client = RhaenaApiClient(
            base_url="http://127.0.0.1:8001",
            transport=httpx.MockTransport(failing_handler),
        )
        runner = ConversationRunner(
            shopper=ShopperAgent(provider=shopper_llm),
            analyst=EvaluationAnalyst(provider=analyst_llm),
            api_client=client,
            rhaena_base_url="http://127.0.0.1:8001",
            simulator_model="mock-model",
            max_turns=5,
            is_mock=True,
        )
        try:
            return await runner.run_conversation(persona=make_persona())
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert result.termination_reason is TerminationReason.ABANDONED_API_ERROR
    assert len(result.api_errors) == 1
    assert "HTTP 503" in result.api_errors[0]
    assert result.shopper_rating.rating == 1.8
    assert result.analyst_diagnosis.findings[0].severity == "high"


def test_runner_handles_quota_exhaustion_gracefully() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "conversation_id": "conv-q",
                "response": "Hello!",
                "product_cards": [],
            },
        )

    shopper_llm = SequenceLLM(
        [
            {
                "internal_thought": "Say hi.",
                "action": "continue",
                "termination_reason": None,
                "message": "Hi!",
                "updated_preferences": ["temple jewellery"],
                "updated_budget_inr": 2000,
                "updated_objective": "Browse.",
                "newly_rejected_products": [],
                "trust": 0.6,
                "patience": 0.7,
                "frustration": 0.0,
                "satisfaction": 0.5,
                "notes": "",
            },
            QuotaExhaustedError("Daily quota reached."),
        ]
    )
    analyst_llm = SequenceLLM([])

    async def run() -> object:
        client = RhaenaApiClient(
            base_url="http://127.0.0.1:8001",
            transport=httpx.MockTransport(ok_handler),
        )
        runner = ConversationRunner(
            shopper=ShopperAgent(provider=shopper_llm),
            analyst=EvaluationAnalyst(provider=analyst_llm),
            api_client=client,
            rhaena_base_url="http://127.0.0.1:8001",
            simulator_model="mock-model",
            max_turns=5,
            is_mock=True,
        )
        try:
            return await runner.run_conversation(persona=make_persona())
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert result.termination_reason is TerminationReason.QUOTA_INTERRUPTED
    assert result.total_turns == 1
    assert result.shopper_rating is None
    assert result.analyst_diagnosis is None
