import asyncio
from typing import Any

from simulator.analyst import EvaluationAnalyst
from simulator.llm import (
    LLMJsonResponse,
    _is_daily_quota_error,
    _sanitize_error_message,
    parse_json_object,
)
from simulator.personas import Persona
from simulator.shopper import ShopperAgent
from simulator.state import ShopperState, TerminationReason, TurnRecord


class FakeLLMProvider:
    provider_name = "fake"
    model_name = "fake-model"

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []

    async def generate_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_output_tokens: int = 1024,
    ) -> LLMJsonResponse:
        self.calls.append(
            {
                "system_instruction": system_instruction,
                "prompt": prompt,
                "json_schema": json_schema,
                "temperature": temperature,
            }
        )
        return LLMJsonResponse(
            text="{}",
            data=self._payloads.pop(0),
            model=self.model_name,
        )

    async def aclose(self) -> None:
        return None


def make_persona() -> Persona:
    return Persona(
        id="test_shopper",
        name="Test Shopper",
        summary="A concise test shopper.",
        personality="Warm and curious.",
        communication_style="Casual.",
        shopping_objective="Find a nice necklace set.",
        initial_preferences=["festive"],
        initial_budget_inr=2500,
    )


def test_parse_json_object_strips_markdown_code_fences() -> None:
    raw = '```json\n{"rating": 7.5, "ok": true}\n```'
    assert parse_json_object(raw) == {"rating": 7.5, "ok": True}


def test_sanitize_error_message_redacts_api_keys() -> None:
    msg = "Key AIzaSyDummyKey1234567890_abcdef was rejected."
    sanitized = _sanitize_error_message(msg)
    assert "AIzaSy" not in sanitized
    assert "[REDACTED]" in sanitized


def test_daily_quota_detection() -> None:
    assert _is_daily_quota_error(429, "Quota exceeded for GenerateRequestsPerDay")
    assert not _is_daily_quota_error(429, "Rate limit per minute reached")
    assert not _is_daily_quota_error(500, "PerDay internal error")


def test_shopper_agent_updates_state_and_truncates_overlong_message() -> None:
    provider = FakeLLMProvider(
        [
            {
                "internal_thought": "Ask for something festive.",
                "action": "continue",
                "termination_reason": None,
                "message": "x" * 600,
                "updated_preferences": ["festive", "traditional"],
                "updated_budget_inr": 2000,
                "updated_objective": "Find a traditional festive set under 2000.",
                "newly_rejected_products": ["Too Heavy Set"],
                "trust": 0.7,
                "patience": 0.8,
                "frustration": 0.1,
                "satisfaction": 0.6,
                "notes": "Tightened budget.",
            },
            {
                "rating": 7.36,
                "explanation": "Warm chat, good listening.",
                "would_continue_shopping": True,
                "would_recommend_rhaena": True,
                "main_reason": "Felt genuinely heard.",
            },
        ]
    )
    agent = ShopperAgent(provider=provider)
    persona = make_persona()
    state = ShopperState(shopping_objective=persona.shopping_objective, budget_inr=2500)

    decision, next_state = asyncio.run(
        agent.next_turn(
            persona=persona,
            state=state,
            transcript=[],
            turn_number=1,
            max_turns=6,
        )
    )
    assert len(decision.message) == 480
    assert next_state.budget_inr == 2000
    assert next_state.rejected_products == ["Too Heavy Set"]
    assert next_state.frustration == 0.1

    rating = asyncio.run(
        agent.rate_experience(
            persona=persona,
            final_state=next_state,
            transcript=[
                TurnRecord(turn_number=1, customer_message="Hi", rhaena_response="Hello!")
            ],
            termination_reason=TerminationReason.GOAL_ACHIEVED,
        )
    )
    assert rating.rating == 7.4
    assert rating.would_recommend_rhaena is True


def test_analyst_runs_with_independent_prompt_without_scoring() -> None:
    provider = FakeLLMProvider(
        [
            {
                "overall_summary": "Good warmth with one repetition.",
                "findings": [
                    {
                        "category": "repetitive_responses",
                        "severity": "low",
                        "turn_numbers": [2],
                        "evidence": "Could you clarify what style you want?",
                        "note": "Asked the same question twice.",
                    }
                ],
                "positive_highlights": ["Kept a friendly tone."],
                "personality_and_warmth_notes": "Warm and approachable.",
            }
        ]
    )
    analyst = EvaluationAnalyst(provider=provider)
    diagnosis = asyncio.run(
        analyst.analyze(
            persona=make_persona(),
            transcript=[
                TurnRecord(
                    turn_number=1,
                    customer_message="Hey, need something festive.",
                    rhaena_response="Could you clarify what style you want?",
                ),
                TurnRecord(
                    turn_number=2,
                    customer_message="Maybe light traditional.",
                    rhaena_response="Could you clarify what style you want?",
                ),
            ],
            termination_reason=TerminationReason.NATURAL_END,
            api_errors=[],
        )
    )
    assert "do not assign, modify, or recommend a numerical score" in (
        provider.calls[0]["system_instruction"].lower()
    )
    assert diagnosis.findings[0].category == "repetitive_responses"
    assert diagnosis.positive_highlights == ["Kept a friendly tone."]
