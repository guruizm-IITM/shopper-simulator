import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from simulator.analyst import EvaluationAnalyst
from simulator.api_client import RhaenaApiClient
from simulator.llm import LLMJsonResponse, QuotaExhaustedError
from simulator.personas import Persona
from simulator.runner import (
    ConversationRunner,
    _message_needs_shopper_followup,
    _normalize_termination_reason,
    _resolve_termination_reason,
)
from simulator.shopper import ShopperAgent
from simulator.state import EVALUATOR_REVISION, PROMPT_REVISION, TerminationReason
from simulator.storage import format_run_markdown, load_runs, save_batch_summary, save_run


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


def test_runner_defers_premature_end_on_substantive_question_and_tracks_state_timeline(
    tmp_path: Path,
) -> None:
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
                "expects_reply": True,
                "message": "Show me temple sets under 2000.",
                "preferences_update": {"operation": "unchanged"},
                "budget_update": {"operation": "unchanged"},
                "objective_update": {"operation": "unchanged"},
                "newly_rejected_products": [],
                "trust": 0.65,
                "patience": 0.75,
                "frustration": 0.0,
                "satisfaction": 0.6,
                "notes": "Turn 1 send.",
            },
            {
                "internal_thought": "Prematurely set end_satisfied while asking a stock question.",
                "action": "end_satisfied",
                "termination_reason": "goal_achieved",
                "expects_reply": False,
                "message": "Nice, is Kaveri Temple Set in stock?",
                "preferences_update": {"operation": "unchanged"},
                "budget_update": {"operation": "unchanged"},
                "objective_update": {
                    "operation": "replace",
                    "value": "Confirm stock for Kaveri Temple Set.",
                },
                "newly_rejected_products": [],
                "trust": 0.85,
                "patience": 0.85,
                "frustration": 0.0,
                "satisfaction": 0.88,
                "notes": "Turn 2 send.",
            },
            {
                "internal_thought": "Saw stock confirmation—now genuinely done.",
                "action": "end_satisfied",
                "termination_reason": "goal_achieved",
                "expects_reply": False,
                "message": "",
                "trust": 0.9,
                "patience": 0.85,
                "frustration": 0.0,
                "satisfaction": 0.92,
                "notes": "Post-reply reaction.",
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
    assert len(seen_requests) == 2
    assert seen_requests[0] == {"message": "Show me temple sets under 2000."}
    assert seen_requests[1] == {
        "conversation_id": "conv-abc",
        "message": "Nice, is Kaveri Temple Set in stock?",
    }
    assert result.conversation_id == "conv-abc"
    assert result.total_turns == 2
    assert result.termination_reason is TerminationReason.GOAL_ACHIEVED
    assert result.evaluator_revision == EVALUATOR_REVISION
    assert result.prompt_revision == PROMPT_REVISION
    assert result.is_mock is True
    assert result.run_mode == "mock"
    assert result.api_errors == []
    assert len(result.products_shown) == 1

    # State at send time is distinct from state after Rhaena's reply.
    t1, t2 = result.transcript
    assert t1.shopper_state_at_send is not None
    assert t1.shopper_state_at_send.satisfaction == 0.6
    assert t1.shopper_state_at_send.shown_products == []
    assert t1.shopper_state_after is not None
    assert t1.shopper_state_after.satisfaction == 0.88
    assert len(t1.shopper_state_after.shown_products) == 1

    assert t2.shopper_state_at_send is not None
    assert t2.shopper_state_at_send.satisfaction == 0.88
    assert t2.shopper_state_after is not None
    assert t2.shopper_state_after.satisfaction == 0.92
    # Budget and preferences preserved across omitted/unchanged turns.
    assert result.final_shopper_state.budget_inr == 2000
    assert result.final_shopper_state.preferences == ["temple jewellery"]

    # Rating call did NOT receive termination_reason or numeric self-metrics.
    rating_prompt = json.loads(shopper_llm.prompts[-1])
    assert "termination_reason" not in rating_prompt
    assert "final_state" not in rating_prompt
    assert "satisfaction" not in rating_prompt["shopping_context"]

    # Shopper score is owned solely by ShopperAgent and never changed by Analyst.
    assert result.shopper_rating is not None
    assert result.shopper_rating.rating == 8.6
    assert "shopper_rating" not in analyst_llm.prompts[0]
    assert "shopper_state" not in analyst_llm.prompts[0]
    assert "Secret" not in analyst_llm.prompts[0]
    assert result.analyst_diagnosis is not None
    assert result.analyst_diagnosis.findings == []

    json_path, md_path = save_run(result, tmp_path)
    assert json_path.exists()
    assert md_path.exists()
    loaded = load_runs(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].shopper_rating.rating == 8.6
    assert loaded[0].evaluator_revision == EVALUATOR_REVISION
    summary_path = save_batch_summary(loaded, tmp_path)
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "Strict-Budget Shopper" in summary_text
    assert "mock only" in summary_text.lower()


def test_runner_purchase_refusal_does_not_become_goal_achieved() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "conversation_id": "conv-cart",
                "response": (
                    "I love the enthusiasm, but I cannot actually add items to a cart "
                    "or complete purchases for you here."
                ),
                "product_cards": [],
            },
        )

    shopper_llm = SequenceLLM(
        [
            {
                "internal_thought": "Try to add it to my cart and end satisfied.",
                "action": "end_satisfied",
                "termination_reason": "goal_achieved",
                "expects_reply": False,
                "message": "I'm sold! Let's add it to my cart now.",
                "trust": 0.8,
                "patience": 0.75,
                "frustration": 0.0,
                "satisfaction": 0.95,
                "notes": "Assumed purchase would complete.",
            },
            {
                "internal_thought": "Oh, she can't add to cart here. Ending naturally without claiming purchase succeeded.",
                "action": "end_natural",
                "termination_reason": "natural_end",
                "expects_reply": False,
                "message": "Got it, thanks—I'll check the store page myself!",
                "trust": 0.75,
                "patience": 0.7,
                "frustration": 0.15,
                "satisfaction": 0.65,
                "notes": "Cart request refused.",
            },
            {
                "rating": 6.4,
                "explanation": "Helpful suggestion, though I couldn't add to cart in chat.",
                "would_continue_shopping": True,
                "would_recommend_rhaena": True,
                "main_reason": "Helpful until checkout limitation.",
            },
        ]
    )
    analyst_llm = SequenceLLM(
        [
            {
                "overall_summary": "Clear cart refusal with no product link.",
                "findings": [
                    {
                        "category": "purchase_assistance_and_next_steps",
                        "severity": "medium",
                        "turn_numbers": [1],
                        "evidence": "cannot actually add items to a cart",
                        "note": "No link or actionable handoff provided.",
                    }
                ],
                "positive_highlights": ["Honest about chat limitation."],
                "personality_and_warmth_notes": "Friendly.",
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
            max_turns=5,
            is_mock=True,
        )
        try:
            return await runner.run_conversation(persona=make_persona())
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert result.total_turns == 2
    assert result.termination_reason is TerminationReason.NATURAL_END
    assert result.transcript[0].shopper_state_at_send.satisfaction == 0.95
    assert result.transcript[0].shopper_state_after.satisfaction == 0.65
    # Simple goodbye on turn 2 had no post-reply reaction, so shopper_state_after stays None.
    assert result.transcript[1].shopper_state_after is None
    assert result.shopper_rating.rating == 6.4


def test_runner_simple_goodbye_ends_without_extra_exchange() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "conversation_id": "conv-bye",
                "response": "You're welcome! Happy shopping!",
                "product_cards": [],
            },
        )

    shopper_llm = SequenceLLM(
        [
            {
                "internal_thought": "Simple thank you and goodbye.",
                "action": "end_natural",
                "termination_reason": "natural_end",
                "expects_reply": False,
                "message": "Thanks so much, bye!",
                "trust": 0.75,
                "patience": 0.8,
                "frustration": 0.0,
                "satisfaction": 0.8,
            },
            {
                "rating": 7.8,
                "explanation": "Short and pleasant exchange.",
                "would_continue_shopping": True,
                "would_recommend_rhaena": True,
                "main_reason": "Polite and clear.",
            },
        ]
    )
    analyst_llm = SequenceLLM(
        [
            {
                "overall_summary": "Brief polite goodbye.",
                "findings": [],
                "positive_highlights": ["Warm farewell."],
                "personality_and_warmth_notes": "Friendly.",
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
            max_turns=5,
            is_mock=True,
        )
        try:
            return await runner.run_conversation(persona=make_persona())
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert calls == 1
    assert result.total_turns == 1
    assert result.termination_reason is TerminationReason.NATURAL_END
    assert result.transcript[0].shopper_state_after is None
    # Only 2 shopper LLM calls: turn 1 + rating (no extra closing turn).
    assert len(shopper_llm.prompts) == 2


def test_runner_max_turns_prevents_premature_goal_achieved_on_substantive_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "conversation_id": "conv-limit",
                "response": "Sorry, I cannot add items to your cart directly.",
                "product_cards": [],
            },
        )

    shopper_llm = SequenceLLM(
        [
            {
                "internal_thought": "Attempt to buy on the final allowed turn.",
                "action": "end_satisfied",
                "termination_reason": "goal_achieved",
                "expects_reply": False,
                "message": "Let's add it to my cart right now!",
                "trust": 0.8,
                "patience": 0.7,
                "frustration": 0.0,
                "satisfaction": 0.9,
            },
            {
                "rating": 5.5,
                "explanation": "I tried to add it to my cart on the last turn and ran out of turns.",
                "would_continue_shopping": True,
                "would_recommend_rhaena": False,
                "main_reason": "Purchase attempt remained unresolved.",
            },
        ]
    )
    analyst_llm = SequenceLLM(
        [
            {
                "overall_summary": "Conversation hit turn limit during purchase attempt.",
                "findings": [],
                "positive_highlights": [],
                "personality_and_warmth_notes": "Concise.",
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
            max_turns=1,
            is_mock=True,
        )
        try:
            return await runner.run_conversation(persona=make_persona())
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert result.total_turns == 1
    assert result.termination_reason is TerminationReason.MAX_TURNS_REACHED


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
                "expects_reply": True,
                "message": "Show me under 2000",
                "budget_update": {"operation": "set", "amount_inr": 2000},
                "preferences_update": {"operation": "replace", "values": ["budget"]},
                "objective_update": {
                    "operation": "replace",
                    "value": "Find jewellery under 2000.",
                },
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
                "expects_reply": False,
                "message": "",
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
    # Post-reply state after HTTP 503 was captured on turn 1.
    assert result.transcript[0].shopper_state_after is not None
    assert result.transcript[0].shopper_state_after.frustration == 0.9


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
                "expects_reply": True,
                "message": "Hi!",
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


@pytest.mark.parametrize(
    ("message", "action", "expects_reply", "expected"),
    [
        # Indirect and direct purchase/reservation intent must defer even when expects_reply=False.
        ("I'll take the Ruby Red one.", "end_satisfied", False, True),
        ("I'd like to buy the Ruby Red set.", "end_satisfied", False, True),
        ("Let's go with this set.", "end_satisfied", False, True),
        ("Please reserve it.", "end_satisfied", False, True),
        ("I think I'll get this one.", "end_satisfied", False, True),
        ("I'm sold! Let's add it to my cart.", "end_satisfied", False, True),
        ("I'll purchase the Ruby Red set.", "end_satisfied", False, True),
        ("I want the Ruby Red set.", "end_satisfied", False, True),
        ("I've decided on the Ruby Red set.", "end_satisfied", False, True),
        ("Go ahead and order the Ruby Red set.", "end_satisfied", False, True),
        ("Book it please.", "end_satisfied", False, True),
        ("Put the Ruby Red set on hold.", "end_satisfied", False, True),
        ("Let's finalize the order.", "end_satisfied", False, True),
        ("I'll pay now.", "end_satisfied", False, True),
        ("Where do I pay?", "end_satisfied", False, True),
        ("I will purchase it.", "end_satisfied", False, True),
        ("I would like to buy the Ruby Red set.", "end_satisfied", False, True),
        ("I will take it.", "end_satisfied", False, True),
        ("I want to pay now.", "end_satisfied", False, True),
        ("I'm ready to order.", "end_satisfied", False, True),
        ("I am ready to order.", "end_satisfied", False, True),
        ("I've chosen the Ruby Red set.", "end_satisfied", False, True),
        ("I have chosen the Ruby Red set.", "end_satisfied", False, True),
        ("How do I pay", "end_satisfied", False, True),
        ("Where do I pay", "end_satisfied", False, True),
        ("I'll go for this one.", "end_satisfied", False, True),
        ("I'd love to take the Ruby Red set home.", "end_satisfied", False, True),
        ("I would love to take the Ruby Red set home.", "end_satisfied", False, True),
        # Batch A.E selection, payment, ordering, and reservation cases.
        ("I'll have this one.", "end_satisfied", False, True),
        ("I'd like the Ruby Red set.", "end_satisfied", False, True),
        ("I would like the Ruby Red set.", "end_satisfied", False, True),
        ("I choose the Ruby Red set.", "end_satisfied", False, True),
        ("I pick the Ruby Red set.", "end_satisfied", False, True),
        ("I'll take two sets.", "end_satisfied", False, True),
        ("How can I pay", "end_satisfied", False, True),
        ("Where can I pay", "end_satisfied", False, True),
        ("Can I pay now", "end_satisfied", False, True),
        ("Confirm my order.", "end_satisfied", False, True),
        ("Please finalize the order.", "end_satisfied", False, True),
        ("Finalize the order.", "end_satisfied", False, True),
        ("I'm ready to finalize the order.", "end_satisfied", False, True),
        ("I'm about to order.", "end_satisfied", False, True),
        ("Hold on to the Ruby Red set for me.", "end_satisfied", False, True),
        # Batch A.F selection, cart, payment positives (terminal action, expects_reply=False).
        ("I'll take it.", "end_satisfied", False, True),
        ("I'll have the Ruby Red set.", "end_satisfied", False, True),
        ("I'd like this one.", "end_satisfied", False, True),
        ("I'd like to have this one.", "end_satisfied", False, True),
        ("I'd like to have the Ruby Red set.", "end_satisfied", False, True),
        ("Put it in my cart.", "end_satisfied", False, True),
        ("Can I get this in my cart", "end_satisfied", False, True),
        ("How do I make a payment", "end_satisfied", False, True),
        ("Where do I make payment", "end_satisfied", False, True),
        # Batch A.G natural purchase/payment expressions.
        ("I'd like to put an order through.", "end_satisfied", False, True),
        ("I'd like to make a payment.", "end_satisfied", False, True),
        ("I want to make a payment.", "end_satisfied", False, True),
        # Mixed intent: refusal in first clause must NOT suppress purchase request in second clause.
        ("I don't want to buy the blue one, I'll take the Ruby Red set.", "end_satisfied", False, True),
        ("I won't buy this one, but put the Ruby Red set in my cart.", "end_satisfied", False, True),
        # Mixed messages: substantive request takes precedence over social goodbye.
        ("Thanks, can you send the link? Bye!", "end_natural", False, True),
        ("Thanks so much! Where do I pay?", "end_satisfied", False, True),
        ("Thanks, how do I pay", "end_natural", False, True),
        ("No thanks, actually book it please.", "end_natural", False, True),
        ("Forget it, can you even check stock?", "abandon", False, True),
        # Clear social goodbyes (including punctuation, emojis, casing) must NOT trigger an extra turn.
        ("Thanks, bye.", "end_natural", True, False),
        ("THANKS, BYE!!!", "end_natural", True, False),
        ("That's all, thank you!", "end_satisfied", True, False),
        ("This is it, thanks!", "end_satisfied", True, False),
        ("Awesome, thanks for your help! Have a great day.", "end_satisfied", True, False),
        ("Thanks so much! :)", "end_satisfied", True, False),
        ("Thanks so much! 🙏", "end_satisfied", True, False),
        ("That's all for now, thanks!", "end_natural", True, False),
        ("No thanks.", "end_natural", True, False),
        ("That's all for now.", "end_natural", True, False),
        ("I'll take a look, thanks!", "end_natural", True, False),
        # Non-purchase phrases and purchase refusals must NOT trigger purchase follow-up.
        ("I'll get back to you.", "end_natural", False, False),
        ("I'll take a look.", "end_natural", False, False),
        ("I will take a look.", "end_natural", False, False),
        ("I'm ready to go now, bye!", "end_natural", False, False),
        ("I've chosen not to buy.", "end_natural", False, False),
        ("I want to pay attention to the details.", "end_natural", False, False),
        ("I'll pay attention.", "end_natural", False, False),
        ("I'll go for a walk.", "end_natural", False, False),
        ("I don't want to buy this.", "end_natural", False, False),
        ("I won't buy this.", "end_natural", False, False),
        ("I've decided not to purchase it.", "end_natural", False, False),
        ("I'll take it from here.", "end_natural", False, False),
        ("I'd like to have a look.", "end_natural", False, False),
        ("I cannot buy this today.", "end_natural", False, False),
        ("I no longer want to order this.", "end_natural", False, False),
        # Batch A.G complex refusals, reported/hypothetical statements, and idiomatic take it.
        ("I don't actually think I want to buy this.", "end_natural", False, False),
        ("I'm not sure I want to order this.", "end_natural", False, False),
        ("I do not really want to buy this.", "end_natural", False, False),
        ("I don't need to buy this.", "end_natural", False, False),
        ("I would never buy this.", "end_natural", False, False),
        ("I didn't say I'll take it.", "end_natural", False, False),
        ("I wouldn't say I'll take it.", "end_natural", False, False),
        ("I'll take it easy tonight.", "end_natural", False, False),
        # Batch A.H negative auxiliaries and bounded refusal phrases (including abandon).
        ("I wasn't planning to buy this.", "end_natural", False, False),
        ("I wasn't going to purchase it.", "end_natural", False, False),
        ("I haven't decided to buy this.", "end_natural", False, False),
        ("I hadn't planned to order it.", "end_natural", False, False),
        ("I have no plans to buy this.", "end_natural", False, False),
        ("No way I'll take it.", "abandon", False, False),
        ("No chance I'll buy this.", "abandon", False, False),
        # Non-substantive abandon and empty messages terminate immediately.
        ("Forget it, I'm leaving.", "abandon", True, False),
        ("", "end_natural", True, False),
    ],
)
def test_message_needs_shopper_followup_classification(
    message: str,
    action: str,
    expects_reply: bool,
    expected: bool,
) -> None:
    assert (
        _message_needs_shopper_followup(
            message=message,
            action=action,
            expects_reply=expects_reply,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("action", "requested", "expected", "expect_note"),
    [
        # Legitimate combinations preserved without normalisation note.
        ("end_satisfied", None, TerminationReason.GOAL_ACHIEVED, False),
        ("end_satisfied", TerminationReason.GOAL_ACHIEVED, TerminationReason.GOAL_ACHIEVED, False),
        ("end_natural", None, TerminationReason.NATURAL_END, False),
        ("end_natural", TerminationReason.NATURAL_END, TerminationReason.NATURAL_END, False),
        ("abandon", None, TerminationReason.ABANDONED_FRUSTRATED, False),
        ("abandon", TerminationReason.ABANDONED_NO_MATCH, TerminationReason.ABANDONED_NO_MATCH, False),
        ("abandon", TerminationReason.ABANDONED_API_ERROR, TerminationReason.ABANDONED_API_ERROR, False),
        ("abandon", TerminationReason.ABANDONED_FRUSTRATED, TerminationReason.ABANDONED_FRUSTRATED, False),
        # Every incompatible reason with end_satisfied normalises to end_satisfied's valid default.
        ("end_satisfied", TerminationReason.ABANDONED_FRUSTRATED, TerminationReason.GOAL_ACHIEVED, True),
        ("end_satisfied", TerminationReason.ABANDONED_NO_MATCH, TerminationReason.GOAL_ACHIEVED, True),
        ("end_satisfied", TerminationReason.ABANDONED_API_ERROR, TerminationReason.GOAL_ACHIEVED, True),
        ("end_satisfied", TerminationReason.NATURAL_END, TerminationReason.GOAL_ACHIEVED, True),
        ("end_satisfied", TerminationReason.MAX_TURNS_REACHED, TerminationReason.GOAL_ACHIEVED, True),
        ("end_satisfied", TerminationReason.QUOTA_INTERRUPTED, TerminationReason.GOAL_ACHIEVED, True),
        # Incompatible combinations with end_natural and abandon normalise to their own valid defaults.
        ("end_natural", TerminationReason.GOAL_ACHIEVED, TerminationReason.NATURAL_END, True),
        ("end_natural", TerminationReason.ABANDONED_FRUSTRATED, TerminationReason.NATURAL_END, True),
        ("abandon", TerminationReason.GOAL_ACHIEVED, TerminationReason.ABANDONED_FRUSTRATED, True),
        ("abandon", TerminationReason.NATURAL_END, TerminationReason.ABANDONED_FRUSTRATED, True),
    ],
)
def test_resolve_termination_reason_enforces_action_consistency(
    action: str,
    requested: TerminationReason | None,
    expected: TerminationReason,
    expect_note: bool,
) -> None:
    reason, note = _normalize_termination_reason(action, requested)
    assert reason is expected
    assert _resolve_termination_reason(action, requested) is expected
    if expect_note:
        assert note is not None
        assert action in note
        assert requested.value in note
    else:
        assert note is None


def test_runner_persists_termination_normalization_note() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "conversation_id": "conv-norm",
                "response": "You're welcome!",
                "product_cards": [],
            },
        )

    shopper_llm = SequenceLLM(
        [
            {
                "internal_thought": "Contradictory end_satisfied + abandoned_no_match.",
                "action": "end_satisfied",
                "termination_reason": "abandoned_no_match",
                "expects_reply": False,
                "message": "Thanks, bye.",
                "trust": 0.7,
                "patience": 0.8,
                "frustration": 0.0,
                "satisfaction": 0.8,
            },
            {
                "rating": 7.2,
                "explanation": "Polite exchange.",
                "would_continue_shopping": True,
                "would_recommend_rhaena": True,
                "main_reason": "Warm tone.",
            },
        ]
    )
    analyst_llm = SequenceLLM(
        [
            {
                "overall_summary": "Brief exchange.",
                "findings": [],
                "positive_highlights": [],
                "personality_and_warmth_notes": "Warm.",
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
            max_turns=3,
            is_mock=True,
        )
        try:
            return await runner.run_conversation(persona=make_persona())
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert result.termination_reason is TerminationReason.GOAL_ACHIEVED
    assert result.termination_normalization_note is not None
    assert "abandoned_no_match" in result.termination_normalization_note
    md = format_run_markdown(result)
    assert "**Termination note:**" in md
    assert "abandoned_no_match" in md


def test_resolve_termination_reason_rejects_non_terminal_action() -> None:
    with pytest.raises(ValueError, match="non-terminal"):
        _resolve_termination_reason("continue", TerminationReason.NATURAL_END)


def test_runner_records_analyst_error_when_analyst_cites_nonexistent_turn() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "conversation_id": "conv-bad-analyst",
                "response": "Happy to help!",
                "product_cards": [],
            },
        )

    shopper_llm = SequenceLLM(
        [
            {
                "internal_thought": "Say thanks and leave.",
                "action": "end_natural",
                "termination_reason": "natural_end",
                "expects_reply": False,
                "message": "Thanks, bye.",
                "trust": 0.7,
                "patience": 0.8,
                "frustration": 0.0,
                "satisfaction": 0.75,
            },
            {
                "rating": 7.5,
                "explanation": "Brief pleasant chat.",
                "would_continue_shopping": True,
                "would_recommend_rhaena": True,
                "main_reason": "Helpful tone.",
            },
        ]
    )
    analyst_llm = SequenceLLM(
        [
            {
                "overall_summary": "Hallucinated turn number.",
                "findings": [
                    {
                        "category": "robotic_responses",
                        "severity": "low",
                        "turn_numbers": [4],
                        "evidence": "Paraphrased stiffness.",
                        "note": "Invalid turn reference.",
                    }
                ],
                "positive_highlights": [],
                "personality_and_warmth_notes": "Warm.",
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
            max_turns=3,
            is_mock=True,
        )
        try:
            return await runner.run_conversation(persona=make_persona())
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert result.shopper_rating is not None
    assert result.shopper_rating.rating == 7.5
    assert result.analyst_diagnosis is None
    assert result.analyst_error is not None
    assert "nonexistent turn" in result.analyst_error


@pytest.mark.parametrize(
    ("message", "action", "expected_turns", "expected_end"),
    [
        ("I don't want to buy this.", "end_natural", 1, TerminationReason.NATURAL_END),
        ("I'll take it from here.", "end_natural", 1, TerminationReason.NATURAL_END),
        ("Put it in my cart.", "end_satisfied", 2, TerminationReason.NATURAL_END),
        ("How do I make a payment", "end_satisfied", 2, TerminationReason.NATURAL_END),
        # Batch A.G new purchase expressions must defer termination even with expects_reply=False.
        ("I'd like to put an order through.", "end_satisfied", 2, TerminationReason.NATURAL_END),
        ("I'd like to make a payment.", "end_satisfied", 2, TerminationReason.NATURAL_END),
        ("I want to make a payment.", "end_satisfied", 2, TerminationReason.NATURAL_END),
        # Batch A.G complex refusals and idiomatic take it must NOT defer termination.
        ("I don't actually think I want to buy this.", "end_natural", 1, TerminationReason.NATURAL_END),
        ("I'm not sure I want to order this.", "end_natural", 1, TerminationReason.NATURAL_END),
        ("I didn't say I'll take it.", "end_natural", 1, TerminationReason.NATURAL_END),
        ("I'll take it easy tonight.", "end_natural", 1, TerminationReason.NATURAL_END),
        # Batch A.H negative auxiliaries and bounded refusal phrases (end_natural and abandon).
        ("I wasn't planning to buy this.", "end_natural", 1, TerminationReason.NATURAL_END),
        ("I haven't decided to buy this.", "end_natural", 1, TerminationReason.NATURAL_END),
        ("I have no plans to buy this.", "end_natural", 1, TerminationReason.NATURAL_END),
        ("No way I'll take it.", "abandon", 1, TerminationReason.ABANDONED_FRUSTRATED),
        ("No chance I'll buy this.", "abandon", 1, TerminationReason.ABANDONED_FRUSTRATED),
        # Mixed-intent control: refusal in first clause must not suppress purchase in second clause.
        ("I wasn't planning to buy the blue one, but I'll take the Ruby Red set.", "end_satisfied", 2, TerminationReason.NATURAL_END),
    ],
)
def test_runner_terminal_action_with_expects_reply_false(
    message: str,
    action: str,
    expected_turns: int,
    expected_end: TerminationReason,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "conversation_id": "conv-af",
                "response": "I cannot complete cart or payment actions directly in chat.",
                "product_cards": [],
            },
        )

    turns_payload: list[dict[str, Any]] = [
        {
            "internal_thought": "Send terminal message with expects_reply=False.",
            "action": action,
            "termination_reason": (
                "goal_achieved"
                if action == "end_satisfied"
                else "abandoned_frustrated"
                if action == "abandon"
                else "natural_end"
            ),
            "expects_reply": False,
            "message": message,
            "trust": 0.7,
            "patience": 0.8,
            "frustration": 0.0,
            "satisfaction": 0.75,
        }
    ]
    if expected_turns == 2:
        turns_payload.append(
            {
                "internal_thought": "Saw limitation reply; ending naturally.",
                "action": "end_natural",
                "termination_reason": "natural_end",
                "expects_reply": False,
                "message": "Thanks, bye.",
                "trust": 0.7,
                "patience": 0.8,
                "frustration": 0.1,
                "satisfaction": 0.65,
            }
        )
    turns_payload.append(
        {
            "rating": 7.0,
            "explanation": "Evaluated across full conversation.",
            "would_continue_shopping": True,
            "would_recommend_rhaena": True,
            "main_reason": "Clear reply.",
        }
    )

    analyst_llm = SequenceLLM(
        [
            {
                "overall_summary": "Handled cleanly.",
                "findings": [],
                "positive_highlights": [],
                "personality_and_warmth_notes": "Warm.",
            }
        ]
    )

    async def run() -> object:
        client = RhaenaApiClient(
            base_url="http://127.0.0.1:8001",
            transport=httpx.MockTransport(handler),
        )
        runner = ConversationRunner(
            shopper=ShopperAgent(provider=SequenceLLM(turns_payload)),
            analyst=EvaluationAnalyst(provider=analyst_llm),
            api_client=client,
            rhaena_base_url="http://127.0.0.1:8001",
            simulator_model="mock-model",
            max_turns=3,
            is_mock=True,
        )
        try:
            return await runner.run_conversation(persona=make_persona())
        finally:
            await client.aclose()

    result = asyncio.run(run())
    assert result.total_turns == expected_turns
    assert result.termination_reason is expected_end


def test_runner_records_malformed_shopper_output_and_batch_continues_to_next_persona(
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "conversation_id": "conv-ok",
                "response": "Happy to help!",
                "product_cards": [],
            },
        )

    invalid_decision = {
        "internal_thought": "Keep browsing.",
        "action": "continue",
        "message": "Show me more.",
        "budget_update": {"operation": "unchanged", "amount_inr": 3500},
        "trust": 0.7,
        "patience": 0.8,
        "frustration": 0.0,
        "satisfaction": 0.6,
    }
    shopper_llm = SequenceLLM(
        [
            # Persona 1 fails both initial attempt and corrective retry.
            invalid_decision,
            invalid_decision,
            # Persona 2 runs normally afterwards.
            {
                "internal_thought": "Say thanks and close.",
                "action": "end_natural",
                "termination_reason": "natural_end",
                "expects_reply": False,
                "message": "Thanks, bye.",
                "trust": 0.8,
                "patience": 0.8,
                "frustration": 0.0,
                "satisfaction": 0.8,
            },
            {
                "rating": 8.0,
                "explanation": "Pleasant brief chat.",
                "would_continue_shopping": True,
                "would_recommend_rhaena": True,
                "main_reason": "Helpful tone.",
            },
        ]
    )
    analyst_llm = SequenceLLM(
        [
            {
                "overall_summary": "Brief polite chat.",
                "findings": [],
                "positive_highlights": ["Warm tone."],
                "personality_and_warmth_notes": "Warm.",
            }
        ]
    )

    persona_1 = make_persona()
    persona_2 = persona_1.model_copy(
        update={"id": "second_persona", "name": "Second Persona"}
    )

    async def run_batch() -> list[Any]:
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
            max_turns=3,
            is_mock=True,
        )
        try:
            return [
                await runner.run_conversation(persona=persona_1),
                await runner.run_conversation(persona=persona_2),
            ]
        finally:
            await client.aclose()

    results = asyncio.run(run_batch())
    failed, succeeded = results

    assert failed.termination_reason is TerminationReason.SIMULATOR_ERROR
    assert failed.shopper_rating is None
    assert failed.analyst_diagnosis is None
    assert failed.simulation_error is not None
    assert "budget_update" in failed.simulation_error
    assert "**Simulation error:**" in format_run_markdown(failed)

    # Subsequent persona completed normally and batch summary reports 2 attempted, 1 rated, 1 unrated.
    assert succeeded.termination_reason is TerminationReason.NATURAL_END
    assert succeeded.shopper_rating is not None
    assert succeeded.shopper_rating.rating == 8.0
    assert succeeded.simulation_error is None

    summary_path = save_batch_summary(results, tmp_path)
    summary_md = summary_path.read_text(encoding="utf-8")
    assert "**Total attempted:** 2" in summary_md
    assert "**Total rated:** 1" in summary_md
    assert "**Total unrated:** 1" in summary_md
