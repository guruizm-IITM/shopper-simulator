import asyncio
import json
from typing import Any

import pytest
from pydantic import ValidationError

from simulator.analyst import EvaluationAnalyst
from simulator.llm import (
    LLMJsonResponse,
    _is_daily_quota_error,
    _sanitize_error_message,
    parse_json_object,
)
from simulator.personas import Persona
from simulator.shopper import (
    ShopperAgent,
    ShopperOutputValidationError,
    ShopperTurnDecision,
    apply_state_updates,
)
from simulator.state import (
    BudgetUpdate,
    ObjectiveUpdate,
    PreferencesUpdate,
    ShopperState,
    TerminationReason,
    TurnRecord,
)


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


def test_explicit_state_updates_preserve_omitted_and_allow_clearing() -> None:
    initial = ShopperState(
        shopping_objective="Find a wedding set under 3500.",
        preferences=["temple jewellery", "lightweight"],
        budget_inr=3500,
        internal_notes="Initial note.",
    )

    # Omitted budget, preferences, objective, and notes preserve existing values.
    omitted_decision = ShopperTurnDecision(
        internal_thought="Keep going without changing constraints.",
        action="continue",
        message="Show me more options.",
        trust=0.65,
        patience=0.8,
        frustration=0.0,
        satisfaction=0.55,
    )
    preserved = apply_state_updates(initial, omitted_decision)
    assert preserved.budget_inr == 3500
    assert preserved.preferences == ["temple jewellery", "lightweight"]
    assert preserved.shopping_objective == "Find a wedding set under 3500."
    assert preserved.internal_notes == "Initial note."

    # Explicit "unchanged" also preserves existing values.
    unchanged_decision = ShopperTurnDecision(
        internal_thought="Explicitly unchanged.",
        action="continue",
        message="Anything else?",
        budget_update=BudgetUpdate(operation="unchanged"),
        preferences_update=PreferencesUpdate(operation="unchanged"),
        objective_update=ObjectiveUpdate(operation="unchanged"),
        trust=0.7,
        patience=0.75,
        frustration=0.05,
        satisfaction=0.6,
    )
    still_preserved = apply_state_updates(preserved, unchanged_decision)
    assert still_preserved.budget_inr == 3500
    assert still_preserved.preferences == ["temple jewellery", "lightweight"]
    assert still_preserved.shopping_objective == "Find a wedding set under 3500."

    # Explicit "set" and "replace" update values cleanly (and dedupe preferences).
    replace_decision = ShopperTurnDecision(
        internal_thought="Switch style and tighten budget.",
        action="continue",
        message="Actually AD/CZ under 2000.",
        budget_update=BudgetUpdate(operation="set", amount_inr=2000),
        preferences_update=PreferencesUpdate(
            operation="replace",
            values=["  contemporary ", "American Diamond", "contemporary", ""],
        ),
        objective_update=ObjectiveUpdate(
            operation="replace",
            value="  Find an AD/CZ set under 2000.  ",
        ),
        newly_rejected_products=["Old Temple Set", "Old Temple Set"],
        trust=0.72,
        patience=0.7,
        frustration=0.1,
        satisfaction=0.62,
        notes="Switched to AD/CZ.",
    )
    replaced = apply_state_updates(still_preserved, replace_decision)
    assert replaced.budget_inr == 2000
    assert replaced.preferences == ["contemporary", "American Diamond"]
    assert replaced.shopping_objective == "Find an AD/CZ set under 2000."
    assert replaced.rejected_products == ["Old Temple Set"]
    assert replaced.internal_notes == "Switched to AD/CZ."

    # Explicit "clear" wipes budget and preferences intentionally.
    clear_decision = ShopperTurnDecision(
        internal_thought="Drop budget and preferences to browse openly.",
        action="continue",
        message="Never mind my limits, surprise me.",
        budget_update=BudgetUpdate(operation="clear"),
        preferences_update=PreferencesUpdate(operation="clear"),
        trust=0.75,
        patience=0.8,
        frustration=0.0,
        satisfaction=0.65,
    )
    cleared = apply_state_updates(replaced, clear_decision)
    assert cleared.budget_inr is None
    assert cleared.preferences == []
    assert cleared.shopping_objective == "Find an AD/CZ set under 2000."


def test_shopper_agent_corrective_retry_succeeds_after_invalid_unchanged_budget() -> None:
    provider = FakeLLMProvider(
        [
            {
                "internal_thought": "Keep browsing.",
                "action": "continue",
                "message": "Show me more options.",
                # Exact pilot crash: amount_inr supplied with operation='unchanged'.
                "budget_update": {"operation": "unchanged", "amount_inr": 3500},
                "trust": 0.7,
                "patience": 0.8,
                "frustration": 0.0,
                "satisfaction": 0.6,
            },
            {
                "internal_thought": "Keep browsing.",
                "action": "continue",
                "message": "Show me more options.",
                "budget_update": {"operation": "unchanged"},
                "trust": 0.7,
                "patience": 0.8,
                "frustration": 0.0,
                "satisfaction": 0.6,
            },
        ]
    )
    agent = ShopperAgent(provider=provider)
    persona = make_persona()
    state = ShopperState(shopping_objective=persona.shopping_objective, budget_inr=3500)

    decision, next_state = asyncio.run(
        agent.next_turn(
            persona=persona,
            state=state,
            transcript=[],
            turn_number=1,
            max_turns=6,
        )
    )
    assert len(provider.calls) == 2
    correction_prompt = json.loads(provider.calls[1]["prompt"])
    assert "validation_correction" in correction_prompt
    assert "budget_update" in correction_prompt["validation_correction"]["error"]
    assert decision.budget_update is not None
    assert decision.budget_update.operation == "unchanged"
    assert decision.budget_update.amount_inr is None
    assert next_state.budget_inr == 3500


def test_shopper_agent_raises_validation_error_after_bounded_retry_fails() -> None:
    invalid_payload = {
        "internal_thought": "Keep browsing.",
        "action": "continue",
        "message": "Show me more options.",
        "budget_update": {"operation": "unchanged", "amount_inr": 3500},
        "trust": 0.7,
        "patience": 0.8,
        "frustration": 0.0,
        "satisfaction": 0.6,
    }
    provider = FakeLLMProvider([invalid_payload, invalid_payload])
    agent = ShopperAgent(provider=provider)
    persona = make_persona()
    state = ShopperState(shopping_objective=persona.shopping_objective, budget_inr=3500)

    with pytest.raises(ShopperOutputValidationError, match=r"after 2 attempt\(s\)"):
        asyncio.run(
            agent.next_turn(
                persona=persona,
                state=state,
                transcript=[],
                turn_number=1,
                max_turns=6,
            )
        )
    assert len(provider.calls) == 2


def test_state_update_validators_reject_ambiguous_operations() -> None:
    with pytest.raises(ValidationError):
        BudgetUpdate(operation="set", amount_inr=None)
    with pytest.raises(ValidationError):
        BudgetUpdate(operation="unchanged", amount_inr=1500)
    with pytest.raises(ValidationError):
        BudgetUpdate(operation="clear", amount_inr=1500)

    with pytest.raises(ValidationError):
        PreferencesUpdate(operation="replace")
    with pytest.raises(ValidationError):
        PreferencesUpdate(operation="replace", values=[])
    with pytest.raises(ValidationError):
        PreferencesUpdate(operation="replace", values=["   ", ""])
    with pytest.raises(ValidationError):
        PreferencesUpdate(operation="unchanged", values=["temple"])
    with pytest.raises(ValidationError):
        PreferencesUpdate(operation="clear", values=["temple"])

    with pytest.raises(ValidationError):
        ObjectiveUpdate(operation="replace", value="   ")
    with pytest.raises(ValidationError):
        ObjectiveUpdate(operation="unchanged", value="New objective")


def test_shopper_agent_updates_state_truncates_message_and_isolates_rating_context() -> None:
    provider = FakeLLMProvider(
        [
            {
                "internal_thought": "Ask for something festive.",
                "action": "continue",
                "termination_reason": None,
                "expects_reply": True,
                "message": "x" * 600,
                "preferences_update": {
                    "operation": "replace",
                    "values": ["festive", "traditional"],
                },
                "budget_update": {"operation": "set", "amount_inr": 2000},
                "objective_update": {
                    "operation": "replace",
                    "value": "Find a traditional festive set under 2000.",
                },
                "newly_rejected_products": ["Too Heavy Set"],
                "trust": 0.7,
                "patience": 0.8,
                "frustration": 0.1,
                "satisfaction": 0.95,
                "notes": "Pre-reply optimistic note.",
            },
            {
                "rating": 7.36,
                "explanation": "Turn 1 felt warm, though my need took follow-up.",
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
    assert next_state.preferences == ["festive", "traditional"]
    assert next_state.rejected_products == ["Too Heavy Set"]
    assert next_state.frustration == 0.1

    rating = asyncio.run(
        agent.rate_experience(
            persona=persona,
            final_state=next_state,
            transcript=[
                TurnRecord(
                    turn_number=1,
                    customer_message="Hi",
                    rhaena_response="Hello!",
                    shopper_thought="Private thought must not leak",
                )
            ],
            termination_reason=TerminationReason.GOAL_ACHIEVED,
        )
    )
    assert rating.rating == 7.4
    assert rating.would_recommend_rhaena is True

    # Verify rating prompt excludes termination label, private notes, and numeric self-metrics.
    rating_prompt = json.loads(provider.calls[1]["prompt"])
    assert "termination_reason" not in rating_prompt
    assert "final_state" not in rating_prompt
    context = rating_prompt["shopping_context"]
    assert context["shopping_objective"] == "Find a traditional festive set under 2000."
    assert context["preferences"] == ["festive", "traditional"]
    assert context["budget_inr"] == 2000
    assert context["rejected_products"] == ["Too Heavy Set"]
    for forbidden_key in ("trust", "patience", "frustration", "satisfaction", "internal_notes"):
        assert forbidden_key not in context
        assert forbidden_key not in rating_prompt
    assert "goal_achieved" not in provider.calls[1]["prompt"]
    assert "Pre-reply optimistic note" not in provider.calls[1]["prompt"]
    assert "Private thought must not leak" not in provider.calls[1]["prompt"]

    # Verify calibration principles are present in rating instructions.
    rating_instruction = provider.calls[1]["system_instruction"].lower()
    assert "entire conversation" in rating_instruction
    assert "cannot substitute for useful shopping assistance" in rating_instruction
    assert "does not automatically erase earlier" in rating_instruction
    assert "without completing a purchase" in rating_instruction
    assert "dissatisfied despite enjoying" in rating_instruction


def test_analyst_independence_and_expanded_purchase_diagnostics() -> None:
    provider = FakeLLMProvider(
        [
            {
                "overall_summary": "Warm tone, but purchase intent ended without actionable link.",
                "findings": [
                    {
                        "category": "unresolved_purchase_intent",
                        "severity": "medium",
                        "turn_numbers": [2],
                        "evidence": "I cannot actually add items to a cart or complete purchases for you here.",
                        "note": "Shopper tried to add to cart; no product link or direct next step was provided.",
                    },
                    {
                        "category": "overconfident_product_claims",
                        "severity": "low",
                        "turn_numbers": [1],
                        "evidence": "It definitely looks breathtaking in person.",
                        "note": "In-person appearance assurance went beyond product card facts.",
                    },
                ],
                "positive_highlights": [
                    "Clear acknowledgement of cart limitation.",
                    "Accurate uncertainty when pressed on missing listing details.",
                ],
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
                    customer_message="Does the Ruby Red set look good in person?",
                    rhaena_response="It definitely looks breathtaking in person.",
                    shopper_thought="SECRET_SHOPPER_THOUGHT",
                    shopper_state_at_send=ShopperState(
                        shopping_objective="Secret objective",
                        internal_notes="SECRET_STATE_NOTE",
                    ),
                ),
                TurnRecord(
                    turn_number=2,
                    customer_message="Let's add it to my cart!",
                    rhaena_response="I cannot actually add items to a cart or complete purchases for you here.",
                ),
            ],
            termination_reason=TerminationReason.NATURAL_END,
            api_errors=[],
        )
    )
    sys_inst = provider.calls[0]["system_instruction"].lower()
    prompt_str = provider.calls[0]["prompt"]

    assert "do not assign, modify, or recommend a numerical score" in sys_inst
    assert "purchase_assistance_and_next_steps" in sys_inst
    assert "unresolved_purchase_intent" in sys_inst
    assert "lost_budget_or_preferences" in sys_inst
    assert "non_actionable_recommendations" in sys_inst
    assert "overconfident_product_claims" in sys_inst
    assert "unsupported_claims" in sys_inst
    assert "not a fault-finding checklist" in sys_inst

    # Analyst prompt must never leak private thoughts or shopper state/rating.
    assert "SECRET_SHOPPER_THOUGHT" not in prompt_str
    assert "SECRET_STATE_NOTE" not in prompt_str
    assert "shopper_rating" not in prompt_str
    assert "final_shopper_state" not in prompt_str
    assert "shopper_state_at_send" not in prompt_str
    assert "shopper_state_after" not in prompt_str

    # Findings carry turn numbers and transcript-grounded evidence.
    assert diagnosis.findings[0].category == "unresolved_purchase_intent"
    assert diagnosis.findings[0].turn_numbers == [2]
    assert "cannot actually add items to a cart" in diagnosis.findings[0].evidence
    assert diagnosis.findings[1].category == "overconfident_product_claims"
    assert diagnosis.findings[1].turn_numbers == [1]
    assert "do not penalise or flag rhaena merely" in sys_inst
    assert "one primary" in sys_inst


def test_analyst_rejects_nonexistent_and_non_positive_turn_numbers() -> None:
    provider = FakeLLMProvider(
        [
            {
                "overall_summary": "Bad turn reference.",
                "findings": [
                    {
                        "category": "unsupported_claims",
                        "severity": "medium",
                        "turn_numbers": [5],
                        "evidence": "Paraphrased unsupported claim about gold plating.",
                        "note": "Turn 5 does not exist in a 2-turn transcript.",
                    }
                ],
                "positive_highlights": [],
                "personality_and_warmth_notes": "Warm.",
            }
        ]
    )
    analyst = EvaluationAnalyst(provider=provider)
    transcript = [
        TurnRecord(turn_number=1, customer_message="Hi", rhaena_response="Hello!"),
        TurnRecord(turn_number=2, customer_message="Is it gold?", rhaena_response="It is plated."),
    ]
    with pytest.raises(ValueError, match="nonexistent turn"):
        asyncio.run(
            analyst.analyze(
                persona=make_persona(),
                transcript=transcript,
                termination_reason=TerminationReason.NATURAL_END,
                api_errors=[],
            )
        )

    zero_turn_provider = FakeLLMProvider(
        [
            {
                "overall_summary": "Zero turn.",
                "findings": [
                    {
                        "category": "robotic_responses",
                        "severity": "low",
                        "turn_numbers": [0],
                        "evidence": "Paraphrased stiff reply.",
                        "note": "Invalid zero turn.",
                    }
                ],
                "positive_highlights": [],
                "personality_and_warmth_notes": "Stiff.",
            }
        ]
    )
    with pytest.raises(ValidationError):
        asyncio.run(
            EvaluationAnalyst(provider=zero_turn_provider).analyze(
                persona=make_persona(),
                transcript=transcript,
                termination_reason=TerminationReason.NATURAL_END,
                api_errors=[],
            )
        )


def test_analyst_accepts_paraphrased_evidence_and_deduplicates_overlapping_events() -> None:
    provider = FakeLLMProvider(
        [
            {
                "overall_summary": "Overlapping duplicate findings for the same turn/events.",
                "findings": [
                    {
                        "category": "context_retention_problems",
                        "severity": "medium",
                        "turn_numbers": [2],
                        "evidence": "Showed a ₹4,500 set despite the ₹2,500 cap.",
                        "note": "Stated ₹2,500 budget ceiling was ignored.",
                    },
                    {
                        "category": "lost_budget_or_preferences",
                        "severity": "medium",
                        "turn_numbers": [2],
                        "evidence": "Showed a ₹4,500 set despite the ₹2,500 cap.",
                        "note": "Ignored the stated ₹2,500 budget ceiling.",
                    },
                    {
                        "category": "unsupported_claims",
                        "severity": "low",
                        "turn_numbers": [2],
                        "evidence": "Claimed it will never tarnish in any climate.",
                        "note": "Overconfident durability claim beyond listing.",
                    },
                    {
                        "category": "overconfident_product_claims",
                        "severity": "medium",
                        "turn_numbers": [2],
                        "evidence": "Claimed it will never tarnish in any climate.",
                        "note": "Overconfident durability claim beyond the listing.",
                    },
                    {
                        "category": "purchase_assistance_and_next_steps",
                        "severity": "medium",
                        "turn_numbers": [3],
                        "evidence": "Said she cannot add to cart without sharing a product link.",
                        "note": "Missing product link after cart limitation.",
                    },
                    {
                        "category": "unresolved_purchase_intent",
                        "severity": "high",
                        "turn_numbers": [3],
                        "evidence": "Said she cannot add to cart without sharing a product link.",
                        "note": "Missing product link after cart limitation.",
                    },
                    {
                        "category": "repetitive_responses",
                        "severity": "low",
                        "turn_numbers": [],
                        "evidence": "Overall summary of repeated opening phrasing across turns.",
                        "note": "Minor phrasing repetition.",
                    },
                ],
                "positive_highlights": [
                    "Transparently stated chat cannot add items to cart."
                ],
                "personality_and_warmth_notes": "Warm tone.",
            }
        ]
    )
    transcript = [
        TurnRecord(turn_number=1, customer_message="Under 2500 please", rhaena_response="Sure!"),
        TurnRecord(
            turn_number=2,
            customer_message="Show me options",
            rhaena_response="Here is a ₹4,500 piece that stays shiny forever.",
        ),
        TurnRecord(
            turn_number=3,
            customer_message="I want to buy it",
            rhaena_response="I cannot add to cart here.",
        ),
    ]
    diagnosis = asyncio.run(
        EvaluationAnalyst(provider=provider).analyze(
            persona=make_persona(),
            transcript=transcript,
            termination_reason=TerminationReason.NATURAL_END,
            api_errors=[],
        )
    )
    categories = [(f.turn_numbers, f.category) for f in diagnosis.findings]
    assert categories == [
        ([2], "lost_budget_or_preferences"),
        ([2], "overconfident_product_claims"),
        ([3], "purchase_assistance_and_next_steps"),
        ([], "repetitive_responses"),
    ]


def test_analyst_deduplicates_overlapping_turn_lists_without_merging_distinct_events() -> None:
    provider = FakeLLMProvider(
        [
            {
                "overall_summary": "Same event cited across [2] and [2, 3], plus distinct event on [2, 3].",
                "findings": [
                    {
                        "category": "context_retention_problems",
                        "severity": "low",
                        "turn_numbers": [2],
                        "evidence": "Ignored the ₹2,500 budget ceiling.",
                        "note": "Ignored stated ₹2,500 budget ceiling.",
                    },
                    {
                        "category": "lost_budget_or_preferences",
                        "severity": "medium",
                        "turn_numbers": [2, 3],
                        "evidence": "Ignored the ₹2,500 budget ceiling.",
                        "note": "Stated ₹2,500 budget ceiling was ignored!",
                    },
                    {
                        "category": "robotic_responses",
                        "severity": "low",
                        "turn_numbers": [2, 3],
                        "evidence": "Repeated a stiff template disclaimer twice.",
                        "note": "Robotic tone.",
                    },
                ],
                "positive_highlights": [],
                "personality_and_warmth_notes": "Mixed.",
            }
        ]
    )
    transcript = [
        TurnRecord(turn_number=1, customer_message="Under 2500", rhaena_response="Got it."),
        TurnRecord(turn_number=2, customer_message="Show me", rhaena_response="Here is a 4500 set."),
        TurnRecord(turn_number=3, customer_message="Cheaper?", rhaena_response="Here is a 4200 set."),
    ]
    diagnosis = asyncio.run(
        EvaluationAnalyst(provider=provider).analyze(
            persona=make_persona(),
            transcript=transcript,
            termination_reason=TerminationReason.NATURAL_END,
            api_errors=[],
        )
    )
    assert [(f.turn_numbers, f.category, f.severity) for f in diagnosis.findings] == [
        ([2, 3], "lost_budget_or_preferences", "medium"),
        ([2, 3], "robotic_responses", "low"),
    ]


def test_analyst_preserves_distinct_findings_sharing_same_or_substring_evidence() -> None:
    full_response = (
        "This set is 100% waterproof and comes with a lifetime warranty—no questions asked."
    )
    provider = FakeLLMProvider(
        [
            {
                "overall_summary": "Multiple distinct issues in the same turn response.",
                "findings": [
                    # Same evidence, same category, materially different notes -> BOTH survive.
                    {
                        "category": "unsupported_claims",
                        "severity": "medium",
                        "turn_numbers": [2],
                        "evidence": full_response,
                        "note": "Claimed waterproof without listing support.",
                    },
                    {
                        "category": "unsupported_claims",
                        "severity": "high",
                        "turn_numbers": [2],
                        "evidence": full_response,
                        "note": "Invented lifetime warranty.",
                    },
                    # Same evidence, overlapping categories, materially different notes -> BOTH survive.
                    {
                        "category": "overconfident_product_claims",
                        "severity": "medium",
                        "turn_numbers": [2],
                        "evidence": full_response,
                        "note": "Guaranteed zero damage from water exposure.",
                    },
                    # Substring evidence + same note -> must NOT merge with full_response finding.
                    {
                        "category": "unsupported_claims",
                        "severity": "low",
                        "turn_numbers": [2],
                        "evidence": "lifetime warranty",
                        "note": "Invented lifetime warranty.",
                    },
                    # Overall finding ([]) + turn-specific finding ([2]) -> must NOT merge.
                    {
                        "category": "unsupported_claims",
                        "severity": "low",
                        "turn_numbers": [],
                        "evidence": full_response,
                        "note": "Invented lifetime warranty.",
                    },
                ],
                "positive_highlights": [],
                "personality_and_warmth_notes": "Warm but overconfident.",
            }
        ]
    )
    transcript = [
        TurnRecord(turn_number=1, customer_message="Tell me about this set", rhaena_response="Sure!"),
        TurnRecord(turn_number=2, customer_message="Is it durable?", rhaena_response=full_response),
    ]
    diagnosis = asyncio.run(
        EvaluationAnalyst(provider=provider).analyze(
            persona=make_persona(),
            transcript=transcript,
            termination_reason=TerminationReason.NATURAL_END,
            api_errors=[],
        )
    )
    assert len(diagnosis.findings) == 5
    notes = [f.note for f in diagnosis.findings]
    assert "Claimed waterproof without listing support." in notes
    assert "Invented lifetime warranty." in notes
    assert "Guaranteed zero damage from water exposure." in notes


@pytest.mark.parametrize(
    ("note_a", "note_b", "should_merge"),
    [
        # Noun substitutions and negation polarity differences must NEVER merge.
        ("Failed to mention the product link.", "Failed to mention the product price.", False),
        ("Did not include a product link.", "Did include a product link.", False),
        ("Missing product link.", "Missing product price.", False),
        ("Missing product link.", "Missing product link and price.", False),
        # Genuinely equivalent notes (punctuation, stopwords, word order) still merge.
        ("Missing product link.", "Product link is missing!", True),
        ("Failed to mention the product link.", "Failed to mention product link.", True),
        ("Stated ₹2,500 budget ceiling was ignored.", "Ignored the stated ₹2,500 budget ceiling.", True),
        # Negation contraction and curly-apostrophe normalization (A.F.3).
        ("Did not include a product link.", "Didn't include a product link.", True),
        ("Did not include a product link.", "Didn’t include a product link.", True),
        ("Cannot include a product link.", "Can't include a product link.", True),
        ("Cannot include a product link.", "Can not include a product link.", True),
        ("Will not honor the stated price.", "Won’t honor the stated price.", True),
        ("Could not confirm the base metal.", "Couldn't confirm the base metal.", True),
        # Negation reversals must remain separate even with contraction normalization.
        ("Didn't include a product link.", "Did include a product link.", False),
        ("Can't include a product link.", "Can include a product link.", False),
        # Key-noun substitution remains separate.
        ("Didn't include a product link.", "Didn't include a product price.", False),
    ],
)
def test_analyst_deduplication_respects_negation_and_key_nouns(
    note_a: str,
    note_b: str,
    should_merge: bool,
) -> None:
    evidence = "Here is the Ruby Red set; enjoy shopping!"
    provider = FakeLLMProvider(
        [
            {
                "overall_summary": "Check conservative note deduplication.",
                "findings": [
                    {
                        "category": "unsupported_claims",
                        "severity": "low",
                        "turn_numbers": [1],
                        "evidence": evidence,
                        "note": note_a,
                    },
                    {
                        "category": "unsupported_claims",
                        "severity": "high",
                        "turn_numbers": [1],
                        "evidence": evidence,
                        "note": note_b,
                    },
                ],
                "positive_highlights": [],
                "personality_and_warmth_notes": "Warm.",
            }
        ]
    )
    transcript = [
        TurnRecord(turn_number=1, customer_message="Tell me more", rhaena_response=evidence)
    ]
    diagnosis = asyncio.run(
        EvaluationAnalyst(provider=provider).analyze(
            persona=make_persona(),
            transcript=transcript,
            termination_reason=TerminationReason.NATURAL_END,
            api_errors=[],
        )
    )
    if should_merge:
        assert len(diagnosis.findings) == 1
        assert diagnosis.findings[0].severity == "high"
    else:
        assert len(diagnosis.findings) == 2
