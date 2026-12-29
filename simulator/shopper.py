"""Autonomous Shopper Agent powered by a modular LLMProvider."""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from simulator.llm import LLMError, LLMProvider
from simulator.personas import Persona
from simulator.state import (
    BudgetUpdate,
    ObjectiveUpdate,
    PreferencesUpdate,
    ShopperRating,
    ShopperState,
    TerminationReason,
    TurnRecord,
)

logger = logging.getLogger(__name__)

_MAX_RHAENA_MESSAGE_CHARS = 480


class ShopperOutputValidationError(LLMError):
    """Raised when the shopper model fails schema validation after corrective retry."""


class ShopperTurnDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    internal_thought: str = Field(min_length=1)
    action: Literal["continue", "end_satisfied", "abandon", "end_natural"]
    termination_reason: TerminationReason | None = None
    expects_reply: bool = False
    message: str = ""
    preferences_update: PreferencesUpdate | None = None
    budget_update: BudgetUpdate | None = None
    objective_update: ObjectiveUpdate | None = None
    newly_rejected_products: list[str] = Field(default_factory=list)
    trust: float = Field(ge=0.0, le=1.0)
    patience: float = Field(ge=0.0, le=1.0)
    frustration: float = Field(ge=0.0, le=1.0)
    satisfaction: float = Field(ge=0.0, le=1.0)
    notes: str | None = None


_TURN_SYSTEM_INSTRUCTION = """\
You are role-playing a REAL online jewellery shopper chatting with Rhaena,
the AI shopping companion for Rhanyera (an Indian online jewellery brand).

Stay completely in character as the given persona. Do NOT act like a QA tester
or follow a fixed script—react naturally to what Rhaena actually says, the
product cards she shows, and any delays or errors.

Key realism guidelines:
- Embody your personality, communication style, shopping objective, and
  natural customer habits. Any "possible_shifts" in your persona are optional
  possibilities—not milestones you must hit. Change direction only if it feels
  natural in the conversation, or never change direction at all.
- React turn by turn: ask vague questions, refine preferences, reject pieces
  that miss the mark, ask for more options, question vague claims, change your
  mind if it feels authentic, joke/banter if it fits your persona, or push back
  when misunderstood.
- If Rhaena makes a small conversational slip and recovers warmly, give her room
  to recover rather than abandoning immediately.
- React naturally to real shopping friction: forgotten preferences, broken
  budget promises, repeated products, unhelpful/robotic replies, unsupported
  claims, missing purchase help, or API errors. Let frustration rise naturally
  and leave if your patience genuinely runs out.

Explicit state update rules (never wipe state accidentally):
- "budget_update": omit it or set {"operation": "unchanged"} to KEEP your
  existing budget (do NOT include "amount_inr" or set it to null when operation
  is "unchanged" or "clear"). Use {"operation": "set", "amount_inr": 2000} to
  change it. Use {"operation": "clear"} ONLY if you genuinely want to drop your
  budget cap.
- "preferences_update": omit it or set {"operation": "unchanged"} to KEEP your
  existing preferences (do NOT include "values" or keep it empty [] when
  operation is "unchanged" or "clear"). Use {"operation": "replace", "values": [...]}
  with at least one non-empty value to replace them. Use {"operation": "clear"}
  ONLY if you genuinely want to clear all preferences.
- "objective_update": omit it or set {"operation": "unchanged"} to KEEP your
  existing shopping objective (do NOT include "value" or set it to null when
  operation is "unchanged"). Use {"operation": "replace", "value": "..."} with a
  non-empty string to update it.
- "newly_rejected_products": include only newly rejected product titles (empty
  list if none).
- "notes": optional; omit it or leave null to keep your previous notes.

Conversation ending & reply rules:
- If your message asks a question, makes a request, attempts a purchase / add-to-cart,
  or raises an unresolved concern, set action="continue" and expects_reply=true
  so you see Rhaena's response BEFORE deciding whether the chat is complete.
- Only set action="end_satisfied" (with termination_reason="goal_achieved")
  after seeing Rhaena's response and feeling your shopping need is genuinely
  resolved. If Rhaena refused or could not complete a purchase/cart/item request,
  do NOT automatically mark "goal_achieved"—either continue, end naturally
  ("end_natural"), or abandon ("abandon") depending on how you genuinely feel.
- When you are truly ready to leave after Rhaena's reply, set expects_reply=false
  and either leave "message" empty or write a brief, simple goodbye with NO new
  question, request, or purchase attempt.
- When abandoning, set action="abandon" and termination_reason to
  "abandoned_frustrated", "abandoned_no_match", or "abandoned_api_error".
- Keep your message realistic for a chat widget (and under 480 characters).
- Never output metadata or break character inside "message".
- Return strictly valid JSON matching the requested schema.
"""

_RATING_SYSTEM_INSTRUCTION = """\
You just finished chatting with Rhaena, the AI shopping companion for Rhanyera.
Stay in character as the same real customer and give your HONEST, subjective
experience rating for the ENTIRE conversation as a continuous score from 1.0 to
10.0 (one decimal place allowed, e.g., 7.4 or 3.5).

Do NOT use a rubric, weighted formula, mandatory penalty, or target score.
Reflect honestly on the full chat after closing the window:
- Was your actual shopping goal understood?
- Were recommendations relevant to what you wanted?
- Were your constraints and preferences retained across turns?
- Was product information reliable and honestly communicated?
- Did the conversation progress toward a purchase or a useful next step?
- How natural, warm, and enjoyable did the interaction feel?
- Were misunderstandings recovered effectively?

Important customer-experience principles:
- Warmth is valuable, but it cannot substitute for useful shopping assistance.
- Recovery deserves credit, but it does not automatically erase earlier
  shortcomings.
- A minor mistake should not dominate an otherwise successful experience.
- Unsupported or overconfident claims can damage confidence even when the
  conversation feels pleasant.
- You may feel satisfied without completing a purchase, provided the assistance
  was genuinely useful.
- You may feel dissatisfied despite enjoying the conversation if your shopping
  need remained unresolved.

In "explanation", reference meaningful moments from across the full
conversation rather than simply praising or reacting to the final response.
Return strictly valid JSON matching the requested schema.
"""


def _dedupe_clean_strings(items: list[str]) -> list[str]:
    cleaned: list[str] = []
    for item in items:
        text = item.strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def apply_state_updates(
    state: ShopperState,
    decision: ShopperTurnDecision,
) -> ShopperState:
    """Apply explicit, lossless shopper state updates from a turn decision."""
    # Budget: omitted or "unchanged" preserves existing budget.
    budget_inr = state.budget_inr
    if decision.budget_update is not None:
        if decision.budget_update.operation == "set":
            budget_inr = decision.budget_update.amount_inr
        elif decision.budget_update.operation == "clear":
            budget_inr = None

    # Preferences: omitted or "unchanged" preserves existing preferences.
    preferences = list(state.preferences)
    if decision.preferences_update is not None:
        if decision.preferences_update.operation == "replace":
            preferences = _dedupe_clean_strings(decision.preferences_update.values)
        elif decision.preferences_update.operation == "clear":
            preferences = []

    # Objective: omitted or "unchanged" preserves existing objective.
    shopping_objective = state.shopping_objective
    if (
        decision.objective_update is not None
        and decision.objective_update.operation == "replace"
        and decision.objective_update.value is not None
    ):
        shopping_objective = decision.objective_update.value.strip()

    # Rejected products accumulate without duplicates.
    rejected = list(state.rejected_products)
    for item in decision.newly_rejected_products:
        text = item.strip()
        if text and text not in rejected:
            rejected.append(text)

    internal_notes = state.internal_notes if decision.notes is None else decision.notes

    return ShopperState(
        shopping_objective=shopping_objective,
        preferences=preferences,
        budget_inr=budget_inr,
        trust=decision.trust,
        patience=decision.patience,
        frustration=decision.frustration,
        satisfaction=decision.satisfaction,
        shown_products=list(state.shown_products),
        rejected_products=rejected,
        internal_notes=internal_notes,
    )


def _format_pydantic_error(error: ValidationError) -> str:
    parts: list[str] = []
    for item in error.errors():
        loc = ".".join(str(piece) for piece in item.get("loc", ())) or "<root>"
        msg = item.get("msg", "validation error")
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts) if parts else str(error)


class ShopperAgent:
    def __init__(
        self,
        *,
        provider: LLMProvider,
        temperature: float = 0.85,
        max_validation_retries: int = 1,
    ) -> None:
        self._provider = provider
        self._temperature = temperature
        self._max_validation_retries = max(0, max_validation_retries)

    async def next_turn(
        self,
        *,
        persona: Persona,
        state: ShopperState,
        transcript: list[TurnRecord],
        turn_number: int,
        max_turns: int,
    ) -> tuple[ShopperTurnDecision, ShopperState]:
        base_payload: dict[str, object] = {
            "persona": persona.model_dump(mode="json"),
            "current_state": state.model_dump(mode="json"),
            "turn_number": turn_number,
            "max_turns": max_turns,
            "conversation_so_far": _format_transcript(transcript),
            "instruction": (
                "Generate your opening customer message."
                if not transcript
                else (
                    "React to Rhaena's latest message/cards (or error), update "
                    "your internal shopper state using explicit unchanged/set/"
                    "replace/clear operations, and decide whether to continue "
                    "or end."
                )
            ),
        }
        schema = ShopperTurnDecision.model_json_schema()
        payload = base_payload
        decision: ShopperTurnDecision | None = None
        last_detail = ""

        for attempt in range(self._max_validation_retries + 1):
            response = await self._provider.generate_json(
                system_instruction=_TURN_SYSTEM_INSTRUCTION,
                prompt=json.dumps(payload, ensure_ascii=False),
                json_schema=schema,
                temperature=self._temperature,
                max_output_tokens=900,
            )
            try:
                decision = ShopperTurnDecision.model_validate(response.data)
                break
            except ValidationError as error:
                last_detail = _format_pydantic_error(error)
                if attempt < self._max_validation_retries:
                    logger.warning(
                        "Shopper turn %d output failed schema validation (%s); "
                        "retrying with corrective feedback (%d/%d).",
                        turn_number,
                        last_detail,
                        attempt + 1,
                        self._max_validation_retries,
                    )
                    payload = {
                        **base_payload,
                        "validation_correction": {
                            "error": last_detail,
                            "instruction": (
                                "Your previous JSON response violated the schema. "
                                "Return a corrected JSON object. Remember: omit "
                                "amount_inr (or set null) when budget_update.operation "
                                "is 'unchanged' or 'clear'; keep preferences_update.values "
                                "empty when operation is 'unchanged' or 'clear' and "
                                "non-empty when 'replace'; omit objective_update.value "
                                "(or set null) when operation is 'unchanged'."
                            ),
                        },
                    }
                    continue
                raise ShopperOutputValidationError(
                    f"Shopper turn decision failed validation after "
                    f"{attempt + 1} attempt(s): {last_detail}"
                ) from None

        assert decision is not None

        # Enforce chat-widget-safe length while preserving natural text.
        if len(decision.message) > _MAX_RHAENA_MESSAGE_CHARS:
            decision = decision.model_copy(
                update={"message": decision.message[:_MAX_RHAENA_MESSAGE_CHARS].rstrip()}
            )

        updated_state = apply_state_updates(state, decision)
        return decision, updated_state

    async def rate_experience(
        self,
        *,
        persona: Persona,
        final_state: ShopperState,
        transcript: list[TurnRecord],
        termination_reason: TerminationReason | None = None,
    ) -> ShopperRating:
        # Deliberately exclude termination_reason, internal_notes, and all
        # numeric self-evaluation metrics (trust, patience, frustration,
        # satisfaction) so the rating reflects only the actual conversation and
        # non-evaluative shopping context.
        del termination_reason
        shopping_context = {
            "shopping_objective": final_state.shopping_objective,
            "preferences": list(final_state.preferences),
            "budget_inr": final_state.budget_inr,
            "shown_products": list(final_state.shown_products),
            "rejected_products": list(final_state.rejected_products),
        }
        prompt = json.dumps(
            {
                "persona": persona.model_dump(mode="json"),
                "shopping_context": shopping_context,
                "full_transcript": _format_transcript(transcript),
                "instruction": (
                    "Evaluate the full conversation as this customer and give "
                    "your honest experience rating from 1.0 to 10.0, referencing "
                    "meaningful moments across the conversation."
                ),
            },
            ensure_ascii=False,
        )
        response = await self._provider.generate_json(
            system_instruction=_RATING_SYSTEM_INSTRUCTION,
            prompt=prompt,
            json_schema=ShopperRating.model_json_schema(),
            temperature=0.6,
            max_output_tokens=600,
        )
        rating = ShopperRating.model_validate(response.data)
        return rating.model_copy(update={"rating": round(rating.rating, 1)})


def _format_transcript(transcript: list[TurnRecord]) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for turn in transcript:
        entry: dict[str, object] = {
            "turn": turn.turn_number,
            "you_said": turn.customer_message,
        }
        if turn.api_error is not None:
            entry["api_error"] = turn.api_error
            entry["http_status"] = turn.http_status
        else:
            entry["rhaena_replied"] = turn.rhaena_response
            entry["product_cards_shown"] = [
                card.short_summary() for card in turn.product_cards
            ]
        if turn.latency_ms is not None:
            entry["latency_ms"] = turn.latency_ms
        items.append(entry)
    return items
