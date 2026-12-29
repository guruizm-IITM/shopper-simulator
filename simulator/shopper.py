"""Autonomous Shopper Agent powered by a modular LLMProvider."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from simulator.llm import LLMProvider
from simulator.personas import Persona
from simulator.state import ShopperRating, ShopperState, TerminationReason, TurnRecord

_MAX_RHAENA_MESSAGE_CHARS = 480


class ShopperTurnDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    internal_thought: str = Field(min_length=1)
    action: Literal["continue", "end_satisfied", "abandon", "end_natural"]
    termination_reason: TerminationReason | None = None
    message: str = ""
    updated_preferences: list[str]
    updated_budget_inr: int | None = None
    updated_objective: str
    newly_rejected_products: list[str] = Field(default_factory=list)
    trust: float = Field(ge=0.0, le=1.0)
    patience: float = Field(ge=0.0, le=1.0)
    frustration: float = Field(ge=0.0, le=1.0)
    satisfaction: float = Field(ge=0.0, le=1.0)
    notes: str = ""


_TURN_SYSTEM_INSTRUCTION = """\
You are role-playing a REAL online jewellery shopper chatting with Rhaena,
the AI shopping companion for Rhanyera (an Indian online jewellery brand).

Stay completely in character as the given persona. Do NOT act like a QA tester
or follow a fixed script—react naturally to what Rhaena actually says, the
product cards she shows, and any delays or errors.

Key realism guidelines:
- Remember your personality, communication style, hidden shifts, and shopping
  objective.
- Adapt turn by turn: ask vague questions, refine preferences, reject pieces
  that miss the mark, ask for more options, challenge vague claims, change your
  mind, tease/joke/flirt if it fits your persona, or push back if misunderstood.
- If Rhaena makes a small conversational slip and recovers warmly, do NOT
  over-penalize or immediately abandon.
- Notice real shopping friction: forgotten preferences, broken budget promises,
  repeated products, unhelpful/robotic replies, canned disclaimers, missing
  warmth, or API errors. Let frustration rise naturally and abandon if your
  patience genuinely runs out.
- When you are satisfied or finished, set action to "end_satisfied" (or
  "end_natural") and write a natural brief closing message if appropriate—or
  leave message empty if you already said goodbye.
- When abandoning, set action to "abandon" and termination_reason to
  "abandoned_frustrated", "abandoned_no_match", or "abandoned_api_error".
- Keep your message realistic for a chat widget (and under 480 characters).
- Never output metadata or break character inside "message".
- Return strictly valid JSON matching the requested schema.
"""

_RATING_SYSTEM_INSTRUCTION = """\
You just finished chatting with Rhaena, the AI shopping companion for Rhanyera.
Stay in character as the same real shopper and give your HONEST, gut-level
experience rating from 1.0 to 10.0 (one decimal place allowed, e.g., 7.4 or 3.5).

Do NOT calculate a score with a rubric or weighted formula. Rate it the way a
real customer actually feels after closing the chat window:
- Did Rhaena feel warm, human, witty, empathetic, and attentive—or stiff,
  repetitive, overly cautious, or robotic?
- Did she understand your vibe, remember context, and adapt when you changed
  your mind?
- Were recommendations helpful and honest (respecting budget and not making up
  facts)?
- Minor slips followed by genuine, warm recovery can still earn a strong rating!
- Repeated misunderstandings, broken promises, robotic refusals, ignoring what
  you said, or errors should naturally pull the score down.

Return strictly valid JSON matching the requested schema.
"""


class ShopperAgent:
    def __init__(
        self,
        *,
        provider: LLMProvider,
        temperature: float = 0.85,
    ) -> None:
        self._provider = provider
        self._temperature = temperature

    async def next_turn(
        self,
        *,
        persona: Persona,
        state: ShopperState,
        transcript: list[TurnRecord],
        turn_number: int,
        max_turns: int,
    ) -> tuple[ShopperTurnDecision, ShopperState]:
        prompt = json.dumps(
            {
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
                        "your internal shopper state, and decide whether to continue "
                        "or end."
                    )
                ),
            },
            ensure_ascii=False,
        )
        response = await self._provider.generate_json(
            system_instruction=_TURN_SYSTEM_INSTRUCTION,
            prompt=prompt,
            json_schema=ShopperTurnDecision.model_json_schema(),
            temperature=self._temperature,
            max_output_tokens=900,
        )
        decision = ShopperTurnDecision.model_validate(response.data)

        # Enforce chat-widget-safe length while preserving natural text.
        if len(decision.message) > _MAX_RHAENA_MESSAGE_CHARS:
            decision = decision.model_copy(
                update={"message": decision.message[:_MAX_RHAENA_MESSAGE_CHARS].rstrip()}
            )

        rejected = list(state.rejected_products)
        for item in decision.newly_rejected_products:
            if item and item not in rejected:
                rejected.append(item)

        updated_state = ShopperState(
            shopping_objective=decision.updated_objective or state.shopping_objective,
            preferences=decision.updated_preferences,
            budget_inr=decision.updated_budget_inr,
            trust=decision.trust,
            patience=decision.patience,
            frustration=decision.frustration,
            satisfaction=decision.satisfaction,
            shown_products=list(state.shown_products),
            rejected_products=rejected,
            internal_notes=decision.notes,
        )
        return decision, updated_state

    async def rate_experience(
        self,
        *,
        persona: Persona,
        final_state: ShopperState,
        transcript: list[TurnRecord],
        termination_reason: TerminationReason,
    ) -> ShopperRating:
        prompt = json.dumps(
            {
                "persona": persona.model_dump(mode="json"),
                "final_state": final_state.model_dump(mode="json"),
                "termination_reason": termination_reason.value,
                "full_transcript": _format_transcript(transcript),
                "instruction": (
                    "Give your honest first-person experience rating from 1.0 to 10.0."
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
