"""Conversation runner coordinating ShopperAgent, RhaenaApiClient, and Analyst."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from uuid import uuid4

from simulator.analyst import EvaluationAnalyst
from simulator.api_client import RhaenaApiClient
from simulator.llm import LLMError, QuotaExhaustedError, RateLimitError
from simulator.personas import Persona
from simulator.shopper import ShopperAgent
from simulator.state import (
    ShopperState,
    SimulationResult,
    TerminationReason,
    TurnRecord,
)

logger = logging.getLogger(__name__)


class ConversationRunner:
    def __init__(
        self,
        *,
        shopper: ShopperAgent,
        analyst: EvaluationAnalyst,
        api_client: RhaenaApiClient,
        rhaena_base_url: str,
        simulator_model: str,
        max_turns: int = 10,
        is_mock: bool = False,
    ) -> None:
        self._shopper = shopper
        self._analyst = analyst
        self._api_client = api_client
        self._rhaena_base_url = rhaena_base_url
        self._simulator_model = simulator_model
        self._max_turns = max_turns
        self._is_mock = is_mock

    async def run_conversation(
        self,
        *,
        persona: Persona,
        repetition_index: int = 1,
    ) -> SimulationResult:
        run_id = f"{persona.id}_r{repetition_index}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:6]}"
        started_at = datetime.now(UTC)
        state = ShopperState(
            shopping_objective=persona.shopping_objective,
            preferences=list(persona.initial_preferences),
            budget_inr=persona.initial_budget_inr,
            trust=persona.initial_trust,
            patience=persona.initial_patience,
            frustration=0.0,
            satisfaction=0.5,
        )
        max_turns = (
            min(self._max_turns, persona.max_turns_hint)
            if persona.max_turns_hint is not None
            else self._max_turns
        )

        transcript: list[TurnRecord] = []
        api_errors: list[str] = []
        latencies: list[float] = []
        conversation_id: str | None = None
        termination_reason = TerminationReason.MAX_TURNS_REACHED
        quota_stopped = False

        for turn_number in range(1, max_turns + 1):
            try:
                decision, next_state = await self._shopper.next_turn(
                    persona=persona,
                    state=state,
                    transcript=transcript,
                    turn_number=turn_number,
                    max_turns=max_turns,
                )
            except (QuotaExhaustedError, RateLimitError) as error:
                logger.warning("LLM quota/rate limit stopped turn %d: %s", turn_number, error)
                termination_reason = TerminationReason.QUOTA_INTERRUPTED
                quota_stopped = True
                break

            state = next_state
            message = decision.message.strip()

            if decision.action != "continue":
                termination_reason = _resolve_termination_reason(
                    decision.action,
                    decision.termination_reason,
                )
                if message:
                    # Send final closing message so Rhaena sees a realistic ending.
                    reply = await self._api_client.send_message(
                        message=message,
                        conversation_id=conversation_id,
                    )
                    latencies.append(reply.latency_ms)
                    if reply.ok:
                        conversation_id = reply.conversation_id or conversation_id
                        state.record_shown_products(list(reply.product_cards))
                    elif reply.error:
                        api_errors.append(f"Turn {turn_number}: {reply.error}")
                    transcript.append(
                        TurnRecord(
                            turn_number=turn_number,
                            customer_message=message,
                            rhaena_response=reply.response_text,
                            product_cards=list(reply.product_cards),
                            http_status=reply.http_status,
                            latency_ms=reply.latency_ms,
                            api_error=reply.error,
                            shopper_thought=decision.internal_thought,
                            shopper_state_after=state.model_copy(deep=True),
                        )
                    )
                break

            if not message:
                termination_reason = TerminationReason.NATURAL_END
                break

            reply = await self._api_client.send_message(
                message=message,
                conversation_id=conversation_id,
            )
            latencies.append(reply.latency_ms)
            if reply.ok:
                conversation_id = reply.conversation_id or conversation_id
                state.record_shown_products(list(reply.product_cards))
            elif reply.error:
                api_errors.append(f"Turn {turn_number}: {reply.error}")

            transcript.append(
                TurnRecord(
                    turn_number=turn_number,
                    customer_message=message,
                    rhaena_response=reply.response_text,
                    product_cards=list(reply.product_cards),
                    http_status=reply.http_status,
                    latency_ms=reply.latency_ms,
                    api_error=reply.error,
                    shopper_thought=decision.internal_thought,
                    shopper_state_after=state.model_copy(deep=True),
                )
            )

        # Shopper owns the rating (independent of Analyst).
        shopper_rating = None
        if transcript and not quota_stopped:
            try:
                shopper_rating = await self._shopper.rate_experience(
                    persona=persona,
                    final_state=state,
                    transcript=transcript,
                    termination_reason=termination_reason,
                )
            except (QuotaExhaustedError, RateLimitError, LLMError) as error:
                logger.warning("Shopper rating could not be completed: %s", error)
                if isinstance(error, (QuotaExhaustedError, RateLimitError)):
                    quota_stopped = True

        # Analyst runs separately and never modifies shopper_rating.
        analyst_diagnosis = None
        analyst_error = None
        if transcript and not quota_stopped:
            try:
                analyst_diagnosis = await self._analyst.analyze(
                    persona=persona,
                    transcript=transcript,
                    termination_reason=termination_reason,
                    api_errors=api_errors,
                )
            except LLMError as error:
                logger.warning("Analyst diagnosis failed: %s", error)
                analyst_error = str(error)

        total_latency = round(sum(latencies), 1)
        avg_latency = round(total_latency / len(latencies), 1) if latencies else 0.0

        return SimulationResult(
            run_id=run_id,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            is_mock=self._is_mock,
            persona_id=persona.id,
            persona_name=persona.name,
            repetition_index=repetition_index,
            rhaena_base_url=self._rhaena_base_url,
            simulator_model=self._simulator_model,
            conversation_id=conversation_id,
            termination_reason=termination_reason,
            total_turns=len(transcript),
            api_errors=api_errors,
            total_latency_ms=total_latency,
            average_latency_ms=avg_latency,
            products_shown=list(state.shown_products),
            final_shopper_state=state,
            transcript=transcript,
            shopper_rating=shopper_rating,
            analyst_diagnosis=analyst_diagnosis,
            analyst_error=analyst_error,
        )


def _resolve_termination_reason(
    action: str,
    requested: TerminationReason | None,
) -> TerminationReason:
    if requested is not None:
        return requested
    if action == "end_satisfied":
        return TerminationReason.GOAL_ACHIEVED
    if action == "abandon":
        return TerminationReason.ABANDONED_FRUSTRATED
    return TerminationReason.NATURAL_END
