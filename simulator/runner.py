"""Conversation runner coordinating ShopperAgent, RhaenaApiClient, and Analyst."""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import ValidationError

from simulator.analyst import EvaluationAnalyst
from simulator.api_client import RhaenaApiClient
from simulator.llm import LLMError, QuotaExhaustedError, RateLimitError
from simulator.personas import Persona
from simulator.shopper import ShopperAgent
from simulator.state import (
    EVALUATOR_REVISION,
    PROMPT_REVISION,
    ShopperState,
    SimulationResult,
    TerminationReason,
    TurnRecord,
)

logger = logging.getLogger(__name__)

_PURCHASE_INTENT_RE = re.compile(
    r"\b("
    r"(?:add|put)\s+(?:it|this|that|one|them|the\s+\w+(?:\s+\w+){0,4})\s+(?:to|in(?:to)?)\s+(?:my\s+|the\s+)?(?:cart|bag)\b"
    r"|get\s+(?:it|this|that|one|them|the\s+\w+(?:\s+\w+){0,4})\s+in(?:to)?\s+(?:my\s+|the\s+)?(?:cart|bag)\b"
    r"|add\s+to\s+(?:my\s+|the\s+)?(?:cart|bag)\b"
    r"|check\s*out"
    r"|buy\s+(?:it|this|that|one|now)"
    r"|place\s+(?:an?|the|my)\s+order"
    r"|complete\s+(?:the|my)\s+purchase"
    r"|order\s+(?:it|this|that|now)"
    r"|purchase\s+(?:it|this|that|now)"
    r"|proceed\s+to\s+(?:checkout|payment)"
    r"|i['’]?m\s+sold"
    r"|i(?:['’]m|\s+am)\s+(?:ready|about)\s+to\s+(?:buy|order|purchase|pay\b(?!\s+attention\b)|check\s*out|proceed|finali[sz]e)\b"
    r"|i(?:['’]ll|\s+will)\s+(?:buy|order|purchase|reserve)\b"
    r"|i(?:['’]ll|\s+will)\s+pay\b(?!\s+(?:attention|heed|tribute|mind|a\s+visit)\b)"
    r"|i(?:['’]ll|\s+will)\s+go\s+(?:with|for)\s+(?:it|this|that|one|them|the\s+\w+)\b"
    r"|i(?:['’]ll|\s+will)\s+(?:take|get|have)\s+(?:it|this|that|one|them|the\s+\w+|(?:two|three|four|five|\d+)\s+\w+)(?!\s+(?:from\s+here|easy)\b)\b"
    r"|i(?:['’]d|\s+would)\s+(?:like|love)\s+(?:to\s+(?:buy|order|purchase|reserve|get|take|check\s*out|pay\b(?!\s+attention\b)|make\s+(?:a\s+|the\s+)?payment\b|put\s+(?:an?|the|my)\s+order\s+through\b|have\s+(?:it|this|that|one|them|the\s+\w+|(?:two|three|four|five|\d+)\s+\w+)\b)|(?:it|this|that|one|them|the\s+\w+)\b)"
    r"|i\s+want\s+to\s+(?:buy|order|purchase|reserve|get|take|check\s*out|pay\b(?!\s+attention\b)|make\s+(?:a\s+|the\s+)?payment\b|put\s+(?:an?|the|my)\s+order\s+through\b)"
    r"|i\s+want\s+(?:it|this|that|one|the\s+\w+)\b"
    r"|i\s+(?:choose|pick)\s+(?:it|this|that|one|them|the\s+\w+)\b"
    r"|i(?:['’]ve|\s+have)\s+(?:decided\s+on|chosen|picked)\s+(?!not\b)(?:it|this|that|one|them|the\s+\w+)\b"
    r"|go\s+ahead\s+and\s+(?:order|buy|purchase|book|reserve|add|place)\b"
    r"|let['’]?s\s+(?:go\s+(?:with|for)\s+(?:it|this|that|one|them|the\s+\w+)\b|buy|order|purchase|reserve|get|take|add|finali[sz]e)"
    r"|(?:please\s+)?(?:confirm|finali[sz]e)\s+(?:my|the|this)\s+order\b"
    r"|(?:please\s+)?(?:reserve|hold|book)\s+(?:it|this|that|one|the\b)"
    r"|hold\s+on\s+to\s+(?:it|this|that|one|the\s+\w+(?:\s+\w+){0,4})\b"
    r"|put\s+(?:it|this|that|one|the\s+\w+(?:\s+\w+){0,4})\s+on\s+hold\b"
    r"|(?:how|where)\s+(?:do|can)\s+i\s+(?:pay|buy|order|purchase|check\s*out|make\s+(?:a\s+|the\s+)?payment)\b"
    r"|can\s+i\s+(?:pay|buy|order|purchase|check\s*out|make\s+(?:a\s+|the\s+)?payment)\b"
    r")\b",
    re.IGNORECASE,
)

# Clause boundaries isolate refusal/negation checks so a refusal in one clause
# does not suppress an independent purchase request in another clause.
_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;,—]+|\b(?:but|however|instead|though|although)\b",
    re.IGNORECASE,
)

# Negation/refusal markers within the same clause preceding a purchase match.
_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:"
    r"not|never|no\s+(?:longer|way|chance|plans?|intention|desire|interest)"
    r"|don['’]?t|doesn['’]?t|didn['’]?t|won['’]?t|can['’]?t|cannot|couldn['’]?t"
    r"|wouldn['’]?t|shouldn['’]?t"
    r"|isn['’]?t|aren['’]?t|wasn['’]?t|weren['’]?t"
    r"|haven['’]?t|hasn['’]?t|hadn['’]?t"
    r"|can\s+not|will\s+not|do\s+not|does\s+not|did\s+not|could\s+not|would\s+not|should\s+not"
    r"|is\s+not|are\s+not|was\s+not|were\s+not|have\s+not|has\s+not|had\s+not"
    r")\b",
    re.IGNORECASE,
)

_SUBSTANTIVE_MESSAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Any question mark signals an open question waiting for a reply.
    re.compile(r"\?"),
    # Direct requests or inquiries phrased without a question mark.
    re.compile(
        r"\b("
        r"can\s+you|could\s+you|would\s+you|will\s+you"
        r"|please\s+(?:send|show|share|check|tell|help|confirm|add|find|give|reserve|hold|book)"
        r"|show\s+me|tell\s+me|send\s+me|let\s+me\s+know"
        r"|check\s+(?:if|whether)|confirm\s+(?:if|whether)"
        r"|do\s+you\s+have|(?<!this\s)(?<!that\s)\bis\s+it|is\s+there|are\s+there"
        r"|what\s+about|how\s+about"
        r")\b",
        re.IGNORECASE,
    ),
    # Unresolved concerns.
    re.compile(
        r"\b("
        r"still\s+(?:not\s+sure|unsure)"
        r"|don['’]?t\s+know\s+if|do\s+not\s+know\s+if"
        r"|not\s+sure\s+if|not\s+clear"
        r"|didn['’]?t\s+answer|did\s+not\s+answer"
        r"|haven['’]?t\s+answered|have\s+not\s+answered"
        r"|before\s+i\s+decide|before\s+deciding"
        r")\b",
        re.IGNORECASE,
    ),
)

_CLOSING_EMOJI_RE = re.compile(
    r"(?:[:;=][-']?[)(DPp]|<3|[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]+)"
)

_GOODBYE_PHRASE = (
    r"(?:"
    r"no(?:\s+worries)?,?\s*thanks?"
    r"|no\s+thank\s+you"
    r"|thanks?(?:\s+(?:so\s+much|a\s+lot|again|for\s+(?:your\s+)?(?:help|everything|time|chatting)))?"
    r"|thank\s+you(?:\s+(?:so\s+much|very\s+much|again|for\s+(?:your\s+)?(?:help|everything|time|chatting)))?"
    r"|appreciate\s+(?:it|your\s+help)"
    r"|(?:good\s*)?bye(?:\s+for\s+now)?"
    r"|see\s+you(?:\s+(?:later|soon))?"
    r"|talk\s+(?:to\s+you\s+)?later"
    r"|take\s+care"
    r"|have\s+a\s+(?:good|great|nice|lovely|wonderful)\s+(?:day|evening|night|one|rest\s+of\s+(?:your\s+)?day)"
    r"|cheers"
    r"|that['’]?s\s+(?:all|it|everything)(?:\s+for\s+now)?"
    r"|this\s+is\s+it(?:\s+for\s+now)?"
    r"|that\s+is\s+(?:all|it|everything)(?:\s+for\s+now)?"
    r"|nothing\s+else(?:\s+(?:for\s+now|today))?"
    r"|i['’]?m\s+(?:all\s+set|good|done)"
    r"|all\s+set"
    r"|i['’]?ll\s+(?:get\s+back\s+to\s+you|take\s+a\s+look)"
    r"|ok(?:ay)?|alright|great|awesome|perfect|got\s+it|sounds\s+good|lovely|cool"
    r")"
)
_SOCIAL_GOODBYE_RE = re.compile(
    rf"^\s*{_GOODBYE_PHRASE}(?:[\s,!.—-]+{_GOODBYE_PHRASE})*[\s,!.—-]*$",
    re.IGNORECASE,
)
_GOODBYE_CORE_RE = re.compile(
    r"\b(?:no,?\s*thanks?|no\s+thank\s+you|thanks?|thank\s+you|appreciate|(?:good\s*)?bye|see\s+you|take\s+care|have\s+a\s+(?:good|great|nice|lovely|wonderful)|cheers|talk\s+(?:to\s+you\s+)?later|for\s+now)\b",
    re.IGNORECASE,
)

_VALID_TERMINATION_REASONS: dict[str, frozenset[TerminationReason]] = {
    "end_satisfied": frozenset({TerminationReason.GOAL_ACHIEVED}),
    "end_natural": frozenset({TerminationReason.NATURAL_END}),
    "abandon": frozenset(
        {
            TerminationReason.ABANDONED_FRUSTRATED,
            TerminationReason.ABANDONED_NO_MATCH,
            TerminationReason.ABANDONED_API_ERROR,
        }
    ),
}

_DEFAULT_TERMINATION_REASONS: dict[str, TerminationReason] = {
    "end_satisfied": TerminationReason.GOAL_ACHIEVED,
    "end_natural": TerminationReason.NATURAL_END,
    "abandon": TerminationReason.ABANDONED_FRUSTRATED,
}


def _clause_prefix(text: str, start: int) -> str:
    """Return the portion of the current clause immediately preceding `start`."""
    prefix = text[:start]
    last_boundary = 0
    for boundary in _CLAUSE_SPLIT_RE.finditer(prefix):
        last_boundary = boundary.end()
    return prefix[last_boundary:]


def _has_purchase_intent(text: str) -> bool:
    """Return True if any purchase/cart/payment match is not negated within its clause."""
    for match in _PURCHASE_INTENT_RE.finditer(text):
        if not _CLAUSE_NEGATION_RE.search(_clause_prefix(text, match.start())):
            return True
    return False


def _looks_like_substantive_message(message: str) -> bool:
    """Return True if a customer message contains a question, request, purchase attempt, or unresolved concern."""
    text = message.strip()
    if not text:
        return False
    return _has_purchase_intent(text) or any(
        pattern.search(text) for pattern in _SUBSTANTIVE_MESSAGE_PATTERNS
    )


def _is_clear_social_goodbye(message: str) -> bool:
    """Return True for a brief closing/thank-you/goodbye with no substantive ask."""
    text = message.strip()
    if not text or _looks_like_substantive_message(text):
        return False
    cleaned = _CLOSING_EMOJI_RE.sub(" ", text).strip()
    if not cleaned:
        return False
    return bool(_SOCIAL_GOODBYE_RE.match(cleaned) and _GOODBYE_CORE_RE.search(cleaned))


def _message_needs_shopper_followup(
    *,
    message: str,
    action: str,
    expects_reply: bool,
) -> bool:
    """Determine whether the shopper must see Rhaena's reply before ending."""
    if not message.strip():
        return False
    if _looks_like_substantive_message(message):
        return True
    if _is_clear_social_goodbye(message):
        return False
    if action == "abandon":
        # Allow parting complaints to end immediately; substantive asks are caught above.
        return False
    return expects_reply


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
        evaluator_revision: str = EVALUATOR_REVISION,
        prompt_revision: str = PROMPT_REVISION,
    ) -> None:
        self._shopper = shopper
        self._analyst = analyst
        self._api_client = api_client
        self._rhaena_base_url = rhaena_base_url
        self._simulator_model = simulator_model
        self._max_turns = max_turns
        self._is_mock = is_mock
        self._evaluator_revision = evaluator_revision
        self._prompt_revision = prompt_revision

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
        termination_normalization_note: str | None = None
        simulation_error: str | None = None
        quota_stopped = False
        shopper_failed = False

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
                termination_normalization_note = None
                simulation_error = f"Turn {turn_number}: {error}"
                quota_stopped = True
                break
            except (LLMError, ValidationError) as error:
                logger.warning("Shopper turn %d failed: %s", turn_number, error)
                termination_reason = TerminationReason.SIMULATOR_ERROR
                termination_normalization_note = None
                simulation_error = f"Turn {turn_number}: {error}"
                shopper_failed = True
                break

            # `next_state` reflects the shopper's genuine reaction to the
            # previous turn's Rhaena reply (when one exists).
            if transcript:
                transcript[-1].shopper_state_after = next_state.model_copy(deep=True)

            state = next_state
            state_at_send = next_state.model_copy(deep=True)
            message = decision.message.strip()

            if decision.action != "continue":
                if not message:
                    (
                        termination_reason,
                        termination_normalization_note,
                    ) = _normalize_termination_reason(
                        decision.action,
                        decision.termination_reason,
                    )
                    break

                needs_followup = _message_needs_shopper_followup(
                    message=message,
                    action=decision.action,
                    expects_reply=decision.expects_reply,
                )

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
                        shopper_state_at_send=state_at_send,
                        shopper_state_after=None,
                    )
                )

                if not needs_followup:
                    # Simple goodbye / closing / parting complaint needs no further turn.
                    (
                        termination_reason,
                        termination_normalization_note,
                    ) = _normalize_termination_reason(
                        decision.action,
                        decision.termination_reason,
                    )
                    break

                if turn_number >= max_turns:
                    # Turn limit prevented the shopper from seeing/reacting to
                    # Rhaena's reply on a substantive message, so do not record
                    # a premature pre-reply outcome such as goal_achieved.
                    termination_reason = TerminationReason.MAX_TURNS_REACHED
                    termination_normalization_note = None
                    break

                # Defer termination so the shopper can react to Rhaena's reply.
                continue

            if not message:
                termination_reason = TerminationReason.NATURAL_END
                termination_normalization_note = None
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
                    shopper_state_at_send=state_at_send,
                    shopper_state_after=None,
                )
            )

        # Shopper owns the rating (independent of Analyst).
        # Do not pass termination_reason or pre-reply numeric self-metrics as anchors.
        shopper_rating = None
        if transcript and not quota_stopped and not shopper_failed:
            try:
                shopper_rating = await self._shopper.rate_experience(
                    persona=persona,
                    final_state=state,
                    transcript=transcript,
                )
            except (QuotaExhaustedError, RateLimitError, LLMError, ValidationError) as error:
                logger.warning("Shopper rating could not be completed: %s", error)
                simulation_error = simulation_error or f"Rating: {error}"
                if isinstance(error, (QuotaExhaustedError, RateLimitError)):
                    quota_stopped = True

        # Analyst runs separately and never modifies shopper_rating.
        analyst_diagnosis = None
        analyst_error = None
        if transcript and not quota_stopped and not shopper_failed:
            try:
                analyst_diagnosis = await self._analyst.analyze(
                    persona=persona,
                    transcript=transcript,
                    termination_reason=termination_reason,
                    api_errors=api_errors,
                )
            except (LLMError, ValueError) as error:
                logger.warning("Analyst diagnosis failed: %s", error)
                analyst_error = str(error)

        total_latency = round(sum(latencies), 1)
        avg_latency = round(total_latency / len(latencies), 1) if latencies else 0.0

        return SimulationResult(
            run_id=run_id,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            is_mock=self._is_mock,
            evaluator_revision=self._evaluator_revision,
            prompt_revision=self._prompt_revision,
            persona_id=persona.id,
            persona_name=persona.name,
            repetition_index=repetition_index,
            rhaena_base_url=self._rhaena_base_url,
            simulator_model=self._simulator_model,
            conversation_id=conversation_id,
            termination_reason=termination_reason,
            termination_normalization_note=termination_normalization_note,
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
            simulation_error=simulation_error,
        )


def _normalize_termination_reason(
    action: str,
    requested: TerminationReason | None,
) -> tuple[TerminationReason, str | None]:
    if action not in _VALID_TERMINATION_REASONS:
        raise ValueError(f"Cannot resolve termination reason for non-terminal action {action!r}.")

    valid = _VALID_TERMINATION_REASONS[action]
    if requested is None:
        return _DEFAULT_TERMINATION_REASONS[action], None
    if requested in valid:
        return requested, None

    fallback = _DEFAULT_TERMINATION_REASONS[action]
    note = (
        f"Normalised incompatible action/termination combination "
        f"({action!r}, {requested.value!r}) to {fallback.value!r}."
    )
    logger.warning("%s", note)
    return fallback, note


def _resolve_termination_reason(
    action: str,
    requested: TerminationReason | None,
) -> TerminationReason:
    reason, _ = _normalize_termination_reason(action, requested)
    return reason
