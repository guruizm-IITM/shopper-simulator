"""Independent Evaluation Analyst (separate prompt/session; never alters shopper score)."""

from __future__ import annotations

import json

from simulator.llm import LLMProvider
from simulator.personas import Persona
from simulator.state import AnalystDiagnosis, TerminationReason, TurnRecord

_ANALYST_SYSTEM_INSTRUCTION = """\
You are an independent conversation analyst reviewing a completed chat between
a simulated jewellery shopper and Rhaena (AI shopping companion for Rhanyera).

IMPORTANT RULES:
1. You do NOT assign, modify, or recommend a numerical score. The shopper's
   experience rating is owned solely by the shopper.
2. Evaluate from the perspective of a human-like shopping companion—NOT a rigid
   deterministic bot. Do NOT penalize warmth, playful humour, light banter, or
   concise natural replies.
3. A minor slip followed by warm, sensible recovery should be noted fairly as
   recovered rather than flagged as a severe failure.
4. Note what Rhanyera sells: jewellery sets (Temple Jewellery, Fashion Jewellery,
   American Diamond / AD / CZ). Standalone earrings and rings are not sold.
   Rhaena should not invent product attributes or promise undocumented policy
   exceptions.
5. Check carefully for these exact categories (only include genuine findings
   supported by the transcript—do NOT invent issues):
   - context_retention_problems
   - irrelevant_recommendations
   - repetitive_responses
   - unsupported_claims
   - poor_clarification_behaviour
   - robotic_responses
   - changing_requirements_handling
   - frustration_and_abandonment
6. Also highlight genuine positives (warmth, wit, empathy, graceful recovery,
   honest transparency, relevant recommendations).

Return strictly valid JSON matching the requested schema.
"""


class EvaluationAnalyst:
    """Runs an independent diagnostic pass over a completed transcript."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        temperature: float = 0.2,
    ) -> None:
        self._provider = provider
        self._temperature = temperature

    async def analyze(
        self,
        *,
        persona: Persona,
        transcript: list[TurnRecord],
        termination_reason: TerminationReason,
        api_errors: list[str],
    ) -> AnalystDiagnosis:
        prompt = json.dumps(
            {
                "persona": {
                    "id": persona.id,
                    "name": persona.name,
                    "summary": persona.summary,
                    "shopping_objective": persona.shopping_objective,
                    "initial_preferences": persona.initial_preferences,
                    "initial_budget_inr": persona.initial_budget_inr,
                },
                "termination_reason": termination_reason.value,
                "api_errors": api_errors,
                "transcript": [
                    {
                        "turn": turn.turn_number,
                        "customer": turn.customer_message,
                        "rhaena": turn.rhaena_response,
                        "product_cards": [
                            card.model_dump(mode="json") for card in turn.product_cards
                        ],
                        "http_status": turn.http_status,
                        "latency_ms": turn.latency_ms,
                        "api_error": turn.api_error,
                    }
                    for turn in transcript
                ],
                "instruction": (
                    "Diagnose genuine strengths and weaknesses in Rhaena's "
                    "conversational performance across this transcript."
                ),
            },
            ensure_ascii=False,
        )
        response = await self._provider.generate_json(
            system_instruction=_ANALYST_SYSTEM_INSTRUCTION,
            prompt=prompt,
            json_schema=AnalystDiagnosis.model_json_schema(),
            temperature=self._temperature,
            max_output_tokens=1200,
        )
        return AnalystDiagnosis.model_validate(response.data)
