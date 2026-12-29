"""Independent Evaluation Analyst (separate prompt/session; never alters shopper score)."""

from __future__ import annotations

import json
import re

from simulator.llm import LLMProvider
from simulator.personas import Persona
from simulator.state import AnalystDiagnosis, AnalystFinding, TerminationReason, TurnRecord

_SEVERITY_RANK: dict[str, int] = {"low": 1, "medium": 2, "high": 3}

# Overlapping category groups ordered from most-specific primary category to broader fallback.
_OVERLAP_GROUPS: tuple[tuple[str, ...], ...] = (
    ("lost_budget_or_preferences", "context_retention_problems"),
    ("overconfident_product_claims", "unsupported_claims"),
    ("purchase_assistance_and_next_steps", "unresolved_purchase_intent"),
    ("non_actionable_recommendations", "irrelevant_recommendations"),
)

_PRIMARY_GROUP_INFO: dict[str, tuple[int, int]] = {
    cat: (group_idx, priority)
    for group_idx, group in enumerate(_OVERLAP_GROUPS)
    for priority, cat in enumerate(group)
}

_ANALYST_SYSTEM_INSTRUCTION = """\
You are an independent conversation analyst reviewing a completed chat between
a simulated jewellery shopper and Rhaena (AI shopping companion for Rhanyera).

IMPORTANT RULES:
1. You do NOT assign, modify, or recommend a numerical score. The shopper's
   experience rating is owned solely by the shopper. You have no access to the
   shopper's rating, private thoughts, or internal state.
2. Evaluate from the perspective of a human-like shopping companion—NOT a rigid
   deterministic bot. Do NOT penalize warmth, playful humour, light banter, or
   concise natural replies.
3. This is NOT a fault-finding checklist. Only report genuine findings that are
   directly supported by the transcript. An empty "findings" list is completely
   appropriate when no real issue occurred.
4. Tie every finding to specific turn numbers ("turn_numbers") and quote or cite
   concrete transcript content in "evidence" whenever applicable.
5. Nuanced recovery: recognise warm, sensible recovery clearly, but do NOT let a
   pleasant recovery automatically erase the real consequences of an earlier
   issue (such as lost preferences, unsupported claims, or wasted turns).
6. Note what Rhanyera sells: jewellery sets (Temple Jewellery, Fashion Jewellery,
   American Diamond / AD / CZ). Standalone earrings and rings are not sold.
   Rhaena should not invent product attributes, overpromise quality/appearance,
   or promise undocumented policy exceptions.
7. Watch for genuine issues across these exact categories, assigning ONE primary
   category per underlying event (do NOT duplicate the same event across
   overlapping categories):
   - context_retention_problems (forgotten conversational context other than explicit budget or stated product preferences)
   - lost_budget_or_preferences (explicitly forgetting or overriding budget or stated product preferences; preferred over context_retention_problems for the same event)
   - irrelevant_recommendations
   - non_actionable_recommendations (relevant suggestions without useful next steps, product links/details, or guidance when the shopper wants to act)
   - repetitive_responses
   - unsupported_claims (attributes, policies, or collection generalizations presented as facts for a specific listing without support in the transcript/cards)
   - overconfident_product_claims (strong assurances about product appearance in person, quality, durability, or performance beyond available listing facts; preferred over unsupported_claims for the same event)
   - poor_clarification_behaviour
   - robotic_responses
   - changing_requirements_handling
   - purchase_assistance_and_next_steps (buying, cart/checkout limitations communicated poorly or without useful next steps; preferred over unresolved_purchase_intent when describing the same interaction)
   - unresolved_purchase_intent (customer expressed clear intent to buy or add to cart that ended without resolution or actionable handoff, when not already covered by purchase_assistance_and_next_steps)
   - frustration_and_abandonment
8. Distinguish transparent capability limitations from poor handling:
   - Do NOT penalise or flag Rhaena merely for honestly stating that a capability
     or item is unavailable (e.g., cannot add to cart/checkout in chat, does not
     sell standalone earrings/rings, missing listing-level details).
   - A reasonable limitation handled transparently WITH a useful next step or
     helpful alternative belongs in "positive_highlights", NOT "findings".
   - Flag a limitation in "findings" only when it is communicated poorly,
     inaccurately, repetitively, or leaves the customer without useful
     assistance or next steps.
9. Also highlight genuine positives when supported by the transcript, such as:
   - useful shopping assistance
   - accurate uncertainty (honestly stating what is not known/listed)
   - appropriate boundaries and helpful handoffs
   - relevant recommendations
   - successful preference and budget retention
   - genuine purchase progress or clear next steps
   - natural, warm, and effective recovery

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
                    "conversational and shopping performance across this "
                    "transcript, tying every finding to specific turn numbers "
                    "and transcript evidence."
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
        diagnosis = AnalystDiagnosis.model_validate(response.data)
        _validate_finding_turns(diagnosis.findings, transcript)
        deduped = _deduplicate_findings(diagnosis.findings)
        if len(deduped) != len(diagnosis.findings):
            diagnosis = diagnosis.model_copy(update={"findings": deduped})
        return diagnosis


_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


_NEGATION_CONTRACTIONS: dict[str, str] = {
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "can't": "cannot",
    "couldn't": "could not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "won't": "will not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
}


def _normalize_text(text: str) -> str:
    lowered = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    return " ".join(lowered.strip().split())


def _normalize_negations(text: str) -> str:
    normalized = _normalize_text(text)
    normalized = re.sub(r"\bcan\s+not\b", "cannot", normalized)
    parts: list[str] = []
    for raw in normalized.split():
        leading = ""
        trailing = ""
        word = raw
        while word and word[0] in ".,!?;:\"'()[]{}₹$-—":
            leading += word[0]
            word = word[1:]
        while word and word[-1] in ".,!?;:\"'()[]{}₹$-—":
            trailing = word[-1] + trailing
            word = word[:-1]
        expanded = _NEGATION_CONTRACTIONS.get(word, word)
        parts.append(f"{leading}{expanded}{trailing}")
    return " ".join(parts)


def _content_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in _normalize_negations(text).split():
        cleaned = raw.strip(".,!?;:\"'()[]{}₹$-—")
        if cleaned and cleaned not in _STOPWORDS and (len(cleaned) > 1 or cleaned.isdigit()):
            tokens.add(cleaned)
    return tokens


def _evidence_matches(a: str, b: str) -> bool:
    """Require strict normalized equality so substring snippets never cause false merges."""
    norm_a = _normalize_text(a)
    norm_b = _normalize_text(b)
    return bool(norm_a and norm_b and norm_a == norm_b)


def _notes_describe_same_issue(a: str, b: str) -> bool:
    """Return True only for identical notes or equivalent normalized content tokens.

    Negation contractions and curly apostrophes are normalized first while
    negation words remain outside _STOPWORDS, so equality of content tokens
    preserves negation polarity and prevents changed/added-noun false merges.
    """
    norm_a = _normalize_negations(a)
    norm_b = _normalize_negations(b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    tokens_a = _content_tokens(a)
    tokens_b = _content_tokens(b)
    if not tokens_a or not tokens_b:
        return False
    return tokens_a == tokens_b


def _validate_finding_turns(
    findings: list[AnalystFinding],
    transcript: list[TurnRecord],
) -> None:
    valid_turns = {turn.turn_number for turn in transcript}
    for finding in findings:
        invalid = [turn for turn in finding.turn_numbers if turn not in valid_turns]
        if invalid:
            raise ValueError(
                f"Analyst finding '{finding.category}' references nonexistent turn "
                f"number(s): {invalid}. Valid turns: {sorted(valid_turns)}."
            )


def _deduplicate_findings(findings: list[AnalystFinding]) -> list[AnalystFinding]:
    """Collapse genuine duplicates conservatively without losing distinct findings."""
    kept: list[AnalystFinding] = []
    for candidate in findings:
        merged = False
        for idx, existing in enumerate(kept):
            if existing.turn_numbers and candidate.turn_numbers:
                if not (set(existing.turn_numbers) & set(candidate.turn_numbers)):
                    continue
            elif existing.turn_numbers != candidate.turn_numbers:
                # Never merge an overall finding ([]) with a turn-specific finding.
                continue

            # Evidence agreement alone must NEVER merge materially different notes.
            same_evidence = _evidence_matches(existing.evidence, candidate.evidence)
            same_issue = _notes_describe_same_issue(existing.note, candidate.note)
            if not (same_evidence and same_issue):
                continue

            merged_turns = sorted(set(existing.turn_numbers) | set(candidate.turn_numbers))

            if existing.category == candidate.category:
                winner = (
                    candidate
                    if _SEVERITY_RANK[candidate.severity] > _SEVERITY_RANK[existing.severity]
                    else existing
                )
                kept[idx] = winner.model_copy(update={"turn_numbers": merged_turns})
                merged = True
                break

            existing_group = _PRIMARY_GROUP_INFO.get(existing.category)
            candidate_group = _PRIMARY_GROUP_INFO.get(candidate.category)
            if (
                existing_group is not None
                and candidate_group is not None
                and existing_group[0] == candidate_group[0]
            ):
                # Same underlying event in an overlapping category pair: keep primary category
                # (breaking ties by higher severity) and preserve justified turn references.
                cand_better = candidate_group[1] < existing_group[1] or (
                    candidate_group[1] == existing_group[1]
                    and _SEVERITY_RANK[candidate.severity] > _SEVERITY_RANK[existing.severity]
                )
                winner = candidate if cand_better else existing
                kept[idx] = winner.model_copy(update={"turn_numbers": merged_turns})
                merged = True
                break
        if not merged:
            kept.append(candidate)
    return kept
