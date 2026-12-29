"""Shopper state, transcript records, rating, and analyst schemas."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EVALUATOR_REVISION = "p1.1"
PROMPT_REVISION = "p1.1"


class TerminationReason(str, Enum):
    GOAL_ACHIEVED = "goal_achieved"
    ABANDONED_FRUSTRATED = "abandoned_frustrated"
    ABANDONED_NO_MATCH = "abandoned_no_match"
    ABANDONED_API_ERROR = "abandoned_api_error"
    NATURAL_END = "natural_end"
    MAX_TURNS_REACHED = "max_turns_reached"
    QUOTA_INTERRUPTED = "quota_interrupted"
    SIMULATOR_ERROR = "simulator_error"


class ProductCardRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    title: str
    price_range: dict[str, Any] = Field(default_factory=dict)
    product_availability: bool | None = None
    image_url: str | None = None
    product_url: str | None = None
    variants: list[dict[str, Any]] = Field(default_factory=list)
    variants_complete: bool | None = None

    def short_summary(self) -> str:
        minimum = self.price_range.get("minimum", {})
        maximum = self.price_range.get("maximum", {})
        min_amt = minimum.get("amount")
        max_amt = maximum.get("amount")
        currency = minimum.get("currency_code") or maximum.get("currency_code") or ""
        if min_amt is not None and max_amt is not None and str(min_amt) != str(max_amt):
            price_text = f"{currency} {min_amt}–{max_amt}".strip()
        elif min_amt is not None:
            price_text = f"{currency} {min_amt}".strip()
        else:
            price_text = "price unknown"
        availability = (
            "available"
            if self.product_availability is True
            else "unavailable"
            if self.product_availability is False
            else "availability unknown"
        )
        return f"{self.title} ({price_text}, {availability})"


class ShopperState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shopping_objective: str
    preferences: list[str] = Field(default_factory=list)
    budget_inr: int | None = Field(default=None, ge=0)
    trust: float = Field(default=0.6, ge=0.0, le=1.0)
    patience: float = Field(default=0.75, ge=0.0, le=1.0)
    frustration: float = Field(default=0.0, ge=0.0, le=1.0)
    satisfaction: float = Field(default=0.5, ge=0.0, le=1.0)
    shown_products: list[str] = Field(default_factory=list)
    rejected_products: list[str] = Field(default_factory=list)
    internal_notes: str = ""

    def record_shown_products(self, cards: list[ProductCardRecord]) -> None:
        for card in cards:
            summary = card.short_summary()
            if summary not in self.shown_products:
                self.shown_products.append(summary)


class BudgetUpdate(BaseModel):
    """Explicit budget update semantics: unchanged, set, or clear."""

    model_config = ConfigDict(extra="forbid")

    operation: Literal["unchanged", "set", "clear"] = "unchanged"
    amount_inr: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_operation(self) -> BudgetUpdate:
        if self.operation == "set" and self.amount_inr is None:
            raise ValueError("budget_update.amount_inr is required when operation='set'.")
        if self.operation != "set" and self.amount_inr is not None:
            raise ValueError(
                f"budget_update.amount_inr must be omitted/null when operation={self.operation!r}."
            )
        return self


class PreferencesUpdate(BaseModel):
    """Explicit preference update semantics: unchanged, replace, or clear."""

    model_config = ConfigDict(extra="forbid")

    operation: Literal["unchanged", "replace", "clear"] = "unchanged"
    values: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_operation(self) -> PreferencesUpdate:
        non_empty = [item.strip() for item in self.values if item.strip()]
        if self.operation == "replace" and not non_empty:
            raise ValueError(
                "preferences_update.values must include at least one non-empty value "
                "when operation='replace'; use operation='clear' to clear preferences."
            )
        if self.operation != "replace" and self.values:
            raise ValueError(
                f"preferences_update.values must be empty when operation={self.operation!r}."
            )
        return self


class ObjectiveUpdate(BaseModel):
    """Explicit shopping objective update semantics: unchanged or replace."""

    model_config = ConfigDict(extra="forbid")

    operation: Literal["unchanged", "replace"] = "unchanged"
    value: str | None = None

    @model_validator(mode="after")
    def _validate_operation(self) -> ObjectiveUpdate:
        if self.operation == "replace" and (self.value is None or not self.value.strip()):
            raise ValueError(
                "objective_update.value must be non-empty when operation='replace'."
            )
        if self.operation == "unchanged" and self.value is not None:
            raise ValueError(
                "objective_update.value must be omitted/null when operation='unchanged'."
            )
        return self


class TurnRecord(BaseModel):
    turn_number: int = Field(ge=1)
    customer_message: str
    rhaena_response: str | None = None
    product_cards: list[ProductCardRecord] = Field(default_factory=list)
    http_status: int | None = None
    latency_ms: float | None = None
    api_error: str | None = None
    shopper_thought: str | None = None
    shopper_state_at_send: ShopperState | None = None
    shopper_state_after: ShopperState | None = None


class ShopperRating(BaseModel):
    """Independent first-person experience rating owned exclusively by the shopper."""

    rating: float = Field(ge=1.0, le=10.0)
    explanation: str = Field(min_length=1)
    would_continue_shopping: bool
    would_recommend_rhaena: bool
    main_reason: str = Field(min_length=1)


class AnalystFinding(BaseModel):
    category: Literal[
        "context_retention_problems",
        "lost_budget_or_preferences",
        "irrelevant_recommendations",
        "non_actionable_recommendations",
        "repetitive_responses",
        "unsupported_claims",
        "overconfident_product_claims",
        "poor_clarification_behaviour",
        "robotic_responses",
        "changing_requirements_handling",
        "purchase_assistance_and_next_steps",
        "unresolved_purchase_intent",
        "frustration_and_abandonment",
    ]
    severity: Literal["low", "medium", "high"]
    turn_numbers: list[int] = Field(default_factory=list)
    evidence: str = Field(min_length=1)
    note: str = Field(min_length=1)

    @field_validator("turn_numbers")
    @classmethod
    def _validate_turn_numbers(cls, values: list[int]) -> list[int]:
        if any(turn < 1 for turn in values):
            raise ValueError("Analyst finding turn_numbers must be positive integers (>= 1).")
        return sorted(set(values))


class AnalystDiagnosis(BaseModel):
    """Independent analytical diagnosis (never modifies ShopperRating)."""

    overall_summary: str = Field(min_length=1)
    findings: list[AnalystFinding] = Field(default_factory=list)
    positive_highlights: list[str] = Field(default_factory=list)
    personality_and_warmth_notes: str = Field(min_length=1)


class SimulationResult(BaseModel):
    run_id: str
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    is_mock: bool | None = None
    evaluator_revision: str | None = None
    prompt_revision: str | None = None
    persona_id: str
    persona_name: str
    repetition_index: int = Field(default=1, ge=1)
    rhaena_base_url: str
    simulator_model: str
    conversation_id: str | None = None
    termination_reason: TerminationReason
    termination_normalization_note: str | None = None
    total_turns: int = Field(ge=0)
    api_errors: list[str] = Field(default_factory=list)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    average_latency_ms: float = Field(default=0.0, ge=0.0)
    products_shown: list[str] = Field(default_factory=list)
    final_shopper_state: ShopperState
    transcript: list[TurnRecord] = Field(default_factory=list)
    shopper_rating: ShopperRating | None = None
    analyst_diagnosis: AnalystDiagnosis | None = None
    analyst_error: str | None = None
    simulation_error: str | None = None

    @property
    def run_mode(self) -> Literal["mock", "live", "unknown"]:
        if self.is_mock is True:
            return "mock"
        if self.is_mock is False:
            return "live"
        return "unknown"
