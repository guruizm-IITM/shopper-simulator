"""Persona definitions and loader (behaviour-driven, not scripted)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Persona(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    personality: str = Field(min_length=1)
    communication_style: str = Field(min_length=1)
    shopping_objective: str = Field(min_length=1)
    initial_preferences: list[str] = Field(default_factory=list)
    initial_budget_inr: int | None = Field(default=None, ge=0)
    behavioral_tendencies: list[str] = Field(default_factory=list)
    possible_shifts: list[str] = Field(default_factory=list)
    initial_patience: float = Field(default=0.75, ge=0.0, le=1.0)
    initial_trust: float = Field(default=0.6, ge=0.0, le=1.0)
    max_turns_hint: int | None = Field(default=None, ge=2, le=25)


def load_personas(path: Path) -> list[Persona]:
    if not path.exists():
        raise FileNotFoundError(f"Personas file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Personas JSON must contain a list of persona objects.")
    personas = [Persona.model_validate(item) for item in raw]
    ids = [persona.id for persona in personas]
    if len(ids) != len(set(ids)):
        raise ValueError("Persona IDs must be unique.")
    return personas


def select_personas(personas: list[Persona], selector: str) -> list[Persona]:
    if selector.strip().lower() == "all":
        return personas
    wanted = {part.strip() for part in selector.split(",") if part.strip()}
    selected = [persona for persona in personas if persona.id in wanted]
    missing = wanted - {persona.id for persona in selected}
    if missing:
        available = ", ".join(persona.id for persona in personas)
        raise ValueError(
            f"Unknown persona id(s): {', '.join(sorted(missing))}. "
            f"Available: {available}"
        )
    return selected
