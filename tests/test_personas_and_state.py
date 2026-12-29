from pathlib import Path

import pytest

from simulator.config import Settings
from simulator.personas import load_personas, select_personas
from simulator.state import ProductCardRecord, ShopperState

PERSONAS_PATH = Path(__file__).resolve().parent.parent / "personas" / "default_personas.json"


def test_default_personas_include_all_twelve_unique_profiles() -> None:
    personas = load_personas(PERSONAS_PATH)
    assert len(personas) == 12
    assert len({p.id for p in personas}) == 12
    expected_ids = {
        "undecided_shopper",
        "wedding_shopper",
        "strict_budget_shopper",
        "changing_requirements_shopper",
        "terse_shopper",
        "detail_sceptic",
        "brand_policy_shopper",
        "more_products_shopper",
        "playful_flirtatious_shopper",
        "frustrated_shopper",
        "unavailable_products_shopper",
        "competing_preferences_shopper",
    }
    assert {p.id for p in personas} == expected_ids


def test_default_personas_use_customer_oriented_language() -> None:
    raw_text = PERSONAS_PATH.read_text(encoding="utf-8").lower()
    forbidden_phrases = [
        "tests whether rhaena",
        "tests if rhaena",
        "checks whether rhaena",
        "watches how rhaena",
        "watches whether rhaena",
        "notices immediately if rhaena",
        "testing empathy",
        "tests negation",
        "tests rhetorical",
        "rewards rhaena",
    ]
    for phrase in forbidden_phrases:
        assert phrase not in raw_text, f"Found QA-style testing phrase: {phrase!r}"


def test_select_personas_handles_all_subset_and_invalid_id() -> None:
    personas = load_personas(PERSONAS_PATH)
    assert len(select_personas(personas, "all")) == 12
    subset = select_personas(personas, "terse_shopper, strict_budget_shopper")
    assert [p.id for p in subset] == ["strict_budget_shopper", "terse_shopper"]
    with pytest.raises(ValueError, match="Unknown persona"):
        select_personas(personas, "nonexistent_persona")


def test_shopper_state_deduplicates_shown_products() -> None:
    state = ShopperState(shopping_objective="Find a wedding set")
    card = ProductCardRecord(
        title="Temple Heritage Set",
        price_range={
            "minimum": {"amount": "1999.00", "currency_code": "INR"},
            "maximum": {"amount": "1999.00", "currency_code": "INR"},
        },
        product_availability=True,
    )
    state.record_shown_products([card, card])
    assert len(state.shown_products) == 1
    assert "Temple Heritage Set" in state.shown_products[0]
    assert "INR 1999.00" in state.shown_products[0]


def test_settings_require_api_key_rejects_missing_and_placeholder(monkeypatch) -> None:
    monkeypatch.delenv("SIMULATOR_GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    with pytest.raises(ValueError, match="not set"):
        settings.require_api_key()

    placeholder = Settings(_env_file=None, gemini_api_key="your-gemini-api-key-here")
    with pytest.raises(ValueError, match="placeholder"):
        placeholder.require_api_key()
    assert "AIza" not in repr(placeholder)
