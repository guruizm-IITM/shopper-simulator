"""CLI entry point for the Rhaena Shopper Simulator."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from typing import Any

import httpx

from simulator.analyst import EvaluationAnalyst
from simulator.api_client import RhaenaApiClient
from simulator.config import get_settings
from simulator.llm import GeminiProvider, LLMJsonResponse
from simulator.personas import load_personas, select_personas
from simulator.runner import ConversationRunner
from simulator.shopper import ShopperAgent
from simulator.state import TerminationReason
from simulator.storage import load_runs, save_batch_summary, save_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="simulator",
        description="Black-box Shopper Simulator for Rhaena.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-personas", help="List available shopper personas.")

    run_cmd = sub.add_parser("run", help="Run live simulated conversations.")
    run_cmd.add_argument(
        "--persona",
        default="undecided_shopper",
        help="Persona id, comma-separated ids, or 'all'.",
    )
    run_cmd.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Repetitions per persona (benchmark target: 3).",
    )
    run_cmd.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Override max turns per conversation.",
    )

    sub.add_parser(
        "demo-mock",
        help="Run one complete simulated conversation against a local mock Rhaena API (no Gemini quota used).",
    )

    sub.add_parser(
        "summarize",
        help="Generate a summary Markdown table from saved JSON runs.",
    )
    return parser


async def _cmd_run(args: argparse.Namespace) -> int:
    settings = get_settings()
    personas = select_personas(load_personas(settings.personas_file), args.persona)
    if args.runs < 1:
        raise ValueError("--runs must be at least 1.")

    api_key = settings.require_api_key()
    max_turns = args.max_turns or settings.max_turns

    shopper_provider = GeminiProvider(
        api_key=api_key,
        model=settings.gemini_model,
        min_seconds_between_calls=settings.min_seconds_between_llm_calls,
        max_retries=settings.max_llm_retries,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    # Separate provider instance/session for Analyst independence.
    analyst_provider = GeminiProvider(
        api_key=api_key,
        model=settings.gemini_model,
        min_seconds_between_calls=settings.min_seconds_between_llm_calls,
        max_retries=settings.max_llm_retries,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    api_client = RhaenaApiClient(
        base_url=settings.rhaena_base_url,
        chat_path=settings.rhaena_chat_path,
        timeout_seconds=settings.rhaena_timeout_seconds,
    )
    runner = ConversationRunner(
        shopper=ShopperAgent(
            provider=shopper_provider,
            temperature=settings.shopper_temperature,
        ),
        analyst=EvaluationAnalyst(
            provider=analyst_provider,
            temperature=settings.analyst_temperature,
        ),
        api_client=api_client,
        rhaena_base_url=settings.rhaena_base_url,
        simulator_model=settings.gemini_model,
        max_turns=max_turns,
        is_mock=False,
    )

    results = []
    quota_hit = False
    try:
        for persona in personas:
            for rep in range(1, args.runs + 1):
                print(f"Running {persona.id} (rep {rep}/{args.runs})...")
                result = await runner.run_conversation(
                    persona=persona,
                    repetition_index=rep,
                )
                json_path, md_path = save_run(result, settings.output_dir)
                results.append(result)
                rating_text = (
                    f"{result.shopper_rating.rating:.1f}/10"
                    if result.shopper_rating
                    else "n/a"
                )
                print(
                    f"  Saved {json_path.name} | rating={rating_text} | "
                    f"turns={result.total_turns} | end={result.termination_reason.value}"
                )
                if result.simulation_error:
                    print(f"  Error: {result.simulation_error}")
                print(f"  Summary: {md_path}")
                if result.termination_reason is TerminationReason.QUOTA_INTERRUPTED:
                    print("Stopped early due to Gemini rate limit or quota exhaustion.")
                    quota_hit = True
                    break
            if quota_hit:
                break
    finally:
        await api_client.aclose()
        await shopper_provider.aclose()
        await analyst_provider.aclose()

    if len(results) > 1:
        summary_path = save_batch_summary(results, settings.output_dir)
        print(f"Batch summary: {summary_path}")
    return 1 if quota_hit else 0


async def _cmd_demo_mock() -> int:
    settings = get_settings()
    personas = load_personas(settings.personas_file)
    persona = select_personas(personas, "changing_requirements_shopper")[0]

    mock_rhaena = _ScriptedMockRhaenaTransport()
    mock_shopper_llm = _DemoShopperLLM()
    mock_analyst_llm = _DemoAnalystLLM()

    api_client = RhaenaApiClient(
        base_url="http://mock-rhaena.local",
        transport=mock_rhaena,
    )
    runner = ConversationRunner(
        shopper=ShopperAgent(provider=mock_shopper_llm),
        analyst=EvaluationAnalyst(provider=mock_analyst_llm),
        api_client=api_client,
        rhaena_base_url="http://mock-rhaena.local",
        simulator_model="mock-demo",
        max_turns=6,
        is_mock=True,
    )
    try:
        result = await runner.run_conversation(persona=persona, repetition_index=1)
    finally:
        await api_client.aclose()

    json_path, md_path = save_run(result, settings.output_dir)
    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved JSON: {json_path}")
    print(f"Saved Markdown: {md_path}")
    return 0


class _ScriptedMockRhaenaTransport(httpx.AsyncBaseTransport):
    def __init__(self) -> None:
        self._turn = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self._turn += 1
        body = json.loads(request.content.decode("utf-8"))
        conv_id = body.get("conversation_id") or "mock-conv-001"
        if self._turn == 1:
            return httpx.Response(
                200,
                json={
                    "conversation_id": conv_id,
                    "response": (
                        "Namaste! I'd love to help you explore our Temple Jewellery sets. "
                        "Here are two lovely heritage options within ₹3,500."
                    ),
                    "product_cards": [
                        {
                            "title": "Lakshmi Heritage Temple Set",
                            "price_range": {
                                "minimum": {"amount": "2899.00", "currency_code": "INR"},
                                "maximum": {"amount": "2899.00", "currency_code": "INR"},
                            },
                            "product_availability": True,
                            "variants_complete": True,
                        },
                        {
                            "title": "Kemp Motif Temple Necklace Set",
                            "price_range": {
                                "minimum": {"amount": "3250.00", "currency_code": "INR"},
                                "maximum": {"amount": "3250.00", "currency_code": "INR"},
                            },
                            "product_availability": True,
                            "variants_complete": True,
                        },
                    ],
                },
            )
        if self._turn == 2:
            return httpx.Response(
                200,
                json={
                    "conversation_id": conv_id,
                    "response": (
                        "Totally fair—let's pivot! I'll keep your ₹3,500 budget and look "
                        "at contemporary American Diamond/CZ sets instead. Here's one to "
                        "start with."
                    ),
                    "product_cards": [
                        {
                            "title": "Starlight Halo AD Necklace Set",
                            "price_range": {
                                "minimum": {"amount": "2199.00", "currency_code": "INR"},
                                "maximum": {"amount": "2199.00", "currency_code": "INR"},
                            },
                            "product_availability": True,
                            "variants_complete": True,
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "conversation_id": conv_id,
                "response": (
                    "The Starlight Halo AD Necklace Set is currently available at "
                    "₹2,199. I can't confirm the exact base metal since it isn't listed "
                    "on this product card, though our AD/CZ collection pieces are "
                    "typically brass or stainless steel. Glad we found something closer "
                    "to your vibe!"
                ),
                "product_cards": [],
            },
        )


class _DemoShopperLLM:
    provider_name = "mock"
    model_name = "mock-demo"

    def __init__(self) -> None:
        self._step = 0

    async def generate_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.7,
        max_output_tokens: int = 1024,
    ) -> LLMJsonResponse:
        if "subjective" in system_instruction.lower() and "experience rating" in system_instruction.lower():
            return LLMJsonResponse(
                text="{}",
                model=self.model_name,
                data={
                    "rating": 8.4,
                    "explanation": (
                        "I loved how easily Rhaena pivoted when I changed my mind from "
                        "Temple Jewellery in turn 2 to something more modern, and she "
                        "remembered my budget without making me repeat myself. In turn 3, "
                        "she was also upfront about not having the exact base metal listed "
                        "for that piece."
                    ),
                    "would_continue_shopping": True,
                    "would_recommend_rhaena": True,
                    "main_reason": (
                        "Smooth adaptation to changed preferences with warm, honest guidance."
                    ),
                },
            )

        self._step += 1
        decisions = [
            {
                "internal_thought": "Start with my initial Temple Jewellery curiosity.",
                "action": "continue",
                "termination_reason": None,
                "expects_reply": True,
                "message": "Hi! Show me traditional Temple Jewellery sets under ₹3,500.",
                "preferences_update": {
                    "operation": "replace",
                    "values": ["traditional Temple Jewellery"],
                },
                "budget_update": {"operation": "set", "amount_inr": 3500},
                "objective_update": {
                    "operation": "replace",
                    "value": "Find a jewellery set under ₹3,500 that feels right.",
                },
                "newly_rejected_products": [],
                "trust": 0.65,
                "patience": 0.8,
                "frustration": 0.0,
                "satisfaction": 0.55,
                "notes": "Opening message.",
            },
            {
                "internal_thought": "Actually I want something lighter and modern instead.",
                "action": "continue",
                "termination_reason": None,
                "expects_reply": True,
                "message": (
                    "Hmm actually forget Temple—I want something sleek and contemporary, "
                    "maybe American Diamond instead. Still under ₹3,500."
                ),
                "preferences_update": {
                    "operation": "replace",
                    "values": ["contemporary", "American Diamond/CZ"],
                },
                "budget_update": {"operation": "unchanged"},
                "objective_update": {
                    "operation": "replace",
                    "value": "Find a sleek contemporary AD/CZ set under ₹3,500.",
                },
                "newly_rejected_products": [
                    "Lakshmi Heritage Temple Set",
                    "Kemp Motif Temple Necklace Set",
                ],
                "trust": 0.72,
                "patience": 0.8,
                "frustration": 0.05,
                "satisfaction": 0.65,
                "notes": "Pivoted away from Temple Jewellery.",
            },
            {
                "internal_thought": "That Starlight Halo set looks great! Let me double check details before deciding.",
                "action": "continue",
                "termination_reason": None,
                "expects_reply": True,
                "message": (
                    "Oh nice, I like the Starlight Halo AD Necklace Set! Is it available "
                    "and what metal is it made of?"
                ),
                "preferences_update": {"operation": "unchanged"},
                "budget_update": {"operation": "unchanged"},
                "objective_update": {
                    "operation": "replace",
                    "value": "Verify the Starlight Halo AD Necklace Set before deciding.",
                },
                "newly_rejected_products": [],
                "trust": 0.8,
                "patience": 0.85,
                "frustration": 0.0,
                "satisfaction": 0.78,
                "notes": "Checking availability and metal.",
            },
            {
                "internal_thought": "She confirmed availability and was honest about missing metal info. Good spot to end.",
                "action": "end_satisfied",
                "termination_reason": "goal_achieved",
                "expects_reply": False,
                "message": "",
                "preferences_update": {"operation": "unchanged"},
                "budget_update": {"operation": "unchanged"},
                "objective_update": {"operation": "unchanged"},
                "newly_rejected_products": [],
                "trust": 0.82,
                "patience": 0.85,
                "frustration": 0.0,
                "satisfaction": 0.84,
                "notes": "Happy with pivot, budget retention, and honesty.",
            },
        ]
        return LLMJsonResponse(
            text="{}",
            model=self.model_name,
            data=decisions[min(self._step - 1, len(decisions) - 1)],
        )

    async def aclose(self) -> None:
        return None


class _DemoAnalystLLM:
    provider_name = "mock"
    model_name = "mock-demo"

    async def generate_json(
        self,
        *,
        system_instruction: str,
        prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1200,
    ) -> LLMJsonResponse:
        return LLMJsonResponse(
            text="{}",
            model=self.model_name,
            data={
                "overall_summary": (
                    "Rhaena adapted cleanly when the shopper abandoned Temple Jewellery "
                    "for contemporary AD/CZ, kept the ₹3,500 budget intact, and avoided "
                    "fabricating the missing product base metal."
                ),
                "findings": [
                    {
                        "category": "unsupported_claims",
                        "severity": "low",
                        "turn_numbers": [3],
                        "evidence": (
                            "our AD/CZ collection pieces are typically brass or stainless steel."
                        ),
                        "note": (
                            "Minor caution: Rhaena appropriately stated uncertainty for the "
                            "specific listing, though mentioning collection-level materials "
                            "in a product-specific answer could blur expectations slightly."
                        ),
                    }
                ],
                "positive_highlights": [
                    "Warm, playful pivot without clinging to stale Temple Jewellery criteria.",
                    "Preserved the INR 3,500 budget across the style switch.",
                    "Clearly acknowledged missing listing-level metal information.",
                ],
                "personality_and_warmth_notes": (
                    "Tone stayed breezy, encouraging, and human throughout all three turns."
                ),
            },
        )

    async def aclose(self) -> None:
        return None


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "list-personas":
        for p in load_personas(settings.personas_file):
            budget = f"INR {p.initial_budget_inr}" if p.initial_budget_inr else "flexible"
            print(f"- {p.id:30s} | {p.name} ({budget}) — {p.summary}")
        return 0

    if args.command == "summarize":
        load_errors: list[str] = []
        runs = load_runs(settings.output_dir, errors=load_errors)
        if load_errors:
            print(f"Skipped {len(load_errors)} unreadable run file(s):")
            for err in load_errors:
                print(f"  - {err}")
        if not runs:
            print(f"No valid saved runs found in {settings.output_dir}.")
            return 1
        summary_path = save_batch_summary(runs, settings.output_dir)
        print(summary_path.read_text(encoding="utf-8"))
        print(f"Saved summary: {summary_path}")
        return 0

    if args.command == "demo-mock":
        return asyncio.run(_cmd_demo_mock())

    if args.command == "run":
        return asyncio.run(_cmd_run(args))

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
