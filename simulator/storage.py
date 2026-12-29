"""JSON persistence and readable Markdown summary reports."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from simulator.state import SimulationResult


def save_run(result: SimulationResult, output_dir: Path) -> tuple[Path, Path]:
    """Persist one SimulationResult as JSON plus a readable Markdown summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{result.run_id}.json"
    md_path = output_dir / f"{result.run_id}.md"

    json_path.write_text(
        json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    md_path.write_text(format_run_markdown(result), encoding="utf-8")
    return json_path, md_path


def save_batch_summary(results: list[SimulationResult], output_dir: Path) -> Path:
    """Write a readable overview table across multiple runs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    summary_path = output_dir / f"summary_{stamp}.md"
    summary_path.write_text(format_batch_markdown(results), encoding="utf-8")
    return summary_path


def load_runs(output_dir: Path) -> list[SimulationResult]:
    if not output_dir.exists():
        return []
    results: list[SimulationResult] = []
    for path in sorted(output_dir.glob("*.json")):
        results.append(
            SimulationResult.model_validate_json(path.read_text(encoding="utf-8"))
        )
    return results


def format_run_markdown(result: SimulationResult) -> str:
    mode_tag = " [MOCK]" if result.is_mock else ""
    lines: list[str] = [
        f"# Simulation Run: {result.persona_name}{mode_tag}",
        "",
        f"- **Run ID:** `{result.run_id}`",
        f"- **Persona ID:** `{result.persona_id}` (rep {result.repetition_index})",
        f"- **Rhaena URL:** `{result.rhaena_base_url}`",
        f"- **Simulator Model:** `{result.simulator_model}`",
        f"- **Conversation ID:** `{result.conversation_id or 'none'}`",
        f"- **Termination:** `{result.termination_reason.value}`",
        f"- **Turns:** {result.total_turns}",
        f"- **Latency:** avg {result.average_latency_ms:.1f} ms | total {result.total_latency_ms:.1f} ms",
        "",
        "## Shopper Rating (Owner: Shopper Agent)",
        "",
    ]

    if result.shopper_rating is not None:
        r = result.shopper_rating
        lines.extend(
            [
                f"- **Rating:** **{r.rating:.1f} / 10.0**",
                f"- **Would continue shopping:** {'Yes' if r.would_continue_shopping else 'No'}",
                f"- **Would recommend Rhaena:** {'Yes' if r.would_recommend_rhaena else 'No'}",
                f"- **Main reason:** {r.main_reason}",
                f"- **Explanation:** {r.explanation}",
            ]
        )
    else:
        lines.append("_No shopper rating recorded._")

    lines.extend(["", "## Products Shown", ""])
    if result.products_shown:
        lines.extend(f"- {item}" for item in result.products_shown)
    else:
        lines.append("_No product cards shown._")

    lines.extend(["", "## API Errors", ""])
    if result.api_errors:
        lines.extend(f"- {err}" for err in result.api_errors)
    else:
        lines.append("_None._")

    lines.extend(["", "## Transcript", ""])
    for turn in result.transcript:
        status_text = (
            f"HTTP {turn.http_status}" if turn.http_status is not None else "no status"
        )
        latency_text = (
            f"{turn.latency_ms:.1f} ms" if turn.latency_ms is not None else "n/a"
        )
        lines.append(f"### Turn {turn.turn_number} ({status_text}, {latency_text})")
        lines.append(f"**Shopper:** {turn.customer_message}")
        if turn.api_error is not None:
            lines.append(f"**API Error:** `{turn.api_error}`")
        else:
            lines.append(f"**Rhaena:** {turn.rhaena_response}")
        if turn.product_cards:
            lines.append("**Cards shown:**")
            for card in turn.product_cards:
                lines.append(f"  - {card.short_summary()}")
        if turn.shopper_thought:
            lines.append(f"_Shopper thought:_ {turn.shopper_thought}")
        lines.append("")

    lines.extend(["## Analyst Diagnosis (Independent; Does Not Modify Score)", ""])
    if result.analyst_diagnosis is not None:
        a = result.analyst_diagnosis
        lines.extend(
            [
                f"**Overall summary:** {a.overall_summary}",
                "",
                f"**Personality & warmth notes:** {a.personality_and_warmth_notes}",
                "",
                "### Findings",
            ]
        )
        if a.findings:
            for finding in a.findings:
                turns = (
                    f"turns {finding.turn_numbers}"
                    if finding.turn_numbers
                    else "overall"
                )
                lines.append(
                    f"- **[{finding.severity.upper()}] `{finding.category}`** ({turns}): "
                    f"{finding.note} — _Evidence:_ \"{finding.evidence}\""
                )
        else:
            lines.append("- _No notable problems identified._")
        lines.extend(["", "### Positive Highlights"])
        if a.positive_highlights:
            lines.extend(f"- {item}" for item in a.positive_highlights)
        else:
            lines.append("- _None recorded._")
    elif result.analyst_error:
        lines.append(f"_Analyst error:_ {result.analyst_error}")
    else:
        lines.append("_No analyst diagnosis recorded._")

    lines.append("")
    return "\n".join(lines)


def format_batch_markdown(results: list[SimulationResult]) -> str:
    lines: list[str] = [
        "# Shopper Simulator Benchmark Summary",
        "",
        f"Total runs: {len(results)}",
        "",
        "| Persona | Rep | Rating | Turns | Termination | Avg Latency | API Errors | Findings |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    ratings: list[float] = []
    for r in results:
        rating_str = f"{r.shopper_rating.rating:.1f}" if r.shopper_rating else "n/a"
        if r.shopper_rating:
            ratings.append(r.shopper_rating.rating)
        findings_count = (
            str(len(r.analyst_diagnosis.findings)) if r.analyst_diagnosis else "n/a"
        )
        lines.append(
            f"| {r.persona_name} | {r.repetition_index} | {rating_str} | "
            f"{r.total_turns} | `{r.termination_reason.value}` | "
            f"{r.average_latency_ms:.0f} ms | {len(r.api_errors)} | {findings_count} |"
        )

    if ratings:
        avg = sum(ratings) / len(ratings)
        lines.extend(
            [
                "",
                f"- **Average shopper rating:** {avg:.2f} / 10.0 ({len(ratings)} rated runs)",
                f"- **Min / Max rating:** {min(ratings):.1f} / {max(ratings):.1f}",
            ]
        )
    lines.append("")
    return "\n".join(lines)
