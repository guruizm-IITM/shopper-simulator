"""JSON persistence and readable Markdown summary reports."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from simulator.state import SimulationResult

logger = logging.getLogger(__name__)


def _normalize_revision(value: str | None) -> str:
    if value is None:
        return "unknown"
    cleaned = value.strip()
    return cleaned if cleaned else "unknown"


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


def _format_validation_error(error: ValidationError) -> str:
    parts: list[str] = []
    for item in error.errors():
        loc = ".".join(str(piece) for piece in item.get("loc", ())) or "<root>"
        msg = item.get("msg", "validation error")
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts) if parts else str(error)


def load_runs(
    output_dir: Path,
    *,
    errors: list[str] | None = None,
) -> list[SimulationResult]:
    """Load valid historical JSON runs without failing the entire batch on bad files."""
    if not output_dir.exists():
        return []
    results: list[SimulationResult] = []
    for path in sorted(output_dir.glob("*.json")):
        try:
            raw_text = path.read_text(encoding="utf-8")
            results.append(SimulationResult.model_validate_json(raw_text))
        except ValidationError as error:
            detail = _format_validation_error(error)
            message = f"{path.name}: {detail}"
            logger.warning("Failed to load run file %s", message)
            if errors is not None:
                errors.append(message)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            detail = str(error).splitlines()[0]
            message = f"{path.name}: {detail}"
            logger.warning("Failed to load run file %s", message)
            if errors is not None:
                errors.append(message)
    return results


def format_run_markdown(result: SimulationResult) -> str:
    mode = result.run_mode
    mode_tag = f" [{mode.upper()}]"
    evaluator_rev = _normalize_revision(result.evaluator_revision)
    prompt_rev = _normalize_revision(result.prompt_revision)
    lines: list[str] = [
        f"# Simulation Run: {result.persona_name}{mode_tag}",
        "",
        f"- **Run ID:** `{result.run_id}`",
        f"- **Mode:** `{mode}`",
        f"- **Evaluator Revision:** `{evaluator_rev}`",
        f"- **Prompt Revision:** `{prompt_rev}`",
        f"- **Persona ID:** `{result.persona_id}` (rep {result.repetition_index})",
        f"- **Rhaena URL:** `{result.rhaena_base_url}`",
        f"- **Simulator Model:** `{result.simulator_model}`",
        f"- **Conversation ID:** `{result.conversation_id or 'none'}`",
        f"- **Termination:** `{result.termination_reason.value}`",
        f"- **Turns:** {result.total_turns}",
        f"- **Latency:** avg {result.average_latency_ms:.1f} ms | total {result.total_latency_ms:.1f} ms",
    ]
    if result.termination_normalization_note:
        lines.append(
            f"- **Termination note:** {result.termination_normalization_note}"
        )
    if result.simulation_error:
        lines.append(f"- **Simulation error:** `{result.simulation_error}`")
    lines.extend(
        [
            "",
            "## Shopper Rating (Owner: Shopper Agent)",
            "",
        ]
    )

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


def _revision_sort_key(value: str) -> tuple[int, str]:
    # Sort known revisions deterministically and keep "unknown" last.
    return (1, "") if value == "unknown" else (0, value)


def _cohort_key(result: SimulationResult) -> tuple[str, str, str]:
    return (
        result.run_mode,
        _normalize_revision(result.evaluator_revision),
        _normalize_revision(result.prompt_revision),
    )


def _format_cohort_aggregate_row(
    key: tuple[str, str, str],
    group: list[SimulationResult],
) -> str:
    mode, eval_rev, prompt_rev = key
    attempted = len(group)
    rated_scores = [r.shopper_rating.rating for r in group if r.shopper_rating is not None]
    rated = len(rated_scores)
    unrated = attempted - rated
    if rated_scores:
        avg_str = f"{sum(rated_scores) / rated:.2f} / 10.0"
        min_max_str = f"{min(rated_scores):.1f} / {max(rated_scores):.1f}"
    else:
        avg_str = "n/a"
        min_max_str = "n/a"
    run_ids = ", ".join(f"`{r.run_id}`" for r in group)
    return (
        f"| `{mode}` | `{eval_rev}` | `{prompt_rev}` | {attempted} | {rated} | {unrated} | "
        f"{avg_str} | {min_max_str} | {run_ids} |"
    )


def _format_run_table(group: list[SimulationResult]) -> list[str]:
    lines = [
        "| Run ID | Persona | Rep | Mode | Eval Rev | Prompt Rev | Rating | Turns | Termination | Avg Latency | API Errors | Findings |",
        "| --- | --- | ---: | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for r in group:
        rating_str = f"{r.shopper_rating.rating:.1f}" if r.shopper_rating else "unrated"
        findings_count = (
            str(len(r.analyst_diagnosis.findings)) if r.analyst_diagnosis else "n/a"
        )
        eval_rev = _normalize_revision(r.evaluator_revision)
        prompt_rev = _normalize_revision(r.prompt_revision)
        lines.append(
            f"| `{r.run_id}` | {r.persona_name} | {r.repetition_index} | `{r.run_mode}` | "
            f"`{eval_rev}` | `{prompt_rev}` | {rating_str} | {r.total_turns} | "
            f"`{r.termination_reason.value}` | {r.average_latency_ms:.0f} ms | "
            f"{len(r.api_errors)} | {findings_count} |"
        )
    return lines


def format_batch_markdown(results: list[SimulationResult]) -> str:
    mode_order = {"live": 0, "mock": 1, "unknown": 2}
    cohorts: dict[tuple[str, str, str], list[SimulationResult]] = {}
    for r in results:
        key = _cohort_key(r)
        cohorts.setdefault(key, []).append(r)

    sorted_keys = sorted(
        cohorts,
        key=lambda k: (
            mode_order[k[0]],
            _revision_sort_key(k[1]),
            _revision_sort_key(k[2]),
        ),
    )

    present_modes = [
        mode for mode in ("live", "mock", "unknown") if any(k[0] == mode for k in sorted_keys)
    ]
    if not present_modes:
        summary_mode = "empty"
    elif len(present_modes) == 1:
        summary_mode = f"{present_modes[0]} only"
    else:
        summary_mode = f"mixed ({', '.join(present_modes)})"

    total_attempted = len(results)
    total_rated = sum(1 for r in results if r.shopper_rating is not None)
    total_unrated = total_attempted - total_rated

    lines: list[str] = [
        "# Shopper Simulator Benchmark Summary",
        "",
        f"- **Summary mode:** {summary_mode}",
        f"- **Total attempted:** {total_attempted}",
        f"- **Total rated:** {total_rated}",
        f"- **Total unrated:** {total_unrated}",
        "",
        "## Evidence Class Aggregates",
        "",
        "_Runs are separated by mode, evaluator revision, and prompt revision. Different modes or revisions (including unknown/legacy metadata) are never averaged together._",
        "",
    ]

    if not sorted_keys:
        lines.extend(["_No runs recorded._", ""])
        return "\n".join(lines)

    lines.extend(
        [
            "| Mode | Eval Rev | Prompt Rev | Attempted | Rated | Unrated | Avg Rating | Min / Max | Run IDs |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for key in sorted_keys:
        lines.append(_format_cohort_aggregate_row(key, cohorts[key]))

    section_titles = {
        "live": "Live Runs",
        "mock": "Mock Runs",
        "unknown": "Unknown / Legacy Runs",
    }

    for mode in ("live", "mock", "unknown"):
        mode_keys = [k for k in sorted_keys if k[0] == mode]
        if not mode_keys:
            if mode == "live":
                lines.extend(
                    [
                        "",
                        "## Live Runs",
                        "",
                        "_No live runs recorded. Mock and unknown/legacy runs do not contribute to live benchmarks._",
                    ]
                )
            continue

        lines.extend(["", f"## {section_titles[mode]}"])
        if mode == "live":
            lines.append("")
            lines.append(
                "_Excluded from live versioned averages: mock, unknown-mode, and runs from other evaluator/prompt revisions._"
            )
        elif mode == "unknown":
            lines.append("")
            lines.append(
                "_Legacy or incomplete metadata: `is_mock` is missing/null, so these runs are not treated as live._"
            )

        for key in mode_keys:
            _, eval_rev, prompt_rev = key
            group = cohorts[key]
            attempted = len(group)
            rated_scores = [
                r.shopper_rating.rating for r in group if r.shopper_rating is not None
            ]
            rated = len(rated_scores)
            unrated = attempted - rated

            lines.extend(
                [
                    "",
                    f"### {mode} — eval `{eval_rev}`, prompt `{prompt_rev}`",
                    "",
                    f"- **Attempted:** {attempted} | **Rated:** {rated} | **Unrated:** {unrated}",
                ]
            )
            if rated_scores:
                avg = sum(rated_scores) / rated
                lines.append(
                    f"- **Average {mode} shopper rating (eval `{eval_rev}`, prompt `{prompt_rev}`):** {avg:.2f} / 10.0 ({rated} rated runs)"
                )
                lines.append(
                    f"- **Min / Max rating:** {min(rated_scores):.1f} / {max(rated_scores):.1f}"
                )
            else:
                lines.append(
                    f"- **Average {mode} shopper rating (eval `{eval_rev}`, prompt `{prompt_rev}`):** n/a (0 rated runs)"
                )
            if eval_rev == "unknown" or prompt_rev == "unknown":
                lines.append(
                    "- _Legacy/unknown revision metadata: kept separate from versioned runs._"
                )
            lines.extend(["", *_format_run_table(group)])

    normalized = [r for r in results if r.termination_normalization_note]
    if normalized:
        lines.extend(["", "## Normalised Terminations", ""])
        for r in normalized:
            lines.append(f"- `{r.run_id}`: {r.termination_normalization_note}")

    sim_errors = [r for r in results if r.simulation_error]
    if sim_errors:
        lines.extend(["", "## Simulation Errors", ""])
        for r in sim_errors:
            lines.append(
                f"- `{r.run_id}` (`{r.termination_reason.value}`): `{r.simulation_error}`"
            )

    lines.append("")
    return "\n".join(lines)
