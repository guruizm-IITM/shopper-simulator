import json
from pathlib import Path

from simulator.state import (
    ShopperRating,
    ShopperState,
    SimulationResult,
    TerminationReason,
)
from simulator.storage import format_batch_markdown, format_run_markdown, load_runs


def _make_result(
    *,
    run_id: str,
    is_mock: bool | None,
    persona_name: str,
    rating: float | None,
    evaluator_revision: str | None = "p1.1",
    prompt_revision: str | None = "p1.1",
    termination: TerminationReason = TerminationReason.NATURAL_END,
) -> SimulationResult:
    shopper_rating = (
        ShopperRating(
            rating=rating,
            explanation="Grounded reflection across turns.",
            would_continue_shopping=True,
            would_recommend_rhaena=True,
            main_reason="Helpful chat.",
        )
        if rating is not None
        else None
    )
    return SimulationResult(
        run_id=run_id,
        is_mock=is_mock,
        evaluator_revision=evaluator_revision,
        prompt_revision=prompt_revision,
        persona_id=persona_name.lower().replace(" ", "_"),
        persona_name=persona_name,
        repetition_index=1,
        rhaena_base_url="http://127.0.0.1:8001",
        simulator_model="test-model",
        termination_reason=termination,
        total_turns=2,
        final_shopper_state=ShopperState(shopping_objective="Find a jewellery set."),
        shopper_rating=shopper_rating,
    )


def test_legacy_json_without_is_mock_or_revision_loads_as_unknown(tmp_path: Path) -> None:
    legacy_payload = {
        "run_id": "legacy_run_001",
        "persona_id": "wedding_shopper",
        "persona_name": "Wedding Jewellery Shopper",
        "repetition_index": 1,
        "rhaena_base_url": "http://127.0.0.1:8001",
        "simulator_model": "old-model",
        "termination_reason": "natural_end",
        "total_turns": 2,
        "final_shopper_state": {"shopping_objective": "Wedding set"},
        "transcript": [],
        "shopper_rating": {
            "rating": 7.0,
            "explanation": "Legacy explanation.",
            "would_continue_shopping": True,
            "would_recommend_rhaena": True,
            "main_reason": "Legacy reason.",
        },
    }
    (tmp_path / "legacy_run_001.json").write_text(
        json.dumps(legacy_payload), encoding="utf-8"
    )
    loaded = load_runs(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].is_mock is None
    assert loaded[0].run_mode == "unknown"
    assert loaded[0].evaluator_revision is None
    assert loaded[0].prompt_revision is None

    run_md = format_run_markdown(loaded[0])
    assert "[UNKNOWN]" in run_md
    assert "**Mode:** `unknown`" in run_md
    assert "**Evaluator Revision:** `unknown`" in run_md
    assert "**Prompt Revision:** `unknown`" in run_md


def test_mixed_batch_report_separates_live_mock_and_unknown_averages() -> None:
    live_rated = _make_result(
        run_id="live_1", is_mock=False, persona_name="Live Alpha", rating=8.0
    )
    live_unrated = _make_result(
        run_id="live_2",
        is_mock=False,
        persona_name="Live Unrated",
        rating=None,
        termination=TerminationReason.QUOTA_INTERRUPTED,
    )
    mock_rated = _make_result(
        run_id="mock_1", is_mock=True, persona_name="Mock Beta", rating=2.0
    )
    unknown_rated = _make_result(
        run_id="legacy_1",
        is_mock=None,
        persona_name="Legacy Gamma",
        rating=4.0,
        evaluator_revision=None,
        prompt_revision=None,
    )

    md = format_batch_markdown([live_rated, live_unrated, mock_rated, unknown_rated])

    # Summary metadata and coverage counts.
    assert "mixed (live, mock, unknown)" in md
    assert "**Total attempted:** 4" in md
    assert "**Total rated:** 3" in md
    assert "**Total unrated:** 1" in md

    # Aggregate rows separate mode + eval revision + prompt revision with run IDs.
    assert (
        "| `live` | `p1.1` | `p1.1` | 2 | 1 | 1 | 8.00 / 10.0 | 8.0 / 8.0 | `live_1`, `live_2` |"
        in md
    )
    assert (
        "| `mock` | `p1.1` | `p1.1` | 1 | 1 | 0 | 2.00 / 10.0 | 2.0 / 2.0 | `mock_1` |"
        in md
    )
    assert (
        "| `unknown` | `unknown` | `unknown` | 1 | 1 | 0 | 4.00 / 10.0 | 4.0 / 4.0 | `legacy_1` |"
        in md
    )

    # Consistent Eval Rev and Prompt Rev columns in individual run tables.
    assert "| Eval Rev | Prompt Rev |" in md

    # Individual persona visibility preserved.
    assert "Live Alpha" in md
    assert "Live Unrated" in md
    assert "Mock Beta" in md
    assert "Legacy Gamma" in md


def test_batch_report_separates_legacy_and_different_evaluator_and_prompt_revisions() -> None:
    legacy_live = _make_result(
        run_id="live_legacy",
        is_mock=False,
        persona_name="Legacy Live Persona",
        rating=9.2,
        evaluator_revision=None,
        prompt_revision=None,
    )
    p11_live = _make_result(
        run_id="live_p11",
        is_mock=False,
        persona_name="P1.1 Live Persona",
        rating=7.0,
        evaluator_revision="p1.1",
        prompt_revision="p1.1",
    )
    p12_eval_live = _make_result(
        run_id="live_p12_eval",
        is_mock=False,
        persona_name="P1.2 Eval Persona",
        rating=6.0,
        evaluator_revision="p1.2",
        prompt_revision="p1.1",
    )
    p12_prompt_live = _make_result(
        run_id="live_p12_prompt",
        is_mock=False,
        persona_name="P1.2 Prompt Persona",
        rating=5.0,
        evaluator_revision="p1.1",
        prompt_revision="p1.2",
    )

    md = format_batch_markdown(
        [legacy_live, p11_live, p12_eval_live, p12_prompt_live]
    )

    assert "**Total attempted:** 4" in md
    assert (
        "| `live` | `p1.1` | `p1.1` | 1 | 1 | 0 | 7.00 / 10.0 | 7.0 / 7.0 | `live_p11` |"
        in md
    )
    assert (
        "| `live` | `p1.1` | `p1.2` | 1 | 1 | 0 | 5.00 / 10.0 | 5.0 / 5.0 | `live_p12_prompt` |"
        in md
    )
    assert (
        "| `live` | `p1.2` | `p1.1` | 1 | 1 | 0 | 6.00 / 10.0 | 6.0 / 6.0 | `live_p12_eval` |"
        in md
    )
    assert (
        "| `live` | `unknown` | `unknown` | 1 | 1 | 0 | 9.20 / 10.0 | 9.2 / 9.2 | `live_legacy` |"
        in md
    )
    # All historical records remain visible.
    assert "Legacy Live Persona" in md
    assert "P1.1 Live Persona" in md
    assert "P1.2 Eval Persona" in md
    assert "P1.2 Prompt Persona" in md


def test_all_mock_and_all_unrated_and_empty_reports_safe() -> None:
    all_mock = format_batch_markdown(
        [
            _make_result(run_id="m1", is_mock=True, persona_name="Mock One", rating=6.0),
            _make_result(run_id="m2", is_mock=True, persona_name="Mock Two", rating=None),
        ]
    )
    assert "mock only" in all_mock
    assert "No live runs recorded" in all_mock
    assert "**Attempted:** 2 | **Rated:** 1 | **Unrated:** 1" in all_mock

    all_unrated = format_batch_markdown(
        [_make_result(run_id="u1", is_mock=False, persona_name="Unrated Live", rating=None)]
    )
    assert "live only" in all_unrated
    assert (
        "**Average live shopper rating (eval `p1.1`, prompt `p1.1`):** n/a (0 rated runs)"
        in all_unrated
    )
    assert "| `live` | `p1.1` | `p1.1` | 1 | 0 | 1 | n/a | n/a | `u1` |" in all_unrated

    empty = format_batch_markdown([])
    assert "**Summary mode:** empty" in empty
    assert "**Total attempted:** 0" in empty


def test_load_runs_skips_corrupt_and_schema_incompatible_files_without_losing_valid(
    tmp_path: Path,
    caplog,
) -> None:
    valid_1 = _make_result(run_id="valid_001", is_mock=False, persona_name="Valid One", rating=7.5)
    valid_2 = _make_result(run_id="valid_002", is_mock=True, persona_name="Valid Two", rating=6.0)
    (tmp_path / "valid_001.json").write_text(
        json.dumps(valid_1.model_dump(mode="json")), encoding="utf-8"
    )
    (tmp_path / "valid_002.json").write_text(
        json.dumps(valid_2.model_dump(mode="json")), encoding="utf-8"
    )
    corrupt_path = tmp_path / "corrupt_run.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    incompat_path = tmp_path / "incompatible_run.json"
    incompat_path.write_text(json.dumps({"run_id": "bad_schema", "total_turns": -5}), encoding="utf-8")
    bad_utf8_path = tmp_path / "bad_encoding.json"
    bad_utf8_path.write_bytes(b"\xff\xfe\x00invalid utf8")

    errors: list[str] = []
    with caplog.at_level("WARNING"):
        loaded = load_runs(tmp_path, errors=errors)

    assert [r.run_id for r in loaded] == ["valid_001", "valid_002"]
    assert len(errors) == 3
    assert any("corrupt_run.json" in err for err in errors)
    incompat_err = next(err for err in errors if "incompatible_run.json" in err)
    assert "total_turns" in incompat_err
    assert "persona_id" in incompat_err
    assert any("bad_encoding.json" in err for err in errors)
    assert any("bad_encoding.json" in rec.message for rec in caplog.records)
    # Historical files must remain untouched on disk.
    assert corrupt_path.exists()
    assert incompat_path.exists()
    assert bad_utf8_path.exists()


def test_batch_report_surfaces_normalized_terminations_only_when_present() -> None:
    clean_run = _make_result(
        run_id="clean_1",
        is_mock=False,
        persona_name="Clean Persona",
        rating=8.0,
    )
    assert "## Normalised Terminations" not in format_batch_markdown([clean_run])

    normalized_run = clean_run.model_copy(
        update={
            "run_id": "norm_1",
            "termination_normalization_note": (
                "Normalised incompatible action/termination combination "
                "('end_satisfied', 'abandoned_no_match') to 'goal_achieved'."
            ),
        }
    )
    batch_md = format_batch_markdown([clean_run, normalized_run])
    assert "## Normalised Terminations" in batch_md
    assert "`norm_1`" in batch_md
    assert "abandoned_no_match" in batch_md


def test_batch_report_surfaces_simulation_errors_only_when_present() -> None:
    clean_run = _make_result(
        run_id="clean_1",
        is_mock=False,
        persona_name="Clean Persona",
        rating=8.0,
    )
    assert "## Simulation Errors" not in format_batch_markdown([clean_run])

    rating_failed_run = _make_result(
        run_id="rating_err_1",
        is_mock=False,
        persona_name="Rating Error Persona",
        rating=None,
        termination=TerminationReason.NATURAL_END,
    ).model_copy(
        update={
            "simulation_error": "Rating: Gemini request failed (status=503, attempts=4): Unavailable"
        }
    )
    sim_err_run = _make_result(
        run_id="sim_err_1",
        is_mock=False,
        persona_name="Sim Error Persona",
        rating=None,
        termination=TerminationReason.SIMULATOR_ERROR,
    ).model_copy(
        update={
            "simulation_error": "Turn 2: Shopper turn decision failed validation after 2 attempt(s): budget_update"
        }
    )

    batch_md = format_batch_markdown([clean_run, rating_failed_run, sim_err_run])
    assert "## Simulation Errors" in batch_md
    assert "`rating_err_1` (`natural_end`)" in batch_md
    assert "status=503" in batch_md
    assert "`sim_err_1` (`simulator_error`)" in batch_md
    assert "budget_update" in batch_md
    assert "`clean_1`" not in batch_md.split("## Simulation Errors", 1)[1]


def test_whitespace_only_revisions_normalize_to_unknown() -> None:
    ws_rev = _make_result(
        run_id="ws_1",
        is_mock=False,
        persona_name="Whitespace Rev",
        rating=7.0,
        evaluator_revision="   ",
        prompt_revision="\t ",
    )
    valid_rev = _make_result(
        run_id="p11_1",
        is_mock=False,
        persona_name="Real Rev",
        rating=8.0,
        evaluator_revision="p1.1",
        prompt_revision="p1.1",
    )

    run_md = format_run_markdown(ws_rev)
    assert "**Evaluator Revision:** `unknown`" in run_md
    assert "**Prompt Revision:** `unknown`" in run_md

    batch_md = format_batch_markdown([ws_rev, valid_rev])
    assert (
        "| `live` | `unknown` | `unknown` | 1 | 1 | 0 | 7.00 / 10.0 | 7.0 / 7.0 | `ws_1` |"
        in batch_md
    )
    assert (
        "| `live` | `p1.1` | `p1.1` | 1 | 1 | 0 | 8.00 / 10.0 | 8.0 / 8.0 | `p11_1` |"
        in batch_md
    )
