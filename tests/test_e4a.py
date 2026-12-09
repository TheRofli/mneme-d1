"""Unit tests for Stage E4-A writer v2, renderer (E4-G2), validator, sampler, and scorer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mneme_d1.experiments.writer.colab_e4a import _assert_no_quarantined_test_files
from mneme_d1.experiments.writer.sample_e4a import E4A_SEED, build_e4a_speed_suite
from mneme_d1.experiments.writer.score_e4a import (
    EXPECTED_N_PROBS,
    EXPECTED_N_QUESTIONS,
    score_e4a_run,
)
from mneme_d1.experiments.pilot_single_process.score_p7 import EXPECTED_DECISION_ROWS as EXPECTED_N_CASES
from mneme_d1.writer import (
    SUPPORTED_LANGS,
    build_writer_card_v2,
    build_writer_messages_v2,
    has_forbidden_all_causes,
    render_final_explanation,
    render_note_lines,
    validate_writer_output_v2,
)
from mneme_d1.writer.renderer import COVERAGE_NOTES, EMPTY_STATE_NOTES, FORMAT_UNSTABLE_NOTES

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV_E3_PATH = REPO_ROOT / "runs" / "2026-12-05_E3_benchmark_a100_r2" / "raw" / "dev_e3.jsonl"


def _sample_measured_card(
    *,
    coverage_status: str = "sufficient_no_omitted",
    empty_state_flag: bool = False,
    format_unstable: bool = False,
    include_against: bool = True,
    include_main_diff: bool = True,
) -> dict[str, Any]:
    return {
        "decision_id": "test_card_001",
        "question": {"type": "choice", "instructions": "What decision fits this claim?"},
        "options": {"approve": 0.62, "reject": 0.38},
        "chosen": "approve",
        "runner_up": "reject",
        "empty_state_flag": empty_state_flag,
        "for_factors": [
            {
                "id": "F1",
                "span": "debt_ratio: 0.7",
                "delta_prob": 0.25,
                "delta_logit": 1.12,
            }
        ],
        "against_factors": (
            [
                {
                    "id": "F2",
                    "span": "Customer filed two disputes in the past 30 days.",
                    "delta_prob": -0.10,
                    "delta_logit": -0.48,
                }
            ]
            if include_against
            else []
        ),
        "main_difference": (
            {
                "id": "F1",
                "span": "debt_ratio: 0.7",
                "delta_contrast": 1.35,
                "role": "boosted_chosen",
            }
            if include_main_diff
            else None
        ),
        "sufficiency": {
            "coverage_status": coverage_status,
            "empty_state_flag": empty_state_flag,
        },
        "format_stability": {"format_unstable": format_unstable},
    }


# ---------------------------------------------------------------------------
# 1. Writer Format v2 & Renderer (`E4-G2` 100% deterministic code guarantee)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lang", SUPPORTED_LANGS)
@pytest.mark.parametrize(
    "cov_status",
    ["sufficient_no_omitted", "sufficient_with_additional", "insufficient"],
)
@pytest.mark.parametrize("empty_flag", [False, True])
@pytest.mark.parametrize("fmt_unstable", [False, True])
def test_renderer_note_all_72_combinations_precision_recall_and_no_all_causes(
    lang: str,
    cov_status: str,
    empty_flag: bool,
    fmt_unstable: bool,
) -> None:
    """E4-G2 code guarantee: 100% exact precision/recall across all 6x3x2x2 combinations & 0 banned phrases."""
    card = _sample_measured_card(
        coverage_status=cov_status,
        empty_state_flag=empty_flag,
        format_unstable=fmt_unstable,
    )
    notes = render_note_lines(card, lang)
    joined = "\n".join(notes)

    # Zero forbidden "all causes" phrasing across all 6 languages
    assert has_forbidden_all_causes(joined) == []

    # Exact coverage sentence present (and other 2 coverage sentences absent)
    assert COVERAGE_NOTES[cov_status][lang] in notes
    for other_cov, mapping in COVERAGE_NOTES.items():
        if other_cov != cov_status:
            assert mapping[lang] not in notes

    # Exact empty_state precision & recall
    assert (EMPTY_STATE_NOTES[lang] in notes) == empty_flag

    # Exact format_unstable precision & recall (100% / 100%)
    assert (FORMAT_UNSTABLE_NOTES[lang] in notes) == fmt_unstable


def test_writer_card_v2_strips_deltas_and_note_flags() -> None:
    card = _sample_measured_card(
        coverage_status="insufficient", empty_state_flag=True, format_unstable=True
    )
    wcard = build_writer_card_v2(card)
    serialized = json.dumps(wcard)
    for forbidden_key in (
        "delta_prob",
        "delta_logit",
        "delta_contrast",
        "coverage_status",
        "empty_state_flag",
        "format_unstable",
        "options",
    ):
        assert forbidden_key not in serialized
    assert wcard["main_difference"]["measured_direction"] == "shifted_toward_chosen"

    for lang in SUPPORTED_LANGS:
        msgs = build_writer_messages_v2(wcard, lang)
        assert len(msgs) == 2
        assert "NOTE" in msgs[0]["content"] or "NOTE" in msgs[1]["content"]


def test_writer_card_v2_drops_illogical_main_difference_from_against_or_negative_shift() -> None:
    """ADR-038: `build_writer_card_v2` must coerce AGAINST or non-positive main_difference to None."""
    # Case 1: main_difference points to an AGAINST factor (even with positive delta_contrast)
    card_ag = _sample_measured_card()
    card_ag["main_difference"] = {
        "id": "F2",
        "key": "disputes_30d",
        "span": "disputes_30d: 2",
        "delta_contrast": 0.15,
        "delta_prob": -0.09,
        "delta_logit": -0.45,
        "role": "suppressed_runner_up",
    }
    assert build_writer_card_v2(card_ag)["main_difference"] is None

    # Case 2: main_difference points to FOR factor but has delta_contrast <= 0
    card_neg = _sample_measured_card()
    card_neg["main_difference"] = {
        "id": "F1",
        "key": "debt_to_income_ratio",
        "span": "debt_to_income_ratio: 0.7",
        "delta_contrast": -0.10,
        "delta_prob": 0.25,
        "delta_logit": 1.12,
        "role": "boosted_chosen",
    }
    assert build_writer_card_v2(card_neg)["main_difference"] is None

    # Case 3: FOR is empty, only AGAINST exists -> main_difference must be None
    card_empty_for = _sample_measured_card()
    card_empty_for["for_factors"] = []
    card_empty_for["main_difference"] = {
        "id": "F2",
        "key": "disputes_30d",
        "span": "disputes_30d: 2",
        "role": "suppressed_runner_up",
    }
    assert build_writer_card_v2(card_empty_for)["main_difference"] is None


def test_render_final_explanation_inserts_metrics_and_note() -> None:
    card = _sample_measured_card(coverage_status="sufficient_with_additional", format_unstable=True)
    llm_ru = (
        "DECISION: approve\n"
        "FOR:\n"
        "- [F1] Коэффициент долговой нагрузки равен 0,7.\n"
        "AGAINST:\n"
        "- [F2] Клиент подал 2 спора за последние 30 дней.\n"
        "WHY approve NOT reject:\n"
        "- [F1] Коэффициент долговой нагрузки равен 0,7 — этот факт сдвинул выбор в пользу approve, а не reject."
    )
    rendered = render_final_explanation(llm_ru, card, "ru", include_metrics=True)
    assert "62.0%" in rendered
    assert "Δp=+0.250" in rendered
    assert "Δlogit=+1.12" in rendered
    assert "NOTE:" in rendered
    assert COVERAGE_NOTES["sufficient_with_additional"]["ru"] in rendered
    assert FORMAT_UNSTABLE_NOTES["ru"] in rendered
    assert has_forbidden_all_causes(rendered) == []


# ---------------------------------------------------------------------------
# 2. Validator v2 checks (decimal comma, unsolicited NOTE, banned phrases, - NONE)
# ---------------------------------------------------------------------------

def test_validator_v2_accepts_russian_decimal_comma_and_word_numbers() -> None:
    wcard = build_writer_card_v2(_sample_measured_card())
    good_ru = (
        "DECISION: approve\n"
        "FOR:\n"
        "- [F1] Коэффициент долговой нагрузки составляет 0,7.\n"
        "AGAINST:\n"
        "- [F2] Клиент подал 2 спора за последние 30 дней.\n"
        "WHY approve NOT reject:\n"
        "- [F1] Коэффициент долговой нагрузки составляет 0,7 — это сдвинуло выбор в пользу approve, а не reject."
    )
    res = validate_writer_output_v2(wcard, good_ru, "ru")
    assert res["all_passed"], res
    assert not res["extra_numbers"]
    assert res["field_copied_n"] == 0
    assert not res["has_unsolicited_note"]
    assert not res["forbidden_all_causes"]


def test_validator_v2_catches_unsolicited_note_banned_phrases_and_field_copy() -> None:
    wcard = build_writer_card_v2(_sample_measured_card())
    bad = (
        "DECISION: approve\n"
        "FOR:\n"
        "- [F1] debt_ratio равен 0.7 и дополнительно 99.\n"
        "AGAINST:\n"
        "- [F2] Клиент подал 2 спора за 30 дней.\n"
        "WHY approve NOT reject:\n"
        "- [F1] Показаны все причины выбора approve.\n"
        "NOTE:\n"
        "- Покрытие полное."
    )
    res = validate_writer_output_v2(wcard, bad, "ru")
    assert not res["all_passed"]
    assert res["has_unsolicited_note"]
    assert res["forbidden_all_causes"]
    assert res["extra_numbers"]
    assert res["field_copied_n"] == 1


def test_validator_v2_empty_sections_none_marker() -> None:
    wcard = build_writer_card_v2(
        _sample_measured_card(include_against=False, include_main_diff=False)
    )
    text = (
        "DECISION: approve\n"
        "FOR:\n"
        "- [F1] The debt ratio is 0.7.\n"
        "AGAINST:\n"
        "- NONE\n"
        "WHY approve NOT reject:\n"
        "- NONE"
    )
    res = validate_writer_output_v2(wcard, text, "en")
    assert res["all_passed"], res


def test_quarantine_guard_rejects_test_jsonl(tmp_path: Path) -> None:
    (tmp_path / "safe.jsonl").write_text("{}\n", encoding="utf-8")
    _assert_no_quarantined_test_files(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "test.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="QUARANTINE VIOLATION"):
        _assert_no_quarantined_test_files(tmp_path)


# ---------------------------------------------------------------------------
# 3. Deterministic 5+50 real E3_r2 sampler (`sample_e4a.py`)
# ---------------------------------------------------------------------------

def test_e4a_sampler_on_real_dev_e3() -> None:
    if not DEV_E3_PATH.is_file():
        pytest.skip("dev_e3.jsonl not present")
    warm1, timed1, sum1 = build_e4a_speed_suite(DEV_E3_PATH, seed=E4A_SEED)
    warm2, timed2, sum2 = build_e4a_speed_suite(DEV_E3_PATH, seed=E4A_SEED)

    assert [x["case_id"] for x in warm1] == [x["case_id"] for x in warm2]
    assert [x["case_id"] for x in timed1] == [x["case_id"] for x in timed2]
    assert len(warm1) == 5
    assert len(timed1) == 50
    assert set(sum1["warmup_case_ids"]).isdisjoint(set(sum1["timed_case_ids"]))
    assert sum1["lang_counts"] == {"de": 8, "en": 9, "es": 8, "fr": 8, "ru": 9, "zh": 8}
    assert sum1["s7_long_count"] == 5
    assert sum1["ru_de_5plus_factors_count"] >= 4
    assert sum1["format_unstable_count"] >= 6
    assert sum1["no_main_difference_count"] >= 5
    assert sum1["empty_state_count"] >= 4


# ---------------------------------------------------------------------------
# 4. Scorer (`score_e4a.py`): PASS, PASS_SPEED_OPEN (Edit #4), and FAIL_STOP
# ---------------------------------------------------------------------------

def _write_synthetic_e4a_run(
    run_dir: Path,
    *,
    writer_ms: float = 1800.0,
    measure_ms: float = 1200.0,
    hit_limit_idx: int | None = None,
    s3_prob_delta: float = 0.0,
    peak_vram_gib: float = 26.2,
    lora_logit_diff: float = 0.65,
    gdn_fast_active: bool = True,
) -> None:
    raw = run_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    # 103 synthetic decision cases totaling 363 questions and 1,207 probabilities
    # Build: 60 cases * 4 q (3 probs each = 12) + 43 cases * 3 q (3 probs + 1 extra on first 14) = 1207
    # Simpler exact arithmetic: 103 cases, assign 363 questions with probs summing to 1207!
    q_counts = [4] * 54 + [3] * 49  # 216 + 147 = 363 questions
    # 363 * 3 = 1089; need +118 probs -> first 118 questions get 4 options, rest 3 options -> 1207!
    assert len(q_counts) == EXPECTED_N_CASES
    assert sum(q_counts) == EXPECTED_N_QUESTIONS

    def _make_dec_rows(delta: float) -> list[dict[str, Any]]:
        rows = []
        q_global = 0
        for ci, nq in enumerate(q_counts):
            ans = {}
            for qi in range(nq):
                n_opt = 4 if q_global < 118 else 3
                q_global += 1
                base = 1.0 / n_opt
                probs = {f"opt_{k}": base for k in range(n_opt)}
                if delta != 0.0 and ci == 0 and qi == 0:
                    probs["opt_0"] += delta
                    probs["opt_1"] -= delta
                ans[f"q{qi}"] = {"type": "choice", "probs": probs, "argmax": "opt_0"}
            rows.append(
                {
                    "case_id": f"c_{ci:03d}",
                    "source": "e1_eval_83" if ci < 83 else "e2b_multilang_debias3",
                    "answers": ans,
                    "error": None,
                }
            )
        return rows

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    ref_rows = _make_dec_rows(0.0)
    _dump(raw / "ref_decisions.jsonl", ref_rows)
    _dump(raw / "s1_pre_decisions.jsonl", ref_rows)
    _dump(raw / "s2_lora_idle_decisions.jsonl", ref_rows)
    _dump(raw / "s3_post_gen_decisions.jsonl", _make_dec_rows(s3_prob_delta))

    # Speed files (2 warmup + 5 timed)
    spd_rows = [
        {"run_idx": i, "warmup": i < 2, "client_wall_ms": 2600.0, "server_time_ms": 2595.0, "error": None}
        for i in range(7)
    ]
    _dump(raw / "ref_speed.jsonl", spd_rows)
    _dump(raw / "single_speed.jsonl", spd_rows)

    # 20 P6 base + 20 P6 lora_on
    p6_base = [
        {
            "item_id": f"C{i:03d}_en",
            "card_id": f"C{i:03d}",
            "lang": "en" if i < 10 else "ru",
            "gen_tokens": 90,
            "gen_ms": 1600.0,
            "tok_per_s": 56.25,
            "hit_limit": False,
            "p4b_checks": {
                "format_ok": True,
                "refs_valid": True,
                "decision_ok": True,
                "all_facts_correct": True,
                "facts_n": 3,
                "facts_correct": 3,
                "trap_n": 0,
                "trap_correct": 0,
                "contrast_ok": True,
                "note_ok": True,
                "bullets_n": 4,
                "lang_ok_n": 4,
                "extra_numbers": False,
                "thinking_leak": False,
            },
            "text": "ok",
            "error": None,
        }
        for i in range(20)
    ]
    p6_lora = [
        {
            "item_id": f"C{i:03d}_en",
            "gen_tokens": 90,
            "gen_ms": 1700.0,
            "tok_per_s": 52.9,
            "first_step_max_abs_logit_diff": lora_logit_diff,
            "error": None,
        }
        for i in range(20)
    ]
    _dump(raw / "p6_base.jsonl", p6_base)
    _dump(raw / "p6_lora_on.jsonl", p6_lora)

    # 50 speed cards
    s50_rows = []
    for i in range(50):
        lg = SUPPORTED_LANGS[i % 6]
        is_hit = hit_limit_idx is not None and i == hit_limit_idx
        s50_rows.append(
            {
                "case_id": f"dev_{i:03d}",
                "lang": lg,
                "trap_family": "S7_LONG" if i < 5 else "M3_ADD",
                "n_factors": 5 if i < 10 else 3,
                "measure_wall_ms": measure_ms,
                "gen_tokens": 400 if is_hit else 100,
                "gen_ms": writer_ms,
                "tok_per_s": 100.0 / (writer_ms / 1000.0),
                "hit_limit": is_hit,
                "validator_v2": {
                    "all_passed": True,
                    "format_ok": True,
                    "has_unsolicited_note": False,
                    "forbidden_all_causes": False,
                    "thinking_leak": False,
                },
                "error": None,
            }
        )
    _dump(raw / "e4a_speed50_lora_on.jsonl", s50_rows)
    _dump(raw / "e4a_speed50_base.jsonl", s50_rows)

    (raw / "vram_checkpoints.json").write_text(
        json.dumps(
            {
                "checkpoints": [{"checkpoint": "final", "nvidia_smi_used_gib": peak_vram_gib}],
                "peak_nvidia_smi_used_gib": peak_vram_gib,
                "peak_torch_max_allocated_gib": 21.4,
                "peak_torch_max_reserved_gib": 25.0,
            }
        ),
        encoding="utf-8",
    )
    (raw / "e4a_meta.json").write_text(
        json.dumps(
            {
                "chosen_accel_mode": "A1_fla_fast_lora_conv",
                "base_weight_ptrs_unchanged": True,
                "n_tracked_base_weight_ptrs": 400,
                "merge_adapter_called": False,
                "rebound_tensors_count": 0,
                "already_shared_tensors_count": 248,
                "kernel_audit": {"summary": {"gdn_fast_active": gdn_fast_active}},
            }
        ),
        encoding="utf-8",
    )


def test_score_e4a_target_pass(tmp_path: Path) -> None:
    _write_synthetic_e4a_run(tmp_path, writer_ms=1900.0, measure_ms=1500.0)
    res = score_e4a_run(tmp_path, require_gpu_artifacts=True)
    assert res["verdict"] == "PASS_TARGET_MET"
    assert res["gates_summary"]["stop_gates_passed"] is True
    assert res["gates_summary"]["E4-A1_status"] == "PASS"
    assert res["e4_a2_decision_parity"]["s3_post_gen_vs_ref"]["n_probs_compared"] == EXPECTED_N_PROBS


def test_score_e4a_soft_zone_4_to_8s_continues_without_stop(tmp_path: Path) -> None:
    """Клод Edit #4: 4.0 < writer p95 <= 8.0s continues with speed logged as [открыто]."""
    _write_synthetic_e4a_run(tmp_path, writer_ms=5400.0, measure_ms=1200.0)
    res = score_e4a_run(tmp_path, require_gpu_artifacts=True)
    assert res["verdict"] == "PASS_SPEED_OPEN_TO_E6"
    assert res["gates_summary"]["stop_gates_passed"] is True
    assert res["gates_summary"]["E4-A1_status"] == "PASS_SPEED_OPEN"
    assert res["gates_summary"]["speed_open_item_for_e6"] is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"writer_ms": 8500.0},        # > 8.0s hard stop
        {"hit_limit_idx": 7},         # truncation > 0% hard stop
        {"s3_prob_delta": 1e-6},      # parity != 0.0 hard stop
        {"peak_vram_gib": 28.5},      # VRAM > 28 GiB hard stop
        {"lora_logit_diff": 0.01},    # LoRA inactive hard stop
    ],
)
def test_score_e4a_hard_stops(tmp_path: Path, kwargs: dict[str, Any]) -> None:
    _write_synthetic_e4a_run(tmp_path, **kwargs)
    res = score_e4a_run(tmp_path, require_gpu_artifacts=True)
    assert res["verdict"] == "STOP"
    assert res["gates_summary"]["stop_gates_passed"] is False
