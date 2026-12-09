"""CPU-only unit tests for Stage `Э4-D` (`colab_e4d_eval`, `export_judge_calib`, `colab_e4d_judges`, `score_e4`).

Runs 100% locally on CPU without downloading weights, launching GPU jobs, or touching E3-Test.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from mneme_d1.experiments.serving.schema import read_jsonl, write_jsonl
from mneme_d1.experiments.writer import colab_e4d_eval, colab_e4d_judges, export_judge_calib
from mneme_d1.experiments.writer.colab_e4d_eval import _build_eval_output_row, run_template_baseline_eval
from mneme_d1.experiments.writer.colab_e4d_judges import (
    JUDGE_PRIMARY_REPO,
    JUDGE_SECONDARY_REPO,
    _assert_valid_eval_judge_model,
    build_judge_item_messages,
    parse_judge_label,
    sample_beta_cross_judge_items,
)
from mneme_d1.experiments.writer.export_judge_calib import (
    BLIND_CSV_COLUMNS,
    export_human_calibration_set,
)
from mneme_d1.experiments.writer.score_e4 import (
    BETA_LANGS,
    BETA_STATUS_LABEL,
    compute_cohens_kappa,
    compute_sensitivity_adjusted_metrics,
    exact_mcnemar_test,
    joint_cluster_bootstrap_e4_g3,
    score_e4_g1_g2,
    score_e4_g3,
    score_e4_j0,
    score_e4_run,
)
from mneme_d1.experiments.writer.score_e4a import EXPECTED_N_QUESTIONS
from mneme_d1.experiments.pilot_single_process.score_p7 import EXPECTED_DECISION_ROWS
from mneme_d1.writer.format_v2 import SUPPORTED_LANGS, build_writer_card_v2


def _write_synthetic_repeat_p7_run(
    run_dir: Path,
    *,
    writer_ms: float = 1800.0,
    measure_ms: float = 1200.0,
    s3_prob_delta: float = 0.0,
    peak_vram_gib: float = 25.3,
) -> None:
    raw = run_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    q_counts = [4] * 54 + [3] * 49
    assert len(q_counts) == EXPECTED_DECISION_ROWS and sum(q_counts) == EXPECTED_N_QUESTIONS

    def _make_dec_rows(delta: float) -> list[dict[str, Any]]:
        rows = []
        qg = 0
        for ci, nq in enumerate(q_counts):
            ans = {}
            for qi in range(nq):
                n_opt = 4 if qg < 118 else 3
                qg += 1
                base = 1.0 / n_opt
                probs = {f"opt_{k}": base for k in range(n_opt)}
                if delta != 0.0 and ci == 0 and qi == 0:
                    probs["opt_0"] += delta
                    probs["opt_1"] -= delta
                ans[f"q{qi}"] = {"type": "choice", "probs": probs, "argmax": "opt_0"}
            rows.append({"case_id": f"c_{ci:03d}", "answers": ans, "error": None})
        return rows

    ref_rows = _make_dec_rows(0.0)
    write_jsonl(raw / "ref_decisions.jsonl", ref_rows)
    write_jsonl(raw / "s1_pre_decisions.jsonl", ref_rows)
    write_jsonl(raw / "s2_lora_idle_decisions.jsonl", ref_rows)
    write_jsonl(raw / "s3_post_gen_decisions.jsonl", _make_dec_rows(s3_prob_delta))

    spd_rows = [
        {"run_idx": i, "warmup": i < 2, "client_wall_ms": 2600.0, "server_time_ms": 2595.0, "error": None}
        for i in range(7)
    ]
    write_jsonl(raw / "ref_speed.jsonl", spd_rows)
    write_jsonl(raw / "single_speed.jsonl", spd_rows)

    p6_base = [
        {
            "item_id": f"C{i:03d}_{'en' if i < 10 else 'ru'}",
            "card_id": f"C{i:03d}",
            "lang": "en" if i < 10 else "ru",
            "gen_tokens": 90,
            "gen_ms": 1500.0,
            "tok_per_s": 60.0,
            "hit_limit": False,
            "p4b_checks": {
                "format_ok": True, "refs_valid": True, "decision_ok": True,
                "all_facts_correct": True, "facts_n": 3, "facts_correct": 3,
                "trap_n": 0, "trap_correct": 0, "contrast_ok": True, "note_ok": True,
                "bullets_n": 4, "lang_ok_n": 4, "extra_numbers": False, "thinking_leak": False,
            },
            "text": "ok",
            "error": None,
        }
        for i in range(20)
    ]
    p6_lora = [
        {
            "item_id": f"C{i:03d}_{'en' if i < 10 else 'ru'}",
            "gen_tokens": 90,
            "gen_ms": 1600.0,
            "tok_per_s": 56.2,
            "first_step_max_abs_logit_diff": 1.15,
            "error": None,
        }
        for i in range(20)
    ]
    write_jsonl(raw / "p6_base.jsonl", p6_base)
    write_jsonl(raw / "p6_lora_on.jsonl", p6_lora)

    s50 = [
        {
            "case_id": f"dev_{i:03d}",
            "lang": SUPPORTED_LANGS[i % 6],
            "trap_family": "S7_LONG" if i < 5 else "M3_ADD",
            "n_factors": 5 if i < 10 else 3,
            "measure_wall_ms": measure_ms,
            "gen_tokens": 110,
            "gen_ms": writer_ms,
            "tok_per_s": 110.0 / (writer_ms / 1000.0),
            "hit_limit": False,
            "validator_v2": {"all_passed": True, "format_ok": True, "has_unsolicited_note": False, "forbidden_all_causes": False, "thinking_leak": False},
            "error": None,
        }
        for i in range(50)
    ]
    write_jsonl(raw / "e4a_speed50_lora_on.jsonl", s50)
    (raw / "vram_checkpoints.json").write_text(
        json.dumps(
            {
                "checkpoints": [{"checkpoint": "final", "nvidia_smi_used_gib": peak_vram_gib}],
                "peak_nvidia_smi_used_gib": peak_vram_gib,
                "peak_torch_max_allocated_gib": 21.4,
                "peak_torch_max_reserved_gib": 24.8,
            }
        ),
        encoding="utf-8",
    )
    (raw / "e4a_meta.json").write_text(
        json.dumps(
            {
                "stage": "E4-G4",
                "trained_adapter_sha256": "deadbeef" * 8,
                "chosen_accel_mode": "A2_fla_compiled_backbone",
                "base_weight_ptrs_unchanged": True,
                "n_tracked_base_weight_ptrs": 400,
                "merge_adapter_called": False,
                "rebound_tensors_count": 0,
                "already_shared_tensors_count": 248,
                "kernel_audit": {"summary": {"gdn_fast_active": False}},
            }
        ),
        encoding="utf-8",
    )


def _make_eval_card_row(
    idx: int,
    lang: str,
    *,
    domain: str = "loan_underwriting",
    source_kind: str = "procedural",
    fmt: str = "json",
    model_tag: str = "best_seed",
) -> dict[str, Any]:
    if fmt == "json":
        f1_span = f"debt_ratio: {0.4 + (idx % 5) * 0.1:.1f}"
        f2_span = f"late_payments_12m: {idx % 4 + 1}"
    elif fmt == "long_text":
        f1_span = (
            f"The quarterly fleet inspection report number {idx} confirmed overdue hydraulic brake servicing "
            "across three regional depots exceeding the mandatory safety interval."
        )
        f2_span = (
            f"Secondary telemetry logs for vehicle group {idx} showed stable engine coolant temperature "
            "during highway operation over the past 30 consecutive days."
        )
    else:
        f1_span = f"Applicant submitted {idx % 6 + 2} verified income statements."
        f2_span = f"Credit history includes {idx % 3 + 1} recent inquiries."

    measured = {
        "decision_id": f"eval_{lang}_{idx:04d}",
        "question": {"type": "choice", "instructions": "Select decision."},
        "options": {"approve": 0.64, "reject": 0.36},
        "chosen": "approve",
        "runner_up": "reject",
        "empty_state_flag": False,
        "for_factors": [{"id": "F1", "span": f1_span, "delta_prob": 0.22, "delta_logit": 0.95}],
        "against_factors": [{"id": "F2", "span": f2_span, "delta_prob": -0.09, "delta_logit": -0.41}],
        "main_difference": {
            "id": "F1",
            "span": f1_span,
            "delta_contrast": 1.10,
            "role": "boosted_chosen",
        },
        "sufficiency": {"coverage_status": "sufficient_no_omitted", "empty_state_flag": False},
        "format_stability": {"format_unstable": False},
    }
    wcard = build_writer_card_v2(measured)
    if lang == "ru":
        text = (
            "DECISION: approve\n"
            "FOR:\n"
            f"- [F1] Показатель долговой нагрузки составляет {0.4 + (idx % 5) * 0.1:.1f}.\n"
            "AGAINST:\n"
            f"- [F2] Зафиксировано {idx % 4 + 1} просроченных платежей за 12 месяцев.\n"
            "WHY approve NOT reject:\n"
            f"- [F1] Показатель долговой нагрузки {0.4 + (idx % 5) * 0.1:.1f} сдвинул выбор в пользу approve, а не reject."
        )
    elif lang == "zh":
        text = (
            "DECISION: approve\n"
            "FOR:\n"
            f"- [F1] 负债比率为 {0.4 + (idx % 5) * 0.1:.1f}。\n"
            "AGAINST:\n"
            f"- [F2] 过去12个月内有 {idx % 4 + 1} 次逾期付款。\n"
            "WHY approve NOT reject:\n"
            f"- [F1] 负债比率为 {0.4 + (idx % 5) * 0.1:.1f}，使选择偏向 approve 而非 reject。"
        )
    else:
        text = (
            "DECISION: approve\n"
            "FOR:\n"
            f"- [F1] The debt ratio is {0.4 + (idx % 5) * 0.1:.1f}.\n"
            "AGAINST:\n"
            f"- [F2] There were {idx % 4 + 1} late payments in the last 12 months.\n"
            "WHY approve NOT reject:\n"
            f"- [F1] The debt ratio is {0.4 + (idx % 5) * 0.1:.1f}, which shifted the choice toward approve over reject."
        )

    return {
        "card_id": f"eval_{lang}_{idx:04d}",
        "lang": lang,
        "domain": domain,
        "format": fmt,
        "template_id": f"tpl_{idx % 5}",
        "source_kind": source_kind,
        "is_new_eval_domain": domain in ("patent_screening", "fleet_maintenance"),
        "has_reversed_sign": False,
        "model_tag": model_tag,
        "measured_card": measured,
        "writer_card": wcard,
        "text": text,
        "gen_tokens": 75,
        "gen_ms": 1200.0,
        "hit_limit": False,
        "validator_v2": {
            "all_passed": True,
            "format_ok": True,
            "decision_ok": True,
            "refs_valid": True,
            "all_facts_correct": True,
            "why_ok": True,
            "lang_ok_all": True,
            "extra_numbers": False,
            "field_copied_n": 0,
            "thinking_leak": False,
            "delta_leak": False,
            "forbidden_all_causes": False,
            "has_unsolicited_note": False,
            "hit_limit": False,
        },
        "renderer_check": {
            "rendered_ok": True,
            "has_note_section": True,
            "forbidden_all_causes": False,
            "forbidden_hits": [],
            "error": None,
        },
        "error": None,
    }


# ---------------------------------------------------------------------------
# 1. Blind Calibration Exporter (`export_judge_calib.py`: 90+90, 0 leakage)
# ---------------------------------------------------------------------------

def test_export_judge_calib_90_en_90_ru_zero_leakage_and_deterministic(tmp_path: Path) -> None:
    fmts = ("json", "short_text", "long_text")
    best_rows: list[dict[str, Any]] = []
    zs_rows: list[dict[str, Any]] = []
    for lg in ("en", "ru"):
        for i in range(120):
            dom = "patent_screening" if i % 2 == 0 else "loan_underwriting"
            best_rows.append(_make_eval_card_row(i, lg, domain=dom, fmt=fmts[i % 3], model_tag="best_seed"))
            zs_rows.append(_make_eval_card_row(i, lg, domain=dom, fmt=fmts[i % 3], model_tag="zeroshot"))

    best_p = tmp_path / "eval_best_seed.jsonl"
    zs_p = tmp_path / "eval_zeroshot_en_ru.jsonl"
    write_jsonl(best_p, best_rows)
    write_jsonl(zs_p, zs_rows)

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    meta1 = export_human_calibration_set(best_seed_jsonl=best_p, zeroshot_jsonl=zs_p, out_dir=out1)
    meta2 = export_human_calibration_set(best_seed_jsonl=best_p, zeroshot_jsonl=zs_p, out_dir=out2)

    assert meta1["total_pairs"] == 180
    assert meta1["blind_csv_blank_sha256"] == meta2["blind_csv_blank_sha256"]

    # Check strictly blind CSV columns and ZERO leaked labels/flags/IDs
    csv_path = out1 / "human_calib_blind.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == BLIND_CSV_COLUMNS
        csv_rows = list(reader)
    assert len(csv_rows) == 180
    assert [r["pair_id"] for r in csv_rows] == [f"CAL_{i:03d}" for i in range(1, 181)]
    assert all(r["human_label"] == "" and r["notes"] == "" for r in csv_rows)
    for leaked_col in ("is_stress", "stress_kind", "model_tag", "card_id", "expected_defect_class"):
        assert leaked_col not in (reader.fieldnames or ())

    # Check private key composition: 60 unbiased + 30 stress per language, 0 overlap, 7 WHY speculation/lang
    key_rows = read_jsonl(out1 / "human_calib_key_PRIVATE.jsonl")
    assert len(key_rows) == 180
    for lg in ("en", "ru"):
        sub = [r for r in key_rows if r["lang"] == lg]
        unb = [r for r in sub if not r["is_stress"]]
        st = [r for r in sub if r["is_stress"]]
        assert len(sub) == 90
        assert len(unb) == 60
        assert len(st) == 30
        unb_keys = {(r["card_id"], r["section"], r["fact_id"]) for r in unb}
        st_keys = {(r["card_id"], r["section"], r["fact_id"]) for r in st}
        assert len(unb_keys) == 60
        assert len(st_keys) == 30
        assert unb_keys.isdisjoint(st_keys)
        # Edit #1: WHY causal speculation traps explicitly present
        why_spec = [r for r in st if r["stress_kind"] == "why_causal_speculation"]
        assert len(why_spec) == 7
        assert all(r["section"] == "WHY" and r["expected_defect_class"] == "added" for r in why_spec)


# ---------------------------------------------------------------------------
# 2. Cross-Family Judge Parser, Anti-Circularity & Beta Sampler
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw_text", "exp_label", "exp_ok"),
    [
        ('{"label": "same", "reason": "Exact paraphrase"}', "same", True),
        ('```json\n{"label": "added", "reason": "Causal speculation in WHY"}\n```', "added", True),
        (
            '<|channel|>analysis<|message|>Checking WHY rule...<|end|>'
            '<|start|>assistant<|channel|>final<|message|>{"label": "added", "reason": "Policy rule invented"}<|return|>',
            "added",
            True,
        ),
        (
            '<|channel|>analysis<|message|>Not {"label": "changed"} because exact.<|end|>'
            '<|start|>assistant<|channel|>final <|constrain|>json<|message|>{"label": "same", "reason": "Exact"}<|return|>',
            "same",
            True,
        ),
        ('<think>check polarity</think> {"label": "changed", "reason": "Flipped sign"}', "changed", True),
        # Invalid / malformed / empty / unknown -> conservative `broken`, NEVER silently `same`!
        ("The bullet looks fine, same!", "broken", False),
        ('{"label": "maybe", "reason": "unsure"}', "broken", False),
        ("", "broken", False),
        ('{"label": "same", "reason": ', "broken", False),
    ],
)
def test_judge_label_parser_harmony_fences_and_conservative_fallback(
    raw_text: str,
    exp_label: str,
    exp_ok: bool,
) -> None:
    res = parse_judge_label(raw_text)
    assert res["label"] == exp_label
    assert res["parse_ok"] is exp_ok


def test_judge_anti_circularity_prompt_edit1_and_beta_sampler() -> None:
    _assert_valid_eval_judge_model(JUDGE_PRIMARY_REPO)
    _assert_valid_eval_judge_model(JUDGE_SECONDARY_REPO)
    for bad in (
        "Qwen/Qwen3.5-27B",
        "utter-project/EuroLLM-22B-Instruct-2512",
        "zai-org/GLM-4-32B-0414",
        "baselabs/elephant-1",
    ):
        with pytest.raises(RuntimeError, match="CIRCULARITY VIOLATION"):
            _assert_valid_eval_judge_model(bad)

    msgs_why = build_judge_item_messages(
        lang="ru",
        section="WHY",
        decision="approve",
        runner_up="reject",
        source_span="debt_ratio: 0.4",
        generated_bullet="Долговая нагрузка 0,4, что указывает на высокую надёжность заёмщика по политике банка.",
        measured_direction="shifted_toward_chosen",
    )
    assert "Edit #1" in msgs_why[1]["content"]
    assert "MUST label it 'added'" in msgs_why[1]["content"]

    # Beta 4x200 sampler
    eval_rows = [
        _make_eval_card_row(i, lg)
        for lg in SUPPORTED_LANGS
        for i in range(120)
    ]
    beta_items = sample_beta_cross_judge_items(eval_rows, per_lang=200, seed=20261205)
    assert len(beta_items) == 800
    for lg in BETA_LANGS:
        sub = [x for x in beta_items if x["lang"] == lg]
        assert len(sub) == 200
        assert len({x["item_id"] for x in sub}) == 200


# ---------------------------------------------------------------------------
# 3. `colab_e4d_eval`: Template Baseline 2 (CPU) + Renderer Check
# ---------------------------------------------------------------------------

def test_template_baseline_eval_and_renderer_check(tmp_path: Path) -> None:
    eval_rows = [_make_eval_card_row(i, lg) for i, lg in enumerate(SUPPORTED_LANGS)]
    eval_p = tmp_path / "e4_eval.jsonl"
    out_p = tmp_path / "eval_template_baseline.jsonl"
    write_jsonl(eval_p, eval_rows)

    res1 = run_template_baseline_eval(eval_jsonl=eval_p, out_path=out_p, resume=False)
    assert res1["newly_rendered"] == 6
    assert res1["forbidden_all_causes_count"] == 0

    # Resume should skip all 6
    res2 = run_template_baseline_eval(eval_jsonl=eval_p, out_path=out_p, resume=True)
    assert res2["resumed_skipped"] == 6
    assert res2["newly_rendered"] == 0

    # Check `_build_eval_output_row` runs validator_v2 + renderer_check cleanly
    built = _build_eval_output_row(
        card_row=eval_rows[1],  # RU card
        model_tag="best_seed",
        text=eval_rows[1]["text"],
        gen_tokens=60,
        gen_ms=950.0,
        hit_limit=False,
        store_rendered_text=True,
    )
    assert built["validator_v2"]["all_passed"] is True
    assert built["renderer_check"]["rendered_ok"] is True
    assert built["renderer_check"]["has_note_section"] is True
    assert built["renderer_check"]["forbidden_all_causes"] is False
    assert "NOTE:" in built["rendered_text"]


# ---------------------------------------------------------------------------
# 4. Gate `E4-J0` (`FNR_unbiased60` vs `FNR_all90`, `Se`, `Sp`, Cohen's κ)
# ---------------------------------------------------------------------------

def _build_synthetic_j0_data(
    *,
    en_fn_stress: int = 3,
    en_fn_unbiased: int = 2,
    ru_fn_stress: int = 4,
    ru_fn_unbiased: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 90 EN + 90 RU calibration pairs (`60` unbiased w/ 4 real errors + `30` stress w/ 30 real errors)."""
    human_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    judge_rows: list[dict[str, Any]] = []
    pid_idx = 1

    for lg, fn_str, fn_unb in (("en", en_fn_stress, en_fn_unbiased), ("ru", ru_fn_stress, ru_fn_unbiased)):
        # 60 unbiased: 56 same (1 FP) + 4 real errors (`fn_unb` missed -> tests FNR_unbiased60 != FNR_all90!)
        for i in range(60):
            pid = f"CAL_{pid_idx:03d}"
            pid_idx += 1
            if i < 4:
                h_lbl = "changed"
                j_lbl = "same" if i < fn_unb else "changed"
            else:
                h_lbl = "same"
                j_lbl = "added" if i == 4 else "same"  # 1 FP
            human_rows.append({"pair_id": pid, "lang": lg, "human_label": h_lbl})
            key_rows.append({"pair_id": pid, "lang": lg, "is_stress": False, "stress_kind": "none"})
            judge_rows.append({"pair_id": pid, "lang": lg, "label": j_lbl})

        # 30 stress: all 30 are real errors (`fn_str` missed)
        for i in range(30):
            pid = f"CAL_{pid_idx:03d}"
            pid_idx += 1
            h_lbl = "added" if i < 12 else ("changed" if i < 24 else "broken")
            j_lbl = "same" if i < fn_str else h_lbl
            human_rows.append({"pair_id": pid, "lang": lg, "human_label": h_lbl})
            key_rows.append({"pair_id": pid, "lang": lg, "is_stress": True, "stress_kind": "why_causal_speculation"})
            judge_rows.append({"pair_id": pid, "lang": lg, "label": j_lbl})

    return human_rows, key_rows, judge_rows


def test_score_e4_j0_fnr_unbiased60_vs_all90_and_kappa() -> None:
    h_rows, k_rows, j_rows = _build_synthetic_j0_data(
        en_fn_stress=3, en_fn_unbiased=2, ru_fn_stress=4, ru_fn_unbiased=2
    )
    res = score_e4_j0(human_rows=h_rows, key_rows=k_rows, judge_rows=j_rows, judge_model=JUDGE_PRIMARY_REPO)
    assert res["passed"] is True

    en = res["per_lang"]["en"]
    # Unbiased60: 4 errors, 2 FN -> FNR_unbiased60 = 0.50; 3 errors total (2 FN + 1 FP) -> ag60 = 57/60 = 0.95
    assert en["fnr_unbiased60"] == pytest.approx(0.50, abs=1e-6)
    assert en["agreement_60"] == pytest.approx(57 / 60, abs=1e-6)
    # All90: 34 errors, 5 FN -> FNR_all90 = 5/34 = 0.147059 <= 0.25; Se = 29/34; Sp = 55/56
    assert en["fnr_all90"] == pytest.approx(5 / 34, abs=1e-6)
    assert en["se_all90"] == pytest.approx(29 / 34, abs=1e-6)
    assert en["sp_all90"] == pytest.approx(55 / 56, abs=1e-6)
    assert en["agreement_90"] == pytest.approx(84 / 90, abs=1e-6)
    assert en["kappa_binary_all90"] > 0.80
    assert compute_cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0

    # High FNR_all90 (> 25%) MUST fail E4-J0!
    h_bad, k_bad, j_bad = _build_synthetic_j0_data(en_fn_stress=8, en_fn_unbiased=2)  # 10/34 = 29.4% > 25%
    res_bad = score_e4_j0(human_rows=h_bad, key_rows=k_bad, judge_rows=j_bad)
    assert res_bad["passed"] is False
    assert res_bad["per_lang"]["en"]["checks"]["fnr_all90_le_25"] is False


# ---------------------------------------------------------------------------
# 5. Gate `E4-G3` (`same_adj`, `same_RG`, borderline flag, joint CI, McNemar, breakdowns)
# ---------------------------------------------------------------------------

def test_sensitivity_adjustment_rogan_gladen_and_borderline_flag() -> None:
    # EN raw passes (>= 0.990), Se = 0.78 -> same_adj = 1 - 0.008 / 0.78 = 0.989744 < 0.990 -> BORDERLINE!
    adj = compute_sensitivity_adjusted_metrics(
        same_raw=0.992,
        added_raw=0.003,
        se=0.78,
        sp=0.98,
        threshold_same=0.990,
    )
    assert adj["same_adj"] == pytest.approx(1.0 - 0.008 / 0.78, abs=1e-5)
    assert adj["added_adj"] == pytest.approx(0.003 / 0.78, abs=1e-5)
    # Rogan-Gladen: err_raw=0.008, sp=0.98 -> err_raw + sp - 1 = -0.012 -> clamped 0 -> same_RG = 1.0
    assert adj["same_RG"] == pytest.approx(1.0, abs=1e-6)
    assert adj["borderline_after_sensitivity_adj"] is True
    assert adj["borderline_label"] == "на границе"

    # Non-borderline when Se is high enough that same_adj >= 0.990
    adj_ok = compute_sensitivity_adjusted_metrics(
        same_raw=0.994,
        added_raw=0.002,
        se=0.90,
        sp=0.99,
        threshold_same=0.990,
    )
    assert adj_ok["same_adj"] == pytest.approx(1.0 - 0.006 / 0.90, abs=1e-5)
    assert adj_ok["borderline_after_sensitivity_adj"] is False
    assert adj_ok["borderline_label"] is None


def test_exact_mcnemar_test() -> None:
    # Strong LoRA win: 40 LoRA-only wins vs 5 zero-shot-only wins -> p < 0.001
    lora_s = [True] * 100 + [True] * 40 + [False] * 5 + [False] * 10
    zs_s = [True] * 100 + [False] * 40 + [True] * 5 + [False] * 10
    mc = exact_mcnemar_test(lora_s, zs_s)
    assert mc["b_lora_better"] == 40
    assert mc["c_zs_better"] == 5
    assert mc["p_value"] < 1e-6
    assert mc["lora_superior_p_lt_005"] is True

    # Near tie: 6 vs 5 -> not significant
    mc_tie = exact_mcnemar_test([True] * 6 + [False] * 5, [False] * 6 + [True] * 5)
    assert mc_tie["p_value"] > 0.5
    assert mc_tie["lora_superior_p_lt_005"] is False


def test_joint_cluster_bootstrap_and_full_g3_breakdowns() -> None:
    h_rows, k_rows, j_rows = _build_synthetic_j0_data()
    j0 = score_e4_j0(human_rows=h_rows, key_rows=k_rows, judge_rows=j_rows)

    best_items: list[dict[str, Any]] = []
    s2_items: list[dict[str, Any]] = []
    zs_items: list[dict[str, Any]] = []
    beta_cross: list[dict[str, Any]] = []

    domains = ("loan_underwriting", "content_moderation", "incident_response", "patent_screening", "fleet_maintenance")
    for lg in SUPPORTED_LANGS:
        for i in range(200):
            dom = domains[i % 5]
            sk = "real_elephant1" if i < 60 else "procedural"
            for sec in ("FOR", "WHY"):
                iid = f"{lg}_{i:03d}__{sec}__F1"
                # EN: 99.5% same (2 changed / 400); RU: 97.0% same (12 changed / 400); others 96.0%
                if lg == "en":
                    lbl = "changed" if (sec == "FOR" and i < 2) else "same"
                    lbl_s2 = "changed" if (sec == "FOR" and i < 3) else "same"
                    lbl_zs = "changed" if (sec == "FOR" and i < 12) else "same"
                elif lg == "ru":
                    lbl = "changed" if (sec == "FOR" and i < 10) else ("added" if (sec == "WHY" and i == 11) else "same")
                    lbl_s2 = "changed" if (sec == "FOR" and i < 12) else "same"
                    lbl_zs = "changed" if (sec == "FOR" and i < 55) else "same"
                else:
                    lbl = "changed" if (sec == "FOR" and i < 14) else "same"
                    lbl_s2 = lbl
                    lbl_zs = lbl

                base_item = {
                    "item_id": iid,
                    "card_id": f"{lg}_{i:03d}",
                    "lang": lg,
                    "section": sec,
                    "domain": dom,
                    "template_id": f"tpl_{i % 10}",
                    "source_kind": sk,
                    "is_new_eval_domain": dom in ("patent_screening", "fleet_maintenance"),
                    "label": lbl,
                    "error": None,
                }
                best_items.append(base_item)
                if lg in ("en", "ru"):
                    s2_items.append({**base_item, "label": lbl_s2})
                    zs_items.append({**base_item, "label": lbl_zs})
                elif len([x for x in beta_cross if x["lang"] == lg]) < 50:
                    beta_cross.append({**base_item, "label": lbl})

    g3 = score_e4_g3(
        judge_best_items=best_items,
        j0_result=j0,
        judge_second_items=s2_items,
        judge_zeroshot_items=zs_items,
        cross_judge_beta_items=beta_cross,
        n_resamples=500,
        seed=20261205,
    )
    assert g3["passed"] is True
    assert g3["en_passed"] is True
    assert g3["ru_passed"] is True

    ru_info = g3["human_calibrated_langs"]["ru"]
    assert ru_info["mcnemar_vs_zeroshot"]["lora_superior_p_lt_005"] is True
    assert ru_info["two_seed_stability"]["passed"] is True
    assert ru_info["breakdowns"]["by_domain_group"]["e3_dev_3_domains"]["n_items"] > 0
    assert ru_info["breakdowns"]["by_domain_group"]["new_2_domains"]["n_items"] > 0
    assert ru_info["breakdowns"]["by_source_kind"]["real"]["n_items"] == 120
    assert ru_info["breakdowns"]["by_source_kind"]["procedural"]["n_items"] == 280
    ci = ru_info["bootstrap_ci95"]["card_cluster_ci95"]
    assert 0.0 <= ci["same_adj_ci95"]["low"] <= ci["same_adj_ci95"]["high"] <= 1.0
    assert ru_info["bootstrap_ci95"]["template_cluster_ci95"]["same_raw_ci95"]["low"] > 0.8

    # Beta 4 languages MUST carry explicit uncalibrated beta label + inter-judge kappa
    for lg in BETA_LANGS:
        b = g3["beta_4_langs"][lg]
        assert b["human_calibrated"] is False
        assert b["status_label"] == BETA_STATUS_LABEL
        assert b["inter_judge_agreement_200"]["binary_agreement"] == 1.0
        assert b["inter_judge_agreement_200"]["kappa_binary"] == 1.0

    # Determinism check for joint cluster bootstrap
    ci1 = joint_cluster_bootstrap_e4_g3(
        [x for x in best_items if x["lang"] == "ru"],
        calib_pairs=j0["_calib_error_pairs_by_lang"]["ru"],
        n_resamples=300,
        seed=20261205,
    )
    ci2 = joint_cluster_bootstrap_e4_g3(
        [x for x in best_items if x["lang"] == "ru"],
        calib_pairs=j0["_calib_error_pairs_by_lang"]["ru"],
        n_resamples=300,
        seed=20261205,
    )
    assert ci1 == ci2


# ---------------------------------------------------------------------------
# 6. Full `score_e4_run` End-to-End (including `E4-G4` Repeat P7) + Quarantine
# ---------------------------------------------------------------------------

def test_score_e4_run_full_end_to_end_and_g4_stop(tmp_path: Path) -> None:
    eval_dir = tmp_path / "e4d_eval"
    raw_dir = eval_dir / "raw"
    raw_dir.mkdir(parents=True)

    # Write synthetic eval_best_seed + judge files
    eval_rows = []
    judge_best = []
    judge_s2 = []
    judge_zs = []
    for lg in SUPPORTED_LANGS:
        for i in range(60):
            dom = "patent_screening" if i < 24 else "loan_underwriting"
            sk = "real_elephant1" if i < 20 else "procedural"
            row = _make_eval_card_row(i, lg, domain=dom, source_kind=sk)
            eval_rows.append(row)
            iid = f"{row['card_id']}__FOR__F1"
            j_base = {
                "item_id": iid,
                "card_id": row["card_id"],
                "lang": lg,
                "section": "FOR",
                "domain": dom,
                "template_id": row["template_id"],
                "source_kind": sk,
                "is_new_eval_domain": row["is_new_eval_domain"],
                "label": "same",
                "error": None,
            }
            judge_best.append(j_base)
            if lg in ("en", "ru"):
                judge_s2.append(j_base)
                zs_lbl = "changed" if (lg == "ru" and i < 15) else "same"
                judge_zs.append({**j_base, "label": zs_lbl})

    write_jsonl(raw_dir / "eval_best_seed.jsonl", eval_rows)
    write_jsonl(raw_dir / "judge_best_seed.jsonl", judge_best)
    write_jsonl(raw_dir / "judge_second_seed_en_ru.jsonl", judge_s2)
    write_jsonl(raw_dir / "judge_zeroshot_en_ru.jsonl", judge_zs)

    # Write Author J0 calibration files
    h_rows, k_rows, j_rows = _build_synthetic_j0_data()
    h_csv = raw_dir / "human_calib_blind.csv"
    with h_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(BLIND_CSV_COLUMNS))
        w.writeheader()
        for r in h_rows:
            w.writerow(
                {
                    "pair_id": r["pair_id"],
                    "lang": r["lang"],
                    "section": "FOR",
                    "decision": "approve",
                    "runner_up": "reject",
                    "source_span": "debt_ratio: 0.5",
                    "generated_bullet": "Debt ratio is 0.5.",
                    "human_label": r["human_label"],
                    "notes": "",
                }
            )
    k_jsonl = raw_dir / "human_calib_key_PRIVATE.jsonl"
    j0_jsonl = raw_dir / "j0_primary.jsonl"
    write_jsonl(k_jsonl, k_rows)
    write_jsonl(j0_jsonl, j_rows)

    # Write synthetic Repeat-P7 (`E4-G4`) directory in soft speed zone (5.0s -> PASS_SPEED_OPEN_TO_E6)
    p7_dir = tmp_path / "p7_repeat"
    _write_synthetic_repeat_p7_run(p7_dir, writer_ms=5000.0, measure_ms=1200.0, s3_prob_delta=0.0)

    res1 = score_e4_run(
        eval_run_dir=eval_dir,
        human_calib_csv=h_csv,
        human_calib_key_jsonl=k_jsonl,
        j0_judge_jsonl=j0_jsonl,
        p7_repeat_dir=p7_dir,
        require_gpu_artifacts=True,
        n_resamples=300,
    )
    res2 = score_e4_run(
        eval_run_dir=eval_dir,
        human_calib_csv=h_csv,
        human_calib_key_jsonl=k_jsonl,
        j0_judge_jsonl=j0_jsonl,
        p7_repeat_dir=p7_dir,
        require_gpu_artifacts=True,
        n_resamples=300,
    )
    assert res1 == res2
    assert res1["verdict"] == "PASS_SPEED_OPEN_TO_E6"
    assert all(res1["gates_summary"][g] is True for g in ("E4-G0", "E4-J0", "E4-G1", "E4-G2", "E4-G3", "E4-G4", "E4-G5"))

    # Any parity drift in E4-G4 MUST force hard STOP!
    p7_bad = tmp_path / "p7_bad"
    _write_synthetic_repeat_p7_run(p7_bad, writer_ms=1800.0, measure_ms=1200.0, s3_prob_delta=1e-6)
    res_stop = score_e4_run(
        eval_run_dir=eval_dir,
        human_calib_csv=h_csv,
        human_calib_key_jsonl=k_jsonl,
        j0_judge_jsonl=j0_jsonl,
        p7_repeat_dir=p7_bad,
        require_gpu_artifacts=True,
        n_resamples=200,
    )
    assert res_stop["gates_summary"]["E4-G4"] is False
    assert res_stop["verdict"] == "STOP"


@pytest.mark.parametrize("mod", [colab_e4d_eval, export_judge_calib, colab_e4d_judges])
@pytest.mark.parametrize("bad_name", ["test.jsonl", "tabular_test.jsonl", "test_gt_elephant1.jsonl"])
def test_e3_test_quarantine_guard_across_all_e4d_modules(
    tmp_path: Path,
    mod: Any,
    bad_name: str,
) -> None:
    guard = mod._assert_no_quarantined_test_files
    safe = tmp_path / "safe"
    safe.mkdir(exist_ok=True)
    (safe / "e4_eval.jsonl").write_text("{}\n", encoding="utf-8")
    guard(safe)

    bad = tmp_path / f"bad_{mod.__name__.split('.')[-1]}_{bad_name}"
    (bad / "nested").mkdir(parents=True)
    (bad / "nested" / bad_name).write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="QUARANTINE VIOLATION"):
        guard(bad)
