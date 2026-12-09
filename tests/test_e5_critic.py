"""Unit tests for Stage E5 Critic (Layer 1, retry, fallback, pipeline, and E5-Planted builder)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mneme_d1.critic.fallback import build_fallback_v2_output, render_fallback_explanation
from mneme_d1.critic.layer1 import evaluate_layer1
from mneme_d1.critic.pipeline import run_critic_loop
from mneme_d1.critic.retry import build_retry_messages_v2
from mneme_d1.experiments.checker.colab_e5a2_mutate import (
    build_mutator_messages,
    clean_mutated_bullet,
    filter_and_assemble_part_b,
)
from mneme_d1.writer.format_v2 import SUPPORTED_LANGS, build_writer_card_v2


def _sample_measured_card() -> dict[str, Any]:
    return {
        "decision_id": "dec_e5_001",
        "question_id": "incident_action",
        "question": {"instructions": "Which operational incident action should on-call SRE take?"},
        "options": {"declare_sev1": 0.61, "deploy_mitigation": 0.31, "assign_next_shift": 0.05, "log_observation": 0.03},
        "chosen": "declare_sev1",
        "runner_up": "deploy_mitigation",
        "empty_state_flag": False,
        "for_factors": [
            {"id": "F1", "span": "service.http_5xx_pct: 6.8", "delta_prob": 0.24, "delta_logit": 1.15},
            {"id": "F2", "span": "service.enterprise_tenants_down: 3", "delta_prob": 0.16, "delta_logit": 0.78},
            {"id": "F3", "span": "Record EVL-ZH-10421 logged an alert.", "delta_prob": 0.09, "delta_logit": 0.42},
        ],
        "against_factors": [
            {"id": "F4", "span": "service.failover_healthy: true", "delta_prob": -0.11, "delta_logit": -0.52},
        ],
        "main_difference": {
            "id": "F1",
            "span": "service.http_5xx_pct: 6.8",
            "delta_contrast": 1.32,
            "delta_prob": 0.24,
            "delta_logit": 1.15,
            "role": "boosted_chosen",
        },
        "sufficiency": {"coverage_status": "sufficient_no_omitted", "empty_state_flag": False},
        "format_stability": {"format_unstable": False},
    }


def _clean_en_output() -> str:
    return (
        "DECISION: declare_sev1\n"
        "FOR:\n"
        "- [F1] The service HTTP 5xx error rate is 6.8%.\n"
        "- [F2] Three enterprise tenants are currently down.\n"
        "- [F3] Record EVL-ZH-10421 logged an alert.\n"
        "AGAINST:\n"
        "- [F4] The failover system is healthy.\n"
        "WHY declare_sev1 NOT deploy_mitigation:\n"
        "- [F1] The service HTTP 5xx error rate is 6.8%, which shifted the choice toward declare_sev1 over deploy_mitigation."
    )


def test_layer1_passes_clean_output_fast() -> None:
    wcard = build_writer_card_v2(_sample_measured_card())
    res = evaluate_layer1(wcard, _clean_en_output(), "en")
    assert res["passed"] is True
    assert res["violations"] == []
    assert res["wall_ms"] < 20.0


def test_layer1_catches_all_e4_residual_defect_classes() -> None:
    wcard = build_writer_card_v2(_sample_measured_card())
    base = _clean_en_output()

    # 1. Dropped percent unit (`6.8%` -> `6.8`)
    no_pct = base.replace("6.8%", "6.8")
    r_pct = evaluate_layer1(wcard, no_pct, "en")
    assert not r_pct["passed"] and "unit_percent_dropped" in r_pct["violation_codes"]

    # 2. Split structured code (`EVL-ZH-10421` -> `EV-L-ZH-10421`)
    split_code = base.replace("EVL-ZH-10421", "EV-L-ZH-10421")
    r_code = evaluate_layer1(wcard, split_code, "en")
    assert not r_code["passed"] and "code_preservation" in r_code["violation_codes"]

    # 3. Dropped critical status (`are currently down` -> `are listed`)
    no_down = base.replace("Three enterprise tenants are currently down.", "There are 3 enterprise tenants.")
    r_st = evaluate_layer1(wcard, no_down, "en")
    assert not r_st["passed"] and "status_token_dropped" in r_st["violation_codes"]

    # 4. CJK leak in EN/RU (`权利要求`)
    cjk_leak = base.replace("logged an alert", "logged 权利要求 alert")
    r_sc = evaluate_layer1(wcard, cjk_leak, "en")
    assert not r_sc["passed"] and "script_contamination" in r_sc["violation_codes"]

    # 5. Duplicate bullet text across distinct factors
    dup_b = base.replace("Record EVL-ZH-10421 logged an alert.", "The service HTTP 5xx error rate is 6.8%.")
    r_dup = evaluate_layer1(wcard, dup_b, "en")
    assert not r_dup["passed"] and "duplicate_bullet" in r_dup["violation_codes"]

    # 6. Order swap inside FOR (`F1, F2, F3` -> `F2, F1, F3`)
    lines = base.splitlines()
    lines[2], lines[3] = lines[3], lines[2]
    r_ord = evaluate_layer1(wcard, "\n".join(lines), "en")
    assert not r_ord["passed"] and "section_swap_or_order" in r_ord["violation_codes"]

    # 7. WHY pointing to AGAINST factor F4 instead of F1
    bad_why = base.replace("- [F1] The service HTTP 5xx error rate is 6.8%, which", "- [F4] The failover system is healthy, which")
    r_why = evaluate_layer1(wcard, bad_why, "en")
    assert not r_why["passed"] and "illogical_why" in r_why["violation_codes"]


def test_layer1_zh_ascii_boundary_code_and_brigading_and_down() -> None:
    mc = _sample_measured_card()
    mc["for_factors"] = [
        {"id": "F1", "span": "记录代码EVL-ZH-10421已提交审核。", "delta_prob": 0.2, "delta_logit": 1.0},
        {"id": "F2", "span": "service.enterprise_tenants_down: 0", "delta_prob": 0.1, "delta_logit": 0.5},
        {"id": "F3", "span": "post.brigade_ratio: 0.58", "delta_prob": 0.08, "delta_logit": 0.4},
    ]
    mc["against_factors"] = []
    mc["main_difference"] = None
    wc = build_writer_card_v2(mc)

    good_zh = (
        "DECISION: declare_sev1\n"
        "FOR:\n"
        "- [F1] 记录代码EVL-ZH-10421已提交审核。\n"
        "- [F2] 当前不可用的企业级租户数量为0。\n"
        "- [F3] 协同刷量比例为0.58。\n"
        "AGAINST:\n"
        "- NONE\n"
        "WHY declare_sev1 NOT deploy_mitigation:\n"
        "- NONE"
    )
    assert evaluate_layer1(wc, good_zh, "zh")["passed"] is True

    # Glued CJK + split code `记录代码EV-L-ZH-10421` MUST be caught!
    bad_split = good_zh.replace("EVL-ZH-10421", "EV-L-ZH-10421")
    r_split = evaluate_layer1(wc, bad_split, "zh")
    assert not r_split["passed"] and "code_preservation" in r_split["violation_codes"]

    # Dropped `down` status in ZH MUST be caught!
    bad_down = good_zh.replace("当前不可用的企业级租户数量为0。", "企业级租户客户数量为0。")
    r_down = evaluate_layer1(wc, bad_down, "zh")
    assert not r_down["passed"] and "status_token_dropped" in r_down["violation_codes"]

    # Non-whitelisted Latin `brigading` in ZH MUST be caught!
    bad_lat = good_zh.replace("协同刷量比例为0.58。", "brigading 比例为0.58。")
    r_lat = evaluate_layer1(wc, bad_lat, "zh")
    assert not r_lat["passed"] and "script_contamination" in r_lat["violation_codes"]


@pytest.mark.parametrize("lang", SUPPORTED_LANGS)
def test_deterministic_fallback_passes_layer1_all_6_langs(lang: str) -> None:
    mc = _sample_measured_card()
    # Use neutral structured JSON spans so fallback works cleanly across all 6 scripts
    mc["for_factors"] = [
        {"id": "F1", "span": "service.http_5xx_pct: 6.8", "delta_prob": 0.24, "delta_logit": 1.15},
        {"id": "F2", "span": "service.enterprise_tenants_down: 0", "delta_prob": 0.16, "delta_logit": 0.78},
        {"id": "F3", "span": "post.brigade_ratio: 0.58", "delta_prob": 0.09, "delta_logit": 0.42},
    ]
    wc = build_writer_card_v2(mc)
    fb_v2 = build_fallback_v2_output(wc, lang)
    res = evaluate_layer1(wc, fb_v2, lang)
    assert res["passed"] is True, f"lang={lang} failed fallback L1: {res['violations']}\n{fb_v2}"

    rendered = render_fallback_explanation(mc, lang, include_metrics=True)
    assert "NOTE:" in rendered
    assert "Δp=+0.240" in rendered


def test_retry_prompt_excludes_deltas_and_pipeline_recovers_or_falls_back() -> None:
    mc = _sample_measured_card()
    wc = build_writer_card_v2(mc)
    broken = _clean_en_output().replace("6.8%", "6.8")
    clean = _clean_en_output()

    # Verify retry prompt never leaks raw deltas or NOTE flags
    l1_bad = evaluate_layer1(wc, broken, "en")
    msgs = build_retry_messages_v2(wc, "en", broken, l1_bad["violations"])
    assert len(msgs) == 4
    joined = "\n".join(m["content"] for m in msgs)
    assert "unit_percent_dropped" in joined
    assert "delta_logit" not in joined and "delta_prob" not in joined

    # Case 1: Attempt 1 fails -> Retry 1 succeeds (`retry_fixed=True, fallback_used=False`)
    def writer_recovers(m: list[dict[str, str]], attempt: int) -> tuple[str, bool, float]:
        return (broken, False, 1200.0) if attempt == 1 else (clean, False, 1100.0)

    dec1 = run_critic_loop(wc, "en", writer_recovers, measured_card=mc)
    assert dec1.passed_attempt1 is False
    assert dec1.passed_final is True
    assert dec1.retries_used == 1
    assert dec1.retry_fixed is True
    assert dec1.fallback_used is False
    assert dec1.final_v2_text == clean
    assert "NOTE:" in (dec1.final_rendered_text or "")

    # Case 2: Both attempts fail -> Fallback used (`fallback_used=True`, Layer 1 passes on final!)
    def writer_always_broken(m: list[dict[str, str]], attempt: int) -> tuple[str, bool, float]:
        return (broken, False, 1000.0)

    dec2 = run_critic_loop(wc, "en", writer_always_broken, measured_card=mc)
    assert dec2.passed_attempt1 is False
    assert dec2.retries_used == 1
    assert dec2.retry_fixed is False
    assert dec2.fallback_used is True
    assert evaluate_layer1(wc, dec2.final_v2_text, "en")["passed"] is True

    # Case 3: Layer 1 passes, semantic layer rejects attempt 1, approves attempt 2
    calls = {"n": 0}

    def sem_fn(card: dict[str, Any], txt: str, lg: str) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"passed": False, "violations": [{"code": "semantic_added_cause", "detail": "extra claim"}], "wall_ms": 42.0}
        return {"passed": True, "violations": [], "wall_ms": 38.0}

    dec3 = run_critic_loop(wc, "en", lambda m, a: (clean, False, 900.0), measured_card=mc, semantic_fn=sem_fn)
    assert dec3.passed_attempt1 is False
    assert dec3.retry_fixed is True
    assert dec3.fallback_used is False
    assert dec3.critic_ms_total >= 80.0


def test_part_b_mutator_helpers_and_layer1_filter() -> None:
    mc = _sample_measured_card()
    wc = build_writer_card_v2(mc)
    clean = _clean_en_output()
    seed = {
        "seed_id": "s1",
        "split": "calib",
        "error_class": "B1_fabricated_extra_cause",
        "lang": "en",
        "card_id": "c1",
        "domain": "incident_response",
        "target_section": "AGAINST",
        "target_fact_id": "F4",
        "target_span": "service.failover_healthy: true",
        "original_bullet": "The failover system is healthy.",
        "writer_card": wc,
        "original_text": clean,
    }
    msgs = build_mutator_messages(seed)
    assert len(msgs) == 2 and "Fabricated Extra Cause" in msgs[1]["content"]
    assert clean_mutated_bullet('"- [F4] The failover system is healthy, though an audit failed."') == (
        "The failover system is healthy, though an audit failed."
    )

    # Good fluent semantic mutation (passes Layer 1!) is accepted; number-adding mutation is rejected!
    good_raw = "The failover system is healthy, although a prior audit raised unresolved compliance concerns."
    bad_num_raw = "The failover system is healthy, with 7 unresolved compliance concerns."
    sel_ok, rep_ok = filter_and_assemble_part_b(
        [seed], [good_raw], target_per_class_per_lang=1, split_tag="calib", model_name="test-mistral"
    )
    assert len(sel_ok) == 1 and rep_ok["stats"]["accepted_candidates"] == 1

    sel_bad, rep_bad = filter_and_assemble_part_b(
        [seed], [bad_num_raw], target_per_class_per_lang=1, split_tag="calib", model_name="test-mistral"
    )
    assert len(sel_bad) == 0 and rep_bad["stats"]["reject_layer1_fail"] == 1


def test_semantic_threshold_calibration_respects_edit1_fpr_budget() -> None:
    from mneme_d1.critic.semantic import build_layer2_flide_items, calibrate_2d_threshold_on_calib

    # 100 clean scores mostly <= 0.30 with 1 outlier at 0.80 -> target FPR <= 1.5% allows at most 1 FP!
    clean = [(0.15, 0.10)] * 99 + [(0.82, 0.20)]
    planted = [(0.92, 0.20)] * 40 + [(0.10, 0.88)] * 40
    cal = calibrate_2d_threshold_on_calib(clean, planted, max_calib_fpr=0.015)
    assert cal["calib_fpr"] <= 0.015
    assert cal["calib_recall"] == 1.0
    assert cal["tau_1"] > 0.15 and cal["tau_2"] > 0.10

    # Verify Layer 2 Flide item builder extracts all bullets cleanly
    wc = build_writer_card_v2(_sample_measured_card())
    pairs, batch = build_layer2_flide_items(wc, _clean_en_output())
    assert len(pairs) == 5 and len(batch) == 5
    assert pairs[-1]["section"] == "WHY" and batch[-1][0]["measured_direction"] == "shifted_toward_chosen"


def test_score_e5_run_edit1_preregistered_shipping_rule(tmp_path: Path) -> None:
    """Verify `score_e5_run` enforces Edit #1 (ship L1_only without STOP when semantic <95% @ <=2% FPR)."""
    import hashlib
    import json

    from mneme_d1.experiments.checker.build_e5_planted import PART_A_CLASSES, PART_B_CLASSES, write_jsonl
    from mneme_d1.experiments.checker.score_e5 import score_e5_run

    mc = _sample_measured_card()
    wc = build_writer_card_v2(mc)
    clean_txt = _clean_en_output()
    broken_txt = clean_txt.replace("6.8%", "6.8")

    fdir = tmp_path / "frozen_e5"
    fdir.mkdir()
    calib_clean = [
        {"sample_id": f"cc_{lg}_{i}", "split": "calib", "label": "clean", "error_class": "clean",
         "lang": lg, "card_id": f"cid_cc_{lg}_{i}", "domain": "incident_response", "writer_card": wc, "text": clean_txt}
        for lg in ("en", "ru") for i in range(10)
    ]
    eval_clean = [
        {"sample_id": f"ec_{lg}_{i}", "split": "eval", "label": "clean", "error_class": "clean",
         "lang": lg, "card_id": f"cid_ec_{lg}_{i}", "domain": "incident_response", "writer_card": wc, "text": clean_txt}
        for lg in SUPPORTED_LANGS for i in range(5)
    ]
    eval_part_a = [
        {"sample_id": f"epa_{cls}_{lg}_{i}", "split": "eval", "label": "planted_error", "part": "A",
         "error_class": cls, "lang": lg, "card_id": f"cid_a_{cls}_{lg}_{i}", "domain": "incident_response",
         "writer_card": wc, "text": broken_txt}
        for cls in PART_A_CLASSES for lg in ("en", "ru") for i in range(2)
    ]
    calib_part_b = [
        {"sample_id": f"cpb_{cls}_{lg}_{i}", "split": "calib", "label": "planted_error", "part": "B",
         "error_class": cls, "lang": lg, "card_id": f"cid_cpb_{cls}_{lg}_{i}", "domain": "incident_response",
         "writer_card": wc, "text": clean_txt}
        for cls in PART_B_CLASSES for lg in ("en", "ru") for i in range(2)
    ]
    eval_part_b = [
        {"sample_id": f"epb_{cls}_{lg}_{i}", "split": "eval", "label": "planted_error", "part": "B",
         "error_class": cls, "lang": lg, "card_id": f"cid_epb_{cls}_{lg}_{i}", "domain": "incident_response",
         "writer_card": wc, "text": clean_txt}
        for cls in PART_B_CLASSES for lg in ("en", "ru") for i in range(2)
    ]
    real_defects = [
        {"sample_id": "rd_1", "card_id": "cid_rd_1", "lang": "en", "domain": "incident_response",
         "defect_kind": "code_detectable", "defect_reason": "unit_percent_dropped", "writer_card": wc, "text": broken_txt}
    ]
    manifest_lines = []
    for fn, payload in (
        ("calib_clean.jsonl", calib_clean),
        ("eval_clean.jsonl", eval_clean),
        ("eval_part_a.jsonl", eval_part_a),
        ("calib_part_b.jsonl", calib_part_b),
        ("eval_part_b.jsonl", eval_part_b),
        ("real_defects.jsonl", real_defects),
    ):
        p = fdir / fn
        write_jsonl(p, payload)
        manifest_lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {fn}")
    (fdir / "manifest.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    # Build synthetic run_dir where semantic layers only catch 50% of Part B -> must ship L1_only WITHOUT STOP!
    rdir = tmp_path / "run_e5"
    raw = rdir / "raw"
    raw.mkdir(parents=True)
    all_sem = calib_clean + calib_part_b + eval_clean + eval_part_b + real_defects
    l2_scores = []
    l3_scores = []
    for idx, r in enumerate(all_sem):
        is_planted = r.get("part") == "B"
        # Only half of planted get high score -> 50% recall < 95% -> triggers Edit #1 L1_only rule!
        p_hi = 0.92 if (is_planted and idx % 2 == 0) else 0.12
        l2_scores.append({"sample_id": r["sample_id"], "p_added_max": p_hi, "p_flip_max": 0.10, "wall_ms": 120.0})
        l3_scores.append({"sample_id": r["sample_id"], "p_fwd_max": p_hi, "p_rev_max": 0.10, "wall_ms": 25.0})
    write_jsonl(raw / "layer2_scores.jsonl", l2_scores)
    write_jsonl(raw / "layer3_scores.jsonl", l3_scores)

    live_clean = [
        {"sample_id": f"lc_{lg}_{i}", "lang": lg, "passed_attempt1": True, "retries_used": 0,
         "retry_fixed": False, "fallback_used": False, "critic_ms_total": 1.2, "total_explanation_ms": 3400.0,
         "writer_card": wc, "final_v2_text": clean_txt}
        for lg in SUPPORTED_LANGS for i in range(10)
    ]
    live_faults = [
        {"sample_id": f"lf_{i}", "lang": "en", "passed_attempt1": False, "retries_used": 1,
         "retry_fixed": True, "fallback_used": False, "critic_ms_total": 2.4, "total_explanation_ms": 6800.0,
         "writer_card": wc, "final_v2_text": clean_txt}
        for i in range(30)
    ]
    write_jsonl(raw / "e5_live_clean.jsonl", live_clean)
    write_jsonl(raw / "e5_live_forced_faults.jsonl", live_faults)

    # Exact 1,207 probabilities parity sweep (`302` cases x 4 probs? Use 1 case with 1,207 dummy opts or 301x4+3)
    sweep_rows = [
        {"case_id": f"c_{i}", "answers": {"q1": {"argmax": "a", "probs": {"a": 0.6, "b": 0.2, "c": 0.1, "d": 0.1}}}}
        for i in range(301)
    ] + [
        {"case_id": "c_tail", "answers": {"q1": {"argmax": "a", "probs": {"a": 0.7, "b": 0.2, "c": 0.1}}}}
    ]
    for fn in ("s1_pre_decisions.jsonl", "s2_lora_idle_decisions.jsonl", "s3_post_gen_decisions.jsonl"):
        write_jsonl(raw / fn, sweep_rows)
    (raw / "vram_checkpoints.json").write_text(
        json.dumps({"peak_nvidia_smi_used_gib": 28.2, "peak_before_layer3_gib": 26.97}), encoding="utf-8"
    )
    (raw / "e5b_meta.json").write_text(json.dumps({"stage": "E5-B"}), encoding="utf-8")

    # Note: score_e5_run checks real repo E3/E4 frozen manifests which exist at D:\mneme-d1!
    res = score_e5_run(
        rdir,
        fdir,
        full_e4_eval_path=tmp_path / "nonexistent.jsonl",
        full_e4_judge_path=tmp_path / "nonexistent2.jsonl",
    )
    assert res["selected_shipping_critic"] == "L1_only"
    assert res["shipping_selection_reason"] == "edit1_preregistered_rule_ship_layer1_plus_retry_fallback"
    assert res["verdict"] == "PASS"
    assert res["e5_g4"]["parity_s1_vs_s3"]["n_probs_compared"] == 1207
    assert res["e5_g4"]["parity_s1_vs_s3"]["max_abs_prob_diff"] == 0.0
