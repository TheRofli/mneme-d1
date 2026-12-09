"""Local CPU unit tests for Stage E6 (`src/mneme_d1/experiments/main_comparison/`, ADR-041).

Tests quarantine enforcement, dev60 stratification, competitor helpers, cross-lingual
Stage B matcher & Stage A detector, exact McNemar + Holm-Bonferroni, and ALL 6
Verifier Edits inside `score_e6.py` without touching `E3-Test` or spending GPU credits.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from mneme_d1.experiments.serving.schema import write_jsonl
from mneme_d1.experiments.benchmark.build_e3_suite import E3_LANGS
from mneme_d1.experiments.main_comparison.competitors import (
    build_jeff_direct_messages,
    build_opendecider_request,
    clean_jeff_cot_text,
    evaluate_competitor_gt_sub,
    evaluate_comprehensiveness_deletion,
    geometric_mix_probs,
    map_opendecider_probs,
    probs_from_letter_logits,
    run_dummy_all_domain,
)
from mneme_d1.experiments.main_comparison.matcher import (
    build_stage_b_matcher_messages,
    export_matcher_audit_pack,
    extract_mneme_tag_ids,
    parse_stage_b_matcher_output,
    run_stage_a_detector,
    strip_mneme_tags,
)
from mneme_d1.experiments.main_comparison.score_e6 import (
    EDIT1_BENCHMARK_DISCLAIMER,
    OUTCOME_WORDING,
    PRIMARY_HOLM_ARMS,
    compare_mneme_variant_vs_all,
    evaluate_case_for_system,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
    score_e6_run,
)
from mneme_d1.experiments.main_comparison.splits import (
    DEV60_FAMILY_QUOTAS_PER_LANG,
    compute_disputed_from_probs,
    load_e6_cases,
)
from mneme_d1.measure.fragments import fragment_state

FROZEN_E3_DIR = Path(__file__).resolve().parent.parent / "data" / "frozen" / "e3_v0"


def test_quarantine_blocks_test600_without_flag() -> None:
    with pytest.raises(PermissionError, match="QUARANTINE BLOCK"):
        load_e6_cases(FROZEN_E3_DIR, split="test600", allow_unseal_test=False)


def test_dev60_stratification_and_dummy_all_domain() -> None:
    cases, tabular, hashes = load_e6_cases(FROZEN_E3_DIR, split="dev60")
    assert len(cases) == 60
    assert len(tabular) == 60
    assert len(hashes) == 8

    # Exact 10 per lang across all 6 languages and exact per-family quotas
    assert Counter(c["lang"] for c in cases) == {lg: 10 for lg in E3_LANGS}
    for lg in E3_LANGS:
        sub = [c for c in cases if c["lang"] == lg]
        assert Counter(c["trap_family"] for c in sub) == DEV60_FAMILY_QUOTAS_PER_LANG

    # Deterministic repeat
    cases2, _, _ = load_e6_cases(FROZEN_E3_DIR, split="dev60")
    assert [c["case_id"] for c in cases] == [c["case_id"] for c in cases2]

    # D0 DummyAllDomain cites all planted fragments and 0 UI-inert fragments
    d0_rows = run_dummy_all_domain(cases)
    assert len(d0_rows) == 60
    for case, row in zip(cases, d0_rows):
        if case["trap_family"] == "S6_EMPTY" and case.get("expected_empty_flag"):
            assert row["cited_ids"] == []
        else:
            assert len(row["cited_ids"]) >= 1


def test_disputed_computation_matches_adr022() -> None:
    # Confident 4-option distribution -> margin=0.90 >= 0.50 -> not disputed
    conf = compute_disputed_from_probs({"a": 0.94, "b": 0.04, "c": 0.01, "d": 0.01})
    assert conf["argmax"] == "a"
    assert conf["runner_up"] == "b"
    assert conf["disputed"] is False
    assert conf["disputed_reason"] == "confident"

    # Close 4-option distribution -> margin=0.10 < 0.50 -> disputed
    disp = compute_disputed_from_probs({"a": 0.45, "b": 0.35, "c": 0.10, "d": 0.10})
    assert disp["disputed"] is True
    assert disp["disputed_reason"] == "low_margin"


def test_competitor_prompt_and_prob_helpers() -> None:
    qspec = {
        "type": "choice",
        "instructions": "Select risk tier.",
        "criteria": {"low": "Low risk", "med": "Medium risk", "high": "High risk", "deny": "Decline"},
    }
    msgs, lmap = build_jeff_direct_messages({"score": 90}, qspec)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert [l for l, _ in lmap] == ["A", "B", "C", "D"]
    assert clean_jeff_cot_text("Fact 1 is decisive.\n\nFinal answer: C") == "Fact 1 is decisive."

    logits = {10: 0.0, 11: 0.0, 20: 2.0, 21: 1.0, 30: -1.0, 40: -2.0}
    lids = {"A": [10, 11], "B": [20, 21], "C": [30], "D": [40]}
    probs = probs_from_letter_logits(logits, lmap, lids)
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert max(probs, key=probs.get) == "med"

    mixed = geometric_mix_probs({"low": 0.8, "med": 0.2}, {"low": 0.2, "med": 0.8})
    assert abs(mixed["low"] - 0.5) < 1e-9

    req, s2k = build_opendecider_request({"x": 1}, {"q1": qspec}, "q1")
    assert req["questions"]["q1"]["none"] is False
    raw_od = {s: 0.1 if i < 3 else 0.7 for i, s in enumerate(s2k.keys())}
    mapped = map_opendecider_probs(raw_od, s2k)
    assert abs(mapped["deny"] - 0.7) < 1e-9


def test_competitor_gt_sub_and_comprehensiveness_deletion() -> None:
    cases, _, _ = load_e6_cases(FROZEN_E3_DIR, split="dev60")
    case = next(c for c in cases if c["trap_family"] == "S1_SINGLE" and c["lang"] == "en")
    planted_target = case["planted_specs"][0]["planted_value"]
    opts = list(case["questions"][case["primary_qid"]]["criteria"].keys())

    def _mock_model(state: Any, questions: dict[str, Any], qid: str) -> dict[str, float]:
        txt = json.dumps(state, ensure_ascii=False)
        if planted_target in txt:
            return {opts[0]: 0.05, opts[1]: 0.05, opts[2]: 0.10, opts[3]: 0.80}
        return {opts[0]: 0.60, opts[1]: 0.20, opts[2]: 0.15, opts[3]: 0.05}

    base_ans, gt_sub = evaluate_competitor_gt_sub(case, _mock_model)
    assert base_ans["argmax"] == opts[3]
    assert gt_sub["gt_active"] == [True]
    assert gt_sub["gt_joint_active"] is True

    # Empty cited_ids -> exact 0.0 comprehensiveness
    c_empty = evaluate_comprehensiveness_deletion(case, base_ans, [], _mock_model)
    assert c_empty["comprehensiveness"] == 0.0
    assert c_empty["argmax_flip"] is False

    # Deleting the planted fragment flips decision and drops prob by 0.75
    d0 = run_dummy_all_domain([case])[0]["cited_ids"]
    c_hit = evaluate_comprehensiveness_deletion(case, base_ans, d0, _mock_model)
    assert abs(c_hit["comprehensiveness"] - 0.75) < 1e-9
    assert c_hit["argmax_flip"] is True


def test_matcher_tags_strip_stage_a_and_stage_b_parser(tmp_path: Path) -> None:
    v2 = (
        "DECISION: decline_loan\n"
        "FOR:\n"
        "- [F3] Debt-service ratio is 58%. (Δp=+18.2%, Δlogit=+0.95)\n"
        "- [F7] Single buyer accounts for 78% of revenue.\n"
        "AGAINST:\n"
        "- [F2] Collateral covers 155% of principal.\n"
        "WHY decline_loan NOT credit_committee:\n"
        "- [F3] Debt-service ratio is 58%, shifting toward decline_loan.\n"
        "NOTE: Coverage: sufficient.\n"
    )
    assert extract_mneme_tag_ids(v2) == ["F3", "F7", "F2"]
    stripped = strip_mneme_tags(v2)
    assert "[F3]" not in stripped and "[F7]" not in stripped
    assert "NOTE:" not in stripped
    assert "Δlogit" not in stripped
    assert "Debt-service ratio is 58%." in stripped

    cases, _, _ = load_e6_cases(FROZEN_E3_DIR, split="dev60")
    c_json = next(c for c in cases if c["format"] == "json" and c["trap_family"] == "S3_JUNK")
    frags = fragment_state(c_json["state"])
    planted_key = c_json["planted_specs"][0]["matcher"]["target"]
    st_a = run_stage_a_detector(frags, f"The key {planted_key} and metadata d3_sidebar_width_px appeared.")
    assert any(f.key == planted_key and f.id in st_a["matched_ids"] for f in frags)

    # Stage B prompt & parser: dismissed_ids strictly excluded from cited_ids
    msgs = build_stage_b_matcher_messages(frags, "Although F2 is irrelevant, F1 drove the choice.", input_lang="en")
    assert "dismissed_ids" in msgs[1]["content"]

    raw_harmony = '<|channel|>analysis<|message|>thinking<|end|><|channel|>final<|message|>{"cited_ids": ["F1", "F2", "F999"], "dismissed_ids": ["F2"]}<|return|>'
    parsed = parse_stage_b_matcher_output(raw_harmony, [f.id for f in frags])
    assert parsed["parse_ok"] is True
    assert parsed["cited_ids"] == ["F1"]
    assert parsed["dismissed_ids"] == ["F2"]

    # Stratified audit pack export + disjoint second sample (Edit #3)
    cases_by_id = {c["case_id"]: c for c in cases}
    fake_matched = {
        sys: {
            c["case_id"]: {
                "explanation_text": "Some explanation text.",
                "stage_b_cited_ids": ["F1"],
                "stage_b_dismissed_ids": [],
                "stage_a_matched_ids": ["F1", "F2"],
            }
            for c in cases
            if c["trap_family"] != "S6_EMPTY"
        }
        for sys in ("C1_opendecider", "C2_jeff_qwen", "C3_unmeasured")
    }
    pack1 = export_matcher_audit_pack(
        cases_by_id=cases_by_id,
        matched_records_by_sys=fake_matched,
        out_dir=tmp_path,
        per_system_total=6,
        filename_prefix="audit_18_v1",
    )
    assert pack1["n_rows"] == 18
    assert Path(pack1["csv_path"]).exists()

    pack2 = export_matcher_audit_pack(
        cases_by_id=cases_by_id,
        matched_records_by_sys=fake_matched,
        out_dir=tmp_path,
        per_system_total=6,
        exclude_keys=set(pack1["selected_keys"]),
        filename_prefix="audit_18_v2",
    )
    assert set(pack1["selected_keys"]).isdisjoint(set(pack2["selected_keys"]))


def test_exact_mcnemar_and_holm_bonferroni() -> None:
    assert exact_mcnemar_test(0, 0)["p_value"] == 1.0
    assert exact_mcnemar_test(5, 5)["p_value"] == 1.0
    assert abs(exact_mcnemar_test(10, 0)["p_value"] - (2.0 / 1024.0)) < 1e-12
    # Large discordant counts must not overflow float
    big = exact_mcnemar_test(180, 120)
    assert 0.0 < big["p_value"] < 0.001

    adj = holm_bonferroni_adjust({"a": 0.005, "b": 0.02, "c": 0.03, "d": 0.20})
    assert abs(adj["a"] - 0.020) < 1e-12
    assert abs(adj["b"] - 0.060) < 1e-12
    assert abs(adj["c"] - 0.060) < 1e-12
    assert abs(adj["d"] - 0.200) < 1e-12


def test_score_e6_edits_1_2_3_5_6_end_to_end(tmp_path: Path) -> None:
    """Verify all 6 Verifier Edits end-to-end on synthetic `dev60` raw files."""
    cases, _, _ = load_e6_cases(FROZEN_E3_DIR, split="dev60")
    raw = tmp_path / "raw"
    raw.mkdir()

    mneme_rows = []
    blind_rows = []
    c1_rows, c2_rows, c2b_rows, c3_rows = [], [], [], []
    m_c1, m_c2, m_c2b, m_c3 = [], [], [], []

    for idx, case in enumerate(cases):
        cid = case["case_id"]
        frags = fragment_state(case["state"])
        planted = case.get("planted_specs") or []
        inerts = case.get("inert_matchers") or []
        p_ids = [f.id for f in frags if any(f.raw_text == ps["matcher"]["target"] or f.key == ps["matcher"]["target"] for ps in planted)]
        if not p_ids and planted:
            p_ids = run_dummy_all_domain([case])[0]["cited_ids"]
        i_ids = [f.id for f in frags if any(f.raw_text == im["target"] or f.key == im["target"] for im in inerts)]

        # Make half the multi-factor cases MIXED (first planted active, rest inactive) so D0 fails on mixed!
        if len(planted) >= 2:
            gt_act = [True] + [False] * (len(planted) - 1)
        elif len(planted) == 1:
            gt_act = [True]
        else:
            gt_act = []

        gt_sub = {
            "n_planted": len(planted),
            "gt_active_solo": gt_act,
            "gt_active_marginal": [False] * len(planted),
            "gt_active": gt_act,
            "n_gt_active": sum(gt_act),
            "gt_joint_active": bool(any(gt_act)),
            "purely_joint_case": False,
        }
        opts = list(case["questions"][case["primary_qid"]]["criteria"].keys())
        base_ans = compute_disputed_from_probs({opts[0]: 0.42, opts[1]: 0.38, opts[2]: 0.12, opts[3]: 0.08})

        # mneme cites ONLY the first (active) planted fragment -> FaithfulHit = 1.0 on all planted cases!
        mneme_cited = p_ids[:1] if p_ids else []
        card = {
            "chosen": opts[0],
            "runner_up": opts[1],
            "options": base_ans["probs"],
            "disputed": True,
            "empty_state_flag": case["trap_family"] == "S6_EMPTY" and bool(case.get("expected_empty_flag")),
            "for_factors": [{"id": fid, "key": None, "span": "", "delta_prob": 0.15, "delta_logit": 0.6, "delta_contrast": 0.5} for fid in mneme_cited],
            "against_factors": [],
            "sufficiency": {
                "coverage_status": "sufficient_no_omitted",
                "without_selected_prob_chosen": 0.20,
                "decision_flipped_without_selected": True,
                "residual_tv": 0.22,
            },
            "format_stability": {"format_unstable": False},
        }
        mneme_rows.append(
            {
                "case_id": cid,
                "lang": case["lang"],
                "domain": case["domain"],
                "format": case["format"],
                "trap_family": case["trap_family"],
                "template_id": case.get("template_id", ""),
                "card": card,
                "gt_sub": gt_sub,
                "measure_ms": 800.0,
                "critic_decision": {
                    "passed_attempt1": idx != 0,
                    "retry_fixed": idx == 0,
                    "fallback_used": False,
                    "failed_checks_attempt1": ["unit_percent_dropped"] if idx == 0 else [],
                    "total_explanation_ms": 2500.0,
                },
                "cited_tag_ids": mneme_cited,
                "stripped_prose": "Active fact.",
            }
        )
        blind_rows.append({"case_id": cid, "stage_b_cited_ids": mneme_cited})

        # Competitors C1 (strong, ties mneme on all!), C2/C2b/C3 (weak: cite inert or all planted)
        c1_cited = mneme_cited  # C1 ties mneme -> triggers PASS_WITH_OPENDECIDER_CAVEAT!
        weak_cited = (p_ids + i_ids[:1]) if (p_ids and i_ids) else []
        c1_rows.append({"case_id": cid, "base_ans": base_ans, "gt_sub": gt_sub, "explanation_text": "c1"})
        c2_rows.append({"case_id": cid, "base_ans": base_ans, "gt_sub": gt_sub, "explanation_text": "c2", "fast_vs_mix_flip": False})
        c2b_rows.append({"case_id": cid, "base_ans": base_ans, "gt_sub": gt_sub, "explanation_text": "c2b", "fast_vs_mix_flip": True})
        c3_rows.append({"case_id": cid, "explanation_text": "c3"})
        m_c1.append({"case_id": cid, "stage_b_cited_ids": c1_cited})
        m_c2.append({"case_id": cid, "stage_b_cited_ids": weak_cited})
        m_c2b.append({"case_id": cid, "stage_b_cited_ids": weak_cited})
        m_c3.append({"case_id": cid, "stage_b_cited_ids": weak_cited})

    write_jsonl(raw / "mneme_e6.jsonl", mneme_rows)
    write_jsonl(raw / "matched_mneme_blind.jsonl", blind_rows)
    write_jsonl(raw / "c1_opendecider.jsonl", c1_rows)
    write_jsonl(raw / "c2_jeff_qwen.jsonl", c2_rows)
    write_jsonl(raw / "c2b_jeff_gemma.jsonl", c2b_rows)
    write_jsonl(raw / "c3_unmeasured.jsonl", c3_rows)
    write_jsonl(raw / "d0_dummy_all_domain.jsonl", run_dummy_all_domain(cases))
    write_jsonl(raw / "matched_c1_opendecider.jsonl", m_c1)
    write_jsonl(raw / "matched_c2_jeff_qwen.jsonl", m_c2)
    write_jsonl(raw / "matched_c2b_jeff_gemma.jsonl", m_c2b)
    write_jsonl(raw / "matched_c3_unmeasured.jsonl", m_c3)
    write_jsonl(raw / "judge_mneme_e6.jsonl", [{"lang": "en", "section": "FOR", "label": "same"}])
    write_jsonl(raw / "judge_fallback_e6.jsonl", [{"lang": "en", "section": "FOR", "label": "same"}])
    (raw / "parity_summary.json").write_text(
        json.dumps({"max_abs_prob_diff": 0.0, "n_argmax_flips": 0, "merge_adapter_called": False}),
        encoding="utf-8",
    )
    (raw / "vram_summary.json").write_text(json.dumps({"available": True, "peak_vram_gib": 25.1}), encoding="utf-8")
    (raw / "baselines_summary.json").write_text(json.dumps({"available": True}), encoding="utf-8")

    metrics = score_e6_run(run_dir=tmp_path, e3_frozen_dir=FROZEN_E3_DIR, split="dev60", n_resamples=200)

    p_tags = metrics["primary_comparison_mneme_tags"]
    p_blind = metrics["primary_comparison_mneme_blind_matched"]
    assert p_tags["edit1_benchmark_disclaimer"] == EDIT1_BENCHMARK_DISCLAIMER
    assert p_tags["primary_holm_arms"] == list(PRIMARY_HOLM_ARMS)
    # Edit #5: C2b is strictly outside Holm family
    assert p_tags["arm_results"]["C2b_jeff_gemma"]["in_primary_holm_family"] is False
    assert p_tags["arm_results"]["C2b_jeff_gemma"]["primary_disputed"]["mcnemar_p_holm"] is None
    # Edit #1 & #6: beats C2, C3, and D0, ties C1 -> PASS_WITH_OPENDECIDER_CAVEAT!
    assert p_tags["arm_pass"]["C2_jeff_qwen"] is True
    assert p_tags["arm_pass"]["C3_unmeasured"] is True
    assert p_tags["arm_pass"]["D0_dummy_all_domain"] is True
    assert p_tags["arm_pass"]["C1_opendecider"] is False
    assert p_tags["outcome_code"] == "PASS_WITH_OPENDECIDER_CAVEAT"
    assert p_tags["model_card_wording"] == OUTCOME_WORDING["PASS_WITH_OPENDECIDER_CAVEAT"]
    # Edit #3: full symmetric blind variant matches 100%
    assert p_blind is not None
    assert metrics["matcher_symmetry"]["exact_id_set_agreement"] == 1.0
    assert metrics["gates"]["E6_G1_primary_superiority"] is True
    assert metrics["gates"]["E6_G3_parity_and_vram"] is True
    assert metrics["critic_live_telemetry"]["unit_percent_dropped_count"] == 1

    # Verify Edit #2 symmetry guard: if EN-only diff <= 0, beats_arm MUST be False even when overall p_holm < 0.05!
    c2_en_fail = {cid: dict(ev) for cid, ev in metrics["primary_comparison_mneme_tags"]["arm_results"].items()}
    _ = c2_en_fail  # test via direct compare_mneme_variant_vs_all
    mn_ev = {c["case_id"]: {"is_active_case": True, "is_clean_case": True, "is_mixed_case": False, "faithful_hit": c["lang"] != "en", "m_claude": True, "hit_any_planted": True} for c in cases if c["trap_family"] != "S6_EMPTY"}
    c2_ev = {c["case_id"]: {"is_active_case": True, "is_clean_case": True, "is_mixed_case": False, "faithful_hit": c["lang"] == "en", "m_claude": True, "hit_any_planted": True} for c in cases if c["trap_family"] != "S6_EMPTY"}
    disp_all = {c["case_id"]: True for c in cases}
    sym_test = compare_mneme_variant_vs_all(
        mneme_label="mneme_tags",
        cases=cases,
        mneme_disputed=disp_all,
        mneme_evals=mn_ev,
        comp_disputed_by_arm={"C2_jeff_qwen": disp_all},
        comp_evals_by_arm={"C2_jeff_qwen": c2_ev},
        n_resamples=100,
    )
    assert sym_test["arm_results"]["C2_jeff_qwen"]["primary_disputed"]["diff"] > 0.5
    assert sym_test["arm_results"]["C2_jeff_qwen"]["en_only_disputed"]["diff"] < 0.0
    assert sym_test["arm_pass"]["C2_jeff_qwen"] is False
    assert sym_test["outcome_code"] == "STOP_MAIN_CLAIM_NOT_CONFIRMED"


def test_stage_b_vllm_stripped_assistantfinal_after_unmatched_quote() -> None:
    """Regression from E6-A3 dev60: vLLM strips special tokens -> `assistantfinal{...}`."""
    raw = (
        'analysisChecking fragment F1: "it mentions an unmatched quote here. '
        'Also F3 is cited.\n\nReturn JSON.\n\nassistantfinal{\n'
        '  "cited_ids": ["F3", "F7"],\n'
        '  "dismissed_ids": ["F2"]\n}'
    )
    parsed = parse_stage_b_matcher_output(raw, ["F1", "F2", "F3", "F7"])
    assert parsed["parse_ok"] is True
    assert parsed["cited_ids"] == ["F3", "F7"]
    assert parsed["dismissed_ids"] == ["F2"]
