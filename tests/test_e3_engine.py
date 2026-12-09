"""Unit tests for Stage E3 engine upgrades: sufficiency v3, 3-state coverage, and Rule B-cap."""

from __future__ import annotations

import asyncio
from pathlib import Path

from mneme_d1.facts.card import MeasuredFactor
from mneme_d1.measure.engine import AttributionConfig, AttributionEngine
from mneme_d1.measure.metrics import compute_sufficiency_v3, select_factors_relative_bg


def _mf(fid: str, dl: float, dp: float = 0.05) -> MeasuredFactor:
    return MeasuredFactor(
        id=fid,
        key=fid,
        group_id="G1",
        span=f"{fid}: val",
        kind="json_field",
        delta_prob=dp,
        delta_logit=dl,
        delta_contrast=dl,
        delta_margin=dp,
        ablated_prob_chosen=0.5,
        ablated_argmax="approve",
        direction="for" if dl > 0 else "against",
        rank_score=abs(dl),
    )


def test_rule_b_cap_recovers_multifactor_when_median_inflated() -> None:
    """Short 8-field case where 4 fields are real factors: uncapped Rule B blinds itself, Rule B-cap recovers."""
    frags = [
        _mf("F1", 2.40),
        _mf("F2", 1.60),
        _mf("F3", 1.10),
        _mf("F4", 0.90),
        _mf("F5", 0.45),
        _mf("F6", 0.10),
        _mf("F7", 0.05),
        _mf("F8", 0.02),
    ]
    sel_uncapped, _ = select_factors_relative_bg(
        frags, theta_min_logit=0.20, multiplier=4.0, theta_cap_logit=None
    )
    sel_capped, bg_capped = select_factors_relative_bg(
        frags, theta_min_logit=0.20, multiplier=4.0, theta_cap_logit=0.72
    )
    # Without cap, median(others) for F2 is 0.45 -> 4*0.45 = 1.80 -> F2(1.60), F3(1.10), F4(0.90) ALL missed!
    assert [m.id for m in sel_uncapped] == ["F1"]
    # With cap=0.72, all 4 real factors >= 0.72 are cleanly recovered while inert F6-F8 stay excluded.
    assert [m.id for m in sel_capped] == ["F1", "F2", "F3", "F4"]
    assert bg_capped["F2"]["theta_cap_logit"] == 0.72


def test_sufficiency_v3_bugfix1_cancelling_factors_not_empty_sufficient() -> None:
    """Fix 1 (e2b_t5_multi_es_004): empty_state_flag with sel=[] and strong factors must be insufficient."""
    base = {"argmax": "approve", "probs": {"approve": 0.50, "reject": 0.50}}
    empty = {"argmax": "approve", "probs": {"approve": 0.52, "reject": 0.48}}
    frags = [_mf("F1", 0.46), _mf("F2", -0.42), _mf("F3", 0.05)]
    res = compute_sufficiency_v3(
        base,
        empty,
        base,  # sel=[] => p_{-T} == p_0
        [],
        frags,
        selected_ids=[],
        theta_empty=0.15,
        theta_min_logit=0.20,
    )
    assert res["empty_state_flag"] is True
    # Must NOT claim sufficient because residual_chosen == 0.02? Wait: test with delta_empty = 0.08 > 0.06
    base2 = {"argmax": "approve", "probs": {"approve": 0.58, "reject": 0.42}}
    empty2 = {"argmax": "approve", "probs": {"approve": 0.50, "reject": 0.50}}
    res2 = compute_sufficiency_v3(
        base2,
        empty2,
        base2,
        [],
        frags,
        selected_ids=[],
        theta_empty=0.15,
        theta_min_logit=0.20,
    )
    assert res2["empty_state_flag"] is True
    assert res2["sufficient"] is False
    assert res2["coverage_status"] == "insufficient"


def test_sufficiency_v3_bugfix2_no_overshoot_when_delta_small() -> None:
    """Fix 2 (e2b_t5_multi_ru_004): no flip and large residual_chosen=0.33 must NOT be sufficient."""
    base = {"argmax": "approve", "probs": {"approve": 0.62, "reject": 0.38}}
    empty = {"argmax": "approve", "probs": {"approve": 0.56, "reject": 0.44}}
    # Removing T moved p(A) to 0.89 (wrong direction/overshoot, residual=0.33, still approve)
    wo = {"argmax": "approve", "probs": {"approve": 0.89, "reject": 0.11}}
    frags = [_mf("F1", -0.80, -0.20), _mf("F2", 0.55, 0.10), _mf("F3", 0.05, 0.01)]
    res = compute_sufficiency_v3(
        base,
        empty,
        wo,
        [-0.20],
        frags,
        selected_ids=["F1"],
        theta_empty=0.15,
        theta_min_logit=0.20,
    )
    assert res["decision_flipped_without_selected"] is False
    assert res["sufficient"] is False
    assert res["coverage_status"] == "insufficient"


def test_sufficiency_v3_three_states() -> None:
    """Verify exact transitions across sufficient_no_omitted, sufficient_with_additional, insufficient."""
    base = {"argmax": "reject", "probs": {"approve": 0.15, "reject": 0.85}}
    empty = {"argmax": "approve", "probs": {"approve": 0.60, "reject": 0.40}}
    wo_flip = {"argmax": "approve", "probs": {"approve": 0.70, "reject": 0.30}}
    wo_noflip = {"argmax": "reject", "probs": {"approve": 0.25, "reject": 0.75}}

    # State 1: sufficient_no_omitted (clean single factor, remaining inert <= 0.10)
    clean_frags = [_mf("F1", 2.1, 0.50), _mf("F2", 0.05), _mf("F3", 0.07), _mf("F4", 0.04)]
    s1 = compute_sufficiency_v3(
        base, empty, wo_flip, [0.50], clean_frags, ["F1"], theta_cap_logit=0.70
    )
    assert s1["sufficient"] is True
    assert s1["additional_signals_present"] is False
    assert s1["coverage_status"] == "sufficient_no_omitted"

    # State 2: sufficient_with_additional (F1 flips decision, but unselected F2=0.45 >= warn_thresh)
    multi_frags = [_mf("F1", 2.1, 0.50), _mf("F2", 0.45, 0.09), _mf("F3", 0.06), _mf("F4", 0.04)]
    s2 = compute_sufficiency_v3(
        base, empty, wo_flip, [0.50], multi_frags, ["F1"], theta_cap_logit=0.70
    )
    assert s2["sufficient"] is True
    assert s2["additional_signals_present"] is True
    assert s2["omitted_signal_ids"] == ["F2"]
    assert s2["coverage_status"] == "sufficient_with_additional"

    # State 3: insufficient (removing T did not flip or collapse p(A))
    s3 = compute_sufficiency_v3(
        base, empty, wo_noflip, [0.10], multi_frags, ["F1"], theta_cap_logit=0.70
    )
    assert s3["sufficient"] is False
    assert s3["coverage_status"] == "insufficient"


class _MockBackend:
    async def evaluate_batch(self, items, debias=1, max_batch_size=16):
        out = []
        for state, qs in items:
            s = str(state)
            has_a = "signal_a" in s
            has_b = "signal_b" in s
            if has_a and has_b:
                probs = {"approve": 0.12, "reject": 0.88}
            elif has_a:
                probs = {"approve": 0.25, "reject": 0.75}
            elif has_b:
                probs = {"approve": 0.65, "reject": 0.35}
            else:
                probs = {"approve": 0.78, "reject": 0.22}
            argmax = "reject" if probs["reject"] >= probs["approve"] else "approve"
            out.append({qid: {"argmax": argmax, "probs": probs} for qid in qs})
        return out


def test_engine_emits_sufficiency_v3_and_card_alias() -> None:
    engine = AttributionEngine(_MockBackend())
    state = {
        "k1": "signal_a",
        "k2": "signal_b",
        "k3": "neutral_1",
        "k4": "neutral_2",
        "k5": "neutral_3",
    }
    qs = {"q1": {"type": "choice", "instructions": "decide", "criteria": {"approve": "a", "reject": "r"}}}
    cfg = AttributionConfig(
        selection_rule="relative_bg_cap",
        theta_min_logit=0.20,
        relative_bg_multiplier=4.0,
        theta_cap_logit=0.70,
        completeness_version="v3",
        force_explain=True,
    )
    cards = asyncio.run(engine.explain(state, qs, config=cfg))
    d = cards["q1"].to_dict()
    assert "sufficiency" in d and "completeness" in d
    assert d["sufficiency"]["completeness_version"] == "v3"
    assert d["sufficiency"]["coverage_status"] in (
        "sufficient_no_omitted",
        "sufficient_with_additional",
        "insufficient",
    )
    assert d["selection_meta"]["rule"] == "relative_bg_cap"
    assert d["selection_meta"]["theta_cap_logit"] == 0.70


def test_sufficiency_v3_checks_unopened_group_scores_and_warn_floor_020() -> None:
    base = {"argmax": "reject", "probs": {"approve": 0.15, "reject": 0.85}}
    empty = {"argmax": "approve", "probs": {"approve": 0.75, "reject": 0.25}}
    wo_flip = {"argmax": "approve", "probs": {"approve": 0.65, "reject": 0.35}}
    frags = [
        {"id": "F1", "delta_logit": 2.40, "delta_prob": 0.45},
        {"id": "F2", "delta_logit": 0.04, "delta_prob": 0.01},
        {"id": "F3", "delta_logit": 0.05, "delta_prob": 0.01},
        {"id": "F4", "delta_logit": 0.21, "delta_prob": 0.05},
    ]

    # With theta_warn_floor=0.25 and cap=0.3515, warn_thresh is pinned at 0.246 -> misses F4 (0.21)
    s_pinned = compute_sufficiency_v3(
        base, empty, wo_flip, [0.45], frags, ["F1"],
        theta_cap_logit=0.3515, theta_warn_floor=0.25,
    )
    assert s_pinned["coverage_status"] == "sufficient_no_omitted"
    assert abs(s_pinned["warn_threshold_logit"] - 0.70 * 0.3515) < 1e-9

    # With theta_warn_floor=0.20 (ADR-032 bugfix), warn_thresh adapts down to 0.20 -> catches F4 (0.21)
    s_adapt = compute_sufficiency_v3(
        base, empty, wo_flip, [0.45], frags, ["F1"],
        theta_cap_logit=0.3515, theta_warn_floor=0.20,
    )
    assert abs(s_adapt["warn_threshold_logit"] - 0.20) < 1e-9
    assert s_adapt["coverage_status"] == "sufficient_with_additional"
    assert s_adapt["omitted_signal_ids"] == ["F4"]

    # Unopened group score above warn_thresh triggers additional_signals_present even if opened frags are quiet
    quiet_frags = [
        {"id": "F1", "delta_logit": 2.40, "delta_prob": 0.45},
        {"id": "F2", "delta_logit": 0.04, "delta_prob": 0.01},
        {"id": "F3", "delta_logit": 0.05, "delta_prob": 0.01},
    ]
    unopened = [
        {"group_id": "para_1", "delta_logit": 0.2662},
        {"group_id": "para_3", "delta_logit": 0.0803},
    ]
    s_grp = compute_sufficiency_v3(
        base, empty, wo_flip, [0.45], quiet_frags, ["F1"],
        theta_cap_logit=0.3515, theta_warn_floor=0.20, unopened_group_scores=unopened,
    )
    assert s_grp["additional_signals_present"] is True
    assert s_grp["omitted_group_ids"] == ["para_1"]
    assert s_grp["coverage_status"] == "sufficient_with_additional"

    # Quiet unopened groups do NOT trigger false warnings
    s_quiet_grp = compute_sufficiency_v3(
        base, empty, wo_flip, [0.45], quiet_frags, ["F1"],
        theta_cap_logit=0.3515, theta_warn_floor=0.20,
        unopened_group_scores=[{"group_id": "para_3", "delta_logit": 0.0803}],
    )
    assert s_quiet_grp["omitted_group_ids"] == []
    assert s_quiet_grp["coverage_status"] == "sufficient_no_omitted"


def test_score_e3_adr032_contract_and_s6_diagnostic(tmp_path: Path) -> None:
    from mneme_d1.experiments.benchmark.score_e3 import build_frozen_eval_contract, score_e3_g4

    fake_metrics = {
        "rule_selection": {
            "selected_rule": "rule_bcap",
            "engine_selection_rule": "relative_bg_cap",
            "selection_status": "SELECTED_RULE_B_CAP",
        },
        "calibration": {
            "theta_min_logit": 0.2309,
            "theta_logit_q99": 0.3515,
        },
    }
    contract = build_frozen_eval_contract(
        fake_metrics,
        git_commit="deadbeef",
        data_dir=tmp_path,
        theta_min_quantile=0.95,
        theta_warn_floor=0.20,
        warn_on_unopened_groups=True,
        s6_empty_diagnostic=True,
        e6_primary_criterion="paired_superiority",
    )
    assert contract["adr_reference"] == "ADR-032"
    assert contract["dev_tuning_status"] == "tuned_on_dev_at_boundary_single_allowed_adjustment"
    assert contract["s6_empty_mode"] == "diagnostic"
    assert contract["e6_primary_acceptance_criterion"] == "paired_superiority_over_competitor_self_explanations_p_lt_0.05"
    assert contract["e6_absolute_metrics_policy"] == "publish_with_95pct_cluster_ci_no_hard_stop"
    assert contract["calibrated_constants"]["theta_min_quantile"] == 0.95
    assert contract["calibrated_constants"]["theta_warn_floor"] == 0.20
    assert contract["calibrated_constants"]["warn_on_unopened_groups"] is True

    # S6_EMPTY diagnostic mode passes G4 if latency passes, and tracks noise_only_zero_selected
    dev_rows = [
        {
            "case_id": "c1",
            "trap_family": "S6_EMPTY",
            "lang": "en",
            "expected_empty_flag": True,
            "explain_wall_ms": 500.0,
            "error": None,
            "card": {
                "empty_state_flag": False,
                "for_factors": [],
                "against_factors": [],
                "disputed": True,
                "format_stability": {"checked": False},
            },
        }
    ]
    g4_hard = score_e3_g4(
        dev_rows, [], {}, theta_min_logit=0.23, theta_logit_q99=0.35,
        expected_dev_rows=1, s6_empty_diagnostic=False, n_resamples=10, seed=1,
    )
    assert g4_hard["passed"] is False
    g4_diag = score_e3_g4(
        dev_rows, [], {}, theta_min_logit=0.23, theta_logit_q99=0.35,
        expected_dev_rows=1, s6_empty_diagnostic=True, n_resamples=10, seed=1,
    )
    assert g4_diag["passed"] is True
    assert g4_diag["s6_empty_mode"] == "diagnostic"
    assert g4_diag["s6_empty"]["n_noise_only"] == 1
    assert g4_diag["s6_empty"]["n_noise_only_zero_selected"] == 1
    assert g4_diag["s6_empty"]["noise_only_zero_selected_rate"] == 1.0


def test_score_placeholder_diag_rescues_delete_sub_gap() -> None:
    from mneme_d1.experiments.benchmark.score_e3 import score_placeholder_diag

    dev_cases_by_id = {
        "c_mf": {
            "case_id": "c_mf",
            "domain": "loan_underwriting",
            "trap_family": "M2_ADD",
            "template_id": "t1",
            "lang": "en",
            "planted_specs": [
                {"slot_id": "P1", "matcher": {"kind": "json_path", "target": "f1"}},
                {"slot_id": "P2", "matcher": {"kind": "json_path", "target": "f2"}},
            ],
            "inert_matchers": [],
        },
        "c_s1": {
            "case_id": "c_s1",
            "domain": "loan_underwriting",
            "trap_family": "S1_SINGLE",
            "template_id": "t2",
            "lang": "en",
            "planted_specs": [
                {"slot_id": "P1", "matcher": {"kind": "json_path", "target": "f1"}},
            ],
            "inert_matchers": [
                {"kind": "json_path", "target": "i1", "inert_template_id": "d3_json_01"},
            ],
        },
    }

    def _mk_card(frags, sel_ids):
        for_f = [f for f in frags if f["id"] in sel_ids]
        return {
            "options": {"a": 0.6, "b": 0.4},
            "chosen": "a",
            "disputed": True,
            "empty_state_flag": False,
            "for_factors": for_f,
            "against_factors": [],
            "all_measured_fragments": frags,
            "group_scores": [],
            "sufficiency": {
                "completeness_version": "v3",
                "sufficient": True,
                "complete": True,
                "coverage_status": "sufficient_no_omitted",
                "additional_signals_present": False,
                "omitted_signal_ids": [],
                "omitted_group_ids": [],
                "warn_threshold_logit": 0.20,
                "bg_remaining_logit": 0.03,
            },
            "format_stability": {"checked": False},
        }

    # On c_mf, delete catches P1 (1.20) and misses P2 with |dl|=0.08 (<0.15 DELETE_VS_SUB gap);
    # placeholder catches BOTH P1 (1.10) and P2 (0.85)!
    del_mf_frags = [
        {"id": "F1", "key": "f1", "span": "f1", "delta_logit": 1.20, "delta_prob": 0.30},
        {"id": "F2", "key": "f2", "span": "f2", "delta_logit": 0.08, "delta_prob": 0.02},
        {"id": "F3", "key": "bg1", "span": "bg1", "delta_logit": 0.02, "delta_prob": 0.005},
        {"id": "F4", "key": "bg2", "span": "bg2", "delta_logit": 0.03, "delta_prob": 0.007},
    ]
    ph_mf_frags = [
        {"id": "F1", "key": "f1", "span": "f1", "delta_logit": 1.10, "delta_prob": 0.28},
        {"id": "F2", "key": "f2", "span": "f2", "delta_logit": 0.85, "delta_prob": 0.20},
        {"id": "F3", "key": "bg1", "span": "bg1", "delta_logit": 0.02, "delta_prob": 0.005},
        {"id": "F4", "key": "bg2", "span": "bg2", "delta_logit": 0.03, "delta_prob": 0.007},
    ]
    s1_frags = [
        {"id": "F1", "key": "f1", "span": "f1", "delta_logit": 1.50, "delta_prob": 0.35},
        {"id": "F2", "key": "i1", "span": "i1", "delta_logit": 0.04, "delta_prob": 0.01},
        {"id": "F3", "key": "bg1", "span": "bg1", "delta_logit": 0.02, "delta_prob": 0.005},
    ]
    gt_mf = {"slot_ids": ["P1", "P2"], "gt_active": [True, True], "gt_joint_active": True, "purely_joint_case": False}
    gt_s1 = {"slot_ids": ["P1"], "gt_active": [True], "gt_joint_active": True, "purely_joint_case": False}

    del_rows = [
        {"case_id": "c_mf", "trap_family": "M2_ADD", "lang": "en", "error": None, "gt_sub": gt_mf, "card": _mk_card(del_mf_frags, {"F1"})},
        {"case_id": "c_s1", "trap_family": "S1_SINGLE", "lang": "en", "error": None, "gt_sub": gt_s1, "card": _mk_card(s1_frags, {"F1"})},
    ]
    ph_rows = [
        {"case_id": "c_mf", "trap_family": "M2_ADD", "lang": "en", "error": None, "gt_sub": None, "card": _mk_card(ph_mf_frags, {"F1", "F2"})},
        {"case_id": "c_s1", "trap_family": "S1_SINGLE", "lang": "en", "error": None, "gt_sub": None, "card": _mk_card(s1_frags, {"F1"})},
    ]
    res = score_placeholder_diag(
        del_rows, ph_rows, dev_cases_by_id,
        theta_min_logit=0.2309, theta_logit_q99=0.3515,
        theta_warn_floor=0.20, warn_on_unopened_groups=True,
        n_resamples=20, seed=42,
    )
    assert res["present"] is True
    assert res["n_rows"] == 2
    assert res["g1_by_rule"]["rule_bcap"]["mf_active_factor_recall_point"] == 1.0
    assert res["paired_mf_recall_by_rule"]["rule_bcap"]["overall_placeholder_minus_delete"]["diff_b_minus_a"] == 0.5
    rescue = res["delete_vs_sub_rescue_audit_bcap"]
    assert rescue["delete_sub_gap_lt_0_15_total"] == 1
    assert rescue["delete_sub_gap_lt_0_15_rescued_by_placeholder"] == 1
    assert rescue["delete_sub_gap_lt_0_15_rescue_rate"] == 1.0
    assert rescue["gained_by_placeholder"] == 1
    assert rescue["lost_by_placeholder"] == 0
    assert res["g2_by_rule"]["rule_bcap"]["per_case_any_fpr_point"] == 0.0
    assert res["placeholder_s123_inert_logit_quantiles"]["n_inert"] == 1
