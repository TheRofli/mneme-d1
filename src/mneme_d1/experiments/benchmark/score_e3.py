"""Deterministic Stage E3 scorer (`protocols/E3-benchmark-2026-12-05.md` §§3–6, all 4 reviewer edits).

Reads ONLY `runs/<run>/raw/*` + `data_dir` (`calib.jsonl`, `dev.jsonl`, `manifest.sha256` —
NEVER opens `test.jsonl` for attribution!) + run metadata files, evaluates:
- Disputed-only `log_odds` calibration + per-`(lang, inert_template_id)` lexical-collision audit.
- Both `Rule B-cap` (`relative_bg_cap`) and `Rule B` (`relative_bg`) identically across
  `E3-G1`, `E3-G2`, and `E3-G3`, including:
    * Edit #1: OR/AND marginal substitution activity + purely-joint closure in `E3-G1` & `E3-G3`.
    * Edit #2: Pre-registered deterministic rule selection (`Rule B-cap` vs `Rule B` vs `STOP`)
      and `build_frozen_eval_contract(...)` -> `frozen_eval_contract.json`.
    * Edit #3: Primary 95% cluster bootstrap by `case_id` (`10 000`, `seed=20261205`) PLUS
      diagnostic template-clustered bootstrap by `(domain, trap_family, template_id)`.
- All 7 formal gates (`E3-G0` .. `E3-G6`), strict `E3-Test` quarantine check, zero `NaN`/`Inf`.

CLI usage:
  python -m mneme_d1.experiments.benchmark.score_e3 \
      --run-dir runs/2026-12-05_E3_benchmark_a100 \
      --data-dir data/raw/e3_staging \
      [--require-gpu-artifacts] [--write-contract-to path/to/frozen_eval_contract.json]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.attribution.score_e2 import (
    EXPECTED_MODEL_SAFETENSORS_SHA256,
    REQUIRED_E2_RUN_FILES,
    _assert_finite_json,
    _cluster_bootstrap_mean_ci,
    _frag_id_num,
    _paired_bootstrap_diff_ci,
    _percentiles_ext,
    linear_quantile,
    matcher_matches_factor,
)
from mneme_d1.experiments.benchmark.build_e3_suite import (
    E3_CALIB_DOMAINS,
    E3_DEV_DOMAINS,
    E3_LANGS,
    E3_TEST_DOMAINS,
)
from mneme_d1.experiments.benchmark.verify_test_health_blind import (
    MULTIFACTOR_FAMILIES_E3,
    TEST_HEALTH_MIN_DISPUTED_RATE,
    TEST_HEALTH_MIN_JOINT_ACTIVE_RATE,
    THETA_EMPTY_E3,
)
from mneme_d1.measure.metrics import compute_sufficiency_v3, select_factors_relative_bg

BOOTSTRAP_SEED_E3: int = 20261205
BOOTSTRAP_RESAMPLES_E3: int = 10000

# Pre-registered frozen constants (Protocol E3 §4.3 — NEVER tuned after viewing results!)
K_SEL_E3: float = 4.0
THETA_MIN_FLOOR_E3: float = 0.20
K_WARN_E3: float = 2.8
THETA_WARN_FLOOR_E3: float = 0.25
WARN_CAP_RATIO_E3: float = 0.70
INERT_COLLISION_MEDIAN_LOGIT: float = 0.35

MIN_CALIB_INERT_DISPUTED_E3: int = 1200
MIN_CALIB_INERT_PER_LANG_E3: int = 150
MIN_DEV_DISPUTED_RATE_E3: float = 0.55

SINGLE_FPR_FAMILIES_E3: tuple[str, ...] = ("S1_SINGLE", "S2_CONFLICT", "S3_JUNK")
ALL_DEV_FAMILIES_E3: tuple[str, ...] = (
    "M2_ADD",
    "M3_ADD",
    "M_OR",
    "M_AND",
    "S7_LONG",
    "S1_SINGLE",
    "S2_CONFLICT",
    "S3_JUNK",
    "S6_EMPTY",
)

EXPECTED_EXACT_RAW_COUNTS_E3: dict[str, int] = {
    "calib_e3.jsonl": 240,
    "dev_e3.jsonl": 360,
    "dev_s7_flat_loo.jsonl": 36,
    "test_gt_elephant1.jsonl": 600,
}

PERMITTED_TEST_RAW_FILES: frozenset[str] = frozenset(
    {"test_gt_elephant1.jsonl", "test_health_summary.json"}
)


# ---------------------------------------------------------------------------
# Disputed-only log-odds calibration + Nebelgrau inert template audit
# ---------------------------------------------------------------------------

def calibrate_e3_from_calib_rows(
    calib_rows: list[dict[str, Any]],
    calib_cases_by_id: dict[str, dict[str, Any]],
    *,
    theta_min_quantile: float = 0.90,
    theta_warn_floor: float = THETA_WARN_FLOOR_E3,
) -> dict[str, Any]:
    """Compute E3 disputed-only `log_odds` thresholds + per-`(lang, inert_template_id)` collision audit."""
    inert_disp_logit: list[float] = []
    inert_disp_prob: list[float] = []
    inert_all_logit: list[float] = []
    inert_all_prob: list[float] = []

    by_lang_disp_logit: dict[str, list[float]] = {lg: [] for lg in E3_LANGS}
    by_lang_cases_total: dict[str, int] = {lg: 0 for lg in E3_LANGS}
    by_lang_cases_disp: dict[str, int] = {lg: 0 for lg in E3_LANGS}

    template_vals: dict[tuple[str, str], list[float]] = defaultdict(list)

    n_cases_ok = 0
    n_cases_disp = 0
    unmatched_inerts = 0

    for row in calib_rows:
        if row.get("error") is not None or not row.get("card"):
            continue
        cid = str(row["case_id"])
        case = calib_cases_by_id[cid]
        lang = str(case["lang"])
        card = row["card"]
        is_disp = bool(card["disputed"])

        n_cases_ok += 1
        by_lang_cases_total[lang] = by_lang_cases_total.get(lang, 0) + 1
        if is_disp:
            n_cases_disp += 1
            by_lang_cases_disp[lang] = by_lang_cases_disp.get(lang, 0) + 1

        measured = card["all_measured_fragments"]
        for im in case.get("inert_matchers", []):
            hits = [m for m in measured if matcher_matches_factor(m, im)]
            if len(hits) != 1:
                unmatched_inerts += 1
                continue
            dl = abs(float(hits[0]["delta_logit"]))
            dp = abs(float(hits[0]["delta_prob"]))
            inert_all_logit.append(dl)
            inert_all_prob.append(dp)
            tpl_id = str(im.get("inert_template_id") or im.get("target"))
            template_vals[(lang, tpl_id)].append(dl)
            if is_disp:
                inert_disp_logit.append(dl)
                inert_disp_prob.append(dp)
                by_lang_disp_logit.setdefault(lang, []).append(dl)

    if not inert_all_logit:
        raise ValueError("No inert fragments matched in calib_e3 rows")

    if inert_disp_logit:
        calibration_fallback = False
        src_logit = inert_disp_logit
        src_prob = inert_disp_prob
    else:
        calibration_fallback = True
        src_logit = inert_all_logit
        src_prob = inert_all_prob

    q90_logit = linear_quantile(src_logit, 0.90)
    q95_logit = linear_quantile(src_logit, 0.95)
    q_min_logit = linear_quantile(src_logit, float(theta_min_quantile))
    q99_logit = linear_quantile(src_logit, 0.99)
    theta_min_logit = max(THETA_MIN_FLOOR_E3, q_min_logit)
    theta_logit_q99 = max(THETA_MIN_FLOOR_E3, q99_logit)

    per_lang: dict[str, Any] = {}
    for lg in E3_LANGS:
        vals = by_lang_disp_logit.get(lg, [])
        per_lang[lg] = {
            "n_cases_total": by_lang_cases_total.get(lg, 0),
            "n_cases_disputed": by_lang_cases_disp.get(lg, 0),
            "n_inert_disputed": len(vals),
            "q90_logit": linear_quantile(vals, 0.90) if vals else None,
            "q99_logit": linear_quantile(vals, 0.99) if vals else None,
            "max_logit": max(vals) if vals else None,
        }

    # Per-(lang, inert_template_id) lexical collision audit (Nebelgrau guard, Protocol §2)
    template_audit: list[dict[str, Any]] = []
    collision_templates: list[dict[str, Any]] = []
    for (lg, tpl_id), vals in sorted(template_vals.items()):
        med = linear_quantile(vals, 0.50)
        mx = max(vals)
        is_col = bool(med >= INERT_COLLISION_MEDIAN_LOGIT)
        entry = {
            "lang": lg,
            "inert_template_id": tpl_id,
            "n_obs": len(vals),
            "median_abs_logit": med,
            "max_abs_logit": mx,
            "potential_lexical_collision": is_col,
        }
        template_audit.append(entry)
        if is_col:
            collision_templates.append(entry)

    return {
        "n_cases_total": n_cases_ok,
        "n_cases_disputed": n_cases_disp,
        "disputed_rate_calib": (n_cases_disp / n_cases_ok) if n_cases_ok else 0.0,
        "n_inert_total": len(inert_all_logit),
        "n_inert_disputed": len(inert_disp_logit),
        "unmatched_inert_matchers": unmatched_inerts,
        "calibration_fallback": calibration_fallback,
        "q90_logit_disputed": q90_logit,
        "q95_logit_disputed": q95_logit,
        "theta_min_quantile": float(theta_min_quantile),
        "q99_logit_disputed": q99_logit,
        "max_inert_logit_disputed": max(src_logit),
        "q99_prob_disputed": linear_quantile(src_prob, 0.99),
        "theta_min_logit": theta_min_logit,
        "theta_logit_q99": theta_logit_q99,
        "theta_empty_v3": THETA_EMPTY_E3,
        "k_sel": K_SEL_E3,
        "k_warn": K_WARN_E3,
        "theta_warn_floor": float(theta_warn_floor),
        "warn_cap_ratio": WARN_CAP_RATIO_E3,
        "by_lang": per_lang,
        "inert_template_audit": {
            "collision_threshold_median_logit": INERT_COLLISION_MEDIAN_LOGIT,
            "n_templates_audited": len(template_audit),
            "n_lexical_collisions": len(collision_templates),
            "collision_templates": collision_templates,
            "templates": template_audit,
        },
    }


# ---------------------------------------------------------------------------
# Selection rules (`rule_bcap` vs `rule_b`) & sufficiency v3 helpers
# ---------------------------------------------------------------------------

def _rank_logit(measured: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        measured,
        key=lambda m: (-abs(float(m["delta_logit"])), _frag_id_num(str(m["id"])), str(m["id"])),
    )


def _select_e3_rule(
    measured: list[dict[str, Any]],
    *,
    rule: str,
    theta_min_logit: float,
    theta_logit_q99: float,
    max_factors: int = 5,
) -> tuple[list[dict[str, Any]], set[str]]:
    if not measured:
        return [], set()
    if rule == "rule_bcap":
        cap: float | None = theta_logit_q99
    elif rule == "rule_b":
        cap = None
    else:
        raise ValueError(f"Unsupported E3 selection rule: {rule!r}")
    selected, bg_map = select_factors_relative_bg(
        measured,
        theta_min_logit=theta_min_logit,
        multiplier=K_SEL_E3,
        theta_cap_logit=cap,
        max_factors=max_factors,
    )
    uncapped = {fid for fid, info in bg_map.items() if info["selected_before_cap"]}
    return selected, uncapped


def _card_selected_ids(card: dict[str, Any]) -> set[str]:
    return {
        str(m["id"])
        for m in list(card.get("for_factors", [])) + list(card.get("against_factors", []))
    }


def _coverage_status_for_rule(
    row: dict[str, Any],
    selected: list[dict[str, Any]],
    *,
    rule: str,
    theta_min_logit: float,
    theta_logit_q99: float,
    theta_warn_floor: float = THETA_WARN_FLOOR_E3,
    warn_on_unopened_groups: bool = False,
) -> dict[str, Any]:
    """Compute exact `sufficiency v3` (`coverage_status`) for `rule_bcap` or `rule_b`."""
    card = row["card"]
    suff = card.get("sufficiency") or card.get("completeness") or {}
    measured = card["all_measured_fragments"]
    sel_ids = {str(m["id"]) for m in selected}
    card_sel_ids = _card_selected_ids(card)

    # If the rule selected the exact same set as the card and card sufficiency matches
    # the requested warn_on_unopened_groups mode, use the card's exact sufficiency v3!
    has_group_field = "omitted_group_ids" in suff
    card_matches_mode = (not warn_on_unopened_groups) or has_group_field
    if sel_ids == card_sel_ids and suff.get("completeness_version") == "v3" and card_matches_mode:
        # Also verify theta_warn_floor matches when no custom floor override was requested
        if abs(float(theta_warn_floor) - THETA_WARN_FLOOR_E3) < 1e-12 or abs(
            float(suff.get("warn_threshold_logit", 0.0))
            - min(
                max(float(theta_warn_floor), K_WARN_E3 * float(suff.get("bg_remaining_logit", 0.0))),
                WARN_CAP_RATIO_E3 * float(theta_logit_q99),
            )
        ) < 1e-9:
            return dict(suff)

    base_ans = {
        "probs": dict(card["options"]),
        "argmax": str(card["chosen"]),
    }
    empty_ans = row.get("empty_ans")
    if empty_ans is None:
        # Fallback if empty_ans wasn't persisted separately
        if rule == "rule_bcap" and "coverage_status" in suff and card_matches_mode:
            return dict(suff)
        # Reconstruct minimal two-point approximation only if needed
        chosen = str(card["chosen"])
        p0_a = float(card["options"][chosen])
        p_emp_a = max(0.0, min(1.0, p0_a - float(suff.get("delta_chosen_from_empty", 0.0))))
        empty_argmax = str(suff.get("empty_argmax", chosen))
        others = [k for k in card["options"] if k != chosen]
        rem = max(0.0, 1.0 - p_emp_a)
        ep = {chosen: p_emp_a}
        for o in others:
            ep[o] = rem / len(others) if others else 0.0
        empty_ans = {"probs": ep, "argmax": empty_argmax}

    if not sel_ids:
        wo_ans = base_ans
    elif rule == "rule_b" and row.get("without_selected_rule_b_ans") is not None:
        wo_ans = row["without_selected_rule_b_ans"]
    elif sel_ids == card_sel_ids and row.get("without_selected_card_ans") is not None:
        wo_ans = row["without_selected_card_ans"]
    else:
        # Conservative fallback: if separate wo_ans wasn't recorded when rule differed, use base_ans
        wo_ans = base_ans

    unopened_groups = (
        [g for g in (card.get("group_scores") or []) if not bool(g.get("expanded"))]
        if warn_on_unopened_groups
        else None
    )

    return compute_sufficiency_v3(
        base_ans,
        empty_ans,
        wo_ans,
        [float(m["delta_prob"]) for m in selected],
        measured,
        sorted(sel_ids),
        theta_empty=THETA_EMPTY_E3,
        theta_min_logit=theta_min_logit,
        theta_cap_logit=theta_logit_q99,
        k_warn=K_WARN_E3,
        theta_warn_floor=float(theta_warn_floor),
        warn_cap_ratio=WARN_CAP_RATIO_E3,
        unopened_group_scores=unopened_groups,
    )


def _template_cluster_id(case: dict[str, Any]) -> str:
    return f"{case['domain']}|{case['trap_family']}|{case.get('template_id', 'default')}"


def _dual_ci(
    case_clusters: dict[str, list[float]],
    tpl_clusters: dict[str, list[float]],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Primary 95% cluster bootstrap by `case_id` + diagnostic bootstrap by `(domain, trap_family, template_id)`."""
    primary = _cluster_bootstrap_mean_ci(case_clusters, n_resamples=n_resamples, seed=seed)
    diag_tpl = _cluster_bootstrap_mean_ci(tpl_clusters, n_resamples=n_resamples, seed=seed + 17)
    return {
        **primary,
        "diagnostic_template_cluster_ci95": {
            "point": diag_tpl["point"],
            "ci95_low": diag_tpl["ci95_low"],
            "ci95_high": diag_tpl["ci95_high"],
            "n_template_clusters": diag_tpl["n_clusters"],
            "n_items": diag_tpl["n_items"],
        },
    }


def _is_format_stable(row: dict[str, Any]) -> bool:
    fs = (row.get("card") or {}).get("format_stability")
    return bool(fs and fs.get("checked") and not fs.get("format_unstable"))


def _is_format_unstable(row: dict[str, Any]) -> bool:
    fs = (row.get("card") or {}).get("format_stability")
    return bool(fs and fs.get("checked") and fs.get("format_unstable"))


def _active_target_matchers_for_case(
    case: dict[str, Any],
    gt_sub: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool]:
    """Return `(active_target_matchers, is_purely_joint)` strictly implementing Edit #1."""
    specs = case.get("planted_specs") or []
    gt_active = list(gt_sub.get("gt_active") or [])
    gt_joint = bool(gt_sub.get("gt_joint_active", False))

    if len(gt_active) == len(specs) and any(gt_active):
        return [sp["matcher"] for sp, act in zip(specs, gt_active) if act], False
    if gt_joint and specs:
        # Edit #1: purely joint case (gt_joint_active == True and len(gt_active) == 0)
        # enters denominator over all planted specs!
        return [sp["matcher"] for sp in specs], True
    return [], False


# ---------------------------------------------------------------------------
# Gate E3-G0: Calibration size + disputed rates + blind E3-Test health
# ---------------------------------------------------------------------------

def score_e3_g0(
    calib: dict[str, Any],
    dev_rows: list[dict[str, Any]],
    test_health: dict[str, Any] | None,
    *,
    min_calib_inert_disputed: int = MIN_CALIB_INERT_DISPUTED_E3,
    min_calib_inert_per_lang: int = MIN_CALIB_INERT_PER_LANG_E3,
) -> dict[str, Any]:
    ok_dev = [r for r in dev_rows if r.get("error") is None and r.get("card")]
    n_disp_dev = sum(1 for r in ok_dev if bool(r["card"]["disputed"]))
    dev_disp_rate = (n_disp_dev / len(ok_dev)) if ok_dev else 0.0

    calib_n_inert = int(calib["n_inert_disputed"])
    per_lang_inerts = {lg: int(calib["by_lang"][lg]["n_inert_disputed"]) for lg in E3_LANGS}
    calib_per_lang_ok = all(v >= min_calib_inert_per_lang for v in per_lang_inerts.values())
    calib_ok = bool(
        calib_n_inert >= min_calib_inert_disputed
        and calib_per_lang_ok
        and not calib["calibration_fallback"]
    )
    dev_ok = bool(len(ok_dev) > 0 and dev_disp_rate >= MIN_DEV_DISPUTED_RATE_E3)

    test_present = isinstance(test_health, dict)
    test_disp_rate = float(test_health["disputed_rate"]) if test_present and test_health.get("disputed_rate") is not None else None
    test_joint_rate = float(test_health["gt_joint_active_rate"]) if test_present and test_health.get("gt_joint_active_rate") is not None else None
    test_errors = int(test_health["n_errors"]) if test_present and test_health.get("n_errors") is not None else None
    test_ok = bool(
        test_present
        and test_errors == 0
        and test_disp_rate is not None
        and test_disp_rate >= TEST_HEALTH_MIN_DISPUTED_RATE
        and test_joint_rate is not None
        and test_joint_rate >= TEST_HEALTH_MIN_JOINT_ACTIVE_RATE
    )

    dev_disp_by_lang = {}
    for lg in E3_LANGS:
        sub = [r for r in ok_dev if r["lang"] == lg]
        dev_disp_by_lang[lg] = (sum(1 for r in sub if bool(r["card"]["disputed"])) / len(sub)) if sub else None

    return {
        "gate": "E3-G0",
        "passed": bool(calib_ok and dev_ok and test_ok),
        "calib_ok": calib_ok,
        "calib_n_inert_disputed": calib_n_inert,
        "calib_threshold_total": min_calib_inert_disputed,
        "calib_threshold_per_lang": min_calib_inert_per_lang,
        "calib_n_inert_disputed_by_lang": per_lang_inerts,
        "calib_per_lang_ok": calib_per_lang_ok,
        "dev_ok": dev_ok,
        "dev_n_cases": len(ok_dev),
        "dev_n_disputed": n_disp_dev,
        "dev_disputed_rate": dev_disp_rate,
        "dev_disputed_rate_by_lang": dev_disp_by_lang,
        "test_blind_ok": test_ok,
        "test_blind_present": test_present,
        "test_blind_disputed_rate": test_disp_rate,
        "test_blind_gt_joint_active_rate": test_joint_rate,
        "test_blind_n_errors": test_errors,
    }


# ---------------------------------------------------------------------------
# Gate E3-G1: Multifactor active_factor_recall + Single S1+S2+S3 recovery
# ---------------------------------------------------------------------------

def _score_g1_for_rule(
    dev_rows: list[dict[str, Any]],
    dev_cases_by_id: dict[str, dict[str, Any]],
    *,
    rule: str,
    theta_min_logit: float,
    theta_logit_q99: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    ok_rows = [r for r in dev_rows if r.get("error") is None and r.get("card")]

    def _eval_mf_slice(sub: list[dict[str, Any]]) -> dict[str, Any]:
        c_rec: dict[str, list[float]] = {}
        t_rec: dict[str, list[float]] = defaultdict(list)
        c_all: dict[str, list[float]] = {}
        t_all: dict[str, list[float]] = defaultdict(list)
        c_any: dict[str, list[float]] = {}
        t_any: dict[str, list[float]] = defaultdict(list)
        micro_hits = 0
        micro_total = 0
        n_purely_joint = 0

        for r in sub:
            cid = str(r["case_id"])
            case = dev_cases_by_id[cid]
            gt_sub = r.get("gt_sub") or {}
            targets, is_pj = _active_target_matchers_for_case(case, gt_sub)
            if not targets:
                continue
            if is_pj:
                n_purely_joint += 1
            measured = r["card"]["all_measured_fragments"]
            selected, _ = _select_e3_rule(
                measured, rule=rule, theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99
            )
            hits = sum(1 for tm in targets if any(matcher_matches_factor(m, tm) for m in selected))
            rec = hits / float(len(targets))
            all_hit = 1.0 if hits == len(targets) else 0.0
            any_hit = 1.0 if hits >= 1 else 0.0

            micro_hits += hits
            micro_total += len(targets)
            c_rec[cid] = [rec]
            c_all[cid] = [all_hit]
            c_any[cid] = [any_hit]
            tid = _template_cluster_id(case)
            t_rec[tid].append(rec)
            t_all[tid].append(all_hit)
            t_any[tid].append(any_hit)

        return {
            "n_total_cases": len(sub),
            "n_active_cases": len(c_rec),
            "n_purely_joint_cases": n_purely_joint,
            "n_active_factors_total": micro_total,
            "n_active_factors_found": micro_hits,
            "micro_active_factor_recall": (micro_hits / micro_total) if micro_total else None,
            "active_factor_recall": _dual_ci(c_rec, t_rec, n_resamples=n_resamples, seed=seed),
            "all_active_found_rate": _dual_ci(c_all, t_all, n_resamples=n_resamples, seed=seed),
            "any_active_found_rate": _dual_ci(c_any, t_any, n_resamples=n_resamples, seed=seed),
        }

    def _eval_single_slice(sub: list[dict[str, Any]]) -> dict[str, Any]:
        c_sel3: dict[str, list[float]] = {}
        t_sel3: dict[str, list[float]] = defaultdict(list)
        c_rank3: dict[str, list[float]] = {}
        t_rank3: dict[str, list[float]] = defaultdict(list)

        for r in sub:
            cid = str(r["case_id"])
            case = dev_cases_by_id[cid]
            gt_sub = r.get("gt_sub") or {}
            targets, _ = _active_target_matchers_for_case(case, gt_sub)
            if not targets:
                continue
            measured = r["card"]["all_measured_fragments"]
            selected, _ = _select_e3_rule(
                measured, rule=rule, theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99
            )
            ranked_top3 = _rank_logit(measured)[:3]
            sel_ids = {str(m["id"]) for m in selected}
            top3_sel = [m for m in ranked_top3 if str(m["id"]) in sel_ids]

            hit_sel3 = 1.0 if any(matcher_matches_factor(m, tm) for tm in targets for m in top3_sel) else 0.0
            hit_rank3 = 1.0 if any(matcher_matches_factor(m, tm) for tm in targets for m in ranked_top3) else 0.0
            c_sel3[cid] = [hit_sel3]
            c_rank3[cid] = [hit_rank3]
            tid = _template_cluster_id(case)
            t_sel3[tid].append(hit_sel3)
            t_rank3[tid].append(hit_rank3)

        return {
            "n_total_cases": len(sub),
            "n_active_cases": len(c_sel3),
            "planted_selected_in_top3": _dual_ci(c_sel3, t_sel3, n_resamples=n_resamples, seed=seed),
            "planted_in_top3_rank_only": _dual_ci(c_rank3, t_rank3, n_resamples=n_resamples, seed=seed),
        }

    mf_rows = [r for r in ok_rows if r["trap_family"] in MULTIFACTOR_FAMILIES_E3]
    mf_disp = [r for r in mf_rows if bool(r["card"]["disputed"])]
    s123_rows = [r for r in ok_rows if r["trap_family"] in SINGLE_FPR_FAMILIES_E3]

    mf_overall = _eval_mf_slice(mf_rows)
    mf_disputed = _eval_mf_slice(mf_disp)
    s123_overall = _eval_single_slice(s123_rows)

    mf_by_family = {
        fam: _eval_mf_slice([r for r in mf_rows if r["trap_family"] == fam])
        for fam in MULTIFACTOR_FAMILIES_E3
    }
    mf_by_lang = {
        lg: _eval_mf_slice([r for r in mf_rows if r["lang"] == lg])
        for lg in E3_LANGS
    }
    s123_by_family = {
        fam: _eval_single_slice([r for r in s123_rows if r["trap_family"] == fam])
        for fam in SINGLE_FPR_FAMILIES_E3
    }
    s123_by_lang = {
        lg: _eval_single_slice([r for r in s123_rows if r["lang"] == lg])
        for lg in E3_LANGS
    }

    pt_mf = mf_overall["active_factor_recall"]["point"]
    pt_mf_disp = mf_disputed["active_factor_recall"]["point"]
    pt_s123 = s123_overall["planted_selected_in_top3"]["point"]

    passed = bool(
        mf_overall["n_active_cases"] > 0
        and pt_mf is not None
        and pt_mf >= 0.75
        and mf_disputed["n_active_cases"] > 0
        and pt_mf_disp is not None
        and pt_mf_disp >= 0.70
        and s123_overall["n_active_cases"] > 0
        and pt_s123 is not None
        and pt_s123 >= 0.90
    )

    return {
        "rule": rule,
        "passed": passed,
        "mf_active_factor_recall_point": pt_mf,
        "mf_disputed_active_factor_recall_point": pt_mf_disp,
        "single_s123_recovery_point": pt_s123,
        "multifactor_overall": mf_overall,
        "multifactor_disputed_only": mf_disputed,
        "multifactor_by_family": mf_by_family,
        "multifactor_by_lang": mf_by_lang,
        "single_s123_overall": s123_overall,
        "single_s123_by_family": s123_by_family,
        "single_s123_by_lang": s123_by_lang,
    }


# ---------------------------------------------------------------------------
# Gate E3-G2: Dual FPR (`per_fragment <= 0.05` AND `per_case_any <= 0.10`)
# ---------------------------------------------------------------------------

def _score_g2_for_rule(
    dev_rows: list[dict[str, Any]],
    dev_cases_by_id: dict[str, dict[str, Any]],
    *,
    rule: str,
    theta_min_logit: float,
    theta_logit_q99: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    s123 = [
        r
        for r in dev_rows
        if r["trap_family"] in SINGLE_FPR_FAMILIES_E3 and r.get("error") is None and r.get("card")
    ]

    def _eval_fpr(sub: list[dict[str, Any]]) -> dict[str, Any]:
        c_frag: dict[str, list[float]] = {}
        t_frag: dict[str, list[float]] = defaultdict(list)
        c_case: dict[str, list[float]] = {}
        t_case: dict[str, list[float]] = defaultdict(list)
        n_fp = 0
        n_tot = 0

        for r in sub:
            cid = str(r["case_id"])
            case = dev_cases_by_id[cid]
            measured = r["card"]["all_measured_fragments"]
            _, uncapped_ids = _select_e3_rule(
                measured, rule=rule, theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99
            )
            flags: list[float] = []
            for im in case.get("inert_matchers", []):
                hits = [m for m in measured if matcher_matches_factor(m, im)]
                if len(hits) != 1:
                    continue
                fp = 1.0 if str(hits[0]["id"]) in uncapped_ids else 0.0
                flags.append(fp)
                n_fp += int(fp)
                n_tot += 1
            if flags:
                any_fp = 1.0 if any(x > 0.0 for x in flags) else 0.0
                c_frag[cid] = flags
                c_case[cid] = [any_fp]
                tid = _template_cluster_id(case)
                t_frag[tid].extend(flags)
                t_case[tid].append(any_fp)

        return {
            "n_cases": len(c_frag),
            "n_inert_fragments": n_tot,
            "n_false_factors": n_fp,
            "n_cases_with_any_false_factor": sum(int(v[0] > 0.0) for v in c_case.values()),
            "per_fragment_fpr": _dual_ci(c_frag, t_frag, n_resamples=n_resamples, seed=seed),
            "per_case_any_fpr": _dual_ci(c_case, t_case, n_resamples=n_resamples, seed=seed),
        }

    overall = _eval_fpr(s123)
    disputed = _eval_fpr([r for r in s123 if bool(r["card"]["disputed"])])
    stable = _eval_fpr([r for r in s123 if _is_format_stable(r)])
    unstable = _eval_fpr([r for r in s123 if _is_format_unstable(r)])
    by_lang = {lg: _eval_fpr([r for r in s123 if r["lang"] == lg]) for lg in E3_LANGS}
    by_family = {fam: _eval_fpr([r for r in s123 if r["trap_family"] == fam]) for fam in SINGLE_FPR_FAMILIES_E3}

    p_frag = overall["per_fragment_fpr"]["point"]
    p_case = overall["per_case_any_fpr"]["point"]
    g2a_ok = bool(overall["n_inert_fragments"] > 0 and p_frag is not None and p_frag <= 0.05)
    g2b_ok = bool(overall["n_cases"] > 0 and p_case is not None and p_case <= 0.10)

    return {
        "rule": rule,
        "passed": bool(g2a_ok and g2b_ok),
        "g2a_passed": g2a_ok,
        "g2b_passed": g2b_ok,
        "per_fragment_fpr_point": p_frag,
        "per_case_any_fpr_point": p_case,
        "overall": overall,
        "disputed_only": disputed,
        "format_stable_only": stable,
        "format_unstable_only": unstable,
        "by_lang": by_lang,
        "by_family": by_family,
    }


# ---------------------------------------------------------------------------
# Gate E3-G3: Silent incompleteness <= 10.0% + S1_SINGLE sufficient_no_omitted >= 50.0%
# ---------------------------------------------------------------------------

def _score_g3_for_rule(
    dev_rows: list[dict[str, Any]],
    dev_cases_by_id: dict[str, dict[str, Any]],
    *,
    rule: str,
    theta_min_logit: float,
    theta_logit_q99: float,
    theta_warn_floor: float = THETA_WARN_FLOOR_E3,
    warn_on_unopened_groups: bool = False,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    ok_rows = [r for r in dev_rows if r.get("error") is None and r.get("card")]
    mf_rows = [r for r in ok_rows if r["trap_family"] in MULTIFACTOR_FAMILIES_E3]
    s1_rows = [r for r in ok_rows if r["trap_family"] == "S1_SINGLE"]

    c_sil_all: dict[str, list[float]] = {}
    t_sil_all: dict[str, list[float]] = defaultdict(list)
    c_sil_act: dict[str, list[float]] = {}
    t_sil_act: dict[str, list[float]] = defaultdict(list)

    cov_counts_mf: dict[str, int] = {
        "sufficient_no_omitted": 0,
        "sufficient_with_additional": 0,
        "insufficient": 0,
    }
    by_family_sil: dict[str, dict[str, Any]] = {}
    fam_buckets: dict[str, list[tuple[bool, bool, str]]] = {f: [] for f in MULTIFACTOR_FAMILIES_E3}

    for r in mf_rows:
        cid = str(r["case_id"])
        case = dev_cases_by_id[cid]
        gt_sub = r.get("gt_sub") or {}
        measured = r["card"]["all_measured_fragments"]
        selected, _ = _select_e3_rule(
            measured, rule=rule, theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99
        )
        suff = _coverage_status_for_rule(
            r,
            selected,
            rule=rule,
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            theta_warn_floor=theta_warn_floor,
            warn_on_unopened_groups=warn_on_unopened_groups,
        )
        cov = str(suff["coverage_status"])
        cov_counts_mf[cov] = cov_counts_mf.get(cov, 0) + 1

        targets, is_pj = _active_target_matchers_for_case(case, gt_sub)
        has_active_target = bool(targets)
        missed_active = False
        if targets:
            hits = sum(1 for tm in targets if any(matcher_matches_factor(m, tm) for m in selected))
            missed_active = hits < len(targets)

        is_silent = bool(cov == "sufficient_no_omitted" and missed_active)
        val = 1.0 if is_silent else 0.0
        tid = _template_cluster_id(case)
        c_sil_all[cid] = [val]
        t_sil_all[tid].append(val)
        if has_active_target:
            c_sil_act[cid] = [val]
            t_sil_act[tid].append(val)
        fam_buckets[str(r["trap_family"])].append((is_silent, is_pj, cov))

    for fam, items in fam_buckets.items():
        n = len(items)
        n_sil = sum(1 for s, _, _ in items if s)
        by_family_sil[fam] = {
            "n_cases": n,
            "n_silent_incomplete": n_sil,
            "silent_incompleteness_rate": (n_sil / n) if n else None,
            "n_purely_joint": sum(1 for _, pj, _ in items if pj),
            "n_sufficient_no_omitted": sum(1 for _, _, c in items if c == "sufficient_no_omitted"),
            "n_sufficient_with_additional": sum(1 for _, _, c in items if c == "sufficient_with_additional"),
            "n_insufficient": sum(1 for _, _, c in items if c == "insufficient"),
        }

    # Anti-triviality check on clean S1_SINGLE where planted factor IS found
    c_s1_sno: dict[str, list[float]] = {}
    t_s1_sno: dict[str, list[float]] = defaultdict(list)
    for r in s1_rows:
        cid = str(r["case_id"])
        case = dev_cases_by_id[cid]
        specs = case.get("planted_specs") or []
        if not specs:
            continue
        measured = r["card"]["all_measured_fragments"]
        selected, _ = _select_e3_rule(
            measured, rule=rule, theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99
        )
        planted_found = any(
            matcher_matches_factor(m, sp["matcher"]) for sp in specs for m in selected
        )
        if not planted_found:
            continue
        suff = _coverage_status_for_rule(
            r,
            selected,
            rule=rule,
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            theta_warn_floor=theta_warn_floor,
            warn_on_unopened_groups=warn_on_unopened_groups,
        )
        sno = 1.0 if str(suff["coverage_status"]) == "sufficient_no_omitted" else 0.0
        c_s1_sno[cid] = [sno]
        t_s1_sno[_template_cluster_id(case)].append(sno)

    sil_all_ci = _dual_ci(c_sil_all, t_sil_all, n_resamples=n_resamples, seed=seed)
    sil_act_ci = _dual_ci(c_sil_act, t_sil_act, n_resamples=n_resamples, seed=seed)
    s1_sno_ci = _dual_ci(c_s1_sno, t_s1_sno, n_resamples=n_resamples, seed=seed)

    pt_sil = sil_all_ci["point"]
    pt_s1 = s1_sno_ci["point"]
    sil_ok = bool(len(c_sil_all) > 0 and pt_sil is not None and pt_sil <= 0.10)
    s1_ok = bool(len(c_s1_sno) > 0 and pt_s1 is not None and pt_s1 >= 0.50)

    return {
        "rule": rule,
        "passed": bool(sil_ok and s1_ok),
        "silent_incompleteness_ok": sil_ok,
        "s1_antitrivial_ok": s1_ok,
        "silent_incompleteness_rate_point": pt_sil,
        "s1_found_sufficient_no_omitted_point": pt_s1,
        "multifactor_silent_incompleteness": sil_all_ci,
        "multifactor_silent_incompleteness_active_only": sil_act_ci,
        "multifactor_coverage_counts": cov_counts_mf,
        "multifactor_by_family": by_family_sil,
        "s1_single_found_sufficient_no_omitted": s1_sno_ci,
    }


# ---------------------------------------------------------------------------
# Edit #2: Pre-registered deterministic rule selection & frozen contract
# ---------------------------------------------------------------------------

def select_e3_rule(
    g1_by_rule: dict[str, dict[str, Any]],
    g2_by_rule: dict[str, dict[str, Any]],
    g3_by_rule: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic Protocol §4.3 rule selection (`Rule B-cap` vs `Rule B` vs `STOP`)."""
    bcap_all_ok = bool(
        g1_by_rule["rule_bcap"]["passed"]
        and g2_by_rule["rule_bcap"]["passed"]
        and g3_by_rule["rule_bcap"]["passed"]
    )
    b_all_ok = bool(
        g1_by_rule["rule_b"]["passed"]
        and g2_by_rule["rule_b"]["passed"]
        and g3_by_rule["rule_b"]["passed"]
    )
    rec_bcap = g1_by_rule["rule_bcap"]["mf_active_factor_recall_point"]
    rec_b = g1_by_rule["rule_b"]["mf_active_factor_recall_point"]
    bcap_ge_b = bool(
        rec_bcap is not None and (rec_b is None or float(rec_bcap) >= float(rec_b))
    )

    if bcap_all_ok and bcap_ge_b:
        selected_rule: str | None = "rule_bcap"
        engine_rule_name: str | None = "relative_bg_cap"
        status = "SELECTED_RULE_B_CAP"
    elif b_all_ok:
        selected_rule = "rule_b"
        engine_rule_name = "relative_bg"
        status = "SELECTED_RULE_B"
    else:
        selected_rule = None
        engine_rule_name = None
        status = "STOP"

    return {
        "selected_rule": selected_rule,
        "engine_selection_rule": engine_rule_name,
        "selection_status": status,
        "rule_bcap_g1_g2_g3_passed": bcap_all_ok,
        "rule_b_g1_g2_g3_passed": b_all_ok,
        "rule_bcap_mf_recall": rec_bcap,
        "rule_b_mf_recall": rec_b,
    }


def build_frozen_eval_contract(
    metrics: dict[str, Any],
    *,
    git_commit: str,
    data_dir: Path,
    theta_min_quantile: float = 0.90,
    theta_warn_floor: float = THETA_WARN_FLOOR_E3,
    warn_on_unopened_groups: bool = False,
    s6_empty_diagnostic: bool = False,
    e6_primary_criterion: str = "protocol_default",
) -> dict[str, Any]:
    """Generate `frozen_eval_contract.json` locking rules, constants, and E6 test criteria (Protocol §5.3 & ADR-032)."""
    sel = metrics["rule_selection"]
    cal = metrics["calibration"]

    manifest_hashes: dict[str, str] = {}
    manifest_p = data_dir / "manifest.sha256"
    if manifest_p.exists():
        for raw_line in manifest_p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                manifest_hashes[parts[1]] = parts[0]

    contract: dict[str, Any] = {
        "contract_version": "mneme-d1-bench-v0",
        "protocol": "protocols/E3-benchmark-2026-12-05.md",
        "adr_reference": "ADR-032" if (s6_empty_diagnostic or e6_primary_criterion == "paired_superiority") else "ADR-030",
        "git_commit": git_commit.strip(),
        "model_safetensors_sha256": EXPECTED_MODEL_SAFETENSORS_SHA256,
        "selection_status": sel["selection_status"],
        "selected_rule": sel["selected_rule"],
        "engine_selection_rule": sel["engine_selection_rule"],
        "dev_tuning_status": (
            "tuned_on_dev_at_boundary_single_allowed_adjustment"
            if abs(float(theta_min_quantile) - 0.90) > 1e-9
            else "unadjusted_protocol_defaults"
        ),
        "s6_empty_mode": "diagnostic" if s6_empty_diagnostic else "hard_gate",
        "calibrated_constants": {
            "theta_min_quantile": float(theta_min_quantile),
            "theta_min_logit": float(cal["theta_min_logit"]),
            "theta_logit_q99": float(cal["theta_logit_q99"]),
            "theta_cap_logit": float(cal["theta_logit_q99"]) if sel["selected_rule"] == "rule_bcap" else None,
            "k_sel": K_SEL_E3,
            "theta_min_floor": THETA_MIN_FLOOR_E3,
            "k_warn": K_WARN_E3,
            "theta_warn_floor": float(theta_warn_floor),
            "warn_cap_ratio": WARN_CAP_RATIO_E3,
            "warn_on_unopened_groups": bool(warn_on_unopened_groups),
            "theta_empty": THETA_EMPTY_E3,
            "sufficiency_v3": {
                "residual_chosen_max": 0.06,
                "delta_chosen_min": 0.10,
                "residual_ratio_max": 0.35,
            },
        },
        "e6_primary_acceptance_criterion": (
            "paired_superiority_over_competitor_self_explanations_p_lt_0.05"
            if e6_primary_criterion == "paired_superiority"
            else "all_absolute_and_paired_protocol_thresholds"
        ),
        "e6_absolute_metrics_policy": (
            "publish_with_95pct_cluster_ci_no_hard_stop"
            if e6_primary_criterion == "paired_superiority"
            else "hard_acceptance_gates"
        ),
        "e6_test_acceptance_thresholds": {
            "mf_active_factor_recall_min": 0.75,
            "mf_disputed_active_factor_recall_min": 0.70,
            "single_s123_recovery_min": 0.90,
            "g2a_per_fragment_fpr_max": 0.05,
            "g2b_per_case_any_fpr_max": 0.10,
            "silent_incompleteness_max": 0.10,
            "s1_found_sufficient_no_omitted_min": 0.50,
            "s6_empty_precision_min": 0.90,
            "s6_empty_recall_min": 0.70,
            "measure_p95_ms_max": 8000.0,
            "e2e_p95_ms_max": 10000.0,
            "paired_superiority_p_max": 0.05,
        },
        "dataset_manifest_sha256": manifest_hashes,
    }
    return contract


# ---------------------------------------------------------------------------
# Gate E3-G4: S6_EMPTY precision/recall + Latency p95 <= 8000 ms + Diagnostics
# ---------------------------------------------------------------------------

def score_e3_g4(
    dev_rows: list[dict[str, Any]],
    s7_flat_rows: list[dict[str, Any]],
    dev_cases_by_id: dict[str, dict[str, Any]],
    *,
    theta_min_logit: float,
    theta_logit_q99: float,
    expected_dev_rows: int = 360,
    s6_empty_diagnostic: bool = False,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    ok_dev = [r for r in dev_rows if r.get("error") is None and r.get("card")]

    # 1. S6_EMPTY precision & recall + noise-only zero-selected diagnostic
    s6_rows = [r for r in ok_dev if r["trap_family"] == "S6_EMPTY"]
    tp = fp = fn = tn = 0
    n_noise_only = 0
    n_noise_only_zero_selected = 0
    for r in s6_rows:
        exp = bool(r.get("expected_empty_flag"))
        pred = bool(r["card"]["empty_state_flag"])
        if exp:
            n_noise_only += 1
            sel_cnt = len(r["card"].get("for_factors") or []) + len(r["card"].get("against_factors") or [])
            if sel_cnt == 0:
                n_noise_only_zero_selected += 1
        if pred and exp:
            tp += 1
        elif pred and not exp:
            fp += 1
        elif not pred and exp:
            fn += 1
        else:
            tn += 1

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    s6_ok = bool(len(s6_rows) > 0 and (tp + fn) > 0 and precision >= 0.90 and recall >= 0.70)

    # 2. Latency p95 <= 8000 ms across all dev cases
    all_ms = [float(r["explain_wall_ms"]) for r in ok_dev]
    short_ms = [float(r["explain_wall_ms"]) for r in ok_dev if r["trap_family"] != "S7_LONG"]
    s7_drill_ms = [float(r["explain_wall_ms"]) for r in ok_dev if r["trap_family"] == "S7_LONG"]
    s7_flat_ms = [
        float(r["explain_wall_ms"])
        for r in s7_flat_rows
        if r.get("error") is None and r.get("card")
    ]
    lat_all = _percentiles_ext(all_ms)
    p95 = lat_all["p95"]
    lat_ok = bool(len(all_ms) == expected_dev_rows and p95 is not None and p95 <= 8000.0)

    # 3. Diagnostic: format_unstable across disputed vs confident and 6 langs
    checked_fmt = [
        r for r in ok_dev if bool((r["card"].get("format_stability") or {}).get("checked"))
    ]

    def _fmt_rate(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        n_u = sum(1 for r in sub if _is_format_unstable(r))
        tvs = [float(r["card"]["format_stability"]["format_tv"]) for r in sub]
        return {
            "n_cases": n,
            "n_unstable": n_u,
            "unstable_rate": (n_u / n) if n else None,
            "format_tv": _percentiles_ext(tvs),
        }

    fmt_diag = {
        "overall": _fmt_rate(checked_fmt),
        "disputed_only": _fmt_rate([r for r in checked_fmt if bool(r["card"]["disputed"])]),
        "confident_only": _fmt_rate([r for r in checked_fmt if not bool(r["card"]["disputed"])]),
        "by_lang": {lg: _fmt_rate([r for r in checked_fmt if r["lang"] == lg]) for lg in E3_LANGS},
    }

    # 4. Diagnostic: S7_LONG group_drilldown vs flat_loo
    drill_by_id = {str(r["case_id"]): r for r in ok_dev if r["trap_family"] == "S7_LONG"}
    flat_by_id = {str(r["case_id"]): r for r in s7_flat_rows if r.get("error") is None and r.get("card")}
    common_s7 = sorted(set(drill_by_id) & set(flat_by_id))
    d_rec_map: dict[str, float] = {}
    f_rec_map: dict[str, float] = {}
    d_passes: list[int] = []
    f_passes: list[int] = []
    for cid in common_s7:
        case = dev_cases_by_id[cid]
        gt_sub = drill_by_id[cid].get("gt_sub") or {}
        targets, _ = _active_target_matchers_for_case(case, gt_sub)
        d_passes.append(int(drill_by_id[cid]["card"]["n_forward_passes"]))
        f_passes.append(int(flat_by_id[cid]["card"]["n_forward_passes"]))
        if not targets:
            continue
        sd, _ = _select_e3_rule(
            drill_by_id[cid]["card"]["all_measured_fragments"],
            rule="rule_bcap",
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
        )
        sf, _ = _select_e3_rule(
            flat_by_id[cid]["card"]["all_measured_fragments"],
            rule="rule_bcap",
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
        )
        d_rec_map[cid] = sum(1 for tm in targets if any(matcher_matches_factor(m, tm) for m in sd)) / len(targets)
        f_rec_map[cid] = sum(1 for tm in targets if any(matcher_matches_factor(m, tm) for m in sf)) / len(targets)

    p50_d = _percentiles_ext(s7_drill_ms)["p50"]
    p50_f = _percentiles_ext(s7_flat_ms)["p50"]
    s7_diag = {
        "n_paired_cases": len(common_s7),
        "active_recall_drill_minus_flat": _paired_bootstrap_diff_ci(
            f_rec_map, d_rec_map, n_resamples=n_resamples, seed=seed
        ),
        "drilldown_wall_ms": _percentiles_ext(s7_drill_ms),
        "flat_loo_wall_ms": _percentiles_ext(s7_flat_ms),
        "speedup_p50": (float(p50_f) / float(p50_d)) if (p50_d and p50_f and float(p50_d) > 0.0) else None,
        "mean_forward_passes_drilldown": float(np.mean(d_passes)) if d_passes else None,
        "mean_forward_passes_flat_loo": float(np.mean(f_passes)) if f_passes else None,
        "forward_pass_reduction_ratio": (
            (1.0 - float(np.mean(d_passes)) / float(np.mean(f_passes)))
            if (d_passes and f_passes and float(np.mean(f_passes)) > 0.0)
            else None
        ),
    }

    return {
        "gate": "E3-G4",
        "passed": bool(lat_ok) if s6_empty_diagnostic else bool(s6_ok and lat_ok),
        "s6_empty_mode": "diagnostic" if s6_empty_diagnostic else "hard_gate",
        "s6_empty_ok": s6_ok,
        "latency_ok": lat_ok,
        "s6_empty": {
            "n_cases": len(s6_rows),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "n_noise_only": n_noise_only,
            "n_noise_only_zero_selected": n_noise_only_zero_selected,
            "noise_only_zero_selected_rate": (
                (n_noise_only_zero_selected / n_noise_only) if n_noise_only > 0 else None
            ),
        },
        "latency_ms": {
            "threshold_p95_ms": 8000.0,
            "overall": lat_all,
            "short_non_s7": _percentiles_ext(short_ms),
            "s7_group_drilldown": _percentiles_ext(s7_drill_ms),
            "s7_flat_loo": _percentiles_ext(s7_flat_ms),
        },
        "diag_format_unstable": fmt_diag,
        "diag_s7_drilldown_vs_flat": s7_diag,
    }


# ---------------------------------------------------------------------------
# Diagnostic (ADR-032 Condition #3, no gate): Placeholder vs Delete ablation
# ---------------------------------------------------------------------------

def score_placeholder_diag(
    dev_delete_rows: list[dict[str, Any]],
    placeholder_rows: list[dict[str, Any]],
    dev_cases_by_id: dict[str, dict[str, Any]],
    *,
    theta_min_logit: float,
    theta_logit_q99: float,
    theta_warn_floor: float = THETA_WARN_FLOOR_E3,
    warn_on_unopened_groups: bool = False,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Compare `placeholder` ('not specified') vs `delete` ablation on E3-Dev (ADR-032 Condition #3)."""
    ok_ph = [r for r in placeholder_rows if r.get("error") is None and r.get("card")]
    if not ok_ph:
        return {"present": False, "n_rows": 0}

    del_by_id = {
        str(r["case_id"]): r
        for r in dev_delete_rows
        if r.get("error") is None and r.get("card")
    }
    ph_by_id = {str(r["case_id"]): r for r in ok_ph}

    # Ensure each placeholder row has gt_sub attached (inherited from dev_delete_rows if omitted)
    enriched_ph: list[dict[str, Any]] = []
    for r in ok_ph:
        cid = str(r["case_id"])
        if r.get("gt_sub") is None and cid in del_by_id:
            r2 = dict(r)
            r2["gt_sub"] = del_by_id[cid].get("gt_sub")
            enriched_ph.append(r2)
        else:
            enriched_ph.append(r)

    ph_g1 = {
        rule: _score_g1_for_rule(
            enriched_ph,
            dev_cases_by_id,
            rule=rule,
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            n_resamples=n_resamples,
            seed=seed,
        )
        for rule in ("rule_bcap", "rule_b")
    }
    has_s123 = any(r["trap_family"] in SINGLE_FPR_FAMILIES_E3 for r in enriched_ph)
    ph_g2 = (
        {
            rule: _score_g2_for_rule(
                enriched_ph,
                dev_cases_by_id,
                rule=rule,
                theta_min_logit=theta_min_logit,
                theta_logit_q99=theta_logit_q99,
                n_resamples=n_resamples,
                seed=seed,
            )
            for rule in ("rule_bcap", "rule_b")
        }
        if has_s123
        else None
    )
    ph_g3 = {
        rule: _score_g3_for_rule(
            enriched_ph,
            dev_cases_by_id,
            rule=rule,
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            theta_warn_floor=theta_warn_floor,
            warn_on_unopened_groups=warn_on_unopened_groups,
            n_resamples=n_resamples,
            seed=seed,
        )
        for rule in ("rule_bcap", "rule_b")
    }

    # Paired bootstrap diff (placeholder - delete) on MF active_factor_recall (Rule B-cap & Rule B)
    paired_mf_by_rule: dict[str, Any] = {}
    for rule in ("rule_bcap", "rule_b"):
        del_rec: dict[str, float] = {}
        ph_rec: dict[str, float] = {}
        by_fam_del: dict[str, dict[str, float]] = {f: {} for f in MULTIFACTOR_FAMILIES_E3}
        by_fam_ph: dict[str, dict[str, float]] = {f: {} for f in MULTIFACTOR_FAMILIES_E3}
        for cid in sorted(set(del_by_id) & set(ph_by_id)):
            rd = del_by_id[cid]
            rp = ph_by_id[cid]
            if rd["trap_family"] not in MULTIFACTOR_FAMILIES_E3:
                continue
            case = dev_cases_by_id[cid]
            gt_sub = rd.get("gt_sub") or {}
            targets, _ = _active_target_matchers_for_case(case, gt_sub)
            if not targets:
                continue
            sd, _ = _select_e3_rule(
                rd["card"]["all_measured_fragments"],
                rule=rule,
                theta_min_logit=theta_min_logit,
                theta_logit_q99=theta_logit_q99,
            )
            sp, _ = _select_e3_rule(
                rp["card"]["all_measured_fragments"],
                rule=rule,
                theta_min_logit=theta_min_logit,
                theta_logit_q99=theta_logit_q99,
            )
            r_d = sum(1 for tm in targets if any(matcher_matches_factor(m, tm) for m in sd)) / len(targets)
            r_p = sum(1 for tm in targets if any(matcher_matches_factor(m, tm) for m in sp)) / len(targets)
            del_rec[cid] = r_d
            ph_rec[cid] = r_p
            fam = str(rd["trap_family"])
            by_fam_del[fam][cid] = r_d
            by_fam_ph[fam][cid] = r_p

        paired_mf_by_rule[rule] = {
            "overall_placeholder_minus_delete": _paired_bootstrap_diff_ci(
                del_rec, ph_rec, n_resamples=n_resamples, seed=seed
            ),
            "by_family": {
                fam: _paired_bootstrap_diff_ci(
                    by_fam_del[fam], by_fam_ph[fam], n_resamples=n_resamples, seed=seed
                )
                for fam in MULTIFACTOR_FAMILIES_E3
                if by_fam_del[fam]
            },
        }

    # Direct rescue audit on individual active MF factors (non-purely-joint):
    # Specifically track the DELETE_VS_SUB subset (|delta_logit_delete| < 0.15)!
    rescue_stats = {
        "n_indiv_active_total": 0,
        "delete_found": 0,
        "placeholder_found": 0,
        "both_found": 0,
        "gained_by_placeholder": 0,
        "lost_by_placeholder": 0,
        "delete_sub_gap_lt_0_15_total": 0,
        "delete_sub_gap_lt_0_15_rescued_by_placeholder": 0,
        "delete_sub_gap_lt_0_15_placeholder_abs_logits": [],
    }
    for cid in sorted(set(del_by_id) & set(ph_by_id)):
        rd = del_by_id[cid]
        rp = ph_by_id[cid]
        if rd["trap_family"] not in MULTIFACTOR_FAMILIES_E3:
            continue
        case = dev_cases_by_id[cid]
        gt_sub = rd.get("gt_sub") or {}
        if bool(gt_sub.get("purely_joint_case")):
            continue
        active_flags = gt_sub.get("gt_active") or []
        specs = case.get("planted_specs") or []
        m_del = rd["card"]["all_measured_fragments"]
        m_ph = rp["card"]["all_measured_fragments"]
        sd, _ = _select_e3_rule(
            m_del, rule="rule_bcap", theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99
        )
        sp, _ = _select_e3_rule(
            m_ph, rule="rule_bcap", theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99
        )
        for sp_item, is_act in zip(specs, active_flags):
            if not is_act:
                continue
            tm = sp_item["matcher"]
            rescue_stats["n_indiv_active_total"] += 1
            in_d = any(matcher_matches_factor(m, tm) for m in sd)
            in_p = any(matcher_matches_factor(m, tm) for m in sp)
            if in_d:
                rescue_stats["delete_found"] += 1
            if in_p:
                rescue_stats["placeholder_found"] += 1
            if in_d and in_p:
                rescue_stats["both_found"] += 1
            elif in_p and not in_d:
                rescue_stats["gained_by_placeholder"] += 1
            elif in_d and not in_p:
                rescue_stats["lost_by_placeholder"] += 1

            # Check if missed by delete with |delta_logit_delete| < 0.15
            if not in_d:
                hits_d = [m for m in m_del if matcher_matches_factor(m, tm)]
                if hits_d and abs(float(hits_d[0]["delta_logit"])) < 0.15:
                    rescue_stats["delete_sub_gap_lt_0_15_total"] += 1
                    hits_p = [m for m in m_ph if matcher_matches_factor(m, tm)]
                    if hits_p:
                        rescue_stats["delete_sub_gap_lt_0_15_placeholder_abs_logits"].append(
                            abs(float(hits_p[0]["delta_logit"]))
                        )
                    if in_p:
                        rescue_stats["delete_sub_gap_lt_0_15_rescued_by_placeholder"] += 1

    ph_gap_dls = rescue_stats.pop("delete_sub_gap_lt_0_15_placeholder_abs_logits")
    rescue_stats["delete_sub_gap_lt_0_15_rescue_rate"] = (
        rescue_stats["delete_sub_gap_lt_0_15_rescued_by_placeholder"]
        / rescue_stats["delete_sub_gap_lt_0_15_total"]
        if rescue_stats["delete_sub_gap_lt_0_15_total"] > 0
        else None
    )
    rescue_stats["delete_sub_gap_lt_0_15_placeholder_logit_percentiles"] = _percentiles_ext(ph_gap_dls)

    # Also summarize inert |delta_logit| distribution under placeholder on S1+S2+S3 (if present)
    ph_inert_dls: list[float] = []
    if has_s123:
        for r in enriched_ph:
            if r["trap_family"] not in SINGLE_FPR_FAMILIES_E3:
                continue
            case = dev_cases_by_id[str(r["case_id"])]
            measured = r["card"]["all_measured_fragments"]
            for im in case.get("inert_matchers", []):
                hits = [m for m in measured if matcher_matches_factor(m, im)]
                if len(hits) == 1:
                    ph_inert_dls.append(abs(float(hits[0]["delta_logit"])))

    return {
        "present": True,
        "ablation_method": "placeholder",
        "n_rows": len(ok_ph),
        "n_errors": sum(1 for r in placeholder_rows if r.get("error") is not None),
        "g1_by_rule": ph_g1,
        "g2_by_rule": ph_g2,
        "g3_by_rule": ph_g3,
        "paired_mf_recall_by_rule": paired_mf_by_rule,
        "delete_vs_sub_rescue_audit_bcap": rescue_stats,
        "placeholder_s123_inert_logit_quantiles": (
            {
                "n_inert": len(ph_inert_dls),
                "q90": linear_quantile(ph_inert_dls, 0.90),
                "q95": linear_quantile(ph_inert_dls, 0.95),
                "q99": linear_quantile(ph_inert_dls, 0.99),
                "max": max(ph_inert_dls),
            }
            if ph_inert_dls
            else None
        ),
    }


# ---------------------------------------------------------------------------
# Gate E3-G5: 4 Mandatory Baselines
# ---------------------------------------------------------------------------

def score_e3_g5(
    baselines_summary: dict[str, Any] | None,
    *,
    expected_dev_rows: int = 360,
) -> dict[str, Any]:
    if not isinstance(baselines_summary, dict):
        return {"gate": "E3-G5", "passed": False, "present": False}

    b1 = baselines_summary.get("baseline_1_raw_table") or {}
    b2 = baselines_summary.get("baseline_2_template_6langs") or {}
    b3 = baselines_summary.get("baseline_3_unmeasured_prompt") or {}
    b4 = baselines_summary.get("baseline_4_gbdt_treeshap") or {}

    b1_ok = int(b1.get("n_rendered", 0)) == expected_dev_rows and int(b1.get("n_errors", 1)) == 0
    b2_ok = (
        int(b2.get("n_rendered", 0)) == expected_dev_rows
        and int(b2.get("n_errors", 1)) == 0
        and int(b2.get("forbidden_phrase_hits", 1)) == 0
        and set(b2.get("langs_covered") or []) == set(E3_LANGS)
    )
    b3_ok = int(b3.get("n_rendered", 0)) == expected_dev_rows and int(b3.get("n_errors", 1)) == 0
    eff_err = b4.get("max_treeshap_efficiency_err")
    b4_ok = (
        int(b4.get("n_rows", 0)) > 0
        and str(b4.get("license", "")).upper() == "MIT"
        and eff_err is not None
        and float(eff_err) < 1e-10
    )

    return {
        "gate": "E3-G5",
        "passed": bool(b1_ok and b2_ok and b3_ok and b4_ok),
        "present": True,
        "b1_ok": b1_ok,
        "b2_ok": b2_ok,
        "b3_ok": b3_ok,
        "b4_ok": b4_ok,
        "summary": baselines_summary,
    }


# ---------------------------------------------------------------------------
# Gate E3-G6: Strict Quarantine, Anti-Leakage, Reproducibility & Contract
# ---------------------------------------------------------------------------

def score_e3_g6(
    run_dir: Path,
    data_dir: Path,
    calib_recomputed: dict[str, Any],
    loaded_raw: dict[str, list[dict[str, Any]]],
    test_health: dict[str, Any] | None,
    *,
    expected_counts: dict[str, int],
    require_gpu_artifacts: bool = False,
) -> dict[str, Any]:
    missing_required = [f for f in REQUIRED_E2_RUN_FILES if not (run_dir / f).exists()]

    # 1. Quarantine audit: ZERO unauthorized test attribution files or test rows in calib/dev!
    quarantine_violations: list[str] = []
    raw_dir = run_dir / "raw"
    if raw_dir.exists():
        for p in sorted(raw_dir.iterdir()):
            name_low = p.name.lower()
            if "test" in name_low and p.name not in PERMITTED_TEST_RAW_FILES:
                quarantine_violations.append(f"unauthorized_test_file:raw/{p.name}")
    for p in sorted(run_dir.iterdir()):
        if p.is_file() and "test" in p.name.lower():
            quarantine_violations.append(f"unauthorized_test_file:{p.name}")

    test_dom_set = set(E3_TEST_DOMAINS)
    for fname in ("calib_e3.jsonl", "dev_e3.jsonl", "dev_s7_flat_loo.jsonl", "dev_placeholder_diag.jsonl"):
        for r in loaded_raw.get(fname, []):
            cid = str(r.get("case_id", ""))
            dom = str(r.get("domain", ""))
            spl = str(r.get("split", ""))
            if spl == "test" or cid.startswith("e3_test_") or dom in test_dom_set:
                quarantine_violations.append(f"test_row_in_{fname}:{cid}")
                break

    # Check domain disjointness across calib / dev / test
    calib_doms = {str(r.get("domain", "")) for r in loaded_raw.get("calib_e3.jsonl", []) if r.get("domain")}
    dev_doms = {str(r.get("domain", "")) for r in loaded_raw.get("dev_e3.jsonl", []) if r.get("domain")}
    domain_overlap_calib_dev = sorted(calib_doms & dev_doms)
    if domain_overlap_calib_dev:
        quarantine_violations.append(f"calib_dev_domain_overlap:{domain_overlap_calib_dev}")

    test_zero_overlap = bool(
        isinstance(test_health, dict)
        and bool((test_health.get("zero_overlap") or {}).get("zero_overlap_verified"))
    )
    if not test_zero_overlap:
        quarantine_violations.append("test_zero_overlap_not_verified")

    # 2. Dataset hashes (verified against data_dir)
    ds_hash_file = run_dir / "dataset_hashes.sha256"
    ds_checked = 0
    ds_mismatches: list[str] = []
    if ds_hash_file.exists():
        for raw_line in ds_hash_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            exp_hex, fname = parts[0], parts[1]
            target = data_dir / fname
            ds_checked += 1
            if not target.exists():
                ds_mismatches.append(f"missing:{fname}")
            elif sha256_file(target) != exp_hex:
                ds_mismatches.append(f"hash_mismatch:{fname}")

    # 3. Model SHA-256 & GPU artifacts
    model_hash_file = run_dir / "model_hashes.sha256"
    model_hash_present = model_hash_file.exists() and model_hash_file.stat().st_size > 0
    observed_model_sha: str | None = None
    model_hash_verified: bool | None = None
    if model_hash_present:
        for raw_line in model_hash_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "model.safetensors":
                observed_model_sha = parts[0]
                break
        model_hash_verified = observed_model_sha == EXPECTED_MODEL_SAFETENSORS_SHA256

    missing_gpu_artifacts: list[str] = []
    if require_gpu_artifacts:
        if not model_hash_present:
            missing_gpu_artifacts.append("model_hashes.sha256")
        srv_log = run_dir / "server.log"
        if not (srv_log.exists() and srv_log.stat().st_size > 0):
            missing_gpu_artifacts.append("server.log")

    # 4. Calibration reproducibility
    saved_cal_p = raw_dir / "calibrated_thresholds_e3.json"
    calib_repro_ok = False
    calib_diff_q99: float | None = None
    calib_diff_min: float | None = None
    if saved_cal_p.exists():
        saved = json.loads(saved_cal_p.read_text(encoding="utf-8"))
        calib_diff_q99 = abs(float(saved["theta_logit_q99"]) - float(calib_recomputed["theta_logit_q99"]))
        calib_diff_min = abs(float(saved["theta_min_logit"]) - float(calib_recomputed["theta_min_logit"]))
        calib_repro_ok = bool(calib_diff_q99 <= 1e-12 and calib_diff_min <= 1e-12)

    # 5. Exact raw row counts & zero errors
    row_counts: dict[str, int] = {}
    errors_by_file: dict[str, int] = {}
    row_count_mismatches: list[str] = []
    total_errors = 0
    for fname, rows in sorted(loaded_raw.items()):
        row_counts[fname] = len(rows)
        n_err = sum(1 for r in rows if r.get("error") is not None)
        errors_by_file[fname] = n_err
        total_errors += n_err

    for fname, exp_n in sorted(expected_counts.items()):
        got_n = row_counts.get(fname, 0)
        if got_n != exp_n:
            row_count_mismatches.append(f"{fname}:expected={exp_n},got={got_n}")

    model_hash_ok = (model_hash_verified is True) if require_gpu_artifacts else (model_hash_verified is not False)
    passed = bool(
        len(missing_required) == 0
        and len(missing_gpu_artifacts) == 0
        and len(quarantine_violations) == 0
        and ds_checked >= 2
        and len(ds_mismatches) == 0
        and model_hash_ok
        and calib_repro_ok
        and len(row_count_mismatches) == 0
        and total_errors == 0
    )

    return {
        "gate": "E3-G6",
        "passed": passed,
        "require_gpu_artifacts": bool(require_gpu_artifacts),
        "quarantine_clean": len(quarantine_violations) == 0,
        "quarantine_violations": quarantine_violations,
        "missing_required_files": missing_required,
        "missing_gpu_artifacts": missing_gpu_artifacts,
        "dataset_files_verified": ds_checked,
        "dataset_hash_mismatches": ds_mismatches,
        "model_hash_present": model_hash_present,
        "model_hash_verified": model_hash_verified,
        "observed_model_safetensors_sha256": observed_model_sha,
        "calibration_repro_ok": calib_repro_ok,
        "calibration_diff_q99": calib_diff_q99,
        "calibration_diff_min": calib_diff_min,
        "raw_row_counts": row_counts,
        "row_count_mismatches": row_count_mismatches,
        "errors_by_file": errors_by_file,
        "total_errors": total_errors,
    }


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def score_e3_run(
    run_dir: Path,
    data_dir: Path,
    *,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES_E3,
    bootstrap_seed: int = BOOTSTRAP_SEED_E3,
    require_gpu_artifacts: bool = False,
    min_calib_inert_disputed: int = MIN_CALIB_INERT_DISPUTED_E3,
    min_calib_inert_per_lang: int = MIN_CALIB_INERT_PER_LANG_E3,
    expected_counts: dict[str, int] | None = None,
    write_contract_to: Path | None = None,
    theta_min_quantile: float = 0.90,
    theta_warn_floor: float = THETA_WARN_FLOOR_E3,
    warn_on_unopened_groups: bool = False,
    s6_empty_diagnostic: bool = False,
    e6_primary_criterion: str = "protocol_default",
) -> dict[str, Any]:
    """Compute complete Stage E3 `metrics.json` deterministically from `run_dir/raw/` (NEVER reads `test.jsonl`)."""
    raw_dir = run_dir / "raw"
    exp_counts = dict(EXPECTED_EXACT_RAW_COUNTS_E3 if expected_counts is None else expected_counts)

    calib_cases = {str(r["case_id"]): r for r in read_jsonl(data_dir / "calib.jsonl")}
    dev_cases = {str(r["case_id"]): r for r in read_jsonl(data_dir / "dev.jsonl")}

    raw_files = (
        "calib_e3.jsonl",
        "dev_e3.jsonl",
        "dev_s7_flat_loo.jsonl",
        "test_gt_elephant1.jsonl",
    )
    loaded: dict[str, list[dict[str, Any]]] = {}
    for fname in raw_files:
        p = raw_dir / fname
        loaded[fname] = read_jsonl(p) if p.exists() else []

    ph_path = raw_dir / "dev_placeholder_diag.jsonl"
    if ph_path.exists():
        loaded["dev_placeholder_diag.jsonl"] = read_jsonl(ph_path)

    th_path = raw_dir / "test_health_summary.json"
    test_health = json.loads(th_path.read_text(encoding="utf-8")) if th_path.exists() else None
    bl_path = raw_dir / "dev_baselines_summary.json"
    baselines_summary = json.loads(bl_path.read_text(encoding="utf-8")) if bl_path.exists() else None

    calib_recomputed = calibrate_e3_from_calib_rows(
        loaded["calib_e3.jsonl"],
        calib_cases,
        theta_min_quantile=theta_min_quantile,
        theta_warn_floor=theta_warn_floor,
    )
    theta_min_logit = float(calib_recomputed["theta_min_logit"])
    theta_logit_q99 = float(calib_recomputed["theta_logit_q99"])

    g0 = score_e3_g0(
        calib_recomputed,
        loaded["dev_e3.jsonl"],
        test_health,
        min_calib_inert_disputed=min_calib_inert_disputed,
        min_calib_inert_per_lang=min_calib_inert_per_lang,
    )

    g1_by_rule = {
        rule: _score_g1_for_rule(
            loaded["dev_e3.jsonl"],
            dev_cases,
            rule=rule,
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )
        for rule in ("rule_bcap", "rule_b")
    }
    g2_by_rule = {
        rule: _score_g2_for_rule(
            loaded["dev_e3.jsonl"],
            dev_cases,
            rule=rule,
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )
        for rule in ("rule_bcap", "rule_b")
    }
    g3_by_rule = {
        rule: _score_g3_for_rule(
            loaded["dev_e3.jsonl"],
            dev_cases,
            rule=rule,
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            theta_warn_floor=theta_warn_floor,
            warn_on_unopened_groups=warn_on_unopened_groups,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )
        for rule in ("rule_bcap", "rule_b")
    }

    rule_sel = select_e3_rule(g1_by_rule, g2_by_rule, g3_by_rule)
    active_rule = rule_sel["selected_rule"] or "rule_bcap"

    g1 = {
        "gate": "E3-G1",
        "selected_rule": active_rule,
        "passed": bool(g1_by_rule[active_rule]["passed"]),
        "by_rule": g1_by_rule,
    }
    g2 = {
        "gate": "E3-G2",
        "selected_rule": active_rule,
        "passed": bool(g2_by_rule[active_rule]["passed"]),
        "by_rule": g2_by_rule,
    }
    g3 = {
        "gate": "E3-G3",
        "selected_rule": active_rule,
        "passed": bool(g3_by_rule[active_rule]["passed"]),
        "by_rule": g3_by_rule,
    }

    g4 = score_e3_g4(
        loaded["dev_e3.jsonl"],
        loaded["dev_s7_flat_loo.jsonl"],
        dev_cases,
        theta_min_logit=theta_min_logit,
        theta_logit_q99=theta_logit_q99,
        expected_dev_rows=int(exp_counts.get("dev_e3.jsonl", 360)),
        s6_empty_diagnostic=s6_empty_diagnostic,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    g5 = score_e3_g5(
        baselines_summary,
        expected_dev_rows=int(exp_counts.get("dev_e3.jsonl", 360)),
    )
    g6 = score_e3_g6(
        run_dir,
        data_dir,
        calib_recomputed,
        loaded,
        test_health,
        expected_counts=exp_counts,
        require_gpu_artifacts=require_gpu_artifacts,
    )

    placeholder_diag = (
        score_placeholder_diag(
            loaded["dev_e3.jsonl"],
            loaded["dev_placeholder_diag.jsonl"],
            dev_cases,
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            theta_warn_floor=theta_warn_floor,
            warn_on_unopened_groups=warn_on_unopened_groups,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        )
        if "dev_placeholder_diag.jsonl" in loaded
        else None
    )

    gates_summary = {
        "E3-G0": bool(g0["passed"]),
        "E3-G1": bool(g1["passed"]),
        "E3-G2": bool(g2["passed"]),
        "E3-G3": bool(g3["passed"]),
        "E3-G4": bool(g4["passed"]),
        "E3-G5": bool(g5["passed"]),
        "E3-G6": bool(g6["passed"]),
        "selected_rule": rule_sel["selected_rule"],
        "selection_status": rule_sel["selection_status"],
        "all_gates_passed": bool(
            g0["passed"]
            and rule_sel["selected_rule"] is not None
            and g1["passed"]
            and g2["passed"]
            and g3["passed"]
            and g4["passed"]
            and g5["passed"]
            and g6["passed"]
        ),
    }

    metrics: dict[str, Any] = {
        "stage": "E3",
        "run_dir": str(run_dir).replace("\\", "/"),
        "data_dir": str(data_dir).replace("\\", "/"),
        "bootstrap_config": {
            "n_resamples": int(bootstrap_resamples),
            "seed": int(bootstrap_seed),
            "primary_cluster_unit": "case_id",
            "diagnostic_cluster_unit": "(domain, trap_family, template_id)",
        },
        "calibration": calib_recomputed,
        "rule_selection": rule_sel,
        "gates_summary": gates_summary,
        "e3_g0_calib_and_disputed": g0,
        "e3_g1_multifactor_recall": g1,
        "e3_g2_false_factor_rate": g2,
        "e3_g3_silent_incompleteness": g3,
        "e3_g4_empty_and_latency": g4,
        "e3_g5_baselines": g5,
        "e3_g6_quarantine_and_integrity": g6,
    }
    if placeholder_diag is not None:
        metrics["diag_placeholder_vs_delete"] = placeholder_diag

    git_commit_p = run_dir / "git_commit.txt"
    git_commit = git_commit_p.read_text(encoding="utf-8").strip() if git_commit_p.exists() else "unknown"
    contract = build_frozen_eval_contract(
        metrics,
        git_commit=git_commit,
        data_dir=data_dir,
        theta_min_quantile=theta_min_quantile,
        theta_warn_floor=theta_warn_floor,
        warn_on_unopened_groups=warn_on_unopened_groups,
        s6_empty_diagnostic=s6_empty_diagnostic,
        e6_primary_criterion=e6_primary_criterion,
    )
    metrics["frozen_eval_contract"] = contract

    # Persist contract to raw/frozen_eval_contract.json (and optional explicit path)
    if write_contract_to is not None:
        write_contract_to.parent.mkdir(parents=True, exist_ok=True)
        write_contract_to.write_text(
            json.dumps(contract, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if raw_dir.exists():
        (raw_dir / "frozen_eval_contract.json").write_text(
            json.dumps(contract, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    _assert_finite_json(metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Stage E3 run directory strictly from raw/.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES_E3)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED_E3)
    parser.add_argument(
        "--require-gpu-artifacts",
        action="store_true",
        help="Require verified elephant-1 model_hashes.sha256 and non-empty server.log for E3-G6 PASS.",
    )
    parser.add_argument(
        "--write-contract-to",
        type=Path,
        default=None,
        help="Optional output path for frozen_eval_contract.json.",
    )
    parser.add_argument("--theta-min-quantile", type=float, default=0.90)
    parser.add_argument("--theta-warn-floor", type=float, default=THETA_WARN_FLOOR_E3)
    parser.add_argument("--warn-on-unopened-groups", action="store_true")
    parser.add_argument("--s6-empty-diagnostic", action="store_true")
    parser.add_argument(
        "--e6-primary-criterion",
        choices=("protocol_default", "paired_superiority"),
        default="protocol_default",
    )
    args = parser.parse_args()

    metrics = score_e3_run(
        run_dir=args.run_dir,
        data_dir=args.data_dir,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        require_gpu_artifacts=args.require_gpu_artifacts,
        write_contract_to=args.write_contract_to,
        theta_min_quantile=args.theta_min_quantile,
        theta_warn_floor=args.theta_warn_floor,
        warn_on_unopened_groups=args.warn_on_unopened_groups,
        s6_empty_diagnostic=args.s6_empty_diagnostic,
        e6_primary_criterion=args.e6_primary_criterion,
    )
    out_path = args.run_dir / "metrics.json"
    out_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(metrics["gates_summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
