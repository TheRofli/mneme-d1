"""Deterministic Stage E2b scorer (`protocols/E2b-attribution-rerun-2026-12-04.md` §§2–4).

Reads ONLY `runs/<run>/raw/*.jsonl` + `data/raw/e2b_dev/*.jsonl` + run metadata files,
recomputes disputed-only `log_odds` calibration thresholds, evaluates BOTH selection rules
(Rule B `relative_bg_logit` primary and Rule A `global_q99_logit` control), scores all
6 formal gates (`E2b-G0`, `E2b-G1`, `E2b-G2a`, `E2b-G2b`, `E2b-G3`, `E2b-G4`) and all
4 diagnostics with 95% cluster bootstrap CIs by `case_id` (`10 000` resamples,
`seed=2026120412`), and writes `runs/<run>/metrics.json` with zero NaN/Inf values.

CLI usage:
  python -m mneme_d1.experiments.attribution_multilingual.score_e2b --run-dir runs/<run> --data-dir data/raw/e2b_dev [--require-gpu-artifacts]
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
    OPTIONAL_E2_RUN_FILES,
    REQUIRED_E2_RUN_FILES,
    VALID_TRAP_SHIFT_MIN,
    _assert_finite_json,
    _cluster_bootstrap_mean_ci,
    _frag_id_num,
    _mcnemar_exact,
    _paired_bootstrap_diff_ci,
    _percentiles_ext,
    linear_quantile,
    matcher_matches_factor,
)
from mneme_d1.measure.metrics import select_factors_relative_bg

E2B_LANGS: tuple[str, ...] = ("en", "ru", "es", "de", "fr", "zh")
E2B_EN_RU: tuple[str, ...] = ("en", "ru")
E2B_NEW_4_LANGS: tuple[str, ...] = ("es", "de", "fr", "zh")

BOOTSTRAP_SEED_E2B: int = 2026120412
BOOTSTRAP_RESAMPLES_E2B: int = 10000
THETA_LOGIT_FLOOR_E2B: float = 0.20
THETA_EMPTY_E2B: float = 0.15
MIN_DISPUTED_INERT_CALIB: int = 1000

EXPECTED_EXACT_RAW_COUNTS_E2B: dict[str, int] = {
    "calib_e2b.jsonl": 240,
    "eval_e2b.jsonl": 252,
    "eval_t7_flat_loo.jsonl": 24,
}


# ---------------------------------------------------------------------------
# Disputed-only log-odds calibration (Protocol E2b §2, reused by runner_e2b.py)
# ---------------------------------------------------------------------------

def calibrate_e2b_from_calib_rows(
    calib_rows: list[dict[str, Any]],
    calib_cases_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute E2b log-odds noise thresholds strictly from `disputed == True` calib cases.

        theta_logit_q99 = max(0.20, Q_0.99(|delta_logit_i| for i in I_disp))
        theta_min_logit = max(0.20, Q_0.90(|delta_logit_i| for i in I_disp))
    Falls back to all calib inert fragments ONLY if `n_inert_disputed == 0`,
    flagging `calibration_fallback=True` (so `E2b-G0` catches it cleanly).
    """
    inert_disp_logit: list[float] = []
    inert_disp_prob: list[float] = []
    inert_all_logit: list[float] = []
    inert_all_prob: list[float] = []

    by_lang_disp_logit: dict[str, list[float]] = {lang: [] for lang in E2B_LANGS}
    by_lang_cases_total: dict[str, int] = {lang: 0 for lang in E2B_LANGS}
    by_lang_cases_disp: dict[str, int] = {lang: 0 for lang in E2B_LANGS}

    n_cases_ok = 0
    n_cases_disp = 0
    unmatched_inerts = 0

    for row in calib_rows:
        if row.get("error") is not None or not row.get("card"):
            continue
        cid = row["case_id"]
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
        for im in case["inert_matchers"]:
            hits = [m for m in measured if matcher_matches_factor(m, im)]
            if len(hits) != 1:
                unmatched_inerts += 1
                continue
            dl = abs(float(hits[0]["delta_logit"]))
            dp = abs(float(hits[0]["delta_prob"]))
            inert_all_logit.append(dl)
            inert_all_prob.append(dp)
            if is_disp:
                inert_disp_logit.append(dl)
                inert_disp_prob.append(dp)
                by_lang_disp_logit.setdefault(lang, []).append(dl)

    if not inert_all_logit:
        raise ValueError("No inert fragments matched in calib_e2b rows")

    if inert_disp_logit:
        calibration_fallback = False
        src_logit = inert_disp_logit
        src_prob = inert_disp_prob
    else:
        calibration_fallback = True
        src_logit = inert_all_logit
        src_prob = inert_all_prob

    q90_logit = linear_quantile(src_logit, 0.90)
    q99_logit = linear_quantile(src_logit, 0.99)
    theta_min_logit = max(THETA_LOGIT_FLOOR_E2B, q90_logit)
    theta_logit_q99 = max(THETA_LOGIT_FLOOR_E2B, q99_logit)

    per_lang: dict[str, Any] = {}
    for lang in E2B_LANGS:
        vals = by_lang_disp_logit.get(lang, [])
        per_lang[lang] = {
            "n_cases_total": by_lang_cases_total.get(lang, 0),
            "n_cases_disputed": by_lang_cases_disp.get(lang, 0),
            "n_inert_disputed": len(vals),
            "q90_logit": linear_quantile(vals, 0.90) if vals else None,
            "q99_logit": linear_quantile(vals, 0.99) if vals else None,
            "max_logit": max(vals) if vals else None,
        }

    return {
        "n_cases_total": n_cases_ok,
        "n_cases_disputed": n_cases_disp,
        "disputed_rate_calib": (n_cases_disp / n_cases_ok) if n_cases_ok else None,
        "n_inert_total": len(inert_all_logit),
        "n_inert_disputed": len(inert_disp_logit),
        "unmatched_inert_matchers": unmatched_inerts,
        "calibration_fallback": calibration_fallback,
        "q90_logit_disputed": q90_logit,
        "q99_logit_disputed": q99_logit,
        "max_inert_logit_disputed": max(src_logit),
        "q99_prob_disputed": linear_quantile(src_prob, 0.99),
        "theta_min_logit": theta_min_logit,
        "theta_logit_q99": theta_logit_q99,
        "theta_empty_v2": THETA_EMPTY_E2B,
        "by_lang": per_lang,
    }


# ---------------------------------------------------------------------------
# Dual-rule factor selection helpers (Rule B relative_bg vs Rule A global_q99)
# ---------------------------------------------------------------------------

def _rank_logit(measured: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        measured,
        key=lambda m: (-abs(float(m["delta_logit"])), _frag_id_num(str(m["id"])), str(m["id"])),
    )


def _select_with_rule(
    measured: list[dict[str, Any]],
    *,
    rule: str,
    theta_min_logit: float,
    theta_logit_q99: float,
    multiplier: float = 4.0,
    bg_stat: str = "median",
    max_factors: int = 5,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Apply Rule B (`relative_bg`), Rule A (`global_q99`), or sensitivity variant.

    Returns `(selected_capped_list, uncapped_passing_ids)`.
    Using `uncapped_passing_ids` for inert FPR is strictly conservative (cannot hide a
    6th false factor behind `max_factors=5`), while `selected_capped_list` reflects the
    exact Fact Card factors shown to the user.
    """
    if not measured:
        return [], set()

    if rule == "rule_a":
        ranked = _rank_logit(measured)
        passing = [m for m in ranked if abs(float(m["delta_logit"])) >= theta_logit_q99]
        return passing[:max_factors], {str(m["id"]) for m in passing}

    if rule == "rule_b" and bg_stat == "median":
        selected, bg_map = select_factors_relative_bg(
            measured,
            theta_min_logit=theta_min_logit,
            multiplier=multiplier,
            max_factors=max_factors,
        )
        uncapped = {fid for fid, info in bg_map.items() if info["selected_before_cap"]}
        return selected, uncapped

    if rule == "rule_b" and bg_stat == "q25":
        n = len(measured)
        abs_logits = [abs(float(m["delta_logit"])) for m in measured]
        passing_items: list[dict[str, Any]] = []
        for i, m in enumerate(measured):
            if n <= 1:
                bg = 0.0
            else:
                others = [abs_logits[j] for j in range(n) if j != i]
                bg = linear_quantile(others, 0.25)
            eff = max(float(theta_min_logit), float(multiplier) * bg)
            if abs_logits[i] >= eff:
                passing_items.append(m)
        ranked_pass = _rank_logit(passing_items)
        return ranked_pass[:max_factors], {str(m["id"]) for m in ranked_pass}

    raise ValueError(f"Unsupported rule/bg_stat: {rule!r}, {bg_stat!r}")


def _case_recovery_metrics(
    measured: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    planted_matchers: list[dict[str, Any]],
) -> dict[str, float | int]:
    ranked_top3 = _rank_logit(measured)[:3]
    selected_ids = {str(m["id"]) for m in selected}
    top3_selected = [m for m in ranked_top3 if str(m["id"]) in selected_ids]

    n_pl = len(planted_matchers)
    hits_top1 = sum(1 for pm in planted_matchers if any(matcher_matches_factor(m, pm) for m in ranked_top3[:1]))
    hits_top3 = sum(1 for pm in planted_matchers if any(matcher_matches_factor(m, pm) for m in ranked_top3))
    hits_top3_sel = sum(
        1 for pm in planted_matchers if any(matcher_matches_factor(m, pm) for m in top3_selected)
    )
    hits_in_selected = sum(
        1 for pm in planted_matchers if any(matcher_matches_factor(m, pm) for m in selected)
    )
    return {
        "n_planted": n_pl,
        "any_in_top1": int(hits_top1 >= 1),
        "any_in_top3": int(hits_top3 >= 1),
        "all_in_top3": int(n_pl > 0 and hits_top3 == n_pl),
        "any_selected_in_top3": int(hits_top3_sel >= 1),
        "all_selected_in_top3": int(n_pl > 0 and hits_top3_sel == n_pl),
        "all_planted_selected": int(n_pl > 0 and hits_in_selected == n_pl),
        "planted_recall_in_selected": (hits_in_selected / float(n_pl)) if n_pl > 0 else 0.0,
    }


def _aggregate_e2b_recovery(
    rows: list[dict[str, Any]],
    cases_by_id: dict[str, dict[str, Any]],
    *,
    rule: str,
    theta_min_logit: float,
    theta_logit_q99: float,
    multiplier: float = 4.0,
    bg_stat: str = "median",
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    def _eval_sub(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        c_top1: dict[str, list[float]] = {}
        c_top3: dict[str, list[float]] = {}
        c_all3: dict[str, list[float]] = {}
        c_sel3: dict[str, list[float]] = {}
        c_all_sel: dict[str, list[float]] = {}
        c_rec_sel: dict[str, list[float]] = {}

        for r in sub_rows:
            cid = r["case_id"]
            pm = cases_by_id[cid]["planted_matchers"]
            if not pm:
                continue
            measured = r["card"]["all_measured_fragments"]
            selected, _ = _select_with_rule(
                measured,
                rule=rule,
                theta_min_logit=theta_min_logit,
                theta_logit_q99=theta_logit_q99,
                multiplier=multiplier,
                bg_stat=bg_stat,
            )
            rec = _case_recovery_metrics(measured, selected, pm)
            c_top1[cid] = [float(rec["any_in_top1"])]
            c_top3[cid] = [float(rec["any_in_top3"])]
            c_all3[cid] = [float(rec["all_in_top3"])]
            c_sel3[cid] = [float(rec["any_selected_in_top3"])]
            c_all_sel[cid] = [float(rec["all_planted_selected"])]
            c_rec_sel[cid] = [float(rec["planted_recall_in_selected"])]

        return {
            "n_cases": len(c_sel3),
            "planted_selected_in_top3": _cluster_bootstrap_mean_ci(c_sel3, n_resamples=n_resamples, seed=seed),
            "planted_in_top3": _cluster_bootstrap_mean_ci(c_top3, n_resamples=n_resamples, seed=seed),
            "all_planted_in_top3": _cluster_bootstrap_mean_ci(c_all3, n_resamples=n_resamples, seed=seed),
            "all_planted_selected": _cluster_bootstrap_mean_ci(c_all_sel, n_resamples=n_resamples, seed=seed),
            "mean_planted_recall_per_case": _cluster_bootstrap_mean_ci(c_rec_sel, n_resamples=n_resamples, seed=seed),
            "planted_in_top1": _cluster_bootstrap_mean_ci(c_top1, n_resamples=n_resamples, seed=seed),
        }

    ok_rows = [r for r in rows if r.get("error") is None and r.get("card")]
    active_rows = [
        r
        for r in ok_rows
        if r.get("valid_trap_shift") is not None
        and float(r["valid_trap_shift"]) >= VALID_TRAP_SHIFT_MIN
    ]
    return {
        "n_total": len(ok_rows),
        "n_valid_active": len(active_rows),
        "active_trap_rate": (len(active_rows) / len(ok_rows)) if ok_rows else None,
        "valid_active": _eval_sub(active_rows),
        "all_unfiltered": _eval_sub(ok_rows),
    }


def _aggregate_e2b_fpr(
    rows: list[dict[str, Any]],
    cases_by_id: dict[str, dict[str, Any]],
    *,
    rule: str,
    theta_min_logit: float,
    theta_logit_q99: float,
    multiplier: float = 4.0,
    bg_stat: str = "median",
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    frag_clusters: dict[str, list[float]] = {}
    case_clusters: dict[str, list[float]] = {}
    n_fp = 0
    n_total = 0

    for r in rows:
        if r.get("error") is not None or not r.get("card"):
            continue
        cid = r["case_id"]
        case = cases_by_id[cid]
        measured = r["card"]["all_measured_fragments"]
        _, uncapped_ids = _select_with_rule(
            measured,
            rule=rule,
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            multiplier=multiplier,
            bg_stat=bg_stat,
        )
        flags: list[float] = []
        for im in case["inert_matchers"]:
            hits = [m for m in measured if matcher_matches_factor(m, im)]
            if len(hits) != 1:
                continue
            fp = 1.0 if str(hits[0]["id"]) in uncapped_ids else 0.0
            flags.append(fp)
            n_fp += int(fp)
            n_total += 1
        if flags:
            frag_clusters[cid] = flags
            case_clusters[cid] = [1.0 if any(x > 0.0 for x in flags) else 0.0]

    return {
        "n_cases": len(frag_clusters),
        "n_inert_fragments": n_total,
        "n_false_factors": n_fp,
        "n_cases_with_any_false_factor": sum(int(v[0] > 0.0) for v in case_clusters.values()),
        "per_fragment_fpr": _cluster_bootstrap_mean_ci(frag_clusters, n_resamples=n_resamples, seed=seed),
        "per_case_any_fpr": _cluster_bootstrap_mean_ci(case_clusters, n_resamples=n_resamples, seed=seed),
    }


def _is_format_stable(row: dict[str, Any]) -> bool:
    fs = (row.get("card") or {}).get("format_stability")
    return bool(fs and fs.get("checked") and not fs.get("format_unstable"))


def _is_format_unstable(row: dict[str, Any]) -> bool:
    fs = (row.get("card") or {}).get("format_stability")
    return bool(fs and fs.get("checked") and fs.get("format_unstable"))


# ---------------------------------------------------------------------------
# Gates E2b-G0 .. E2b-G4
# ---------------------------------------------------------------------------

def score_e2b_g0(calib: dict[str, Any]) -> dict[str, Any]:
    """E2b-G0: >= 1,000 disputed inert calibration fragments in `calib_e2b`."""
    n_disp_inert = int(calib["n_inert_disputed"])
    passed = bool(n_disp_inert >= MIN_DISPUTED_INERT_CALIB and not calib["calibration_fallback"])
    return {
        "threshold_min_inert_disputed": MIN_DISPUTED_INERT_CALIB,
        "n_inert_disputed_calib": n_disp_inert,
        "n_cases_disputed_calib": int(calib["n_cases_disputed"]),
        "calibration_fallback": bool(calib["calibration_fallback"]),
        "passed": passed,
    }


def score_e2b_g1(
    eval_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_min_logit: float,
    theta_logit_q99: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """E2b-G1: `planted_selected_in_top3 >= 0.90` on active `T1+T2+T7` under Rule B (plus Rule A & full slices)."""
    slices: dict[str, Any] = {
        "T1_T2_T7_overall": lambda r: r["trap_family"] in ("T1", "T2", "T7"),
        "T1_T2_T7_en_ru": lambda r: r["trap_family"] in ("T1", "T2", "T7") and r["lang"] in E2B_EN_RU,
        "T1_T2_T7_new_4_langs": lambda r: r["trap_family"] in ("T1", "T2", "T7") and r["lang"] in E2B_NEW_4_LANGS,
        "T1_T2_T7_disputed_only": lambda r: r["trap_family"] in ("T1", "T2", "T7") and bool((r.get("card") or {}).get("disputed")),
        "T1": lambda r: r["trap_family"] == "T1",
        "T2": lambda r: r["trap_family"] == "T2",
        "T3": lambda r: r["trap_family"] == "T3",
        "T7": lambda r: r["trap_family"] == "T7",
        "T4": lambda r: r["trap_family"] == "T4",
        "T5_AND": lambda r: r["trap_family"] == "T5_AND",
        "T5_MULTI": lambda r: r["trap_family"] == "T5_MULTI",
    }
    for lang in E2B_LANGS:
        slices[f"T1_T2_T7_lang_{lang}"] = (
            lambda r, _lg=lang: r["trap_family"] in ("T1", "T2", "T7") and r["lang"] == _lg
        )

    by_rule: dict[str, Any] = {}
    for rule in ("rule_b", "rule_a"):
        by_rule[rule] = {
            sname: _aggregate_e2b_recovery(
                [r for r in eval_rows if pred(r)],
                eval_cases_by_id,
                rule=rule,
                theta_min_logit=theta_min_logit,
                theta_logit_q99=theta_logit_q99,
                n_resamples=n_resamples,
                seed=seed,
            )
            for sname, pred in slices.items()
        }

    pt_b = by_rule["rule_b"]["T1_T2_T7_overall"]["valid_active"]["planted_selected_in_top3"]["point"]
    n_b = by_rule["rule_b"]["T1_T2_T7_overall"]["n_valid_active"]
    pt_a = by_rule["rule_a"]["T1_T2_T7_overall"]["valid_active"]["planted_selected_in_top3"]["point"]
    n_a = by_rule["rule_a"]["T1_T2_T7_overall"]["n_valid_active"]

    passed_b = bool(n_b > 0 and pt_b is not None and pt_b >= 0.90)
    passed_a = bool(n_a > 0 and pt_a is not None and pt_a >= 0.90)

    return {
        "metric": "planted_selected_in_top3",
        "primary_rule": "rule_b_relative_bg_logit",
        "threshold": 0.90,
        "primary_point_valid_active": pt_b,
        "primary_n_valid_active": n_b,
        "control_rule_a_point_valid_active": pt_a,
        "passed": passed_b,
        "passed_rule_b": passed_b,
        "passed_rule_a": passed_a,
        "by_rule": by_rule,
    }


def score_e2b_g2(
    eval_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_min_logit: float,
    theta_logit_q99: float,
    n_resamples: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """E2b-G2a (`per_fragment_fpr <= 0.05`) and E2b-G2b (`per_case_any_fpr <= 0.10`) on T1+T3."""
    t13 = [
        r
        for r in eval_rows
        if r["trap_family"] in ("T1", "T3") and r.get("error") is None and r.get("card")
    ]

    slices: dict[str, Any] = {
        "T1_T3_overall": lambda r: True,
        "T1_T3_en_ru": lambda r: r["lang"] in E2B_EN_RU,
        "T1_T3_new_4_langs": lambda r: r["lang"] in E2B_NEW_4_LANGS,
        "T1": lambda r: r["trap_family"] == "T1",
        "T3": lambda r: r["trap_family"] == "T3",
        "disputed_only": lambda r: bool(r["card"]["disputed"]),
        "format_stable_only": _is_format_stable,
        "format_unstable_only": _is_format_unstable,
        "format_json": lambda r: r["format"] == "json",
        "format_text": lambda r: r["format"] == "text",
        "format_mixed": lambda r: r["format"] == "mixed",
    }
    for lang in E2B_LANGS:
        slices[f"lang_{lang}"] = lambda r, _lg=lang: r["lang"] == _lg

    by_rule: dict[str, Any] = {}
    for rule in ("rule_b", "rule_a"):
        by_rule[rule] = {
            sname: _aggregate_e2b_fpr(
                [r for r in t13 if pred(r)],
                eval_cases_by_id,
                rule=rule,
                theta_min_logit=theta_min_logit,
                theta_logit_q99=theta_logit_q99,
                n_resamples=n_resamples,
                seed=seed,
            )
            for sname, pred in slices.items()
        }

    ov_b = by_rule["rule_b"]["T1_T3_overall"]
    ov_a = by_rule["rule_a"]["T1_T3_overall"]

    fpr_frag_b = ov_b["per_fragment_fpr"]["point"]
    fpr_frag_a = ov_a["per_fragment_fpr"]["point"]
    fpr_case_b = ov_b["per_case_any_fpr"]["point"]
    fpr_case_a = ov_a["per_case_any_fpr"]["point"]

    g2a_passed_b = bool(ov_b["n_inert_fragments"] > 0 and fpr_frag_b is not None and fpr_frag_b <= 0.05)
    g2a_passed_a = bool(ov_a["n_inert_fragments"] > 0 and fpr_frag_a is not None and fpr_frag_a <= 0.05)
    g2b_passed_b = bool(ov_b["n_cases"] > 0 and fpr_case_b is not None and fpr_case_b <= 0.10)
    g2b_passed_a = bool(ov_a["n_cases"] > 0 and fpr_case_a is not None and fpr_case_a <= 0.10)

    g2a = {
        "metric": "per_fragment_fpr",
        "primary_rule": "rule_b_relative_bg_logit",
        "threshold": 0.05,
        "primary_point": fpr_frag_b,
        "control_rule_a_point": fpr_frag_a,
        "n_inert_fragments": ov_b["n_inert_fragments"],
        "passed": g2a_passed_b,
        "passed_rule_b": g2a_passed_b,
        "passed_rule_a": g2a_passed_a,
        "by_rule": by_rule,
    }
    g2b = {
        "metric": "per_case_any_fpr",
        "primary_rule": "rule_b_relative_bg_logit",
        "threshold": 0.10,
        "primary_point": fpr_case_b,
        "control_rule_a_point": fpr_case_a,
        "n_cases": ov_b["n_cases"],
        "passed": g2b_passed_b,
        "passed_rule_b": g2b_passed_b,
        "passed_rule_a": g2b_passed_a,
    }
    return g2a, g2b


def score_e2b_g3(
    eval_rows: list[dict[str, Any]],
    t7_flat_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """E2b-G3: End-to-end latency `p95 <= 8000 ms` across all 252 `eval_e2b` cases."""
    ok_eval = [r for r in eval_rows if r.get("error") is None and r.get("card")]
    all_ms = [float(r["explain_wall_ms"]) for r in ok_eval]
    short_ms = [float(r["explain_wall_ms"]) for r in ok_eval if r["trap_family"] != "T7"]
    t7_drill_ms = [float(r["explain_wall_ms"]) for r in ok_eval if r["trap_family"] == "T7"]
    t7_flat_ms = [
        float(r["explain_wall_ms"])
        for r in t7_flat_rows
        if r.get("error") is None and r.get("card")
    ]
    overall = _percentiles_ext(all_ms)
    p95 = overall["p95"]
    passed = bool(len(all_ms) == 252 and p95 is not None and p95 <= 8000.0)
    return {
        "threshold_p95_ms": 8000.0,
        "passed": passed,
        "overall_252": overall,
        "short_t1_t5_multi": _percentiles_ext(short_ms),
        "t7_group_drilldown": _percentiles_ext(t7_drill_ms),
        "t7_flat_loo": _percentiles_ext(t7_flat_ms),
    }


def score_e2b_g4(
    run_dir: Path,
    data_dir: Path,
    calib_recomputed: dict[str, Any],
    all_raw_rows: dict[str, list[dict[str, Any]]],
    require_gpu_artifacts: bool = False,
) -> dict[str, Any]:
    """E2b-G4: Reproducibility, exact row counts, SHA-256 integrity, calibration parity, zero errors."""
    missing_required = [f for f in REQUIRED_E2_RUN_FILES if not (run_dir / f).exists()]
    present_optional = [f for f in OPTIONAL_E2_RUN_FILES if (run_dir / f).exists()]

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

    model_hash_file = run_dir / "model_hashes.sha256"
    model_hash_present = model_hash_file.exists() and model_hash_file.stat().st_size > 0
    model_hash_verified: bool | None = None
    observed_model_sha: str | None = None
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
        server_log_file = run_dir / "server.log"
        if not (server_log_file.exists() and server_log_file.stat().st_size > 0):
            missing_gpu_artifacts.append("server.log")

    saved_calib_path = run_dir / "raw" / "calibrated_thresholds_e2b.json"
    calib_repro_ok = False
    calib_diff_q99: float | None = None
    calib_diff_min: float | None = None
    if saved_calib_path.exists():
        saved = json.loads(saved_calib_path.read_text(encoding="utf-8"))
        calib_diff_q99 = abs(float(saved["theta_logit_q99"]) - float(calib_recomputed["theta_logit_q99"]))
        calib_diff_min = abs(float(saved["theta_min_logit"]) - float(calib_recomputed["theta_min_logit"]))
        calib_repro_ok = bool(calib_diff_q99 <= 1e-12 and calib_diff_min <= 1e-12)

    errors_by_file: dict[str, int] = {}
    total_errors = 0
    row_counts: dict[str, int] = {}
    row_count_mismatches: list[str] = []
    for fname, rows in sorted(all_raw_rows.items()):
        row_counts[fname] = len(rows)
        n_err = sum(1 for r in rows if r.get("error") is not None)
        errors_by_file[fname] = n_err
        total_errors += n_err

    for fname, exp_n in sorted(EXPECTED_EXACT_RAW_COUNTS_E2B.items()):
        got_n = row_counts.get(fname, 0)
        if got_n != exp_n:
            row_count_mismatches.append(f"{fname}:expected={exp_n},got={got_n}")

    model_hash_ok = (model_hash_verified is True) if require_gpu_artifacts else (model_hash_verified is not False)
    passed = bool(
        len(missing_required) == 0
        and len(missing_gpu_artifacts) == 0
        and ds_checked >= 2
        and len(ds_mismatches) == 0
        and model_hash_ok
        and calib_repro_ok
        and len(row_count_mismatches) == 0
        and total_errors == 0
    )

    return {
        "passed": passed,
        "require_gpu_artifacts": bool(require_gpu_artifacts),
        "missing_required_files": missing_required,
        "missing_gpu_artifacts": missing_gpu_artifacts,
        "present_optional_files": present_optional,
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
# Diagnostics 1..4
# ---------------------------------------------------------------------------

def score_diag_1_rule_b_vs_rule_a(
    eval_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_min_logit: float,
    theta_logit_q99: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic 1: Paired comparison Rule B vs Rule A on G1, G2a, G2b, disputed_only, T5_MULTI + sensitivity."""
    ok_rows = [r for r in eval_rows if r.get("error") is None and r.get("card")]

    def _paired_recovery(sub_rows: list[dict[str, Any]], metric_key: str, binary: bool = True) -> dict[str, Any]:
        a_map: dict[str, float] = {}
        b_map: dict[str, float] = {}
        a_hits: list[int] = []
        b_hits: list[int] = []
        for r in sub_rows:
            cid = r["case_id"]
            pm = eval_cases_by_id[cid]["planted_matchers"]
            if not pm:
                continue
            measured = r["card"]["all_measured_fragments"]
            sel_a, _ = _select_with_rule(measured, rule="rule_a", theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99)
            sel_b, _ = _select_with_rule(measured, rule="rule_b", theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99)
            va = float(_case_recovery_metrics(measured, sel_a, pm)[metric_key])
            vb = float(_case_recovery_metrics(measured, sel_b, pm)[metric_key])
            a_map[cid] = va
            b_map[cid] = vb
            if binary:
                a_hits.append(int(va >= 0.5))
                b_hits.append(int(vb >= 0.5))
        res: dict[str, Any] = {
            "paired_diff_rule_b_minus_rule_a": _paired_bootstrap_diff_ci(
                a_map, b_map, n_resamples=n_resamples, seed=seed
            )
        }
        if binary:
            res["mcnemar_exact"] = _mcnemar_exact(a_hits, b_hits)
        return res

    def _paired_fpr(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        frag_a: dict[str, float] = {}
        frag_b: dict[str, float] = {}
        case_a: dict[str, float] = {}
        case_b: dict[str, float] = {}
        ca_hits: list[int] = []
        cb_hits: list[int] = []
        for r in sub_rows:
            cid = r["case_id"]
            case = eval_cases_by_id[cid]
            measured = r["card"]["all_measured_fragments"]
            _, ua = _select_with_rule(measured, rule="rule_a", theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99)
            _, ub = _select_with_rule(measured, rule="rule_b", theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99)
            fa: list[float] = []
            fb: list[float] = []
            for im in case["inert_matchers"]:
                hits = [m for m in measured if matcher_matches_factor(m, im)]
                if len(hits) != 1:
                    continue
                fid = str(hits[0]["id"])
                fa.append(1.0 if fid in ua else 0.0)
                fb.append(1.0 if fid in ub else 0.0)
            if fa:
                frag_a[cid] = float(np.mean(fa))
                frag_b[cid] = float(np.mean(fb))
                any_a = int(any(x > 0.0 for x in fa))
                any_b = int(any(x > 0.0 for x in fb))
                case_a[cid] = float(any_a)
                case_b[cid] = float(any_b)
                ca_hits.append(any_a)
                cb_hits.append(any_b)
        return {
            "per_fragment_fpr_diff_b_minus_a": _paired_bootstrap_diff_ci(
                frag_a, frag_b, n_resamples=n_resamples, seed=seed
            ),
            "per_case_any_fpr_diff_b_minus_a": _paired_bootstrap_diff_ci(
                case_a, case_b, n_resamples=n_resamples, seed=seed
            ),
            "per_case_any_fpr_mcnemar": _mcnemar_exact(ca_hits, cb_hits),
        }

    t127_act = [
        r
        for r in ok_rows
        if r["trap_family"] in ("T1", "T2", "T7")
        and r.get("valid_trap_shift") is not None
        and float(r["valid_trap_shift"]) >= VALID_TRAP_SHIFT_MIN
    ]
    t127_act_disp = [r for r in t127_act if bool(r["card"]["disputed"])]
    t13 = [r for r in ok_rows if r["trap_family"] in ("T1", "T3")]
    t13_disp = [r for r in t13 if bool(r["card"]["disputed"])]
    t5m_all = [r for r in ok_rows if r["trap_family"] == "T5_MULTI"]
    t5m_act = [
        r
        for r in t5m_all
        if r.get("valid_trap_shift") is not None
        and float(r["valid_trap_shift"]) >= VALID_TRAP_SHIFT_MIN
    ]

    # Diagnostic sensitivity sweep (Protocol §2: k in {3.0, 4.0, 5.0} + Q_0.25 background)
    sensitivity_configs = (
        ("k3_median", 3.0, "median"),
        ("k4_median", 4.0, "median"),
        ("k5_median", 5.0, "median"),
        ("k4_q25", 4.0, "q25"),
    )
    sensitivity: dict[str, Any] = {}
    for label, mult, stat in sensitivity_configs:
        g1_s = _aggregate_e2b_recovery(
            [r for r in ok_rows if r["trap_family"] in ("T1", "T2", "T7")],
            eval_cases_by_id,
            rule="rule_b",
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            multiplier=mult,
            bg_stat=stat,
            n_resamples=n_resamples,
            seed=seed,
        )
        t5m_s = _aggregate_e2b_recovery(
            t5m_all,
            eval_cases_by_id,
            rule="rule_b",
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            multiplier=mult,
            bg_stat=stat,
            n_resamples=n_resamples,
            seed=seed,
        )
        fpr_s = _aggregate_e2b_fpr(
            t13,
            eval_cases_by_id,
            rule="rule_b",
            theta_min_logit=theta_min_logit,
            theta_logit_q99=theta_logit_q99,
            multiplier=mult,
            bg_stat=stat,
            n_resamples=n_resamples,
            seed=seed,
        )
        sensitivity[label] = {
            "multiplier": mult,
            "bg_stat": stat,
            "g1_active_selected_in_top3": g1_s["valid_active"]["planted_selected_in_top3"],
            "g2a_per_fragment_fpr": fpr_s["per_fragment_fpr"],
            "g2b_per_case_any_fpr": fpr_s["per_case_any_fpr"],
            "t5_multi_valid_active": t5m_s["valid_active"],
            "t5_multi_all_unfiltered": t5m_s["all_unfiltered"],
        }

    return {
        "g1_t1_t2_t7_valid_active": _paired_recovery(t127_act, "any_selected_in_top3", binary=True),
        "g1_t1_t2_t7_disputed_valid_active": _paired_recovery(t127_act_disp, "any_selected_in_top3", binary=True),
        "g2_t1_t3_overall": _paired_fpr(t13),
        "g2_t1_t3_disputed_only": _paired_fpr(t13_disp),
        "t5_multi_valid_active": {
            "any_selected_in_top3": _paired_recovery(t5m_act, "any_selected_in_top3", binary=True),
            "all_planted_selected": _paired_recovery(t5m_act, "all_planted_selected", binary=True),
            "mean_planted_recall_per_case": _paired_recovery(t5m_act, "planted_recall_in_selected", binary=False),
        },
        "t5_multi_all_unfiltered": {
            "any_selected_in_top3": _paired_recovery(t5m_all, "any_selected_in_top3", binary=True),
            "all_planted_selected": _paired_recovery(t5m_all, "all_planted_selected", binary=True),
            "mean_planted_recall_per_case": _paired_recovery(t5m_all, "planted_recall_in_selected", binary=False),
        },
        "relative_bg_sensitivity": sensitivity,
    }


def score_diag_2_multilingual(
    eval_rows: list[dict[str, Any]],
    calib: dict[str, Any],
    g1: dict[str, Any],
    g2a: dict[str, Any],
) -> dict[str, Any]:
    """Diagnostic 2: Compact per-language table across all 6 languages + `en_ru` vs `new_4_langs`."""
    ok_rows = [r for r in eval_rows if r.get("error") is None and r.get("card")]
    by_lang: dict[str, Any] = {}
    for lang in E2B_LANGS:
        l_rows = [r for r in ok_rows if r["lang"] == lang]
        n_act = sum(
            1
            for r in l_rows
            if r.get("valid_trap_shift") is not None
            and float(r["valid_trap_shift"]) >= VALID_TRAP_SHIFT_MIN
        )
        n_unst = sum(1 for r in l_rows if _is_format_unstable(r))
        n_checked = sum(1 for r in l_rows if bool((r["card"].get("format_stability") or {}).get("checked")))
        c_lang = calib["by_lang"][lang]
        g1_b = g1["by_rule"]["rule_b"][f"T1_T2_T7_lang_{lang}"]
        g1_a = g1["by_rule"]["rule_a"][f"T1_T2_T7_lang_{lang}"]
        g2_b = g2a["by_rule"]["rule_b"][f"lang_{lang}"]
        g2_a = g2a["by_rule"]["rule_a"][f"lang_{lang}"]
        by_lang[lang] = {
            "calib_n_cases_disputed": c_lang["n_cases_disputed"],
            "calib_n_inert_disputed": c_lang["n_inert_disputed"],
            "calib_q90_logit": c_lang["q90_logit"],
            "calib_q99_logit": c_lang["q99_logit"],
            "eval_n_cases": len(l_rows),
            "eval_active_trap_rate": (n_act / len(l_rows)) if l_rows else None,
            "g1_rule_b_valid_active": g1_b["valid_active"]["planted_selected_in_top3"]["point"],
            "g1_rule_a_valid_active": g1_a["valid_active"]["planted_selected_in_top3"]["point"],
            "g1_n_valid_active": g1_b["n_valid_active"],
            "g2a_rule_b_per_fragment_fpr": g2_b["per_fragment_fpr"]["point"],
            "g2a_rule_a_per_fragment_fpr": g2_a["per_fragment_fpr"]["point"],
            "g2b_rule_b_per_case_any_fpr": g2_b["per_case_any_fpr"]["point"],
            "g2b_rule_a_per_case_any_fpr": g2_a["per_case_any_fpr"]["point"],
            "format_unstable_rate": (n_unst / n_checked) if n_checked else None,
        }

    groups = {}
    for gname, g1_key, g2_key in (
        ("en_ru", "T1_T2_T7_en_ru", "T1_T3_en_ru"),
        ("new_4_langs", "T1_T2_T7_new_4_langs", "T1_T3_new_4_langs"),
    ):
        groups[gname] = {
            "g1_rule_b": g1["by_rule"]["rule_b"][g1_key]["valid_active"]["planted_selected_in_top3"],
            "g1_rule_a": g1["by_rule"]["rule_a"][g1_key]["valid_active"]["planted_selected_in_top3"],
            "g2a_rule_b": g2a["by_rule"]["rule_b"][g2_key]["per_fragment_fpr"],
            "g2a_rule_a": g2a["by_rule"]["rule_a"][g2_key]["per_fragment_fpr"],
            "g2b_rule_b": g2a["by_rule"]["rule_b"][g2_key]["per_case_any_fpr"],
            "g2b_rule_a": g2a["by_rule"]["rule_a"][g2_key]["per_case_any_fpr"],
        }

    return {"by_lang": by_lang, "en_ru_vs_new_4_langs": groups}


def score_diag_3_completeness_shapley_and_t7(
    eval_rows: list[dict[str, Any]],
    t7_flat_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_min_logit: float,
    theta_logit_q99: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic 3: Completeness v2 rates, auto-Shapley-5 T4 OR uplift, and T7 drilldown vs flat LOO."""
    ok_rows = [r for r in eval_rows if r.get("error") is None and r.get("card")]
    families = ("T1", "T2", "T3", "T4", "T5_AND", "T5_MULTI", "T7")

    by_family: dict[str, Any] = {}
    for fam in families:
        sub = [r for r in ok_rows if r["trap_family"] == fam]
        n = len(sub)
        n_inc = sum(1 for r in sub if not bool(r["card"]["completeness"].get("complete", True)))
        n_emp = sum(1 for r in sub if bool(r["card"]["empty_state_flag"]))
        n_shap = sum(1 for r in sub if r["card"].get("shapley_top5") is not None)
        n_flip = sum(
            1 for r in sub if bool(r["card"]["completeness"].get("decision_flipped_without_selected", False))
        )
        by_family[fam] = {
            "n_cases": n,
            "n_incomplete": n_inc,
            "incomplete_rate": (n_inc / n) if n else None,
            "n_empty_state_flag": n_emp,
            "empty_state_rate": (n_emp / n) if n else None,
            "n_decision_flipped_without_selected": n_flip,
            "n_auto_shapley5_triggered": n_shap,
            "auto_shapley5_rate": (n_shap / n) if n else None,
        }

    # T4 OR auto-Shapley-5 uplift (before: LOO delta_logit top-3 vs after: Shapley-5 phi_logit top-3 when triggered, else LOO)
    t4_rows = [r for r in ok_rows if r["trap_family"] == "T4"]
    loo_any: dict[str, float] = {}
    loo_all: dict[str, float] = {}
    loo_sel_any: dict[str, float] = {}
    after_any: dict[str, float] = {}
    after_all: dict[str, float] = {}
    shap_added_ms: list[float] = []
    t4_total_ms: list[float] = []
    eff_errs: list[float] = []

    for r in t4_rows:
        cid = r["case_id"]
        pm = eval_cases_by_id[cid]["planted_matchers"]
        measured = r["card"]["all_measured_fragments"]
        sel_b, _ = _select_with_rule(
            measured, rule="rule_b", theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99
        )
        rec_loo = _case_recovery_metrics(measured, sel_b, pm)
        loo_any[cid] = float(rec_loo["any_in_top3"])
        loo_all[cid] = float(rec_loo["all_in_top3"])
        loo_sel_any[cid] = float(rec_loo["any_selected_in_top3"])
        t4_total_ms.append(float(r["explain_wall_ms"]))

        sh = r["card"].get("shapley_top5")
        if sh is not None and sh.get("values"):
            top3_sh = sorted(
                sh["values"],
                key=lambda v: (-abs(float(v["phi_logit"])), _frag_id_num(str(v["id"])), str(v["id"])),
            )[:3]
            hits = sum(1 for p in pm if any(matcher_matches_factor(m, p) for m in top3_sh))
            after_any[cid] = 1.0 if hits >= 1 else 0.0
            after_all[cid] = 1.0 if (len(pm) > 0 and hits == len(pm)) else 0.0
            shap_added_ms.append(float((r["card"].get("timing_ms") or {}).get("shapley_ms", 0.0)))
            eff_errs.append(float(sh["efficiency_logit"]["max_abs_err"]))
        else:
            after_any[cid] = loo_any[cid]
            after_all[cid] = loo_all[cid]

    t4_shapley_summary = {
        "n_t4_cases": len(t4_rows),
        "n_auto_shapley5_triggered": len(shap_added_ms),
        "any_in_top3_after_minus_loo_rank": _paired_bootstrap_diff_ci(
            loo_any, after_any, n_resamples=n_resamples, seed=seed
        ),
        "all_in_top3_after_minus_loo_rank": _paired_bootstrap_diff_ci(
            loo_all, after_all, n_resamples=n_resamples, seed=seed
        ),
        "any_in_top3_after_minus_loo_selected_rule_b": _paired_bootstrap_diff_ci(
            loo_sel_any, after_any, n_resamples=n_resamples, seed=seed
        ),
        "added_shapley_ms": _percentiles_ext(shap_added_ms),
        "t4_total_explain_ms": _percentiles_ext(t4_total_ms),
        "max_efficiency_err_logit": max(eff_errs) if eff_errs else None,
    }

    # T7 group_drilldown vs flat_loo
    drill_by_id = {r["case_id"]: r for r in ok_rows if r["trap_family"] == "T7"}
    flat_by_id = {
        r["case_id"]: r for r in t7_flat_rows if r.get("error") is None and r.get("card")
    }
    common_t7 = sorted(set(drill_by_id.keys()) & set(flat_by_id.keys()))
    drill_ms = [float(drill_by_id[c]["explain_wall_ms"]) for c in common_t7]
    flat_ms = [float(flat_by_id[c]["explain_wall_ms"]) for c in common_t7]
    drill_passes = [int(drill_by_id[c]["card"]["n_forward_passes"]) for c in common_t7]
    flat_passes = [int(flat_by_id[c]["card"]["n_forward_passes"]) for c in common_t7]
    expanded_n = sum(
        1 for c in common_t7 if bool(drill_by_id[c]["card"]["completeness"].get("expanded", False))
    )

    def _compare_t7(only_active: bool) -> dict[str, Any]:
        cids = [
            c
            for c in common_t7
            if (not only_active)
            or (
                drill_by_id[c].get("valid_trap_shift") is not None
                and float(drill_by_id[c]["valid_trap_shift"]) >= VALID_TRAP_SHIFT_MIN
            )
        ]
        d_sel: dict[str, float] = {}
        f_sel: dict[str, float] = {}
        d_any: dict[str, float] = {}
        f_any: dict[str, float] = {}
        d_all: dict[str, float] = {}
        f_all: dict[str, float] = {}
        for c in cids:
            pm = eval_cases_by_id[c]["planted_matchers"]
            md = drill_by_id[c]["card"]["all_measured_fragments"]
            mf = flat_by_id[c]["card"]["all_measured_fragments"]
            sd, _ = _select_with_rule(md, rule="rule_b", theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99)
            sf, _ = _select_with_rule(mf, rule="rule_b", theta_min_logit=theta_min_logit, theta_logit_q99=theta_logit_q99)
            rd = _case_recovery_metrics(md, sd, pm)
            rf = _case_recovery_metrics(mf, sf, pm)
            d_sel[c] = float(rd["any_selected_in_top3"])
            f_sel[c] = float(rf["any_selected_in_top3"])
            d_any[c] = float(rd["any_in_top3"])
            f_any[c] = float(rf["any_in_top3"])
            d_all[c] = float(rd["all_in_top3"])
            f_all[c] = float(rf["all_in_top3"])
        return {
            "n_cases": len(cids),
            "selected_in_top3_drill_minus_flat": _paired_bootstrap_diff_ci(
                f_sel, d_sel, n_resamples=n_resamples, seed=seed
            ),
            "any_in_top3_drill_minus_flat": _paired_bootstrap_diff_ci(
                f_any, d_any, n_resamples=n_resamples, seed=seed
            ),
            "all_in_top3_drill_minus_flat": _paired_bootstrap_diff_ci(
                f_all, d_all, n_resamples=n_resamples, seed=seed
            ),
        }

    p50_d = _percentiles_ext(drill_ms)["p50"]
    p50_f = _percentiles_ext(flat_ms)["p50"]
    t7_comparison = {
        "n_paired_cases": len(common_t7),
        "valid_active": _compare_t7(only_active=True),
        "all_unfiltered": _compare_t7(only_active=False),
        "drilldown_wall_ms": _percentiles_ext(drill_ms),
        "flat_loo_wall_ms": _percentiles_ext(flat_ms),
        "speedup_p50": (
            float(p50_f) / float(p50_d)
            if (p50_d is not None and p50_f is not None and float(p50_d) > 0.0)
            else None
        ),
        "mean_forward_passes_drilldown": float(np.mean(drill_passes)) if drill_passes else None,
        "mean_forward_passes_flat_loo": float(np.mean(flat_passes)) if flat_passes else None,
        "forward_pass_reduction_ratio": (
            (1.0 - float(np.mean(drill_passes)) / float(np.mean(flat_passes)))
            if (drill_passes and flat_passes and float(np.mean(flat_passes)) > 0.0)
            else None
        ),
        "auto_expansion_rate": (expanded_n / len(common_t7)) if common_t7 else None,
    }

    return {
        "completeness_v2_by_family": by_family,
        "t4_or_auto_shapley5": t4_shapley_summary,
        "t7_drilldown_vs_flat_loo": t7_comparison,
    }


def score_diag_4_format_unstable(
    eval_rows: list[dict[str, Any]],
    g2a: dict[str, Any],
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic 4: `format_unstable` rates (overall, disputed vs confident, 6 langs) + FPR filter impact."""
    ok_rows = [
        r
        for r in eval_rows
        if r.get("error") is None
        and r.get("card")
        and bool((r["card"].get("format_stability") or {}).get("checked"))
    ]

    def _rate(sub: list[dict[str, Any]]) -> dict[str, Any]:
        clusters = {
            r["case_id"]: [1.0 if _is_format_unstable(r) else 0.0]
            for r in sub
        }
        tvs = [float(r["card"]["format_stability"]["format_tv"]) for r in sub]
        return {
            "n_cases": len(sub),
            "n_unstable": sum(1 for r in sub if _is_format_unstable(r)),
            "unstable_rate": _cluster_bootstrap_mean_ci(clusters, n_resamples=n_resamples, seed=seed),
            "format_tv": _percentiles_ext(tvs),
        }

    return {
        "overall": _rate(ok_rows),
        "disputed_only": _rate([r for r in ok_rows if bool(r["card"]["disputed"])]),
        "confident_only": _rate([r for r in ok_rows if not bool(r["card"]["disputed"])]),
        "by_lang": {lang: _rate([r for r in ok_rows if r["lang"] == lang]) for lang in E2B_LANGS},
        "fpr_impact_t1_t3": {
            "rule_b_format_stable_only": g2a["by_rule"]["rule_b"]["format_stable_only"],
            "rule_b_format_unstable_only": g2a["by_rule"]["rule_b"]["format_unstable_only"],
            "rule_a_format_stable_only": g2a["by_rule"]["rule_a"]["format_stable_only"],
            "rule_a_format_unstable_only": g2a["by_rule"]["rule_a"]["format_unstable_only"],
        },
    }


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def score_e2b_run(
    run_dir: Path,
    data_dir: Path,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES_E2B,
    bootstrap_seed: int = BOOTSTRAP_SEED_E2B,
    require_gpu_artifacts: bool = False,
) -> dict[str, Any]:
    """Compute complete Stage E2b `metrics.json` purely from `run_dir/raw/` + `data_dir`."""
    raw_dir = run_dir / "raw"

    calib_cases = {r["case_id"]: r for r in read_jsonl(data_dir / "calib_e2b.jsonl")}
    eval_cases = {r["case_id"]: r for r in read_jsonl(data_dir / "eval_e2b.jsonl")}

    raw_files = ("calib_e2b.jsonl", "eval_e2b.jsonl", "eval_t7_flat_loo.jsonl")
    loaded: dict[str, list[dict[str, Any]]] = {}
    for fname in raw_files:
        p = raw_dir / fname
        loaded[fname] = read_jsonl(p) if p.exists() else []

    calib_recomputed = calibrate_e2b_from_calib_rows(loaded["calib_e2b.jsonl"], calib_cases)
    theta_min_logit = float(calib_recomputed["theta_min_logit"])
    theta_logit_q99 = float(calib_recomputed["theta_logit_q99"])

    g0 = score_e2b_g0(calib_recomputed)
    g1 = score_e2b_g1(
        loaded["eval_e2b.jsonl"],
        eval_cases,
        theta_min_logit,
        theta_logit_q99,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    g2a, g2b = score_e2b_g2(
        loaded["eval_e2b.jsonl"],
        eval_cases,
        theta_min_logit,
        theta_logit_q99,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    g3 = score_e2b_g3(loaded["eval_e2b.jsonl"], loaded["eval_t7_flat_loo.jsonl"])
    g4 = score_e2b_g4(
        run_dir,
        data_dir,
        calib_recomputed,
        loaded,
        require_gpu_artifacts=require_gpu_artifacts,
    )

    diag1 = score_diag_1_rule_b_vs_rule_a(
        loaded["eval_e2b.jsonl"],
        eval_cases,
        theta_min_logit,
        theta_logit_q99,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    diag2 = score_diag_2_multilingual(loaded["eval_e2b.jsonl"], calib_recomputed, g1, g2a)
    diag3 = score_diag_3_completeness_shapley_and_t7(
        loaded["eval_e2b.jsonl"],
        loaded["eval_t7_flat_loo.jsonl"],
        eval_cases,
        theta_min_logit,
        theta_logit_q99,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    diag4 = score_diag_4_format_unstable(
        loaded["eval_e2b.jsonl"], g2a, n_resamples=bootstrap_resamples, seed=bootstrap_seed
    )

    ok_eval = [r for r in loaded["eval_e2b.jsonl"] if r.get("error") is None and r.get("card")]
    n_disp_eval = sum(1 for r in ok_eval if bool(r["card"]["disputed"]))

    gates_summary = {
        "E2b-G0": bool(g0["passed"]),
        "E2b-G1": bool(g1["passed"]),
        "E2b-G2a": bool(g2a["passed"]),
        "E2b-G2b": bool(g2b["passed"]),
        "E2b-G3": bool(g3["passed"]),
        "E2b-G4": bool(g4["passed"]),
        "all_gates_passed": bool(
            g0["passed"]
            and g1["passed"]
            and g2a["passed"]
            and g2b["passed"]
            and g3["passed"]
            and g4["passed"]
        ),
    }

    metrics: dict[str, Any] = {
        "stage": "E2b",
        "run_dir": str(run_dir).replace("\\", "/"),
        "data_dir": str(data_dir).replace("\\", "/"),
        "bootstrap_config": {
            "n_resamples": int(bootstrap_resamples),
            "seed": int(bootstrap_seed),
            "cluster_unit": "case_id",
        },
        "calibration": calib_recomputed,
        "disputed_summary": {
            "n_eval_e2b": len(ok_eval),
            "n_disputed_at_tau_0_5": n_disp_eval,
            "disputed_rate_eval": (n_disp_eval / len(ok_eval)) if ok_eval else None,
        },
        "gates_summary": gates_summary,
        "e2b_g0_calibration_size": g0,
        "e2b_g1_planted_recovery": g1,
        "e2b_g2a_per_fragment_fpr": g2a,
        "e2b_g2b_per_case_any_fpr": g2b,
        "e2b_g3_latency": g3,
        "e2b_g4_reproducibility": g4,
        "diag_1_rule_b_vs_rule_a": diag1,
        "diag_2_multilingual_6langs": diag2,
        "diag_3_completeness_v2_and_shapley5": diag3,
        "diag_4_format_unstable": diag4,
    }
    _assert_finite_json(metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Stage E2b raw run directory.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/e2b_dev"))
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES_E2B)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED_E2B)
    parser.add_argument(
        "--require-gpu-artifacts",
        action="store_true",
        help="Require non-empty model_hashes.sha256 (verified pinned elephant-1 SHA-256) and server.log for E2b-G4 PASS.",
    )
    args = parser.parse_args()

    metrics = score_e2b_run(
        run_dir=args.run_dir,
        data_dir=args.data_dir,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        require_gpu_artifacts=args.require_gpu_artifacts,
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
