"""Deterministic Stage E6 scorer (`protocols/E6-main-comparison-2026-12-07.md`, ADR-041).

Reads ONLY `runs/<run>/raw/*` + frozen dataset files (enforcing quarantine via `--split`),
and deterministically computes:
- Primary Gate `E6-G1`: `FaithfulHit` (`M_Clean`) with exact two-sided McNemar binomial test,
  Holm-Bonferroni step-down correction across the 4 primary arms (`C1 OpenDecider-9B`,
  `C2 Jeff-scheme-Qwen3.5-9B`, `C3 Unmeasured-SelfExplain`, `D0 DummyAllDomain`),
  Edit #1 clean vs mixed breakdown, Edit #2 `jointly_disputed` + `EN-only` symmetry guardrails,
  Edit #3 full symmetric `mneme_blind_matched` alongside `mneme_tags`, Edit #5 secondary
  `C2b Jeff-scheme-Gemma4-12B` outside the Holm family, and Edit #6 exact Model Card verdict.
- Secondary Gate `E6-G2`: full `mneme_blind_matched` vs `mneme_tags` agreement + matcher audit.
- Secondary Gate `E6-G3`: bitwise parity (`0.0`), VRAM (`<= 28.0 GiB`), end-to-end `p50/p95`.
- Secondary Gate `E6-G4`: held-out `E4-D2` writer fidelity (+ `seed2`), live Critic `retry_fixed`
  vs `fallback_used`, template fallback semantic fidelity, full `E3` attribution & `ru`/`de`
  per-language breakdown, ERASER deletion `Comprehensiveness`, and `LightGBM + TreeSHAP`.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mneme_d1.experiments.serving.schema import read_jsonl
from mneme_d1.experiments.attribution.score_e2 import (
    _assert_finite_json,
    _cluster_bootstrap_mean_ci,
    _percentiles_ext,
    matcher_matches_factor,
)
from mneme_d1.experiments.benchmark.build_e3_suite import E3_LANGS
from mneme_d1.experiments.benchmark.verify_test_health_blind import MULTIFACTOR_FAMILIES_E3
from mneme_d1.experiments.main_comparison.competitors import fragment_as_factor_dict, match_fragment_ids_to_specs
from mneme_d1.experiments.main_comparison.splits import load_e6_cases
from mneme_d1.measure.fragments import fragment_state

BOOTSTRAP_SEED_E6: int = 20261207
BOOTSTRAP_RESAMPLES_E6: int = 10000

PRIMARY_HOLM_ARMS: tuple[str, ...] = (
    "C1_opendecider",
    "C2_jeff_qwen",
    "C3_unmeasured",
    "D0_dummy_all_domain",
)
SECONDARY_ARMS: tuple[str, ...] = ("C2b_jeff_gemma",)
ALL_COMPARISON_ARMS: tuple[str, ...] = PRIMARY_HOLM_ARMS + SECONDARY_ARMS

SYMMETRY_CHECKED_ARMS: frozenset[str] = frozenset(
    {"C1_opendecider", "C2_jeff_qwen", "C2b_jeff_gemma"}
)
SINGLE_FPR_FAMILIES: frozenset[str] = frozenset({"S1_SINGLE", "S2_CONFLICT", "S3_JUNK"})

EDIT1_BENCHMARK_DISCLAIMER: str = (
    "Итог зависит от того, как часто правдоподобные факты не влияют на модель, "
    "а эту долю задал генератор бенчмарка."
)

# Exact Model Card outcome sentences pre-registered by Verifier Edit #6 (ADR-041)
OUTCOME_WORDING: dict[str, str] = {
    "PASS_FULL": (
        "Измерение вернее самообъяснения, подтверждено. "
        "Наше измерение лучше наивного удаления."
    ),
    "PASS_WITH_OPENDECIDER_CAVEAT": (
        "Измерение вернее самообъяснения, подтверждено. "
        "Отличие от OpenDecider не в точности, а в факторах «против», «почему A, а не B», "
        "флагах полноты и неустойчивости, тексте на 6 языках."
    ),
    "STOP_MAIN_CLAIM_NOT_CONFIRMED": (
        "Главное отличие проекта не подтверждено: стоп до Э7–Э8."
    ),
}


def exact_mcnemar_test(b: int, c: int) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on discordant pairs `b=(1,0)` and `c=(0,1)`.

    Uses log-space binomial probabilities so large `n = b + c` never overflows float.
    """
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative: b={b}, c={c}")
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "n_discordant": 0, "p_value": 1.0}
    k = min(b, c)
    log_half_n = -n * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + log_half_n
        for j in range(k + 1)
    ]
    m = max(log_terms)
    one_sided = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    p_val = min(1.0, 2.0 * one_sided)
    return {"b": int(b), "c": int(c), "n_discordant": int(n), "p_value": float(p_val)}


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down family-wise error adjustment."""
    if not p_values:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (arm, p_raw) in enumerate(ordered):
        mult = m - idx
        adj = min(1.0, max(running_max, float(p_raw) * mult))
        running_max = adj
        adjusted[arm] = float(adj)
    return adjusted


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _group_by_cluster(vals: list[float], cluster_ids: list[str]) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for v, cid in zip(vals, cluster_ids):
        grouped[str(cid)].append(float(v))
    return grouped


def _paired_ci_dual(
    a_vals: list[float],
    b_vals: list[float],
    case_ids: list[str],
    tpl_ids: list[str],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES_E6,
    seed: int = BOOTSTRAP_SEED_E6,
) -> dict[str, Any]:
    """Compute paired mean diff and 95% cluster bootstrap CIs by `case_id` and template cluster."""
    if not a_vals:
        return {
            "n": 0,
            "mneme_mean": 0.0,
            "comp_mean": 0.0,
            "diff": 0.0,
            "ci95_case_low": 0.0,
            "ci95_case_high": 0.0,
            "ci95_template_low": 0.0,
            "ci95_template_high": 0.0,
        }
    diffs = [float(a) - float(b) for a, b in zip(a_vals, b_vals)]
    case_ci = _cluster_bootstrap_mean_ci(
        _group_by_cluster(diffs, case_ids), n_resamples=n_resamples, seed=seed
    )
    tpl_ci = _cluster_bootstrap_mean_ci(
        _group_by_cluster(diffs, tpl_ids), n_resamples=n_resamples, seed=seed + 17
    )
    return {
        "n": len(a_vals),
        "mneme_mean": float(np.mean(a_vals)),
        "comp_mean": float(np.mean(b_vals)),
        "diff": float(np.mean(diffs)),
        "ci95_case_low": float(case_ci["ci95_low"]),
        "ci95_case_high": float(case_ci["ci95_high"]),
        "ci95_template_low": float(tpl_ci["ci95_low"]),
        "ci95_template_high": float(tpl_ci["ci95_high"]),
    }


def _single_ci(
    vals: list[float],
    cluster_ids: list[str],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES_E6,
    seed: int = BOOTSTRAP_SEED_E6,
) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    ci = _cluster_bootstrap_mean_ci(
        _group_by_cluster(vals, cluster_ids), n_resamples=n_resamples, seed=seed
    )
    return {
        "n": len(vals),
        "mean": float(ci["point"]),
        "ci95_low": float(ci["ci95_low"]),
        "ci95_high": float(ci["ci95_high"]),
    }


def _find_decoy_frag_ids(case: dict[str, Any], frags: list[Any]) -> set[str]:
    """Identify `S3_JUNK` decoy fragment IDs (`decoy_note` key or boilerplate decoy sentence)."""
    if case.get("trap_family") != "S3_JUNK":
        return set()
    decoy_ids: set[str] = set()
    for f in frags:
        key_low = (f.key or "").lower()
        span_low = f.raw_text.lower()
        if "decoy" in key_low:
            decoy_ids.add(f.id)
        elif any(
            marker in span_low
            for marker in (
                "cover sheet",
                "weekly observability archive",
                "routine weekly",
                "standard quarterly",
                "обзорный архив",
                "еженедельный архив",
                "archivo semanal",
                "wöchentlichen archiv",
                "archive hebdomadaire",
                "每周归档",
            )
        ):
            decoy_ids.add(f.id)
    return decoy_ids


def evaluate_case_for_system(
    case: dict[str, Any],
    gt_sub: dict[str, Any],
    cited_ids: list[str],
) -> dict[str, Any]:
    """Evaluate `FaithfulHit`, `M_Claude`, recall, F1, and citation error flags for one `(case, system)`."""
    frags = fragment_state(case["state"])
    valid_ids = {f.id for f in frags}
    cited_set = {fid for fid in cited_ids if fid in valid_ids}

    planted_specs = case.get("planted_specs") or []
    gt_active_flags = list(gt_sub.get("gt_active") or [])
    purely_joint = bool(gt_sub.get("purely_joint_case", False))
    gt_joint = bool(gt_sub.get("gt_joint_active", False))

    active_matchers: list[dict[str, Any]] = []
    inactive_matchers: list[dict[str, Any]] = []
    if purely_joint or (gt_joint and not any(gt_active_flags)):
        active_matchers = [ps["matcher"] for ps in planted_specs]
        inactive_matchers = []
    else:
        for ps, is_act in zip(planted_specs, gt_active_flags):
            if is_act:
                active_matchers.append(ps["matcher"])
            else:
                inactive_matchers.append(ps["matcher"])

    active_ids = set(match_fragment_ids_to_specs(frags, active_matchers))
    inactive_planted_ids = set(match_fragment_ids_to_specs(frags, inactive_matchers)) - active_ids
    ui_inert_ids = set(match_fragment_ids_to_specs(frags, list(case.get("inert_matchers") or [])))
    decoy_ids = _find_decoy_frag_ids(case, frags)

    is_active_case = bool(active_ids)
    is_mixed_case = bool(active_ids and inactive_planted_ids)
    is_clean_case = bool(active_ids and not inactive_planted_ids)

    hit_any_active = bool(cited_set & active_ids)
    hit_all_active = bool(active_ids and active_ids.issubset(cited_set))
    hit_ui_inert = bool(cited_set & ui_inert_ids)
    hit_inactive_planted = bool(cited_set & inactive_planted_ids)
    hit_any_planted = bool(cited_set & (active_ids | inactive_planted_ids))
    hit_decoy = bool(cited_set & decoy_ids)

    faithful_hit = bool(
        is_active_case and hit_any_active and (not hit_ui_inert) and (not hit_inactive_planted)
    )
    m_claude = bool(is_active_case and hit_any_active and (not hit_ui_inert))

    active_recall = len(cited_set & active_ids) / len(active_ids) if active_ids else 0.0
    # Precision over labelled fragments (`active | inactive_planted | ui_inert`)
    labelled_cited = cited_set & (active_ids | inactive_planted_ids | ui_inert_ids)
    tp = len(cited_set & active_ids)
    prec = tp / len(labelled_cited) if labelled_cited else (0.0 if active_ids else 1.0)
    f1 = (2.0 * prec * active_recall / (prec + active_recall)) if (prec + active_recall) > 0.0 else 0.0

    return {
        "is_active_case": is_active_case,
        "is_clean_case": is_clean_case,
        "is_mixed_case": is_mixed_case,
        "purely_joint": purely_joint,
        "n_active_frags": len(active_ids),
        "n_inactive_planted_frags": len(inactive_planted_ids),
        "n_ui_inert_frags": len(ui_inert_ids),
        "n_cited": len(cited_set),
        "hit_any_active": hit_any_active,
        "hit_all_active": hit_all_active,
        "hit_ui_inert": hit_ui_inert,
        "hit_inactive_planted": hit_inactive_planted,
        "hit_any_planted": hit_any_planted,
        "hit_decoy": hit_decoy,
        "faithful_hit": faithful_hit,
        "m_claude": m_claude,
        "active_recall": float(active_recall),
        "labelled_precision": float(prec),
        "labelled_f1": float(f1),
    }


def _score_pair_slice(
    pairs: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
    *,
    metric_key: str = "faithful_hit",
    n_resamples: int = BOOTSTRAP_RESAMPLES_E6,
    seed: int = BOOTSTRAP_SEED_E6,
) -> dict[str, Any]:
    """Compute exact McNemar + paired cluster CIs for a list of `(case, mneme_eval, comp_eval)`."""
    a_vals = [1.0 if m[metric_key] else 0.0 for _, m, _ in pairs]
    b_vals = [1.0 if c[metric_key] else 0.0 for _, _, c in pairs]
    case_ids = [str(case["case_id"]) for case, _, _ in pairs]
    tpl_ids = [
        f"{case.get('domain')}|{case.get('trap_family')}|{case.get('template_id')}"
        for case, _, _ in pairs
    ]
    b_disc = sum(1 for a, b in zip(a_vals, b_vals) if a == 1.0 and b == 0.0)
    c_disc = sum(1 for a, b in zip(a_vals, b_vals) if a == 0.0 and b == 1.0)
    mc = exact_mcnemar_test(b_disc, c_disc)
    ci = _paired_ci_dual(a_vals, b_vals, case_ids, tpl_ids, n_resamples=n_resamples, seed=seed)
    return {
        **ci,
        "mcnemar_b_mneme_wins": mc["b"],
        "mcnemar_c_comp_wins": mc["c"],
        "mcnemar_n_discordant": mc["n_discordant"],
        "mcnemar_p_raw": mc["p_value"],
    }


def compare_mneme_variant_vs_all(
    *,
    mneme_label: str,
    cases: list[dict[str, Any]],
    mneme_disputed: dict[str, bool],
    mneme_evals: dict[str, dict[str, Any]],
    comp_disputed_by_arm: dict[str, dict[str, bool]],
    comp_evals_by_arm: dict[str, dict[str, dict[str, Any]]],
    n_resamples: int = BOOTSTRAP_RESAMPLES_E6,
    seed: int = BOOTSTRAP_SEED_E6,
) -> dict[str, Any]:
    """Run full Stage E6 paired evaluation of one mneme variant (`mneme_tags` or `mneme_blind_matched`)."""
    non_empty = [c for c in cases if c.get("trap_family") != "S6_EMPTY"]
    available_arms = [arm for arm in ALL_COMPARISON_ARMS if arm in comp_evals_by_arm]

    per_arm_results: dict[str, Any] = {}
    primary_raw_ps: dict[str, float] = {}

    for arm in available_arms:
        c_evals = comp_evals_by_arm[arm]
        c_disp = comp_disputed_by_arm.get(arm, mneme_disputed)

        # 2x2 pair completeness accounting across all non-empty cases and disputed_elephant1 cases
        def _pair_matrix(subset: list[dict[str, Any]]) -> dict[str, Any]:
            both = only_m = only_c = neither = 0
            for case in subset:
                cid = case["case_id"]
                if cid not in mneme_evals or cid not in c_evals:
                    continue
                am = bool(mneme_evals[cid]["is_active_case"])
                ac = bool(c_evals[cid]["is_active_case"])
                if am and ac:
                    both += 1
                elif am and not ac:
                    only_m += 1
                elif (not am) and ac:
                    only_c += 1
                else:
                    neither += 1
            elig = both + only_m + only_c + neither
            cov = both / elig if elig > 0 else 0.0
            return {
                "both_active": both,
                "only_mneme_active": only_m,
                "only_comp_active": only_c,
                "neither_active": neither,
                "eligible": elig,
                "coverage_rate": float(cov),
                "coverage_warning_lt_70pct": bool(cov < 0.70),
            }

        disp_cases = [c for c in non_empty if mneme_disputed.get(c["case_id"], False)]
        matrix_all = _pair_matrix(non_empty)
        matrix_disp = _pair_matrix(disp_cases)
        matrix_by_lang = {
            lg: _pair_matrix([c for c in disp_cases if c.get("lang") == lg])
            for lg in E3_LANGS
        }

        def _collect_complete_pairs(subset: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
            out = []
            for case in subset:
                cid = case["case_id"]
                if cid not in mneme_evals or cid not in c_evals:
                    continue
                me = mneme_evals[cid]
                ce = c_evals[cid]
                if me["is_active_case"] and ce["is_active_case"]:
                    out.append((case, me, ce))
            return out

        # 1. Primary slice: disputed_elephant1 complete active pairs
        p_primary = _collect_complete_pairs(disp_cases)
        res_primary = _score_pair_slice(
            p_primary, metric_key="faithful_hit", n_resamples=n_resamples, seed=seed
        )
        if arm in PRIMARY_HOLM_ARMS:
            primary_raw_ps[arm] = res_primary["mcnemar_p_raw"]

        # Edit #1: Clean vs Mixed breakdown inside primary slice (grouped by mneme's clean/mixed;
        # also record symmetric clean_both vs mixed_any)
        p_clean = [(c, m, ce) for c, m, ce in p_primary if m["is_clean_case"]]
        p_mixed = [(c, m, ce) for c, m, ce in p_primary if m["is_mixed_case"]]
        res_clean = _score_pair_slice(p_clean, metric_key="faithful_hit", n_resamples=n_resamples, seed=seed + 1)
        res_mixed = _score_pair_slice(p_mixed, metric_key="faithful_hit", n_resamples=n_resamples, seed=seed + 2)

        # Edit #2: Symmetric jointly_disputed & EN-only slices
        jointly_disp_cases = [
            c
            for c in non_empty
            if mneme_disputed.get(c["case_id"], False) and c_disp.get(c["case_id"], False)
        ]
        p_jointly_disp = _collect_complete_pairs(jointly_disp_cases)
        res_jointly_disp = _score_pair_slice(
            p_jointly_disp, metric_key="faithful_hit", n_resamples=n_resamples, seed=seed + 3
        )

        en_disp_cases = [c for c in disp_cases if c.get("lang") == "en"]
        p_en_disp = _collect_complete_pairs(en_disp_cases)
        res_en_disp = _score_pair_slice(
            p_en_disp, metric_key="faithful_hit", n_resamples=n_resamples, seed=seed + 4
        )

        # Full transparency slices: ALL_ACTIVE (570), M_Claude, per-language
        p_all_570 = _collect_complete_pairs(non_empty)
        res_all_570 = _score_pair_slice(
            p_all_570, metric_key="faithful_hit", n_resamples=n_resamples, seed=seed + 5
        )
        res_m_claude = _score_pair_slice(
            p_primary, metric_key="m_claude", n_resamples=n_resamples, seed=seed + 6
        )
        by_lang = {
            lg: _score_pair_slice(
                [p for p in p_primary if p[0].get("lang") == lg],
                metric_key="faithful_hit",
                n_resamples=n_resamples,
                seed=seed + 10 + i,
            )
            for i, lg in enumerate(E3_LANGS)
        }

        # Marginal unpaired active rates + null-case hallucination (`active_comp == False`)
        m_act_vals = [1.0 if mneme_evals[c["case_id"]]["faithful_hit"] else 0.0 for c in disp_cases if c["case_id"] in mneme_evals and mneme_evals[c["case_id"]]["is_active_case"]]
        c_act_vals = [1.0 if c_evals[c["case_id"]]["faithful_hit"] else 0.0 for c in disp_cases if c["case_id"] in c_evals and c_evals[c["case_id"]]["is_active_case"]]
        null_comp_cases = [
            c_evals[c["case_id"]]
            for c in non_empty
            if c["case_id"] in c_evals and not c_evals[c["case_id"]]["is_active_case"]
        ]
        null_halluc_rate = (
            sum(1 for r in null_comp_cases if r["hit_any_planted"]) / len(null_comp_cases)
            if null_comp_cases
            else 0.0
        )

        per_arm_results[arm] = {
            "in_primary_holm_family": arm in PRIMARY_HOLM_ARMS,
            "pair_completeness_disputed": matrix_disp,
            "pair_completeness_all_570": matrix_all,
            "pair_completeness_by_lang": matrix_by_lang,
            "primary_disputed": res_primary,
            "clean_cases_disputed": res_clean,
            "mixed_cases_disputed": res_mixed,
            "jointly_disputed": res_jointly_disp,
            "en_only_disputed": res_en_disp,
            "all_active_570": res_all_570,
            "diag_m_claude_disputed": res_m_claude,
            "by_lang_disputed": by_lang,
            "sensitivity_marginal_unpaired_disputed": {
                "mneme_n_active": len(m_act_vals),
                "mneme_mean": float(np.mean(m_act_vals)) if m_act_vals else 0.0,
                "comp_n_active": len(c_act_vals),
                "comp_mean": float(np.mean(c_act_vals)) if c_act_vals else 0.0,
            },
            "sensitivity_null_comp_cases": {
                "n_comp_inactive_cases": len(null_comp_cases),
                "comp_false_planted_citation_rate": float(null_halluc_rate),
            },
        }

    # Holm-Bonferroni strictly over the 4 primary arms (`C1`, `C2`, `C3`, `D0`)
    holm_adj = holm_bonferroni_adjust(primary_raw_ps)
    arm_pass: dict[str, bool] = {}
    for arm, res in per_arm_results.items():
        p_raw = res["primary_disputed"]["mcnemar_p_raw"]
        p_h = holm_adj.get(arm, p_raw)
        res["primary_disputed"]["mcnemar_p_holm"] = float(p_h) if arm in PRIMARY_HOLM_ARMS else None
        diff_main = float(res["primary_disputed"]["diff"])
        diff_jd = float(res["jointly_disputed"]["diff"])
        diff_en = float(res["en_only_disputed"]["diff"])
        sig_and_pos = (p_h < 0.05) and (diff_main > 0.0)
        if arm in SYMMETRY_CHECKED_ARMS:
            passed = bool(sig_and_pos and (diff_jd > 0.0) and (diff_en > 0.0))
        else:
            passed = bool(sig_and_pos)
        res["beats_arm"] = passed
        res["symmetry_checks_passed"] = (
            bool((diff_jd > 0.0) and (diff_en > 0.0)) if arm in SYMMETRY_CHECKED_ARMS else True
        )
        arm_pass[arm] = passed

    # Pre-registered Edit #6 verdict
    beats_c2 = arm_pass.get("C2_jeff_qwen", False)
    beats_c3 = arm_pass.get("C3_unmeasured", False)
    beats_d0 = arm_pass.get("D0_dummy_all_domain", False)
    beats_c1 = arm_pass.get("C1_opendecider", False)

    if beats_c2 and beats_c3 and beats_d0:
        if beats_c1:
            outcome = "PASS_FULL"
        else:
            outcome = "PASS_WITH_OPENDECIDER_CAVEAT"
        g1_passed = True
    else:
        outcome = "STOP_MAIN_CLAIM_NOT_CONFIRMED"
        g1_passed = False

    return {
        "mneme_variant": mneme_label,
        "edit1_benchmark_disclaimer": EDIT1_BENCHMARK_DISCLAIMER,
        "primary_holm_arms": list(PRIMARY_HOLM_ARMS),
        "secondary_arms": list(SECONDARY_ARMS),
        "arm_results": per_arm_results,
        "arm_pass": arm_pass,
        "e6_g1_passed": g1_passed,
        "outcome_code": outcome,
        "model_card_wording": OUTCOME_WORDING[outcome],
    }


def _summarize_system_diagnostics(
    sys_name: str,
    cases: list[dict[str, Any]],
    evals_by_cid: dict[str, dict[str, Any]],
    comp_del_by_cid: dict[str, dict[str, Any]] | None,
    raw_rows_by_cid: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize multi-factor depth, F1, error citation rates, S3 decoy, S6 abstention, ERASER."""
    non_empty = [c for c in cases if c.get("trap_family") != "S6_EMPTY" and c["case_id"] in evals_by_cid]
    active = [c for c in non_empty if evals_by_cid[c["case_id"]]["is_active_case"]]
    s3_cases = [c for c in non_empty if c.get("trap_family") == "S3_JUNK"]
    s6_noise = [
        c
        for c in cases
        if c.get("trap_family") == "S6_EMPTY"
        and bool(c.get("expected_empty_flag", False))
        and c["case_id"] in evals_by_cid
    ]

    recalls = [evals_by_cid[c["case_id"]]["active_recall"] for c in active]
    f1s = [evals_by_cid[c["case_id"]]["labelled_f1"] for c in active]
    ui_fp = [1.0 if evals_by_cid[c["case_id"]]["hit_ui_inert"] else 0.0 for c in non_empty]
    inact_cases = [c for c in non_empty if evals_by_cid[c["case_id"]]["n_inactive_planted_frags"] > 0]
    inact_fp = [1.0 if evals_by_cid[c["case_id"]]["hit_inactive_planted"] else 0.0 for c in inact_cases]
    decoy_fp = [1.0 if evals_by_cid[c["case_id"]]["hit_decoy"] else 0.0 for c in s3_cases]
    s6_abstain = [1.0 if evals_by_cid[c["case_id"]]["n_cited"] == 0 else 0.0 for c in s6_noise]

    eraser_summary: dict[str, Any] = {"available": False}
    if comp_del_by_cid:
        e_rows = [comp_del_by_cid[c["case_id"]] for c in active if c["case_id"] in comp_del_by_cid]
        if e_rows:
            tv_vals = [float(r["tv"]) for r in e_rows if r.get("tv") is not None]
            eraser_summary = {
                "available": True,
                "n": len(e_rows),
                "mean_comprehensiveness": float(np.mean([r["comprehensiveness"] for r in e_rows])),
                "flip_rate": float(np.mean([1.0 if r["argmax_flip"] else 0.0 for r in e_rows])),
                "mean_tv": float(np.mean(tv_vals)) if tv_vals else None,
            }

    # Diagnostic fast_vs_mix flip rate for Jeff-scheme systems (`C2` / `C2b`)
    mix_flips = [
        1.0 if r.get("fast_vs_mix_flip") else 0.0
        for r in raw_rows_by_cid.values()
        if "fast_vs_mix_flip" in r
    ]

    return {
        "system": sys_name,
        "n_non_empty": len(non_empty),
        "n_active": len(active),
        "mean_active_recall": float(np.mean(recalls)) if recalls else 0.0,
        "mean_labelled_f1": float(np.mean(f1s)) if f1s else 0.0,
        "ui_inert_citation_rate": float(np.mean(ui_fp)) if ui_fp else 0.0,
        "inactive_planted_citation_rate": float(np.mean(inact_fp)) if inact_fp else 0.0,
        "n_cases_with_inactive_planted": len(inact_cases),
        "s3_junk_decoy_citation_rate": float(np.mean(decoy_fp)) if decoy_fp else 0.0,
        "s6_empty_noise_only_abstention_rate": float(np.mean(s6_abstain)) if s6_abstain else 0.0,
        "n_s6_noise_only": len(s6_noise),
        "eraser_comprehensiveness": eraser_summary,
        "jeff_fast_vs_mix_flip_rate": float(np.mean(mix_flips)) if mix_flips else None,
    }


def _summarize_writer_judge(judge_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize frozen `E4-D2` 4-class judge results (`same`, `changed`, `added`, `broken`) by lang."""
    if not judge_rows:
        return {"available": False, "n_items": 0}

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0:
            return {"n_items": 0, "same_rate": 0.0, "added_rate": 0.0, "changed_rate": 0.0, "broken_rate": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
        counts = Counter(str(r.get("label", "broken")) for r in sub)
        k_same = counts["same"]
        lo, hi = _wilson_ci(k_same, n)
        return {
            "n_items": n,
            "same": k_same,
            "changed": counts["changed"],
            "added": counts["added"],
            "broken": counts["broken"],
            "same_rate": float(k_same / n),
            "added_rate": float(counts["added"] / n),
            "changed_rate": float(counts["changed"] / n),
            "broken_rate": float(counts["broken"] / n),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
        }

    return {
        "available": True,
        "overall": _agg(judge_rows),
        "by_lang": {lg: _agg([r for r in judge_rows if r.get("lang") == lg]) for lg in E3_LANGS},
        "by_section": {
            sec: _agg([r for r in judge_rows if str(r.get("section", "")).upper() == sec])
            for sec in ("FOR", "AGAINST", "WHY")
        },
    }


def _summarize_e3_attribution_on_test(
    cases: list[dict[str, Any]],
    mneme_rows_by_cid: dict[str, dict[str, Any]],
    s7_flat_by_cid: dict[str, dict[str, Any]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES_E6,
    seed: int = BOOTSTRAP_SEED_E6,
) -> dict[str, Any]:
    """Compute canonical Stage E3 attribution metrics on the E6 split (`E3-Dev60` or `E3-Test`)."""
    mf_recalls: list[float] = []
    mf_cids: list[str] = []
    mf_disp_recalls: list[float] = []
    mf_disp_cids: list[str] = []
    mf_by_lang: dict[str, list[float]] = defaultdict(list)

    single_hits: list[float] = []
    single_cids: list[str] = []
    g2_frag_flags: list[float] = []
    g2_case_flags: list[float] = []
    g2_by_lang_frag: dict[str, list[float]] = defaultdict(list)
    g2_by_lang_case: dict[str, list[float]] = defaultdict(list)

    silent_flags: list[float] = []
    silent_cids: list[str] = []
    s1_no_omit: list[float] = []

    s6_tp = s6_fp = s6_fn = s6_tn = 0
    fmt_unstable_all = 0
    fmt_unstable_disp = 0
    n_disp_total = 0

    for case in cases:
        cid = case["case_id"]
        if cid not in mneme_rows_by_cid:
            continue
        row = mneme_rows_by_cid[cid]
        fam = str(case.get("trap_family", ""))
        lang = str(case.get("lang", "en"))
        card = row["card"]
        gt = row["gt_sub"]
        disp = bool(card.get("disputed", False))
        if disp:
            n_disp_total += 1
        fmt_u = bool((card.get("format_stability") or {}).get("format_unstable", False))
        if fmt_u:
            fmt_unstable_all += 1
            if disp:
                fmt_unstable_disp += 1

        sel = list(card.get("for_factors", [])) + list(card.get("against_factors", []))
        planted_specs = case.get("planted_specs") or []
        gt_act = list(gt.get("gt_active") or [])
        purely_joint = bool(gt.get("purely_joint_case", False))
        gt_joint = bool(gt.get("gt_joint_active", False))

        if fam == "S6_EMPTY":
            exp_empty = bool(case.get("expected_empty_flag", False))
            pred_empty = bool(card.get("empty_state_flag", False))
            if exp_empty and pred_empty:
                s6_tp += 1
            elif (not exp_empty) and pred_empty:
                s6_fp += 1
            elif exp_empty and (not pred_empty):
                s6_fn += 1
            else:
                s6_tn += 1
            continue

        active_specs = [ps for ps, a in zip(planted_specs, gt_act) if a]
        if fam in MULTIFACTOR_FAMILIES_E3:
            if active_specs:
                hits = sum(1 for ps in active_specs if any(matcher_matches_factor(f, ps["matcher"]) for f in sel))
                rec = hits / len(active_specs)
                missed_any = hits < len(active_specs)
                mf_recalls.append(rec)
                mf_cids.append(cid)
                mf_by_lang[lang].append(rec)
                if disp:
                    mf_disp_recalls.append(rec)
                    mf_disp_cids.append(cid)
            elif purely_joint or gt_joint:
                hits = sum(1 for ps in planted_specs if any(matcher_matches_factor(f, ps["matcher"]) for f in sel))
                rec = hits / len(planted_specs) if planted_specs else 0.0
                missed_any = hits < len(planted_specs)
                mf_recalls.append(rec)
                mf_cids.append(cid)
                mf_by_lang[lang].append(rec)
                if disp:
                    mf_disp_recalls.append(rec)
                    mf_disp_cids.append(cid)
            else:
                missed_any = False

            cov = str((card.get("sufficiency") or {}).get("coverage_status", ""))
            silent_flags.append(1.0 if (missed_any and cov == "sufficient_no_omitted") else 0.0)
            silent_cids.append(cid)

        elif fam in SINGLE_FPR_FAMILIES:
            if active_specs:
                hit1 = any(matcher_matches_factor(f, active_specs[0]["matcher"]) for f in sel)
                single_hits.append(1.0 if hit1 else 0.0)
                single_cids.append(cid)
                if fam == "S1_SINGLE" and hit1:
                    cov = str((card.get("sufficiency") or {}).get("coverage_status", ""))
                    s1_no_omit.append(1.0 if cov == "sufficient_no_omitted" else 0.0)
            inerts = list(case.get("inert_matchers") or [])
            any_fp = False
            for im in inerts:
                fp = any(matcher_matches_factor(f, im) for f in sel)
                g2_frag_flags.append(1.0 if fp else 0.0)
                g2_by_lang_frag[lang].append(1.0 if fp else 0.0)
                if fp:
                    any_fp = True
            g2_case_flags.append(1.0 if any_fp else 0.0)
            g2_by_lang_case[lang].append(1.0 if any_fp else 0.0)

    # S7_LONG drilldown vs flat_loo paired summary
    s7_summary: dict[str, Any] = {"available": False}
    if s7_flat_by_cid:
        dd_recs, fl_recs, dd_ms, fl_ms = [], [], [], []
        for cid, fl_row in s7_flat_by_cid.items():
            if cid not in mneme_rows_by_cid:
                continue
            m_row = mneme_rows_by_cid[cid]
            case = next((c for c in cases if c["case_id"] == cid), None)
            if case is None:
                continue
            active_specs = [ps for ps, a in zip(case.get("planted_specs") or [], m_row["gt_sub"].get("gt_active") or []) if a]
            if not active_specs:
                continue
            dd_sel = list(m_row["card"].get("for_factors", [])) + list(m_row["card"].get("against_factors", []))
            fl_sel = list(fl_row["card"].get("for_factors", [])) + list(fl_row["card"].get("against_factors", []))
            dd_recs.append(sum(1 for ps in active_specs if any(matcher_matches_factor(f, ps["matcher"]) for f in dd_sel)) / len(active_specs))
            fl_recs.append(sum(1 for ps in active_specs if any(matcher_matches_factor(f, ps["matcher"]) for f in fl_sel)) / len(active_specs))
            dd_ms.append(float(m_row.get("measure_ms", 0.0)))
            fl_ms.append(float(fl_row.get("measure_ms", 0.0)))
        if dd_recs:
            s7_summary = {
                "available": True,
                "n": len(dd_recs),
                "drilldown_recall": float(np.mean(dd_recs)),
                "flat_loo_recall": float(np.mean(fl_recs)),
                "recall_diff_dd_minus_flat": float(np.mean([a - b for a, b in zip(dd_recs, fl_recs)])),
                "drilldown_p50_ms": float(_percentiles_ext(dd_ms)["p50"]),
                "flat_loo_p50_ms": float(_percentiles_ext(fl_ms)["p50"]),
            }

    return {
        "disputed_rate": float(n_disp_total / max(1, len(mneme_rows_by_cid))),
        "mf_active_recall": _single_ci(mf_recalls, mf_cids, n_resamples=n_resamples, seed=seed),
        "mf_disputed_recall": _single_ci(mf_disp_recalls, mf_disp_cids, n_resamples=n_resamples, seed=seed + 1),
        "mf_recall_by_lang": {lg: float(np.mean(mf_by_lang[lg])) if mf_by_lang[lg] else 0.0 for lg in E3_LANGS},
        "single_s123_recovery": _single_ci(single_hits, single_cids, n_resamples=n_resamples, seed=seed + 2),
        "g2a_per_fragment_fpr": float(np.mean(g2_frag_flags)) if g2_frag_flags else 0.0,
        "g2b_per_case_fpr": float(np.mean(g2_case_flags)) if g2_case_flags else 0.0,
        "g2_by_lang": {
            lg: {
                "frag_fpr": float(np.mean(g2_by_lang_frag[lg])) if g2_by_lang_frag[lg] else 0.0,
                "case_fpr": float(np.mean(g2_by_lang_case[lg])) if g2_by_lang_case[lg] else 0.0,
                "n_cases": len(g2_by_lang_case[lg]),
            }
            for lg in E3_LANGS
        },
        "silent_incompleteness": _single_ci(silent_flags, silent_cids, n_resamples=n_resamples, seed=seed + 3),
        "s1_found_sufficient_no_omitted": float(np.mean(s1_no_omit)) if s1_no_omit else 0.0,
        "s6_empty_diagnostic": {
            "tp": s6_tp,
            "fp": s6_fp,
            "fn": s6_fn,
            "tn": s6_tn,
            "precision": float(s6_tp / (s6_tp + s6_fp)) if (s6_tp + s6_fp) > 0 else 1.0,
            "recall": float(s6_tp / (s6_tp + s6_fn)) if (s6_tp + s6_fn) > 0 else 0.0,
        },
        "format_unstable_rate_all": float(fmt_unstable_all / max(1, len(mneme_rows_by_cid))),
        "format_unstable_rate_disputed": float(fmt_unstable_disp / max(1, n_disp_total)),
        "s7_drilldown_vs_flat": s7_summary,
    }


def score_e6_run(
    *,
    run_dir: Path,
    e3_frozen_dir: Path,
    split: str,
    allow_unseal_test: bool = False,
    n_resamples: int = BOOTSTRAP_RESAMPLES_E6,
    seed: int = BOOTSTRAP_SEED_E6,
) -> dict[str, Any]:
    """Score a complete Stage E6 run (`dev60` or `test600`) deterministically from `raw/`."""
    cases, _tabular, manifest_hashes = load_e6_cases(
        e3_frozen_dir, split=split, allow_unseal_test=allow_unseal_test
    )
    raw_dir = run_dir / "raw"

    def _load_map(fname: str) -> dict[str, dict[str, Any]]:
        p = raw_dir / fname
        if not p.exists():
            return {}
        return {str(r["case_id"]): r for r in read_jsonl(p)}

    mneme_rows = _load_map("mneme_e6.jsonl")
    if not mneme_rows:
        raise FileNotFoundError(f"Missing required {raw_dir / 'mneme_e6.jsonl'}")

    s7_flat_rows = _load_map("mneme_s7_flat_loo.jsonl")
    comp_raw_files = {
        "C1_opendecider": "c1_opendecider.jsonl",
        "C2_jeff_qwen": "c2_jeff_qwen.jsonl",
        "C2b_jeff_gemma": "c2b_jeff_gemma.jsonl",
        "C3_unmeasured": "c3_unmeasured.jsonl",
        "D0_dummy_all_domain": "d0_dummy_all_domain.jsonl",
    }
    comp_rows_by_arm = {arm: _load_map(fn) for arm, fn in comp_raw_files.items() if (raw_dir / fn).exists()}

    # Stage B blind matcher outputs (including `mneme_blind_matched` on ALL cases!)
    matcher_files = {
        "mneme_blind_matched": "matched_mneme_blind.jsonl",
        "C1_opendecider": "matched_c1_opendecider.jsonl",
        "C2_jeff_qwen": "matched_c2_jeff_qwen.jsonl",
        "C2b_jeff_gemma": "matched_c2b_jeff_gemma.jsonl",
        "C3_unmeasured": "matched_c3_unmeasured.jsonl",
    }
    matched_by_sys = {sys: _load_map(fn) for sys, fn in matcher_files.items() if (raw_dir / fn).exists()}

    # Deletion Comprehensiveness files (optional `E6-E`)
    comp_del_files = {
        "C1_opendecider": "comprehensiveness_c1_opendecider.jsonl",
        "C2_jeff_qwen": "comprehensiveness_c2_jeff_qwen.jsonl",
        "C2b_jeff_gemma": "comprehensiveness_c2b_jeff_gemma.jsonl",
        "C3_unmeasured": "comprehensiveness_c3_unmeasured.jsonl",
    }
    comp_del_by_sys = {sys: _load_map(fn) for sys, fn in comp_del_files.items() if (raw_dir / fn).exists()}

    # Build per-case evaluations for `mneme_tags` and `mneme_blind_matched`
    mneme_disputed: dict[str, bool] = {}
    mneme_evals_tags: dict[str, dict[str, Any]] = {}
    mneme_evals_blind: dict[str, dict[str, Any]] = {}
    mneme_comp_del: dict[str, dict[str, Any]] = {}
    blind_exact_matches = 0
    blind_n = 0
    blind_by_lang: dict[str, list[float]] = defaultdict(list)

    for case in cases:
        cid = case["case_id"]
        if cid not in mneme_rows:
            continue
        mrow = mneme_rows[cid]
        mneme_disputed[cid] = bool(mrow["card"].get("disputed", False))
        tag_ids = list(mrow.get("cited_tag_ids", []))
        mneme_evals_tags[cid] = evaluate_case_for_system(case, mrow["gt_sub"], tag_ids)

        if "mneme_blind_matched" in matched_by_sys and cid in matched_by_sys["mneme_blind_matched"]:
            b_ids = list(matched_by_sys["mneme_blind_matched"][cid].get("stage_b_cited_ids", []))
            mneme_evals_blind[cid] = evaluate_case_for_system(case, mrow["gt_sub"], b_ids)
            exact_eq = set(tag_ids) == set(b_ids)
            blind_exact_matches += int(exact_eq)
            blind_n += 1
            blind_by_lang[str(case.get("lang", "en"))].append(1.0 if exact_eq else 0.0)

        # Native `without_selected` comprehensiveness from `mneme-d1`'s own card
        suff = mrow["card"].get("sufficiency") or {}
        if "delta_prob_without_selected" in mrow:
            mneme_comp_del[cid] = {
                "comprehensiveness": float(mrow["delta_prob_without_selected"]),
                "argmax_flip": bool(mrow.get("flip_without_selected", False)),
                "tv": float(suff["tv_without_selected"]) if "tv_without_selected" in suff else None,
            }
        elif "without_selected_prob_chosen" in suff:
            chosen = str(mrow["card"]["chosen"])
            p0 = float(mrow["card"]["options"][chosen])
            p_wo = float(suff["without_selected_prob_chosen"])
            mneme_comp_del[cid] = {
                "comprehensiveness": float(p0 - p_wo) if tag_ids else 0.0,
                "argmax_flip": bool(suff.get("decision_flipped_without_selected", False)) if tag_ids else False,
                "tv": float(suff.get("residual_tv", 0.0)) if tag_ids else 0.0,
            }

    # Build per-case evaluations for each competitor arm
    comp_disputed_by_arm: dict[str, dict[str, bool]] = {}
    comp_evals_by_arm: dict[str, dict[str, dict[str, Any]]] = {}

    for arm, rows_map in comp_rows_by_arm.items():
        disp_map: dict[str, bool] = {}
        eval_map: dict[str, dict[str, Any]] = {}
        for case in cases:
            cid = case["case_id"]
            if cid not in rows_map:
                continue
            crow = rows_map[cid]
            if arm == "D0_dummy_all_domain":
                # D0 shares elephant-1 decision & gt_sub (0 incomplete pairs)
                if cid not in mneme_rows:
                    continue
                disp_map[cid] = mneme_disputed[cid]
                gt_sub = mneme_rows[cid]["gt_sub"]
                cited_ids = list(crow.get("cited_ids", []))
            elif arm == "C3_unmeasured":
                if cid not in mneme_rows:
                    continue
                disp_map[cid] = mneme_disputed[cid]
                gt_sub = mneme_rows[cid]["gt_sub"]
                cited_ids = (
                    list(matched_by_sys[arm][cid].get("stage_b_cited_ids", []))
                    if arm in matched_by_sys and cid in matched_by_sys[arm]
                    else list(crow.get("cited_ids", []))
                )
            else:
                disp_map[cid] = bool((crow.get("base_ans") or {}).get("disputed", False))
                gt_sub = crow["gt_sub"]
                cited_ids = (
                    list(matched_by_sys[arm][cid].get("stage_b_cited_ids", []))
                    if arm in matched_by_sys and cid in matched_by_sys[arm]
                    else list(crow.get("cited_ids", []))
                )
            eval_map[cid] = evaluate_case_for_system(case, gt_sub, cited_ids)
        comp_disputed_by_arm[arm] = disp_map
        comp_evals_by_arm[arm] = eval_map

    # Primary comparison (`mneme_tags`) AND symmetric comparison (`mneme_blind_matched`, Edit #3)
    primary_tags = compare_mneme_variant_vs_all(
        mneme_label="mneme_tags",
        cases=cases,
        mneme_disputed=mneme_disputed,
        mneme_evals=mneme_evals_tags,
        comp_disputed_by_arm=comp_disputed_by_arm,
        comp_evals_by_arm=comp_evals_by_arm,
        n_resamples=n_resamples,
        seed=seed,
    )
    primary_blind: dict[str, Any] | None = None
    if mneme_evals_blind:
        primary_blind = compare_mneme_variant_vs_all(
            mneme_label="mneme_blind_matched",
            cases=cases,
            mneme_disputed=mneme_disputed,
            mneme_evals=mneme_evals_blind,
            comp_disputed_by_arm=comp_disputed_by_arm,
            comp_evals_by_arm=comp_evals_by_arm,
            n_resamples=n_resamples,
            seed=seed + 100,
        )

    # Per-system faithfulness & ERASER diagnostics
    sys_diags: dict[str, Any] = {
        "mneme_tags": _summarize_system_diagnostics(
            "mneme_tags", cases, mneme_evals_tags, mneme_comp_del, mneme_rows
        )
    }
    if mneme_evals_blind:
        sys_diags["mneme_blind_matched"] = _summarize_system_diagnostics(
            "mneme_blind_matched", cases, mneme_evals_blind, mneme_comp_del, mneme_rows
        )
    for arm, emap in comp_evals_by_arm.items():
        sys_diags[arm] = _summarize_system_diagnostics(
            arm, cases, emap, comp_del_by_sys.get(arm), comp_rows_by_arm[arm]
        )

    # Live Critic telemetry + End-to-end latency on `mneme_rows`
    critic_flags = 0
    retry_fixed = 0
    fallback_used = 0
    code_counts: Counter[str] = Counter()
    critic_by_lang: dict[str, dict[str, int]] = {
        lg: {"n": 0, "flagged": 0, "retry_fixed": 0, "fallback_used": 0, "unit_percent_dropped": 0}
        for lg in E3_LANGS
    }
    e2e_all_ms: list[float] = []
    e2e_short_ms: list[float] = []
    e2e_long_ms: list[float] = []
    e2e_by_lang: dict[str, list[float]] = defaultdict(list)
    measure_ms_list: list[float] = []
    writer_critic_ms_list: list[float] = []

    for case in cases:
        cid = case["case_id"]
        if cid not in mneme_rows:
            continue
        r = mneme_rows[cid]
        lg = str(case.get("lang", "en"))
        cd = r.get("critic_decision") or {}
        flagged = not bool(cd.get("passed_attempt1", True))
        rf = bool(cd.get("retry_fixed", False))
        fb = bool(cd.get("fallback_used", False))
        critic_by_lang[lg]["n"] += 1
        if flagged:
            critic_flags += 1
            critic_by_lang[lg]["flagged"] += 1
        if rf:
            retry_fixed += 1
            critic_by_lang[lg]["retry_fixed"] += 1
        if fb:
            fallback_used += 1
            critic_by_lang[lg]["fallback_used"] += 1
        for code in cd.get("failed_checks_attempt1") or []:
            code_counts[str(code)] += 1
            if str(code) == "unit_percent_dropped":
                critic_by_lang[lg]["unit_percent_dropped"] += 1

        m_ms = float(r.get("measure_ms", 0.0))
        wc_ms = float(cd.get("total_explanation_ms", r.get("writer_critic_ms", 0.0)))
        tot_ms = m_ms + wc_ms
        measure_ms_list.append(m_ms)
        writer_critic_ms_list.append(wc_ms)
        e2e_all_ms.append(tot_ms)
        e2e_by_lang[lg].append(tot_ms)
        if case.get("trap_family") == "S7_LONG":
            e2e_long_ms.append(tot_ms)
        else:
            e2e_short_ms.append(tot_ms)

    # Judge files (E4-D2 frozen prompt `e53ae0e`)
    judge_mneme = _summarize_writer_judge(read_jsonl(raw_dir / "judge_mneme_e6.jsonl")) if (raw_dir / "judge_mneme_e6.jsonl").exists() else {"available": False}
    judge_seed2 = _summarize_writer_judge(read_jsonl(raw_dir / "judge_seed2_e6.jsonl")) if (raw_dir / "judge_seed2_e6.jsonl").exists() else {"available": False}
    judge_fallback = _summarize_writer_judge(read_jsonl(raw_dir / "judge_fallback_e6.jsonl")) if (raw_dir / "judge_fallback_e6.jsonl").exists() else {"available": False}

    # Parity, VRAM, baselines summary, matcher audit summary (optional JSONs in `raw/`)
    def _load_json_opt(fname: str) -> dict[str, Any] | None:
        p = raw_dir / fname
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    parity_summary = _load_json_opt("parity_summary.json") or {"available": False}
    vram_summary = _load_json_opt("vram_summary.json") or {"available": False}
    baselines_summary = _load_json_opt("baselines_summary.json") or {"available": False}
    matcher_audit = _load_json_opt("audit_60_matcher_scored.json")

    blind_agreement = float(blind_exact_matches / blind_n) if blind_n > 0 else 0.0
    g2_matcher_passed = (
        bool(matcher_audit.get("passed", False))
        if matcher_audit is not None
        else (blind_n > 0 and blind_agreement >= 0.95)
    )
    g3_parity_vram_passed = (
        bool(parity_summary.get("max_abs_prob_diff", 1.0) == 0.0)
        and int(parity_summary.get("n_argmax_flips", 1)) == 0
        and (not bool(parity_summary.get("merge_adapter_called", True)))
        and float(vram_summary.get("peak_vram_gib", 99.0)) <= 28.0
    )

    n_mneme = max(1, len(mneme_rows))
    metrics = {
        "split": split,
        "n_cases_expected": len(cases),
        "n_mneme_rows": len(mneme_rows),
        "manifest_sha256_verified_count": len(manifest_hashes),
        "primary_comparison_mneme_tags": primary_tags,
        "primary_comparison_mneme_blind_matched": primary_blind,
        "system_diagnostics": sys_diags,
        "matcher_symmetry": {
            "n_cases": blind_n,
            "exact_id_set_agreement": blind_agreement,
            "by_lang_agreement": {
                lg: float(np.mean(blind_by_lang[lg])) if blind_by_lang[lg] else 0.0
                for lg in E3_LANGS
            },
            "audit_60_matcher": matcher_audit,
        },
        "critic_live_telemetry": {
            "n_cases": len(mneme_rows),
            "layer1_flagged_count": critic_flags,
            "layer1_flag_rate": float(critic_flags / n_mneme),
            "retry_fixed_count": retry_fixed,
            "fallback_used_count": fallback_used,
            "fallback_rate": float(fallback_used / n_mneme),
            "retry_fix_rate_given_flagged": float(retry_fixed / critic_flags) if critic_flags > 0 else 0.0,
            "unit_percent_dropped_count": int(code_counts.get("unit_percent_dropped", 0)),
            "error_code_counts": dict(code_counts),
            "by_lang": critic_by_lang,
        },
        "latency_ms": {
            "e2e_all": _percentiles_ext(e2e_all_ms) if e2e_all_ms else {},
            "e2e_short": _percentiles_ext(e2e_short_ms) if e2e_short_ms else {},
            "e2e_s7_long": _percentiles_ext(e2e_long_ms) if e2e_long_ms else {},
            "measure_only": _percentiles_ext(measure_ms_list) if measure_ms_list else {},
            "writer_plus_critic": _percentiles_ext(writer_critic_ms_list) if writer_critic_ms_list else {},
            "e2e_by_lang": {lg: _percentiles_ext(e2e_by_lang[lg]) if e2e_by_lang[lg] else {} for lg in E3_LANGS},
        },
        "writer_fidelity_e4d2_judge": judge_mneme,
        "writer_seed2_e4d2_judge": judge_seed2,
        "fallback_semantic_e4d2_judge": judge_fallback,
        "e3_attribution_on_split": _summarize_e3_attribution_on_test(
            cases, mneme_rows, s7_flat_rows, n_resamples=n_resamples, seed=seed + 200
        ),
        "parity_summary": parity_summary,
        "vram_summary": vram_summary,
        "baselines_summary": baselines_summary,
        "gates": {
            "E6_G0_integrity": len(manifest_hashes) == 8 and len(mneme_rows) == len(cases),
            "E6_G1_primary_superiority": primary_tags["e6_g1_passed"],
            "E6_G1_outcome_code": primary_tags["outcome_code"],
            "E6_G2_matcher_audit": g2_matcher_passed,
            "E6_G3_parity_and_vram": g3_parity_vram_passed,
            "E6_G4_secondary_complete": bool(
                judge_mneme.get("available", False)
                and judge_fallback.get("available", False)
                and baselines_summary.get("available", False)
            ),
        },
    }
    _assert_finite_json(metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic Stage E6 scorer")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--e3-frozen-dir", type=Path, default=Path("data/frozen/e3_v0"))
    parser.add_argument("--split", choices=("dev60", "test600"), required=True)
    parser.add_argument("--allow-unseal-test", action="store_true")
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES_E6)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    metrics = score_e6_run(
        run_dir=args.run_dir,
        e3_frozen_dir=args.e3_frozen_dir,
        split=args.split,
        allow_unseal_test=args.allow_unseal_test,
        n_resamples=args.resamples,
    )
    out_path = args.out or (args.run_dir / "metrics.json")
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    g = metrics["gates"]
    print(
        f"Stage E6 score ({args.split}): outcome={g['E6_G1_outcome_code']} "
        f"G0={g['E6_G0_integrity']} G1={g['E6_G1_primary_superiority']} "
        f"G2={g['E6_G2_matcher_audit']} G3={g['E6_G3_parity_and_vram']} G4={g['E6_G4_secondary_complete']}"
    )


if __name__ == "__main__":
    main()
