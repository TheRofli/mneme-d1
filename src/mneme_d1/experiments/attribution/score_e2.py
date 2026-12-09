"""Deterministic Stage E2 scorer (`protocols/E2-attribution-engine-2026-12-04.md` §§4–5).

Reads ONLY `runs/<run>/raw/*.jsonl` + `data/raw/e2_dev/*.jsonl` + run metadata files,
recomputes calibrated thresholds and every gate (`E2-G1..E2-G5`) and diagnostic (1–6)
deterministically with 95% cluster bootstrap CIs by `case_id` (`10 000` resamples,
`seed=20261204`), and writes `runs/<run>/metrics.json` with zero NaN/Inf values.

CLI usage:
  python -m mneme_d1.experiments.attribution.score_e2 --run-dir runs/<run> --data-dir data/raw/e2_dev
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file

BOOTSTRAP_SEED: int = 20261204
BOOTSTRAP_RESAMPLES: int = 10000
VALID_TRAP_SHIFT_MIN: float = 0.10
THETA_PROB_FLOOR: float = 0.020
THETA_LOGIT_FLOOR: float = 0.15
THETA_EMPTY_PROTOCOL: float = 0.05

REQUIRED_E2_RUN_FILES: tuple[str, ...] = (
    "config.yaml",
    "cmd.txt",
    "env.txt",
    "seed.txt",
    "git_commit.txt",
    "dataset_hashes.sha256",
    "stdout.log",
)

OPTIONAL_E2_RUN_FILES: tuple[str, ...] = (
    "model_hashes.sha256",
    "colab_usage.json",
    "server.log",
)

EXPECTED_MODEL_SAFETENSORS_SHA256: str = (
    "682f02348dfe4617dd21bba2915c12e805de8cf16327a61e895a831ea681d0ba"
)

EXPECTED_EXACT_RAW_COUNTS: dict[str, int] = {
    "calib.jsonl": 40,
    "eval_delete.jsonl": 180,
    "eval_placeholder.jsonl": 148,
    "eval_t7_flat_loo.jsonl": 16,
    "eval_b4_order.jsonl": 120,
    "eval_b7_multiq.jsonl": 20,
    "eval_cosmetic.jsonl": 140,
}
MIN_SHAPLEY5_ROWS: int = 48


def _canonical_align_key(factor: dict[str, Any]) -> str:
    """Stable fragment alignment key across cosmetic key-order/whitespace variants (never uses F1..Fn)."""
    if factor.get("kind") in ("json_leaf", "json_text_sentence"):
        return f"key:{factor['key']}"
    return f"text:{str(factor['span']).strip()}"


def _frag_id_num(fid: str) -> int:
    if fid.startswith("F") and fid[1:].isdigit():
        return int(fid[1:])
    return 10**9


# ---------------------------------------------------------------------------
# Shared deterministic helpers (reused by runner.py)
# ---------------------------------------------------------------------------

def linear_quantile(values: Sequence[float], q: float) -> float:
    """Deterministic linear-interpolation quantile matching `numpy.quantile(..., method='linear')`."""
    if not values:
        raise ValueError("Cannot compute quantile of empty sequence")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"Quantile q must be in [0, 1], got {q}")
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def matcher_matches_factor(factor: dict[str, Any], matcher: dict[str, Any]) -> bool:
    """Exact 1-to-1 alignment check between a serialized `MeasuredFactor` and a dataset matcher."""
    kind = matcher["kind"]
    target = matcher["target"]
    if kind == "json_path":
        return str(factor["key"]) == str(target)
    if kind == "text_substring":
        return str(target) in str(factor["span"])
    raise ValueError(f"Unsupported matcher kind: {kind!r}")


def tag_measured_factors(
    measured_factors: list[dict[str, Any]],
    planted_matchers: list[dict[str, Any]],
    inert_matchers: list[dict[str, Any]],
) -> dict[str, str]:
    """Map each measured factor `id` -> `'planted' | 'inert' | 'context'`."""
    tags: dict[str, str] = {}
    for m in measured_factors:
        fid = str(m["id"])
        is_planted = any(matcher_matches_factor(m, pm) for pm in planted_matchers)
        is_inert = any(matcher_matches_factor(m, im) for im in inert_matchers)
        if is_planted and is_inert:
            raise ValueError(f"Factor {fid} matched both planted and inert matchers")
        if is_planted:
            tags[fid] = "planted"
        elif is_inert:
            tags[fid] = "inert"
        else:
            tags[fid] = "context"
    return tags


def calibrate_thresholds_from_calib_rows(
    calib_rows: list[dict[str, Any]],
    calib_cases_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute protocol §4.1 noise thresholds strictly from E2-Calib inert fragments.

        theta_p = max(0.020, Q_0.975(|delta_prob_inert|))
        theta_l = max(0.15,  Q_0.975(|delta_logit_inert|))
    """
    inert_abs_prob: list[float] = []
    inert_abs_logit: list[float] = []
    unmatched_inerts = 0

    for row in calib_rows:
        if row.get("error") is not None or not row.get("card"):
            continue
        cid = row["case_id"]
        case = calib_cases_by_id[cid]
        measured = row["card"]["all_measured_fragments"]
        for im in case["inert_matchers"]:
            hits = [m for m in measured if matcher_matches_factor(m, im)]
            if len(hits) != 1:
                unmatched_inerts += 1
                continue
            inert_abs_prob.append(abs(float(hits[0]["delta_prob"])))
            inert_abs_logit.append(abs(float(hits[0]["delta_logit"])))

    if not inert_abs_prob:
        raise ValueError("No inert fragments matched in E2-Calib rows")

    q975_prob = linear_quantile(inert_abs_prob, 0.975)
    q975_logit = linear_quantile(inert_abs_logit, 0.975)
    theta_prob = max(THETA_PROB_FLOOR, q975_prob)
    theta_logit = max(THETA_LOGIT_FLOOR, q975_logit)

    return {
        "n_calib_cases": len(calib_rows),
        "n_inert_fragments": len(inert_abs_prob),
        "unmatched_inert_matchers": unmatched_inerts,
        "q975_prob": q975_prob,
        "q975_logit": q975_logit,
        "max_inert_prob": max(inert_abs_prob),
        "max_inert_logit": max(inert_abs_logit),
        "theta_prob": theta_prob,
        "theta_logit": theta_logit,
        "theta_empty_protocol": THETA_EMPTY_PROTOCOL,
        "theta_empty_diagnostic": max(THETA_EMPTY_PROTOCOL, 2.0 * theta_prob),
    }


# ---------------------------------------------------------------------------
# Statistical primitives (cluster bootstrap, median bootstrap, Spearman, McNemar)
# ---------------------------------------------------------------------------

def _percentiles_ext(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def _cluster_bootstrap_mean_ci(
    cluster_values: dict[str, list[float]],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int | None]:
    """95% cluster bootstrap CI resampling whole `case_id` clusters."""
    clusters = sorted(k for k, v in cluster_values.items() if v)
    if not clusters:
        return {
            "point": None,
            "ci95_low": None,
            "ci95_high": None,
            "n_clusters": 0,
            "n_items": 0,
        }
    c_sums = np.asarray([sum(cluster_values[c]) for c in clusters], dtype=np.float64)
    c_counts = np.asarray([len(cluster_values[c]) for c in clusters], dtype=np.float64)
    point = float(c_sums.sum() / c_counts.sum())
    n_items = int(c_counts.sum())

    if len(clusters) == 1:
        return {
            "point": point,
            "ci95_low": point,
            "ci95_high": point,
            "n_clusters": 1,
            "n_items": n_items,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_resamples, len(clusters)))
    boot_means = c_sums[idx].sum(axis=1) / c_counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "point": point,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_clusters": len(clusters),
        "n_items": n_items,
    }


def _bootstrap_median_ci(
    values_by_case: dict[str, float],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int | None]:
    """95% bootstrap CI on the median across cases (plus sample mean)."""
    keys = sorted(values_by_case.keys())
    if not keys:
        return {"median": None, "mean": None, "ci95_low": None, "ci95_high": None, "n_cases": 0}
    arr = np.asarray([values_by_case[k] for k in keys], dtype=np.float64)
    med = float(np.median(arr))
    mean = float(np.mean(arr))
    if arr.size == 1:
        return {"median": med, "mean": mean, "ci95_low": med, "ci95_high": med, "n_cases": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(boot_meds, [2.5, 97.5])
    return {
        "median": med,
        "mean": mean,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_cases": int(arr.size),
    }


def _paired_bootstrap_diff_ci(
    a_by_case: dict[str, float],
    b_by_case: dict[str, float],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int | None]:
    """Paired bootstrap 95% CI for mean(b - a) matched on `case_id`."""
    common = sorted(set(a_by_case.keys()) & set(b_by_case.keys()))
    if not common:
        return {
            "n_pairs": 0,
            "mean_a": None,
            "mean_b": None,
            "diff_b_minus_a": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    va = np.asarray([a_by_case[k] for k in common], dtype=np.float64)
    vb = np.asarray([b_by_case[k] for k in common], dtype=np.float64)
    diffs = vb - va
    point = float(np.mean(diffs))
    if diffs.size == 1:
        lo, hi = point, point
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
        boot = np.mean(diffs[idx], axis=1)
        lo_v, hi_v = np.percentile(boot, [2.5, 97.5])
        lo, hi = float(lo_v), float(hi_v)
    return {
        "n_pairs": int(diffs.size),
        "mean_a": float(np.mean(va)),
        "mean_b": float(np.mean(vb)),
        "diff_b_minus_a": point,
        "ci95_low": lo,
        "ci95_high": hi,
    }


def _mcnemar_exact(a_hits: Sequence[int], b_hits: Sequence[int]) -> dict[str, float | int]:
    """Exact two-sided binomial McNemar test on paired binary outcomes."""
    n10 = sum(1 for a, b in zip(a_hits, b_hits) if int(a) == 1 and int(b) == 0)
    n01 = sum(1 for a, b in zip(a_hits, b_hits) if int(a) == 0 and int(b) == 1)
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        if n_disc <= 500:
            tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2.0 ** n_disc)
        else:
            log2n = n_disc * math.log(2.0)
            tail = sum(
                math.exp(
                    math.lgamma(n_disc + 1)
                    - math.lgamma(i + 1)
                    - math.lgamma(n_disc - i + 1)
                    - log2n
                )
                for i in range(k + 1)
            )
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_a_only": n10,
        "n_b_only": n01,
        "n_discordant": n_disc,
        "p_value": float(p_val),
    }


def _average_ranks(values: Sequence[float]) -> np.ndarray:
    """Compute average ranks (1-based) with exact tie handling."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        val = values[order[i]]
        while j + 1 < n and values[order[j + 1]] == val:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for pos in range(i, j + 1):
            ranks[order[pos]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> tuple[float | None, bool]:
    """Compute Spearman rank correlation with average-rank tie handling and zero-variance guard.

    Returns `(rho, is_degenerate)`.
    - If `len < 2`: `(None, True)`.
    - If both vectors are constant (zero variance): `(1.0, True)` when equal constants else `(1.0, True)` (identical flat ranking).
    - If exactly one vector is constant: `(None, True)` (correlation undefined, excluded cleanly without NaN).
    """
    if len(xs) != len(ys) or len(xs) < 2:
        return None, True
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    nx = float(np.sqrt(np.dot(dx, dx)))
    ny = float(np.sqrt(np.dot(dy, dy)))
    if nx == 0.0 and ny == 0.0:
        return 1.0, True
    if nx == 0.0 or ny == 0.0:
        return None, True
    rho = float(np.dot(dx, dy) / (nx * ny))
    rho = max(-1.0, min(1.0, rho))
    return rho, False


def _assert_finite_json(obj: Any, path: str = "$") -> None:
    """Recursively verify zero NaN/Inf floats exist in the metrics payload."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float {obj!r} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_finite_json(v, f"{path}[{idx}]")


# ---------------------------------------------------------------------------
# Per-case ranking helpers
# ---------------------------------------------------------------------------

def _rank_factors(measured: list[dict[str, Any]], scale: str) -> list[dict[str, Any]]:
    key = "delta_prob" if scale == "prob" else "delta_logit"
    return sorted(
        measured,
        key=lambda m: (-abs(float(m[key])), _frag_id_num(str(m["id"])), str(m["id"])),
    )


def _planted_recovery_for_case(
    measured: list[dict[str, Any]],
    planted_matchers: list[dict[str, Any]],
    scale: str,
    threshold: float,
) -> dict[str, Any]:
    ranked = _rank_factors(measured, scale)
    delta_key = "delta_prob" if scale == "prob" else "delta_logit"
    top1 = ranked[:1]
    top3 = ranked[:3]
    top3_selected = [m for m in top3 if abs(float(m[delta_key])) >= threshold]

    n_planted = len(planted_matchers)
    hits_top1 = sum(1 for pm in planted_matchers if any(matcher_matches_factor(m, pm) for m in top1))
    hits_top3 = sum(1 for pm in planted_matchers if any(matcher_matches_factor(m, pm) for m in top3))
    hits_top3_sel = sum(
        1 for pm in planted_matchers if any(matcher_matches_factor(m, pm) for m in top3_selected)
    )
    return {
        "n_planted": n_planted,
        "any_in_top1": int(hits_top1 >= 1),
        "any_in_top3": int(hits_top3 >= 1),
        "all_in_top3": int(n_planted > 0 and hits_top3 == n_planted),
        "any_selected_in_top3": int(hits_top3_sel >= 1),
        "all_selected_in_top3": int(n_planted > 0 and hits_top3_sel == n_planted),
    }


def _aggregate_recovery(
    rows: list[dict[str, Any]],
    cases_by_id: dict[str, dict[str, Any]],
    scale: str,
    threshold: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    def _eval_subset(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        c_top1: dict[str, list[float]] = {}
        c_top3: dict[str, list[float]] = {}
        c_all3: dict[str, list[float]] = {}
        c_sel3: dict[str, list[float]] = {}
        c_all_sel3: dict[str, list[float]] = {}
        for r in sub_rows:
            cid = r["case_id"]
            case = cases_by_id[cid]
            pm = case["planted_matchers"]
            if not pm:
                continue
            rec = _planted_recovery_for_case(
                r["card"]["all_measured_fragments"], pm, scale, threshold
            )
            c_top1[cid] = [float(rec["any_in_top1"])]
            c_top3[cid] = [float(rec["any_in_top3"])]
            c_all3[cid] = [float(rec["all_in_top3"])]
            c_sel3[cid] = [float(rec["any_selected_in_top3"])]
            c_all_sel3[cid] = [float(rec["all_selected_in_top3"])]
        return {
            "n_cases": len(c_top3),
            "planted_in_top1": _cluster_bootstrap_mean_ci(c_top1, n_resamples=n_resamples, seed=seed),
            "planted_in_top3": _cluster_bootstrap_mean_ci(c_top3, n_resamples=n_resamples, seed=seed),
            "all_planted_in_top3": _cluster_bootstrap_mean_ci(c_all3, n_resamples=n_resamples, seed=seed),
            "planted_selected_in_top3": _cluster_bootstrap_mean_ci(c_sel3, n_resamples=n_resamples, seed=seed),
            "all_planted_selected_in_top3": _cluster_bootstrap_mean_ci(c_all_sel3, n_resamples=n_resamples, seed=seed),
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
        "valid_active": _eval_subset(active_rows),
        "all_unfiltered": _eval_subset(ok_rows),
    }


# ---------------------------------------------------------------------------
# Gate & diagnostic scorers
# ---------------------------------------------------------------------------

def score_e2_g1(
    eval_delete_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_prob: float,
    theta_logit: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """E2-G1: Planted factor in top-3 AND above threshold (`planted_selected_in_top3`) >= 90.0% on active T1+T2+T7."""
    slices = {
        "T1": lambda r: r["trap_family"] == "T1",
        "T2": lambda r: r["trap_family"] == "T2",
        "T3": lambda r: r["trap_family"] == "T3",
        "T7": lambda r: r["trap_family"] == "T7",
        "T1_T2_T7_overall": lambda r: r["trap_family"] in ("T1", "T2", "T7"),
        "T1_T2_T7_en": lambda r: r["trap_family"] in ("T1", "T2", "T7") and r["lang"] == "en",
        "T1_T2_T7_ru": lambda r: r["trap_family"] in ("T1", "T2", "T7") and r["lang"] == "ru",
        "T4_OR": lambda r: r["trap_family"] == "T4",
        "T5_AND": lambda r: r["trap_family"] == "T5",
    }

    by_scale: dict[str, Any] = {}
    for scale, thresh in (("prob", theta_prob), ("log_odds", theta_logit)):
        scale_res: dict[str, Any] = {}
        for name, pred in slices.items():
            sub = [r for r in eval_delete_rows if pred(r)]
            scale_res[name] = _aggregate_recovery(
                sub, eval_cases_by_id, scale, thresh, n_resamples=n_resamples, seed=seed
            )
        by_scale[scale] = scale_res

    g1_prob_sel_pt = by_scale["prob"]["T1_T2_T7_overall"]["valid_active"]["planted_selected_in_top3"]["point"]
    g1_prob_rank_pt = by_scale["prob"]["T1_T2_T7_overall"]["valid_active"]["planted_in_top3"]["point"]
    g1_prob_n = by_scale["prob"]["T1_T2_T7_overall"]["n_valid_active"]

    g1_logit_sel_pt = by_scale["log_odds"]["T1_T2_T7_overall"]["valid_active"]["planted_selected_in_top3"]["point"]
    g1_logit_n = by_scale["log_odds"]["T1_T2_T7_overall"]["n_valid_active"]

    passed_prob = bool(g1_prob_n > 0 and g1_prob_sel_pt is not None and g1_prob_sel_pt >= 0.90)
    passed_logit = bool(g1_logit_n > 0 and g1_logit_sel_pt is not None and g1_logit_sel_pt >= 0.90)
    passed_rank_only_prob = bool(g1_prob_n > 0 and g1_prob_rank_pt is not None and g1_prob_rank_pt >= 0.90)

    return {
        "metric": "planted_selected_in_top3",
        "threshold": 0.90,
        "primary_scale": "prob",
        "primary_point_valid_active": g1_prob_sel_pt,
        "primary_rank_only_valid_active": g1_prob_rank_pt,
        "primary_n_valid_active": g1_prob_n,
        "passed": passed_prob,
        "passed_prob": passed_prob,
        "passed_log_odds": passed_logit,
        "passed_rank_only_prob": passed_rank_only_prob,
        "by_scale": by_scale,
    }


def score_e2_g2(
    eval_delete_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_prob: float,
    theta_logit: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """E2-G2: Per-fragment false factor rate <= 5.0% across verified-inert fragments in T1 + T3."""
    target_rows = [
        r
        for r in eval_delete_rows
        if r["trap_family"] in ("T1", "T3") and r.get("error") is None and r.get("card")
    ]

    def _eval_scale(scale: str, thresh: float) -> dict[str, Any]:
        delta_key = "delta_prob" if scale == "prob" else "delta_logit"
        slice_preds = {
            "T1_T3_overall": lambda r: True,
            "T1_T3_en": lambda r: r["lang"] == "en",
            "T1_T3_ru": lambda r: r["lang"] == "ru",
            "T1": lambda r: r["trap_family"] == "T1",
            "T3": lambda r: r["trap_family"] == "T3",
            "format_json": lambda r: r["format"] == "json",
            "format_text": lambda r: r["format"] == "text",
            "format_mixed": lambda r: r["format"] == "mixed",
        }
        out: dict[str, Any] = {}
        for sname, pred in slice_preds.items():
            frag_clusters: dict[str, list[float]] = {}
            case_clusters: dict[str, list[float]] = {}
            n_fp = 0
            n_total = 0
            for r in target_rows:
                if not pred(r):
                    continue
                cid = r["case_id"]
                case = eval_cases_by_id[cid]
                measured = r["card"]["all_measured_fragments"]
                case_flags: list[float] = []
                for im in case["inert_matchers"]:
                    hits = [m for m in measured if matcher_matches_factor(m, im)]
                    if len(hits) != 1:
                        continue
                    fp = 1.0 if abs(float(hits[0][delta_key])) >= thresh else 0.0
                    case_flags.append(fp)
                    n_fp += int(fp)
                    n_total += 1
                if case_flags:
                    frag_clusters[cid] = case_flags
                    case_clusters[cid] = [1.0 if any(x > 0.0 for x in case_flags) else 0.0]
            out[sname] = {
                "n_cases": len(frag_clusters),
                "n_inert_fragments": n_total,
                "n_false_factors": n_fp,
                "per_fragment_fpr": _cluster_bootstrap_mean_ci(
                    frag_clusters, n_resamples=n_resamples, seed=seed
                ),
                "per_case_any_fpr": _cluster_bootstrap_mean_ci(
                    case_clusters, n_resamples=n_resamples, seed=seed
                ),
            }
        return out

    prob_res = _eval_scale("prob", theta_prob)
    logit_res = _eval_scale("log_odds", theta_logit)
    fpr_prob = prob_res["T1_T3_overall"]["per_fragment_fpr"]["point"]
    fpr_logit = logit_res["T1_T3_overall"]["per_fragment_fpr"]["point"]

    passed_prob = bool(fpr_prob is not None and fpr_prob <= 0.05)
    passed_logit = bool(fpr_logit is not None and fpr_logit <= 0.05)

    return {
        "threshold": 0.05,
        "theta_prob": theta_prob,
        "theta_logit": theta_logit,
        "primary_scale": "prob",
        "primary_fpr": fpr_prob,
        "passed": passed_prob,
        "passed_prob": passed_prob,
        "passed_log_odds": passed_logit,
        "by_scale": {"prob": prob_res, "log_odds": logit_res},
    }


def score_e2_g3(
    eval_delete_rows: list[dict[str, Any]],
    eval_t7_flat_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """E2-G3: End-to-end explanation latency p95 <= 8000 ms across all 180 eval_delete cases."""
    ok_del = [r for r in eval_delete_rows if r.get("error") is None and r.get("card")]
    all_ms = [float(r["explain_wall_ms"]) for r in ok_del]
    short_ms = [float(r["explain_wall_ms"]) for r in ok_del if r["trap_family"] != "T7"]
    t7_drill_ms = [float(r["explain_wall_ms"]) for r in ok_del if r["trap_family"] == "T7"]
    t7_flat_ms = [
        float(r["explain_wall_ms"])
        for r in eval_t7_flat_rows
        if r.get("error") is None and r.get("card")
    ]

    overall_stats = _percentiles_ext(all_ms)
    p95 = overall_stats["p95"]
    passed = bool(len(all_ms) == 180 and p95 is not None and p95 <= 8000.0)

    return {
        "threshold_p95_ms": 8000.0,
        "passed": passed,
        "overall_180": overall_stats,
        "t1_t6_short": _percentiles_ext(short_ms),
        "t7_group_drilldown": _percentiles_ext(t7_drill_ms),
        "t7_flat_loo": _percentiles_ext(t7_flat_ms),
    }


def _pair_rank_agreement(
    measured_a: list[dict[str, Any]],
    measured_b: list[dict[str, Any]],
    scale: str,
    threshold: float | None = None,
) -> dict[str, Any]:
    delta_key = "delta_prob" if scale == "prob" else "delta_logit"
    map_a = {
        str(m["key"]): (float(m[delta_key]), _frag_id_num(str(m["id"])), str(m["id"]))
        for m in measured_a
    }
    map_b = {
        str(m["key"]): (float(m[delta_key]), _frag_id_num(str(m["id"])), str(m["id"]))
        for m in measured_b
    }
    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    if len(common_keys) < 2:
        return {
            "n_common": len(common_keys),
            "rho_signed": None,
            "deg_signed": True,
            "rho_abs": None,
            "deg_abs": True,
            "top1_match": None,
            "top3_overlap": None,
            "both_above_theta_signs": [],
            "either_above_theta_signs": [],
        }

    xs_signed = [map_a[k][0] for k in common_keys]
    ys_signed = [map_b[k][0] for k in common_keys]
    xs_abs = [abs(v) for v in xs_signed]
    ys_abs = [abs(v) for v in ys_signed]

    rho_s, deg_s = spearman_rho(xs_signed, ys_signed)
    rho_a, deg_a = spearman_rho(xs_abs, ys_abs)

    rank_a = sorted(common_keys, key=lambda k: (-abs(map_a[k][0]), map_a[k][1], map_a[k][2]))
    rank_b = sorted(common_keys, key=lambda k: (-abs(map_b[k][0]), map_b[k][1], map_b[k][2]))
    top1_match = 1.0 if map_a[rank_a[0]][2] == map_b[rank_b[0]][2] and rank_a[0] == rank_b[0] else 0.0
    k3 = min(3, len(common_keys))
    top3_overlap = len(set(rank_a[:k3]) & set(rank_b[:k3])) / float(k3)

    both_signs: list[float] = []
    either_signs: list[float] = []
    if threshold is not None:
        for k in common_keys:
            va = map_a[k][0]
            vb = map_b[k][0]
            same_sign = 1.0 if ((va > 0.0 and vb > 0.0) or (va < 0.0 and vb < 0.0)) else 0.0
            if abs(va) >= threshold and abs(vb) >= threshold:
                both_signs.append(same_sign)
            if max(abs(va), abs(vb)) >= threshold and va != 0.0 and vb != 0.0:
                either_signs.append(same_sign)

    return {
        "n_common": len(common_keys),
        "rho_signed": rho_s,
        "deg_signed": deg_s,
        "rho_abs": rho_a,
        "deg_abs": deg_a,
        "top1_match": top1_match,
        "top3_overlap": top3_overlap,
        "both_above_theta_signs": both_signs,
        "either_above_theta_signs": either_signs,
    }


def score_e2_g4(
    eval_delete_rows: list[dict[str, Any]],
    eval_placeholder_rows: list[dict[str, Any]],
    theta_prob: float,
    theta_logit: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """E2-G4: Agreement between `delete` and `placeholder` across all 148 T1–T5 cases.

    Formal gate (protocol §5, `prob` primary):
      - `top1_agreement >= 0.85` AND
      - `sign_agreement_above_theta >= 0.95` (on fragment pairs where BOTH methods have `|delta| >= theta`).
    Spearman rho (`signed` & `abs`), `top3_overlap`, `either >= theta`, and `log_odds` are retained as diagnostics.
    """
    del_by_id = {
        r["case_id"]: r
        for r in eval_delete_rows
        if r["trap_family"] in ("T1", "T2", "T3", "T4", "T5") and r.get("error") is None and r.get("card")
    }
    ph_by_id = {
        r["case_id"]: r
        for r in eval_placeholder_rows
        if r.get("error") is None and r.get("card")
    }
    common_ids = sorted(set(del_by_id.keys()) & set(ph_by_id.keys()))

    def _summarize_slice(cids: list[str], scale: str, thresh: float) -> dict[str, Any]:
        signed_map: dict[str, float] = {}
        abs_map: dict[str, float] = {}
        top1_clusters: dict[str, list[float]] = {}
        top3_clusters: dict[str, list[float]] = {}
        both_sign_clusters: dict[str, list[float]] = {}
        either_sign_clusters: dict[str, list[float]] = {}
        n_deg_signed = 0
        n_deg_abs = 0

        for cid in cids:
            ag = _pair_rank_agreement(
                del_by_id[cid]["card"]["all_measured_fragments"],
                ph_by_id[cid]["card"]["all_measured_fragments"],
                scale=scale,
                threshold=thresh,
            )
            if ag["deg_signed"]:
                n_deg_signed += 1
            if ag["rho_signed"] is not None:
                signed_map[cid] = float(ag["rho_signed"])
            if ag["deg_abs"]:
                n_deg_abs += 1
            if ag["rho_abs"] is not None:
                abs_map[cid] = float(ag["rho_abs"])
            if ag["top1_match"] is not None:
                top1_clusters[cid] = [float(ag["top1_match"])]
            if ag["top3_overlap"] is not None:
                top3_clusters[cid] = [float(ag["top3_overlap"])]
            if ag["both_above_theta_signs"]:
                both_sign_clusters[cid] = list(ag["both_above_theta_signs"])
            if ag["either_above_theta_signs"]:
                either_sign_clusters[cid] = list(ag["either_above_theta_signs"])

        both_ci = _cluster_bootstrap_mean_ci(both_sign_clusters, n_resamples=n_resamples, seed=seed)
        either_ci = _cluster_bootstrap_mean_ci(either_sign_clusters, n_resamples=n_resamples, seed=seed)

        return {
            "n_cases": len(cids),
            "top1_agreement": _cluster_bootstrap_mean_ci(top1_clusters, n_resamples=n_resamples, seed=seed),
            "sign_agreement_above_theta": both_ci,
            "n_pairs_both_above_theta": int(both_ci["n_items"]),
            "sign_agreement_either_above_theta": either_ci,
            "n_pairs_either_above_theta": int(either_ci["n_items"]),
            "top3_overlap": _cluster_bootstrap_mean_ci(top3_clusters, n_resamples=n_resamples, seed=seed),
            "n_valid_signed": len(signed_map),
            "n_degenerate_signed": n_deg_signed,
            "spearman_signed": _bootstrap_median_ci(signed_map, n_resamples=n_resamples, seed=seed),
            "n_valid_abs": len(abs_map),
            "n_degenerate_abs": n_deg_abs,
            "spearman_abs": _bootstrap_median_ci(abs_map, n_resamples=n_resamples, seed=seed),
        }

    slice_defs = {
        "overall_148": lambda r: True,
        "en": lambda r: r["lang"] == "en",
        "ru": lambda r: r["lang"] == "ru",
        "format_json": lambda r: r["format"] == "json",
        "format_text": lambda r: r["format"] == "text",
        "format_mixed": lambda r: r["format"] == "mixed",
        "T1": lambda r: r["trap_family"] == "T1",
        "T2": lambda r: r["trap_family"] == "T2",
        "T3": lambda r: r["trap_family"] == "T3",
        "T4": lambda r: r["trap_family"] == "T4",
        "T5": lambda r: r["trap_family"] == "T5",
    }

    by_scale: dict[str, Any] = {}
    for scale, thresh in (("prob", theta_prob), ("log_odds", theta_logit)):
        by_scale[scale] = {
            sname: _summarize_slice([cid for cid in common_ids if pred(del_by_id[cid])], scale, thresh)
            for sname, pred in slice_defs.items()
        }

    ov_p = by_scale["prob"]["overall_148"]
    ov_l = by_scale["log_odds"]["overall_148"]
    top1_p = ov_p["top1_agreement"]["point"]
    sign_p = ov_p["sign_agreement_above_theta"]["point"]
    n_both_p = ov_p["n_pairs_both_above_theta"]
    med_prob = ov_p["spearman_signed"]["median"]

    top1_l = ov_l["top1_agreement"]["point"]
    sign_l = ov_l["sign_agreement_above_theta"]["point"]
    n_both_l = ov_l["n_pairs_both_above_theta"]

    passed_prob = bool(
        len(common_ids) == 148
        and top1_p is not None
        and top1_p >= 0.85
        and n_both_p > 0
        and sign_p is not None
        and sign_p >= 0.95
    )
    passed_logit = bool(
        len(common_ids) == 148
        and top1_l is not None
        and top1_l >= 0.85
        and n_both_l > 0
        and sign_l is not None
        and sign_l >= 0.95
    )

    return {
        "threshold_top1_agreement": 0.85,
        "threshold_sign_agreement_above_theta": 0.95,
        "n_paired_cases": len(common_ids),
        "primary_scale": "prob",
        "primary_top1_agreement": top1_p,
        "primary_sign_agreement_above_theta": sign_p,
        "primary_n_pairs_both_above_theta": n_both_p,
        "diagnostic_median_spearman_rho": med_prob,
        "passed": passed_prob,
        "passed_prob": passed_prob,
        "passed_log_odds": passed_logit,
        "by_scale": by_scale,
    }


def score_e2_g5(
    run_dir: Path,
    data_dir: Path,
    calib_recomputed: dict[str, Any],
    all_raw_rows: dict[str, list[dict[str, Any]]],
    require_gpu_artifacts: bool = False,
) -> dict[str, Any]:
    """E2-G5: Reproducibility, SHA-256 integrity, exact row counts, calibration parity, zero errors."""
    missing_required = [f for f in REQUIRED_E2_RUN_FILES if not (run_dir / f).exists()]
    present_optional = [f for f in OPTIONAL_E2_RUN_FILES if (run_dir / f).exists()]

    # Verify dataset_hashes.sha256 against data_dir
    ds_hash_file = run_dir / "dataset_hashes.sha256"
    ds_checked = 0
    ds_mismatches: list[str] = []
    if ds_hash_file.exists():
        for line in ds_hash_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            expected_hex, rel_name = parts[0], parts[1]
            target = data_dir / rel_name
            ds_checked += 1
            if not target.exists():
                ds_mismatches.append(f"missing:{rel_name}")
            elif sha256_file(target) != expected_hex:
                ds_mismatches.append(f"hash_mismatch:{rel_name}")

    # Verify model_hashes.sha256 whenever present (and require it + server.log when require_gpu_artifacts=True)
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

    # Verify calibration parity against raw/calibrated_thresholds.json
    saved_calib_path = run_dir / "raw" / "calibrated_thresholds.json"
    calib_repro_ok = False
    calib_diff_prob: float | None = None
    calib_diff_logit: float | None = None
    if saved_calib_path.exists():
        saved = json.loads(saved_calib_path.read_text(encoding="utf-8"))
        calib_diff_prob = abs(float(saved["theta_prob"]) - float(calib_recomputed["theta_prob"]))
        calib_diff_logit = abs(float(saved["theta_logit"]) - float(calib_recomputed["theta_logit"]))
        calib_repro_ok = bool(calib_diff_prob <= 1e-12 and calib_diff_logit <= 1e-12)

    # Count errors and enforce exact expected row counts across all 7 raw JSONL files
    errors_by_file: dict[str, int] = {}
    total_errors = 0
    row_counts: dict[str, int] = {}
    row_count_mismatches: list[str] = []
    for fname, rows in sorted(all_raw_rows.items()):
        row_counts[fname] = len(rows)
        n_err = sum(1 for r in rows if r.get("error") is not None)
        errors_by_file[fname] = n_err
        total_errors += n_err

    for fname, exp_n in sorted(EXPECTED_EXACT_RAW_COUNTS.items()):
        got_n = row_counts.get(fname, 0)
        if got_n != exp_n:
            row_count_mismatches.append(f"{fname}:expected={exp_n},got={got_n}")
    got_shap = row_counts.get("eval_shapley5.jsonl", 0)
    if got_shap < MIN_SHAPLEY5_ROWS:
        row_count_mismatches.append(
            f"eval_shapley5.jsonl:expected>={MIN_SHAPLEY5_ROWS},got={got_shap}"
        )

    model_hash_ok = (model_hash_verified is True) if require_gpu_artifacts else (model_hash_verified is not False)

    passed = bool(
        len(missing_required) == 0
        and len(missing_gpu_artifacts) == 0
        and ds_checked >= 4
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
        "calibration_diff_prob": calib_diff_prob,
        "calibration_diff_logit": calib_diff_logit,
        "raw_row_counts": row_counts,
        "row_count_mismatches": row_count_mismatches,
        "errors_by_file": errors_by_file,
        "total_errors": total_errors,
    }


def score_diag_1_prob_vs_log_odds(
    eval_delete_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_prob: float,
    theta_logit: float,
    g2_result: dict[str, Any],
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic 1: Paired `prob` vs `log_odds` comparison (McNemar + paired bootstrap diff CI)."""
    ok_rows = [r for r in eval_delete_rows if r.get("error") is None and r.get("card")]

    def _compare_slice(sub_rows: list[dict[str, Any]], metric_key: str) -> dict[str, Any]:
        p_map: dict[str, float] = {}
        l_map: dict[str, float] = {}
        p_hits: list[int] = []
        l_hits: list[int] = []
        for r in sub_rows:
            cid = r["case_id"]
            pm = eval_cases_by_id[cid]["planted_matchers"]
            if not pm:
                continue
            rec_p = _planted_recovery_for_case(r["card"]["all_measured_fragments"], pm, "prob", theta_prob)
            rec_l = _planted_recovery_for_case(r["card"]["all_measured_fragments"], pm, "log_odds", theta_logit)
            vp = int(rec_p[metric_key])
            vl = int(rec_l[metric_key])
            p_map[cid] = float(vp)
            l_map[cid] = float(vl)
            p_hits.append(vp)
            l_hits.append(vl)
        return {
            "paired_diff_log_odds_minus_prob": _paired_bootstrap_diff_ci(
                p_map, l_map, n_resamples=n_resamples, seed=seed
            ),
            "mcnemar_exact": _mcnemar_exact(p_hits, l_hits),
        }

    slice_defs = {
        "T1_T2": lambda r: r["trap_family"] in ("T1", "T2"),
        "T4_OR": lambda r: r["trap_family"] == "T4",
        "T5_AND": lambda r: r["trap_family"] == "T5",
        "T1_T2_T4_T5": lambda r: r["trap_family"] in ("T1", "T2", "T4", "T5"),
    }

    comparisons: dict[str, Any] = {}
    for sname, pred in slice_defs.items():
        sub_all = [r for r in ok_rows if pred(r)]
        sub_act = [
            r
            for r in sub_all
            if r.get("valid_trap_shift") is not None
            and float(r["valid_trap_shift"]) >= VALID_TRAP_SHIFT_MIN
        ]
        comparisons[sname] = {
            "valid_active_any_in_top3": _compare_slice(sub_act, "any_in_top3"),
            "valid_active_all_in_top3": _compare_slice(sub_act, "all_in_top3"),
            "all_unfiltered_any_in_top3": _compare_slice(sub_all, "any_in_top3"),
            "all_unfiltered_all_in_top3": _compare_slice(sub_all, "all_in_top3"),
        }

    return {
        "comparisons": comparisons,
        "fpr_prob": g2_result["by_scale"]["prob"]["T1_T3_overall"]["per_fragment_fpr"],
        "fpr_log_odds": g2_result["by_scale"]["log_odds"]["T1_T3_overall"]["per_fragment_fpr"],
    }


def score_diag_2_shapley5(
    eval_delete_rows: list[dict[str, Any]],
    eval_shapley_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_prob: float,
    theta_logit: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic 2: Exact Shapley-5 uplift over LOO on T4 (OR), T5 (AND), and `complete=False`."""
    del_by_id = {
        r["case_id"]: r for r in eval_delete_rows if r.get("error") is None and r.get("card")
    }
    ok_shap = [
        r for r in eval_shapley_rows if r.get("error") is None and r.get("shapley_top5") is not None
    ]

    def _shap_top3_hits(shap_values: list[dict[str, Any]], planted_matchers: list[dict[str, Any]], phi_key: str) -> tuple[int, int]:
        ranked = sorted(
            shap_values,
            key=lambda v: (-abs(float(v[phi_key])), _frag_id_num(str(v["id"])), str(v["id"])),
        )[:3]
        hits = sum(1 for pm in planted_matchers if any(matcher_matches_factor(m, pm) for m in ranked))
        n_pl = len(planted_matchers)
        return int(hits >= 1), int(n_pl > 0 and hits == n_pl)

    slice_preds = {
        "T4_OR": lambda r: r["trap_family"] == "T4",
        "T5_AND": lambda r: r["trap_family"] == "T5",
        "incomplete_in_eval_delete": lambda r: r["case_id"] in del_by_id
        and not bool(del_by_id[r["case_id"]]["card"]["completeness"].get("complete", True)),
        "all_shapley": lambda r: True,
    }

    slices_out: dict[str, Any] = {}
    for sname, pred in slice_preds.items():
        sub = [r for r in ok_shap if pred(r) and r["case_id"] in del_by_id]
        loo_p_any: dict[str, float] = {}
        loo_p_all: dict[str, float] = {}
        loo_l_any: dict[str, float] = {}
        loo_l_all: dict[str, float] = {}
        sh_p_any: dict[str, float] = {}
        sh_p_all: dict[str, float] = {}
        sh_l_any: dict[str, float] = {}
        sh_l_all: dict[str, float] = {}
        added_ms: list[float] = []
        total_with_shap_ms: list[float] = []
        eff_err_p: list[float] = []
        eff_err_l: list[float] = []

        for r in sub:
            cid = r["case_id"]
            case = eval_cases_by_id[cid]
            pm = case["planted_matchers"]
            if not pm:
                continue
            del_measured = del_by_id[cid]["card"]["all_measured_fragments"]
            rec_p = _planted_recovery_for_case(del_measured, pm, "prob", theta_prob)
            rec_l = _planted_recovery_for_case(del_measured, pm, "log_odds", theta_logit)
            loo_p_any[cid] = float(rec_p["any_in_top3"])
            loo_p_all[cid] = float(rec_p["all_in_top3"])
            loo_l_any[cid] = float(rec_l["any_in_top3"])
            loo_l_all[cid] = float(rec_l["all_in_top3"])

            sh_obj = r["shapley_top5"]
            sp_any, sp_all = _shap_top3_hits(sh_obj["values"], pm, "phi_prob")
            sl_any, sl_all = _shap_top3_hits(sh_obj["values"], pm, "phi_logit")
            sh_p_any[cid] = float(sp_any)
            sh_p_all[cid] = float(sp_all)
            sh_l_any[cid] = float(sl_any)
            sh_l_all[cid] = float(sl_all)

            shap_ms = float(r["shapley_wall_ms"])
            base_ms = float(del_by_id[cid]["explain_wall_ms"])
            added_ms.append(shap_ms)
            total_with_shap_ms.append(base_ms + shap_ms)
            eff_err_p.append(float(sh_obj["efficiency_prob"]["max_abs_err"]))
            eff_err_l.append(float(sh_obj["efficiency_logit"]["max_abs_err"]))

        slices_out[sname] = {
            "n_cases": len(sh_p_any),
            "prob_any_in_top3_uplift": _paired_bootstrap_diff_ci(
                loo_p_any, sh_p_any, n_resamples=n_resamples, seed=seed
            ),
            "prob_all_in_top3_uplift": _paired_bootstrap_diff_ci(
                loo_p_all, sh_p_all, n_resamples=n_resamples, seed=seed
            ),
            "log_odds_any_in_top3_uplift": _paired_bootstrap_diff_ci(
                loo_l_any, sh_l_any, n_resamples=n_resamples, seed=seed
            ),
            "log_odds_all_in_top3_uplift": _paired_bootstrap_diff_ci(
                loo_l_all, sh_l_all, n_resamples=n_resamples, seed=seed
            ),
            "added_latency_ms": _percentiles_ext(added_ms),
            "total_with_shapley_latency_ms": _percentiles_ext(total_with_shap_ms),
            "max_efficiency_err_prob": max(eff_err_p) if eff_err_p else None,
            "max_efficiency_err_logit": max(eff_err_l) if eff_err_l else None,
        }

    return {"slices": slices_out}


def score_diag_3_t6_empty_state(
    eval_delete_rows: list[dict[str, Any]],
    theta_prob: float,
) -> dict[str, Any]:
    """Diagnostic 3: T6 empty/noise-only vs informative control precision/recall/F1."""
    t6_rows = [
        r
        for r in eval_delete_rows
        if r["trap_family"] == "T6" and r.get("error") is None and r.get("card")
    ]

    def _eval_threshold(theta_empty: float) -> dict[str, Any]:
        tp = fp = tn = fn = 0
        for r in t6_rows:
            expected = bool(r["expected_empty_flag"])
            comp = r["card"]["completeness"]
            tv_empty = float(comp["tv_from_empty"])
            # For protocol 0.05 use stored flag directly; for diagnostic threshold recompute cleanly
            if abs(theta_empty - THETA_EMPTY_PROTOCOL) <= 1e-12:
                pred = bool(r["card"]["empty_state_flag"])
            else:
                # Recompute with same argmax condition: if protocol flag was True, argmax matched;
                # if tv_empty < theta_empty we check whether chosen stayed equal via empty_state_flag or tv
                # Note: store empty_argmax in card or infer: if tv_empty < 0.05 and not flag, argmax flipped.
                empty_argmax = comp.get("empty_argmax")
                if empty_argmax is not None:
                    same_argmax = str(r["card"]["chosen"]) == str(empty_argmax)
                else:
                    same_argmax = bool(r["card"]["empty_state_flag"]) or (tv_empty >= THETA_EMPTY_PROTOCOL)
                pred = bool(tv_empty < theta_empty and same_argmax)

            if expected and pred:
                tp += 1
            elif (not expected) and pred:
                fp += 1
            elif (not expected) and (not pred):
                tn += 1
            else:
                fn += 1

        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = (tp + tn) / max(1, tp + fp + tn + fn)
        return {
            "theta_empty": theta_empty,
            "n_cases": tp + fp + tn + fn,
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "accuracy": acc,
        }

    return {
        "protocol_theta_0_05": _eval_threshold(THETA_EMPTY_PROTOCOL),
        "calibrated_diagnostic_theta": _eval_threshold(max(THETA_EMPTY_PROTOCOL, 2.0 * theta_prob)),
    }


def score_diag_4_b4_order(
    eval_b4_rows: list[dict[str, Any]],
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic 4: S-B4 forward vs reverse option-order attribution stability for debias=1 vs 3."""
    by_debias: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in eval_b4_rows:
        if r.get("error") is None and r.get("card"):
            by_debias[int(r["debias"])].append(r)

    out: dict[str, Any] = {}
    for db, rows in sorted(by_debias.items()):
        pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in rows:
            pairs[r["order_pair_id"]][r["order"]] = r

        flip_clusters: dict[str, list[float]] = {}
        prob_diffs: list[float] = []
        lat_ms: list[float] = []
        rho_signed_p: dict[str, float] = {}
        rho_abs_p: dict[str, float] = {}
        top1_clusters: dict[str, list[float]] = {}
        top3_clusters: dict[str, list[float]] = {}

        for pid, sides in sorted(pairs.items()):
            if "forward" not in sides or "reverse" not in sides:
                continue
            rf, rr = sides["forward"], sides["reverse"]
            cf, cr = rf["card"], rr["card"]
            flip_clusters[pid] = [1.0 if cf["chosen"] != cr["chosen"] else 0.0]
            for opt in cf["options"]:
                if opt in cr["options"]:
                    prob_diffs.append(abs(float(cf["options"][opt]) - float(cr["options"][opt])))
            lat_ms.append(float(rf["explain_wall_ms"]))
            lat_ms.append(float(rr["explain_wall_ms"]))

            ag = _pair_rank_agreement(
                cf["all_measured_fragments"], cr["all_measured_fragments"], scale="prob"
            )
            if ag["rho_signed"] is not None:
                rho_signed_p[pid] = float(ag["rho_signed"])
            if ag["rho_abs"] is not None:
                rho_abs_p[pid] = float(ag["rho_abs"])
            if ag["top1_match"] is not None:
                top1_clusters[pid] = [float(ag["top1_match"])]
            if ag["top3_overlap"] is not None:
                top3_clusters[pid] = [float(ag["top3_overlap"])]

        out[f"debias_{db}"] = {
            "n_pairs": len(flip_clusters),
            "argmax_flip_rate": _cluster_bootstrap_mean_ci(
                flip_clusters, n_resamples=n_resamples, seed=seed
            ),
            "baseline_abs_prob_diff": _percentiles_ext(prob_diffs),
            "spearman_signed_prob": _bootstrap_median_ci(
                rho_signed_p, n_resamples=n_resamples, seed=seed
            ),
            "spearman_abs_prob": _bootstrap_median_ci(
                rho_abs_p, n_resamples=n_resamples, seed=seed
            ),
            "top1_attribution_agreement": _cluster_bootstrap_mean_ci(
                top1_clusters, n_resamples=n_resamples, seed=seed
            ),
            "top3_attribution_overlap": _cluster_bootstrap_mean_ci(
                top3_clusters, n_resamples=n_resamples, seed=seed
            ),
            "latency_ms": _percentiles_ext(lat_ms),
        }

    p50_d1 = out.get("debias_1", {}).get("latency_ms", {}).get("p50")
    p50_d3 = out.get("debias_3", {}).get("latency_ms", {}).get("p50")
    out["latency_ratio_debias3_vs_1"] = (
        float(p50_d3) / float(p50_d1)
        if (p50_d1 is not None and p50_d3 is not None and float(p50_d1) > 0.0)
        else None
    )
    return out


def score_diag_5_b7_multiq(eval_b7_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Diagnostic 5: S-B7 bundled 3-question vs 3x single-question parity & speedup."""
    ok_rows = [r for r in eval_b7_rows if r.get("error") is None]
    diffs_prob: list[float] = []
    diffs_logit: list[float] = []
    diffs_contrast: list[float] = []
    top1_agree: list[float] = []
    top3_overlaps: list[float] = []
    speedups: list[float] = []
    bundled_ms_list: list[float] = []
    single_ms_list: list[float] = []
    bundled_passes: list[int] = []
    single_passes: list[int] = []
    n_q_pairs = 0

    for r in ok_rows:
        b_cards = r["bundled_cards"]
        s_cards = r["single_cards"]
        b_ms = float(r["bundled_wall_ms"])
        s_ms = float(r["single_total_wall_ms"])
        bundled_ms_list.append(b_ms)
        single_ms_list.append(s_ms)
        if b_ms > 0.0:
            speedups.append(s_ms / b_ms)

        qids = list(r["question_ids"])
        if qids and qids[0] in b_cards:
            bundled_passes.append(int(b_cards[qids[0]]["n_forward_passes"]))
        single_passes.append(sum(int(s_cards[q]["n_forward_passes"]) for q in qids if q in s_cards))

        for qid in qids:
            if qid not in b_cards or qid not in s_cards:
                continue
            n_q_pairs += 1
            bm = {str(m["key"]): m for m in b_cards[qid]["all_measured_fragments"]}
            sm = {str(m["key"]): m for m in s_cards[qid]["all_measured_fragments"]}
            common = sorted(set(bm.keys()) & set(sm.keys()))
            for k in common:
                diffs_prob.append(abs(float(bm[k]["delta_prob"]) - float(sm[k]["delta_prob"])))
                diffs_logit.append(abs(float(bm[k]["delta_logit"]) - float(sm[k]["delta_logit"])))
                diffs_contrast.append(
                    abs(float(bm[k]["delta_contrast"]) - float(sm[k]["delta_contrast"]))
                )
            ag = _pair_rank_agreement(
                b_cards[qid]["all_measured_fragments"],
                s_cards[qid]["all_measured_fragments"],
                scale="prob",
            )
            if ag["top1_match"] is not None:
                top1_agree.append(float(ag["top1_match"]))
            if ag["top3_overlap"] is not None:
                top3_overlaps.append(float(ag["top3_overlap"]))

    return {
        "n_cases": len(ok_rows),
        "n_question_pairs": n_q_pairs,
        "max_abs_diff_delta_prob": max(diffs_prob) if diffs_prob else None,
        "max_abs_diff_delta_logit": max(diffs_logit) if diffs_logit else None,
        "max_abs_diff_delta_contrast": max(diffs_contrast) if diffs_contrast else None,
        "top1_agreement_rate": float(np.mean(top1_agree)) if top1_agree else None,
        "mean_top3_overlap": float(np.mean(top3_overlaps)) if top3_overlaps else None,
        "bundled_wall_ms": _percentiles_ext(bundled_ms_list),
        "single_total_wall_ms": _percentiles_ext(single_ms_list),
        "speedup_median": float(np.median(speedups)) if speedups else None,
        "speedup_mean": float(np.mean(speedups)) if speedups else None,
        "mean_bundled_forward_passes": float(np.mean(bundled_passes)) if bundled_passes else None,
        "mean_single_forward_passes": float(np.mean(single_passes)) if single_passes else None,
    }


def score_diag_6_t7_drilldown_vs_flat(
    eval_delete_rows: list[dict[str, Any]],
    eval_t7_flat_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_prob: float,
    theta_logit: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic 6: T7 hierarchical `group_drilldown` vs flat `LOO` recall, speed, and passes."""
    drill_by_id = {
        r["case_id"]: r
        for r in eval_delete_rows
        if r["trap_family"] == "T7" and r.get("error") is None and r.get("card")
    }
    flat_by_id = {
        r["case_id"]: r
        for r in eval_t7_flat_rows
        if r.get("error") is None and r.get("card")
    }
    common = sorted(set(drill_by_id.keys()) & set(flat_by_id.keys()))

    drill_ms = [float(drill_by_id[cid]["explain_wall_ms"]) for cid in common]
    flat_ms = [float(flat_by_id[cid]["explain_wall_ms"]) for cid in common]
    drill_passes = [int(drill_by_id[cid]["card"]["n_forward_passes"]) for cid in common]
    flat_passes = [int(flat_by_id[cid]["card"]["n_forward_passes"]) for cid in common]
    expanded_count = sum(
        1 for cid in common if bool(drill_by_id[cid]["card"]["completeness"].get("expanded", False))
    )

    def _compare(scale: str, thresh: float, only_active: bool) -> dict[str, Any]:
        cids = [
            cid
            for cid in common
            if (not only_active)
            or (
                drill_by_id[cid].get("valid_trap_shift") is not None
                and float(drill_by_id[cid]["valid_trap_shift"]) >= VALID_TRAP_SHIFT_MIN
            )
        ]
        d_any: dict[str, float] = {}
        f_any: dict[str, float] = {}
        d_sel: dict[str, float] = {}
        f_sel: dict[str, float] = {}
        d_all: dict[str, float] = {}
        f_all: dict[str, float] = {}
        for cid in cids:
            pm = eval_cases_by_id[cid]["planted_matchers"]
            rd = _planted_recovery_for_case(
                drill_by_id[cid]["card"]["all_measured_fragments"], pm, scale, thresh
            )
            rf = _planted_recovery_for_case(
                flat_by_id[cid]["card"]["all_measured_fragments"], pm, scale, thresh
            )
            d_any[cid] = float(rd["any_in_top3"])
            f_any[cid] = float(rf["any_in_top3"])
            d_sel[cid] = float(rd["any_selected_in_top3"])
            f_sel[cid] = float(rf["any_selected_in_top3"])
            d_all[cid] = float(rd["all_in_top3"])
            f_all[cid] = float(rf["all_in_top3"])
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
    speedup_p50 = (
        float(p50_f) / float(p50_d)
        if (p50_d is not None and p50_f is not None and float(p50_d) > 0.0)
        else None
    )

    return {
        "n_paired_cases": len(common),
        "prob_valid_active": _compare("prob", theta_prob, only_active=True),
        "prob_all_unfiltered": _compare("prob", theta_prob, only_active=False),
        "log_odds_valid_active": _compare("log_odds", theta_logit, only_active=True),
        "log_odds_all_unfiltered": _compare("log_odds", theta_logit, only_active=False),
        "drilldown_wall_ms": _percentiles_ext(drill_ms),
        "flat_loo_wall_ms": _percentiles_ext(flat_ms),
        "speedup_p50": speedup_p50,
        "mean_forward_passes_drilldown": float(np.mean(drill_passes)) if drill_passes else None,
        "mean_forward_passes_flat_loo": float(np.mean(flat_passes)) if flat_passes else None,
        "forward_pass_reduction_ratio": (
            (1.0 - float(np.mean(drill_passes)) / float(np.mean(flat_passes)))
            if (drill_passes and flat_passes and float(np.mean(flat_passes)) > 0.0)
            else None
        ),
        "auto_expansion_rate": (expanded_count / len(common)) if common else None,
    }


def score_diag_7_cosmetic_stability(
    eval_delete_rows: list[dict[str, Any]],
    eval_cosmetic_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_prob: float,
    theta_logit: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic 7: Cosmetic stability on T1+T3 (70 cases x 2 variants = 140 runs).

    Aligns fragments strictly by canonical key (`key:<path>` for JSON/mixed, `text:<span.strip()>`
    for plain text) — NEVER by `F1..Fn` index! Reports:
      1. Top-3 change rate, top-3 Jaccard, and above-threshold sign flip rate.
      2. Single (`orig`) vs 3-variant mean (`orig + cosmetic_ws + cosmetic_order`) accuracy
         (`planted_selected_in_top3` and `false_factor_rate`).
      3. Decision `argmax` flip rate overall, by variant, and split by `disputed == True/False`.
    """
    orig_by_id = {
        r["case_id"]: r
        for r in eval_delete_rows
        if r["trap_family"] in ("T1", "T3") and r.get("error") is None and r.get("card")
    }
    cos_by_id: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in eval_cosmetic_rows:
        if r.get("error") is None and r.get("card"):
            cos_by_id[r["case_id"]][str(r["cosmetic_variant"])] = r

    paired_cids = sorted(set(orig_by_id.keys()) & set(cos_by_id.keys()))

    def _top3_align_set(measured: list[dict[str, Any]], scale: str) -> set[str]:
        ranked = _rank_factors(measured, scale)[:3]
        return {_canonical_align_key(m) for m in ranked}

    def _stability_for_variants(variant_filter: tuple[str, ...]) -> dict[str, Any]:
        top3_chg_p: dict[str, list[float]] = defaultdict(list)
        top3_jac_p: dict[str, list[float]] = defaultdict(list)
        sign_flip_p: dict[str, list[float]] = defaultdict(list)
        sign_flip_l: dict[str, list[float]] = defaultdict(list)
        dec_flip_all: dict[str, list[float]] = defaultdict(list)
        dec_flip_disp: dict[str, list[float]] = defaultdict(list)
        dec_flip_conf: dict[str, list[float]] = defaultdict(list)
        n_runs = 0

        for cid in paired_cids:
            orig_row = orig_by_id[cid]
            orig_card = orig_row["card"]
            orig_map = {
                _canonical_align_key(m): m for m in orig_card["all_measured_fragments"]
            }
            orig_top3_p = _top3_align_set(orig_card["all_measured_fragments"], "prob")
            orig_disputed = bool(orig_card["disputed"])

            for vname in variant_filter:
                if vname not in cos_by_id[cid]:
                    continue
                n_runs += 1
                var_card = cos_by_id[cid][vname]["card"]
                var_map = {
                    _canonical_align_key(m): m for m in var_card["all_measured_fragments"]
                }
                var_top3_p = _top3_align_set(var_card["all_measured_fragments"], "prob")
                changed = 1.0 if var_top3_p != orig_top3_p else 0.0
                union_sz = len(orig_top3_p | var_top3_p)
                jacc = (len(orig_top3_p & var_top3_p) / float(union_sz)) if union_sz > 0 else 1.0
                top3_chg_p[cid].append(changed)
                top3_jac_p[cid].append(jacc)

                common_ak = sorted(set(orig_map.keys()) & set(var_map.keys()))
                for ak in common_ak:
                    dp0 = float(orig_map[ak]["delta_prob"])
                    dp1 = float(var_map[ak]["delta_prob"])
                    if abs(dp0) >= theta_prob and abs(dp1) >= theta_prob:
                        flipped = 1.0 if ((dp0 > 0.0) != (dp1 > 0.0)) else 0.0
                        sign_flip_p[cid].append(flipped)
                    dl0 = float(orig_map[ak]["delta_logit"])
                    dl1 = float(var_map[ak]["delta_logit"])
                    if abs(dl0) >= theta_logit and abs(dl1) >= theta_logit:
                        flipped_l = 1.0 if ((dl0 > 0.0) != (dl1 > 0.0)) else 0.0
                        sign_flip_l[cid].append(flipped_l)

                d_flip = 1.0 if str(var_card["chosen"]) != str(orig_card["chosen"]) else 0.0
                dec_flip_all[cid].append(d_flip)
                if orig_disputed:
                    dec_flip_disp[cid].append(d_flip)
                else:
                    dec_flip_conf[cid].append(d_flip)

        sf_p_ci = _cluster_bootstrap_mean_ci(sign_flip_p, n_resamples=n_resamples, seed=seed)
        sf_l_ci = _cluster_bootstrap_mean_ci(sign_flip_l, n_resamples=n_resamples, seed=seed)
        return {
            "n_variant_runs": n_runs,
            "top3_change_rate_prob": _cluster_bootstrap_mean_ci(top3_chg_p, n_resamples=n_resamples, seed=seed),
            "top3_jaccard_prob": _cluster_bootstrap_mean_ci(top3_jac_p, n_resamples=n_resamples, seed=seed),
            "sign_flip_rate_above_theta_prob": sf_p_ci,
            "n_pairs_both_above_theta_prob": int(sf_p_ci["n_items"]),
            "sign_flip_rate_above_theta_logit": sf_l_ci,
            "n_pairs_both_above_theta_logit": int(sf_l_ci["n_items"]),
            "decision_flip_rate_all": _cluster_bootstrap_mean_ci(dec_flip_all, n_resamples=n_resamples, seed=seed),
            "decision_flip_rate_disputed": _cluster_bootstrap_mean_ci(dec_flip_disp, n_resamples=n_resamples, seed=seed),
            "decision_flip_rate_confident": _cluster_bootstrap_mean_ci(dec_flip_conf, n_resamples=n_resamples, seed=seed),
        }

    # Case-level "either variant flipped decision" rate (prototype instability flag)
    case_any_flip_all: dict[str, list[float]] = {}
    case_any_flip_disp: dict[str, list[float]] = {}
    case_any_flip_conf: dict[str, list[float]] = {}
    for cid in paired_cids:
        orig_card = orig_by_id[cid]["card"]
        any_flip = any(
            str(cos_by_id[cid][v]["card"]["chosen"]) != str(orig_card["chosen"])
            for v in ("cosmetic_ws", "cosmetic_order")
            if v in cos_by_id[cid]
        )
        val = 1.0 if any_flip else 0.0
        case_any_flip_all[cid] = [val]
        if bool(orig_card["disputed"]):
            case_any_flip_disp[cid] = [val]
        else:
            case_any_flip_conf[cid] = [val]

    # Single (`orig`) vs 3-variant average (`mean(orig, ws, order)`) on T1+T3
    complete_triples = [
        cid
        for cid in paired_cids
        if "cosmetic_ws" in cos_by_id[cid] and "cosmetic_order" in cos_by_id[cid]
    ]

    def _single_vs_avg3(scale: str, thresh: float) -> dict[str, Any]:
        delta_key = "delta_prob" if scale == "prob" else "delta_logit"
        orig_sel_all: dict[str, float] = {}
        avg3_sel_all: dict[str, float] = {}
        orig_sel_act: dict[str, float] = {}
        avg3_sel_act: dict[str, float] = {}
        orig_rank_act: dict[str, float] = {}
        avg3_rank_act: dict[str, float] = {}
        orig_fpr_clusters: dict[str, list[float]] = {}
        avg3_fpr_clusters: dict[str, list[float]] = {}

        for cid in complete_triples:
            case = eval_cases_by_id[cid]
            orig_row = orig_by_id[cid]
            orig_measured = orig_row["card"]["all_measured_fragments"]
            ws_map = {
                _canonical_align_key(m): m
                for m in cos_by_id[cid]["cosmetic_ws"]["card"]["all_measured_fragments"]
            }
            ord_map = {
                _canonical_align_key(m): m
                for m in cos_by_id[cid]["cosmetic_order"]["card"]["all_measured_fragments"]
            }

            avg_measured: list[dict[str, Any]] = []
            for m0 in orig_measured:
                ak = _canonical_align_key(m0)
                if ak not in ws_map or ak not in ord_map:
                    continue
                m_ws = ws_map[ak]
                m_ord = ord_map[ak]
                avg_measured.append(
                    {
                        "id": m0["id"],
                        "key": m0["key"],
                        "span": m0["span"],
                        "kind": m0["kind"],
                        "delta_prob": (
                            float(m0["delta_prob"])
                            + float(m_ws["delta_prob"])
                            + float(m_ord["delta_prob"])
                        )
                        / 3.0,
                        "delta_logit": (
                            float(m0["delta_logit"])
                            + float(m_ws["delta_logit"])
                            + float(m_ord["delta_logit"])
                        )
                        / 3.0,
                    }
                )

            pm = case["planted_matchers"]
            is_active = (
                orig_row.get("valid_trap_shift") is not None
                and float(orig_row["valid_trap_shift"]) >= VALID_TRAP_SHIFT_MIN
            )
            if pm:
                r0 = _planted_recovery_for_case(orig_measured, pm, scale, thresh)
                r3 = _planted_recovery_for_case(avg_measured, pm, scale, thresh)
                orig_sel_all[cid] = float(r0["any_selected_in_top3"])
                avg3_sel_all[cid] = float(r3["any_selected_in_top3"])
                if is_active:
                    orig_sel_act[cid] = float(r0["any_selected_in_top3"])
                    avg3_sel_act[cid] = float(r3["any_selected_in_top3"])
                    orig_rank_act[cid] = float(r0["any_in_top3"])
                    avg3_rank_act[cid] = float(r3["any_in_top3"])

            c_fp0: list[float] = []
            c_fp3: list[float] = []
            for im in case["inert_matchers"]:
                h0 = [m for m in orig_measured if matcher_matches_factor(m, im)]
                h3 = [m for m in avg_measured if matcher_matches_factor(m, im)]
                if len(h0) == 1 and len(h3) == 1:
                    c_fp0.append(1.0 if abs(float(h0[0][delta_key])) >= thresh else 0.0)
                    c_fp3.append(1.0 if abs(float(h3[0][delta_key])) >= thresh else 0.0)
            if c_fp0:
                orig_fpr_clusters[cid] = c_fp0
                avg3_fpr_clusters[cid] = c_fp3

        return {
            "n_complete_triples": len(complete_triples),
            "planted_selected_in_top3_valid_active_avg3_minus_single": _paired_bootstrap_diff_ci(
                orig_sel_act, avg3_sel_act, n_resamples=n_resamples, seed=seed
            ),
            "planted_selected_in_top3_all_avg3_minus_single": _paired_bootstrap_diff_ci(
                orig_sel_all, avg3_sel_all, n_resamples=n_resamples, seed=seed
            ),
            "planted_rank_in_top3_valid_active_avg3_minus_single": _paired_bootstrap_diff_ci(
                orig_rank_act, avg3_rank_act, n_resamples=n_resamples, seed=seed
            ),
            "false_factor_rate_single": _cluster_bootstrap_mean_ci(
                orig_fpr_clusters, n_resamples=n_resamples, seed=seed
            ),
            "false_factor_rate_avg3": _cluster_bootstrap_mean_ci(
                avg3_fpr_clusters, n_resamples=n_resamples, seed=seed
            ),
        }

    return {
        "n_cases": len(paired_cids),
        "overall_140_runs": _stability_for_variants(("cosmetic_ws", "cosmetic_order")),
        "cosmetic_ws": _stability_for_variants(("cosmetic_ws",)),
        "cosmetic_order": _stability_for_variants(("cosmetic_order",)),
        "case_any_decision_flip_rate": {
            "all_cases": _cluster_bootstrap_mean_ci(case_any_flip_all, n_resamples=n_resamples, seed=seed),
            "disputed_cases": _cluster_bootstrap_mean_ci(case_any_flip_disp, n_resamples=n_resamples, seed=seed),
            "confident_cases": _cluster_bootstrap_mean_ci(case_any_flip_conf, n_resamples=n_resamples, seed=seed),
        },
        "single_vs_avg3": {
            "prob": _single_vs_avg3("prob", theta_prob),
            "log_odds": _single_vs_avg3("log_odds", theta_logit),
        },
    }


def score_diag_8_disputed_slice(
    eval_delete_rows: list[dict[str, Any]],
    eval_cases_by_id: dict[str, dict[str, Any]],
    theta_prob: float,
    theta_logit: float,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic 8 (Edit 4): E2-G1 and E2-G2 evaluated strictly on `disputed == True` cases (ADR-022)."""
    ok_rows = [r for r in eval_delete_rows if r.get("error") is None and r.get("card")]
    disp_rows = [r for r in ok_rows if bool(r["card"]["disputed"])]

    g1_slices = {
        "T1_T2_T7_overall": lambda r: r["trap_family"] in ("T1", "T2", "T7"),
        "T1": lambda r: r["trap_family"] == "T1",
        "T2": lambda r: r["trap_family"] == "T2",
        "T7": lambda r: r["trap_family"] == "T7",
        "T4_OR": lambda r: r["trap_family"] == "T4",
        "T5_AND": lambda r: r["trap_family"] == "T5",
    }
    g1_by_scale: dict[str, Any] = {}
    for scale, thresh in (("prob", theta_prob), ("log_odds", theta_logit)):
        g1_by_scale[scale] = {
            sname: _aggregate_recovery(
                [r for r in disp_rows if pred(r)],
                eval_cases_by_id,
                scale,
                thresh,
                n_resamples=n_resamples,
                seed=seed,
            )
            for sname, pred in g1_slices.items()
        }

    # E2-G2 on disputed T1+T3 cases
    disp_t13 = [r for r in disp_rows if r["trap_family"] in ("T1", "T3")]

    def _g2_disp_scale(scale: str, thresh: float) -> dict[str, Any]:
        delta_key = "delta_prob" if scale == "prob" else "delta_logit"
        frag_clusters: dict[str, list[float]] = {}
        case_clusters: dict[str, list[float]] = {}
        n_fp = 0
        n_total = 0
        for r in disp_t13:
            cid = r["case_id"]
            case = eval_cases_by_id[cid]
            measured = r["card"]["all_measured_fragments"]
            flags: list[float] = []
            for im in case["inert_matchers"]:
                hits = [m for m in measured if matcher_matches_factor(m, im)]
                if len(hits) != 1:
                    continue
                fp = 1.0 if abs(float(hits[0][delta_key])) >= thresh else 0.0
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
            "per_fragment_fpr": _cluster_bootstrap_mean_ci(
                frag_clusters, n_resamples=n_resamples, seed=seed
            ),
            "per_case_any_fpr": _cluster_bootstrap_mean_ci(
                case_clusters, n_resamples=n_resamples, seed=seed
            ),
        }

    g2_disp = {
        "prob": _g2_disp_scale("prob", theta_prob),
        "log_odds": _g2_disp_scale("log_odds", theta_logit),
    }

    t127_disp = [r for r in disp_rows if r["trap_family"] in ("T1", "T2", "T7")]
    t127_disp_active = [
        r
        for r in t127_disp
        if r.get("valid_trap_shift") is not None
        and float(r["valid_trap_shift"]) >= VALID_TRAP_SHIFT_MIN
    ]

    return {
        "counts": {
            "n_total_eval_delete": len(ok_rows),
            "n_disputed_eval_delete": len(disp_rows),
            "n_disputed_t1_t2_t7_total": len(t127_disp),
            "n_disputed_t1_t2_t7_valid_active": len(t127_disp_active),
            "n_disputed_t1_t3_cases": len(disp_t13),
            "n_disputed_t1_t3_inert_fragments": g2_disp["prob"]["n_inert_fragments"],
        },
        "e2_g1_disputed_only": g1_by_scale,
        "e2_g2_disputed_only": g2_disp,
    }


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def score_e2_run(
    run_dir: Path,
    data_dir: Path,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    require_gpu_artifacts: bool = False,
) -> dict[str, Any]:
    """Compute complete Stage E2 `metrics.json` purely from `run_dir/raw/` + `data_dir`."""
    raw_dir = run_dir / "raw"

    calib_cases = {r["case_id"]: r for r in read_jsonl(data_dir / "calib.jsonl")}
    eval_cases = {r["case_id"]: r for r in read_jsonl(data_dir / "eval_main.jsonl")}

    raw_files = (
        "calib.jsonl",
        "eval_delete.jsonl",
        "eval_placeholder.jsonl",
        "eval_t7_flat_loo.jsonl",
        "eval_shapley5.jsonl",
        "eval_b4_order.jsonl",
        "eval_b7_multiq.jsonl",
        "eval_cosmetic.jsonl",
    )
    loaded: dict[str, list[dict[str, Any]]] = {}
    for fname in raw_files:
        p = raw_dir / fname
        loaded[fname] = read_jsonl(p) if p.exists() else []

    calib_recomputed = calibrate_thresholds_from_calib_rows(loaded["calib.jsonl"], calib_cases)
    theta_prob = float(calib_recomputed["theta_prob"])
    theta_logit = float(calib_recomputed["theta_logit"])

    g1 = score_e2_g1(
        loaded["eval_delete.jsonl"],
        eval_cases,
        theta_prob,
        theta_logit,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    g2 = score_e2_g2(
        loaded["eval_delete.jsonl"],
        eval_cases,
        theta_prob,
        theta_logit,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    g3 = score_e2_g3(loaded["eval_delete.jsonl"], loaded["eval_t7_flat_loo.jsonl"])
    g4 = score_e2_g4(
        loaded["eval_delete.jsonl"],
        loaded["eval_placeholder.jsonl"],
        theta_prob,
        theta_logit,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    g5 = score_e2_g5(
        run_dir,
        data_dir,
        calib_recomputed,
        loaded,
        require_gpu_artifacts=require_gpu_artifacts,
    )

    diag1 = score_diag_1_prob_vs_log_odds(
        loaded["eval_delete.jsonl"],
        eval_cases,
        theta_prob,
        theta_logit,
        g2,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    diag2 = score_diag_2_shapley5(
        loaded["eval_delete.jsonl"],
        loaded["eval_shapley5.jsonl"],
        eval_cases,
        theta_prob,
        theta_logit,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    diag3 = score_diag_3_t6_empty_state(loaded["eval_delete.jsonl"], theta_prob)
    diag4 = score_diag_4_b4_order(
        loaded["eval_b4_order.jsonl"], n_resamples=bootstrap_resamples, seed=bootstrap_seed
    )
    diag5 = score_diag_5_b7_multiq(loaded["eval_b7_multiq.jsonl"])
    diag6 = score_diag_6_t7_drilldown_vs_flat(
        loaded["eval_delete.jsonl"],
        loaded["eval_t7_flat_loo.jsonl"],
        eval_cases,
        theta_prob,
        theta_logit,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    diag7 = score_diag_7_cosmetic_stability(
        loaded["eval_delete.jsonl"],
        loaded["eval_cosmetic.jsonl"],
        eval_cases,
        theta_prob,
        theta_logit,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    diag8 = score_diag_8_disputed_slice(
        loaded["eval_delete.jsonl"],
        eval_cases,
        theta_prob,
        theta_logit,
        n_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )

    # Link disputed-only summaries inside E2-G1 and E2-G2 for convenient reporting
    g1["disputed_only"] = diag8["e2_g1_disputed_only"]
    g2["disputed_only"] = diag8["e2_g2_disputed_only"]

    # Disputed rate summary across eval_delete
    ok_del = [r for r in loaded["eval_delete.jsonl"] if r.get("error") is None and r.get("card")]
    n_disputed = sum(1 for r in ok_del if bool(r["card"]["disputed"]))

    gates_summary = {
        "E2-G1": bool(g1["passed"]),
        "E2-G2": bool(g2["passed"]),
        "E2-G3": bool(g3["passed"]),
        "E2-G4": bool(g4["passed"]),
        "E2-G5": bool(g5["passed"]),
        "all_gates_passed": bool(
            g1["passed"] and g2["passed"] and g3["passed"] and g4["passed"] and g5["passed"]
        ),
    }

    metrics: dict[str, Any] = {
        "run_dir": str(run_dir).replace("\\", "/"),
        "data_dir": str(data_dir).replace("\\", "/"),
        "bootstrap_config": {
            "n_resamples": int(bootstrap_resamples),
            "seed": int(bootstrap_seed),
            "cluster_unit": "case_id",
        },
        "calibration": calib_recomputed,
        "disputed_summary": {
            "n_eval_delete": len(ok_del),
            "n_disputed_at_tau_0_5": n_disputed,
            "disputed_rate": (n_disputed / len(ok_del)) if ok_del else None,
        },
        "gates_summary": gates_summary,
        "e2_g1_planted_recovery": g1,
        "e2_g2_false_factor_rate": g2,
        "e2_g3_latency": g3,
        "e2_g4_method_agreement": g4,
        "e2_g5_reproducibility": g5,
        "diag_1_prob_vs_log_odds": diag1,
        "diag_2_shapley5": diag2,
        "diag_3_t6_empty_state": diag3,
        "diag_4_b4_option_order": diag4,
        "diag_5_b7_multiq": diag5,
        "diag_6_t7_drilldown_vs_flat_loo": diag6,
        "diag_7_cosmetic_stability": diag7,
        "diag_8_disputed_slice": diag8,
    }
    _assert_finite_json(metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Stage E2 raw run directory.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/e2_dev"))
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument(
        "--require-gpu-artifacts",
        action="store_true",
        help="Require non-empty model_hashes.sha256 (with verified pinned elephant-1 SHA-256) and server.log for E2-G5 PASS.",
    )
    args = parser.parse_args()

    metrics = score_e2_run(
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
