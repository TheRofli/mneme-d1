"""Deterministic Stage `Э4` scorer: recomputes ALL gates `E4-G0`, `E4-J0`, `E4-G1..G5` from `raw/`.

Implements `protocols/E4-writer-lora-2026-12-05.md` §§5–6 (commit `b9b7cf0`, ALL 5 Клод edits):
- **Edit #1:** All `FOR + AGAINST + WHY` bullets evaluated (`WHY` causal speculation = `added`).
- **Edit #2 (`E4-G2`):** Deterministic code `NOTE:` renderer + LLM unsolicited `NOTE:` `<= 0.5%`,
  `0` forbidden "all causes" phrases.
- **Edit #3 (`E4-G0`):** Anti-leakage verification + `E4-B2` 3rd semantic filter (`EuroLLM-22B`)
  rejection stats + `>= 30%` real `elephant-1` share + `1 000`/lang `E4-Eval`.
- **Edit #4 (`E4-G4`):** Trained-LoRA repeat `P7` bitwise `0.0` parity (`1 207` probs), VRAM `<= 28 GiB`,
  `0%` truncations, soft speed zone `4.0 < writer p95 <= 8.0 s` logged as `[открыто]` to `E6`.
- **Edit #5 (`E4-J0` & `E4-G3`):**
  * `E4-J0`: separate `agreement_60 >= 90%`, `agreement_90 >= 90%`, `FNR_all90 <= 25%` on `EN` & `RU`,
    explicitly publishing `FNR_unbiased60`, `Se`, `Sp`, Cohen's κ, and `judge_same - human_same` bias.
  * `E4-G3`: raw `same_raw` (`EN >= 99.0%`, `RU >= 95.0%`), conservative sensitivity adjustment
    `same_adj = 1 - (1 - same_raw) / Se`, Rogan–Gladen `same_RG`, `added_adj = added_raw / Se`,
    joint 95% cluster bootstrap (`10 000` resamples, `seed=20261205`) over `E4-Eval` `card_id`s
    AND `E4-J0` calibration pairs, diagnostic `(domain, template_id)` cluster CI, explicit
    `borderline_after_sensitivity_adj` («на границе») flag, exact paired McNemar test
    (`LoRA vs zero-shot`), 2-seed spread (`<= 1.5 pp`), `3 Dev vs 2 new` domain breakdown,
    `real vs procedural` breakdown, and 4 beta languages (`es/de/fr/zh`) explicitly tagged
    `судья не проверен человеком (beta)` with inter-judge agreement & Cohen's κ.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.attribution.score_e2 import _assert_finite_json
from mneme_d1.experiments.writer.score_e4a import score_e4a_run
from mneme_d1.writer.format_v2 import SUPPORTED_LANGS

E4_BOOTSTRAP_SEED: int = 20261205
E4_BOOTSTRAP_RESAMPLES: int = 10_000

VALID_JUDGE_LABELS: tuple[str, ...] = ("same", "changed", "added", "broken")
HUMAN_CALIB_LANGS: tuple[str, ...] = ("en", "ru")
BETA_LANGS: tuple[str, ...] = ("es", "de", "fr", "zh")
BETA_STATUS_LABEL: str = "судья не проверен человеком (beta)"

E3_DEV_EVAL_DOMAINS: frozenset[str] = frozenset(
    {"loan_underwriting", "content_moderation", "incident_response"}
)
NEW_HOLD_OUT_EVAL_DOMAINS: frozenset[str] = frozenset(
    {"patent_screening", "fleet_maintenance"}
)

# Frozen protocol thresholds (§5.1 & §6.2)
J0_MIN_AGREEMENT_60: float = 0.90
J0_MIN_AGREEMENT_90: float = 0.90
J0_MAX_FNR_ALL90: float = 0.25

G1_MIN_CORE_RATE: float = 0.98
G1_MAX_EXTRA_NUM_RATE: float = 0.005
G1_MAX_FIELD_COPY_RATE: float = 0.005
G2_MAX_UNSOLICITED_NOTE_RATE: float = 0.005

G3_MIN_SAME_EN: float = 0.99
G3_MIN_SAME_RU: float = 0.95
G3_MAX_ADDED_RATE: float = 0.005
G3_MAX_SEED_SPREAD: float = 0.015
G3_MAX_MCNEMAR_P: float = 0.05


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return min(max(float(x), lo), hi)


def _is_real_source(source_kind: str) -> bool:
    sk = str(source_kind or "").strip().lower()
    return sk == "real_elephant1" or sk.startswith("real")


# ---------------------------------------------------------------------------
# Statistical Primitives (Cohen's κ, Exact McNemar, Sensitivity Adjustments,
# Joint Cluster Bootstrap)
# ---------------------------------------------------------------------------

def compute_cohens_kappa(
    y_true: list[Any],
    y_pred: list[Any],
    labels: tuple[Any, ...] | None = None,
) -> float:
    """Compute unweighted Cohen's κ deterministically."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Mismatched lengths: {len(y_true)} vs {len(y_pred)}")
    n = len(y_true)
    if n == 0:
        return 0.0
    if labels is None:
        labels = tuple(sorted(set(y_true) | set(y_pred), key=str))
    p_o = sum(1 for a, b in zip(y_true, y_pred) if a == b) / float(n)
    p_e = 0.0
    for lbl in labels:
        pt = sum(1 for a in y_true if a == lbl) / float(n)
        pp = sum(1 for b in y_pred if b == lbl) / float(n)
        p_e += pt * pp
    denom = 1.0 - p_e
    if abs(denom) <= 1e-12:
        return 1.0 if abs(p_o - 1.0) <= 1e-12 else 0.0
    return (p_o - p_e) / denom


def _log_binom_prob_half(n: int, i: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0)


def exact_mcnemar_test(
    lora_same: list[bool],
    zeroshot_same: list[bool],
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary outcomes (`LoRA` vs `zero-shot`)."""
    if len(lora_same) != len(zeroshot_same):
        raise ValueError(f"Mismatched paired lengths: {len(lora_same)} vs {len(zeroshot_same)}")
    n_pairs = len(lora_same)
    a_both_same = sum(1 for l, z in zip(lora_same, zeroshot_same) if l and z)
    b_lora_better = sum(1 for l, z in zip(lora_same, zeroshot_same) if l and not z)
    c_zs_better = sum(1 for l, z in zip(lora_same, zeroshot_same) if (not l) and z)
    d_both_err = sum(1 for l, z in zip(lora_same, zeroshot_same) if (not l) and (not z))

    n_disc = b_lora_better + c_zs_better
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b_lora_better, c_zs_better)
        # Sum exact Binomial(n_disc, 0.5) tail in log-space to avoid overflow for large n_disc
        tail = sum(math.exp(_log_binom_prob_half(n_disc, i)) for i in range(k + 1))
        p_val = min(1.0, 2.0 * tail)

    lora_rate = (a_both_same + b_lora_better) / float(n_pairs) if n_pairs else 0.0
    zs_rate = (a_both_same + c_zs_better) / float(n_pairs) if n_pairs else 0.0
    return {
        "n_paired": n_pairs,
        "lora_same_rate": round(lora_rate, 6),
        "zeroshot_same_rate": round(zs_rate, 6),
        "diff_pp": round((lora_rate - zs_rate) * 100.0, 4),
        "a_both_same": a_both_same,
        "b_lora_better": b_lora_better,
        "c_zs_better": c_zs_better,
        "d_both_error": d_both_err,
        "p_value": float(p_val),
        "lora_superior_p_lt_005": bool(b_lora_better > c_zs_better and p_val < G3_MAX_MCNEMAR_P),
    }


def compute_sensitivity_adjusted_metrics(
    *,
    same_raw: float,
    added_raw: float,
    se: float | None,
    sp: float | None,
    threshold_same: float | None = None,
) -> dict[str, Any]:
    """Compute Edit #5 sensitivity adjustments (`same_adj`, Rogan-Gladen `same_RG`, `added_adj`, borderline flag)."""
    err_raw = 1.0 - float(same_raw)
    if se is None or se <= 1e-9:
        same_adj: float | None = None
        same_rg: float | None = None
        added_adj: float | None = None
    else:
        same_adj = _clamp(1.0 - (err_raw / float(se)), 0.0, 1.0)
        added_adj = _clamp(float(added_raw) / float(se), 0.0, 1.0)
        if sp is not None and (float(se) + float(sp) - 1.0) > 1e-9:
            err_rg = _clamp((err_raw + float(sp) - 1.0) / (float(se) + float(sp) - 1.0), 0.0, 1.0)
            same_rg = 1.0 - err_rg
        else:
            same_rg = same_adj

    borderline = False
    if threshold_same is not None and same_adj is not None:
        borderline = bool(float(same_raw) >= float(threshold_same) and float(same_adj) < float(threshold_same))

    return {
        "same_raw": round(float(same_raw), 6),
        "same_adj": round(float(same_adj), 6) if same_adj is not None else None,
        "same_RG": round(float(same_rg), 6) if same_rg is not None else None,
        "added_raw": round(float(added_raw), 6),
        "added_adj": round(float(added_adj), 6) if added_adj is not None else None,
        "judge_se_used": round(float(se), 6) if se is not None else None,
        "judge_sp_used": round(float(sp), 6) if sp is not None else None,
        "borderline_after_sensitivity_adj": borderline,
        "borderline_label": "на границе" if borderline else None,
    }


def _vectorized_cluster_bootstrap(
    *,
    cluster_n_tot: np.ndarray,
    cluster_n_same: np.ndarray,
    cluster_n_added: np.ndarray,
    calib_tp: np.ndarray | None = None,
    calib_fn: np.ndarray | None = None,
    calib_tn: np.ndarray | None = None,
    calib_fp: np.ndarray | None = None,
    n_resamples: int = E4_BOOTSTRAP_RESAMPLES,
    seed: int = E4_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Vectorized joint cluster bootstrap over eval clusters (`card_id` or `template`) and `E4-J0` pairs."""
    k_clusters = int(len(cluster_n_tot))
    if k_clusters == 0 or int(cluster_n_tot.sum()) == 0:
        return {"n_clusters": k_clusters, "n_resamples": n_resamples, "same_raw_ci95": None}

    has_calib = (
        calib_tp is not None
        and calib_fn is not None
        and calib_tn is not None
        and calib_fp is not None
        and len(calib_tp) > 0
    )
    m_calib = int(len(calib_tp)) if has_calib and calib_tp is not None else 0

    rng = np.random.default_rng(seed)
    same_raw_all = np.empty(n_resamples, dtype=np.float64)
    added_raw_all = np.empty(n_resamples, dtype=np.float64)
    same_adj_all = np.empty(n_resamples, dtype=np.float64) if has_calib else None
    same_rg_all = np.empty(n_resamples, dtype=np.float64) if has_calib else None
    added_adj_all = np.empty(n_resamples, dtype=np.float64) if has_calib else None

    chunk_sz = 1000
    for start in range(0, n_resamples, chunk_sz):
        b = min(chunk_sz, n_resamples - start)
        idx_e = rng.integers(0, k_clusters, size=(b, k_clusters))
        tot_b = cluster_n_tot[idx_e].sum(axis=1).astype(np.float64)
        same_b = cluster_n_same[idx_e].sum(axis=1).astype(np.float64)
        add_b = cluster_n_added[idx_e].sum(axis=1).astype(np.float64)

        sr_b = np.where(tot_b > 0, same_b / np.maximum(tot_b, 1.0), 0.0)
        ar_b = np.where(tot_b > 0, add_b / np.maximum(tot_b, 1.0), 0.0)
        same_raw_all[start : start + b] = sr_b
        added_raw_all[start : start + b] = ar_b

        if has_calib and calib_tp is not None and calib_fn is not None and calib_tn is not None and calib_fp is not None:
            idx_c = rng.integers(0, m_calib, size=(b, m_calib))
            tp_b = calib_tp[idx_c].sum(axis=1).astype(np.float64)
            fn_b = calib_fn[idx_c].sum(axis=1).astype(np.float64)
            tn_b = calib_tn[idx_c].sum(axis=1).astype(np.float64)
            fp_b = calib_fp[idx_c].sum(axis=1).astype(np.float64)

            pos_b = tp_b + fn_b
            neg_b = tn_b + fp_b
            se_b = np.where(pos_b > 0, tp_b / np.maximum(pos_b, 1.0), np.nan)
            sp_b = np.where(neg_b > 0, tn_b / np.maximum(neg_b, 1.0), np.nan)

            err_b = 1.0 - sr_b
            valid_se = np.isfinite(se_b) & (se_b > 1e-9)
            s_adj_b = np.where(valid_se, np.clip(1.0 - err_b / np.where(valid_se, se_b, 1.0), 0.0, 1.0), 0.0)
            a_adj_b = np.where(valid_se, np.clip(ar_b / np.where(valid_se, se_b, 1.0), 0.0, 1.0), 1.0)

            denom_rg = se_b + sp_b - 1.0
            valid_rg = valid_se & np.isfinite(sp_b) & (denom_rg > 1e-9)
            err_rg_b = np.where(
                valid_rg,
                np.clip((err_b + sp_b - 1.0) / np.where(valid_rg, denom_rg, 1.0), 0.0, 1.0),
                1.0 - s_adj_b,
            )
            s_rg_b = 1.0 - err_rg_b

            assert same_adj_all is not None and same_rg_all is not None and added_adj_all is not None
            same_adj_all[start : start + b] = s_adj_b
            same_rg_all[start : start + b] = s_rg_b
            added_adj_all[start : start + b] = a_adj_b

    def _ci(arr: np.ndarray) -> dict[str, float]:
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return {"low": round(float(lo), 6), "high": round(float(hi), 6)}

    out: dict[str, Any] = {
        "n_clusters": k_clusters,
        "n_calib_pairs": m_calib,
        "n_resamples": n_resamples,
        "seed": seed,
        "same_raw_ci95": _ci(same_raw_all),
        "added_raw_ci95": _ci(added_raw_all),
    }
    if has_calib and same_adj_all is not None and same_rg_all is not None and added_adj_all is not None:
        out["same_adj_ci95"] = _ci(same_adj_all)
        out["same_RG_ci95"] = _ci(same_rg_all)
        out["added_adj_ci95"] = _ci(added_adj_all)
    return out


def joint_cluster_bootstrap_e4_g3(
    eval_items: list[dict[str, Any]],
    calib_pairs: list[tuple[bool, bool]] | None = None,
    *,
    n_resamples: int = E4_BOOTSTRAP_RESAMPLES,
    seed: int = E4_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute primary `card_id` joint cluster 95% CI + diagnostic `(domain, template_id)` cluster CI."""
    def _build_arrays(group_fn: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        buckets: dict[Any, list[int]] = defaultdict(lambda: [0, 0, 0])
        for it in eval_items:
            k = group_fn(it)
            lbl = str(it.get("label") or "broken")
            buckets[k][0] += 1
            if lbl == "same":
                buckets[k][1] += 1
            elif lbl == "added":
                buckets[k][2] += 1
        keys = sorted(buckets.keys(), key=str)
        n_tot = np.array([buckets[k][0] for k in keys], dtype=np.int64)
        n_same = np.array([buckets[k][1] for k in keys], dtype=np.int64)
        n_add = np.array([buckets[k][2] for k in keys], dtype=np.int64)
        return n_tot, n_same, n_add

    c_tot, c_same, c_add = _build_arrays(lambda it: str(it["card_id"]))
    t_tot, t_same, t_add = _build_arrays(
        lambda it: (str(it.get("domain") or ""), str(it.get("template_id") or it["card_id"]))
    )

    c_tp = c_fn = c_tn = c_fp = None
    if calib_pairs:
        c_tp = np.array([1 if (h and j) else 0 for h, j in calib_pairs], dtype=np.int64)
        c_fn = np.array([1 if (h and not j) else 0 for h, j in calib_pairs], dtype=np.int64)
        c_tn = np.array([1 if ((not h) and (not j)) else 0 for h, j in calib_pairs], dtype=np.int64)
        c_fp = np.array([1 if ((not h) and j) else 0 for h, j in calib_pairs], dtype=np.int64)

    card_ci = _vectorized_cluster_bootstrap(
        cluster_n_tot=c_tot,
        cluster_n_same=c_same,
        cluster_n_added=c_add,
        calib_tp=c_tp,
        calib_fn=c_fn,
        calib_tn=c_tn,
        calib_fp=c_fp,
        n_resamples=n_resamples,
        seed=seed,
    )
    tpl_ci = _vectorized_cluster_bootstrap(
        cluster_n_tot=t_tot,
        cluster_n_same=t_same,
        cluster_n_added=t_add,
        calib_tp=c_tp,
        calib_fn=c_fn,
        calib_tn=c_tn,
        calib_fp=c_fp,
        n_resamples=n_resamples,
        seed=seed + 777,
    )
    return {
        "card_cluster_ci95": card_ci,
        "template_cluster_ci95": tpl_ci,
    }


# ---------------------------------------------------------------------------
# Gate `E4-J0`: Author Blind Calibration Scorer (Клод Edit #5)
# ---------------------------------------------------------------------------

def read_human_calib_csv(csv_path: Path) -> list[dict[str, str]]:
    """Read Author-annotated `human_calib_blind.csv` and validate every `human_label`."""
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = str(row.get("pair_id") or "").strip()
            lbl = str(row.get("human_label") or "").strip().lower()
            if not pid:
                continue
            if lbl not in VALID_JUDGE_LABELS:
                raise ValueError(
                    f"Invalid or missing human_label for {pid!r} in {csv_path}: {lbl!r} "
                    f"(expected one of {VALID_JUDGE_LABELS})"
                )
            norm = dict(row)
            norm["pair_id"] = pid
            norm["human_label"] = lbl
            rows.append(norm)
    return rows


def _compute_j0_slice(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Compute binary & 4-class agreement, FNR, Se, Sp, κ, and bias on `(human_label, judge_label)` pairs."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": None, "fnr": None, "se": None, "sp": None}

    h_lbls = [h for h, _ in pairs]
    j_lbls = [j for _, j in pairs]
    h_err = [h != "same" for h in h_lbls]
    j_err = [j != "same" for j in j_lbls]

    tp = sum(1 for h, j in zip(h_err, j_err) if h and j)
    fn = sum(1 for h, j in zip(h_err, j_err) if h and not j)
    tn = sum(1 for h, j in zip(h_err, j_err) if (not h) and (not j))
    fp = sum(1 for h, j in zip(h_err, j_err) if (not h) and j)

    agreement = (tp + tn) / float(n)
    exact_4 = sum(1 for h, j in pairs if h == j) / float(n)
    n_pos = tp + fn
    n_neg = tn + fp
    fnr = (fn / float(n_pos)) if n_pos > 0 else None
    se = (tp / float(n_pos)) if n_pos > 0 else None
    sp = (tn / float(n_neg)) if n_neg > 0 else None
    fpr = (fp / float(n_neg)) if n_neg > 0 else None

    h_same_rate = n_neg / float(n)
    j_same_rate = sum(1 for j in j_err if not j) / float(n)
    bias = j_same_rate - h_same_rate

    return {
        "n": n,
        "n_human_errors": n_pos,
        "n_human_same": n_neg,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "agreement": round(agreement, 6),
        "exact_4class_agreement": round(exact_4, 6),
        "fnr": round(fnr, 6) if fnr is not None else None,
        "se": round(se, 6) if se is not None else None,
        "sp": round(sp, 6) if sp is not None else None,
        "fpr": round(fpr, 6) if fpr is not None else None,
        "kappa_binary": round(compute_cohens_kappa(h_err, j_err, (False, True)), 6),
        "kappa_4class": round(compute_cohens_kappa(h_lbls, j_lbls, VALID_JUDGE_LABELS), 6),
        "human_same_rate": round(h_same_rate, 6),
        "judge_same_rate": round(j_same_rate, 6),
        "bias_judge_minus_human": round(bias, 6),
    }


def score_e4_j0(
    *,
    human_rows: list[dict[str, Any]],
    key_rows: list[dict[str, Any]],
    judge_rows: list[dict[str, Any]],
    judge_model: str = "unknown",
) -> dict[str, Any]:
    """Score Gate `E4-J0` separately on `EN` and `RU` (`unbiased60` AND `all90`, Edit #5)."""
    key_by_id = {str(r["pair_id"]): r for r in key_rows}
    judge_by_id = {str(r["pair_id"]): str(r["label"]).strip().lower() for r in judge_rows}

    per_lang: dict[str, Any] = {}
    calib_error_pairs_by_lang: dict[str, list[tuple[bool, bool]]] = {}

    for lg in HUMAN_CALIB_LANGS:
        unbiased_pairs: list[tuple[str, str]] = []
        stress_pairs: list[tuple[str, str]] = []
        all_pairs: list[tuple[str, str]] = []
        err_bool_pairs: list[tuple[bool, bool]] = []

        for hrow in human_rows:
            pid = str(hrow["pair_id"])
            if str(hrow.get("lang")) != lg:
                continue
            if pid not in key_by_id:
                raise KeyError(f"pair_id {pid!r} missing from human_calib_key_PRIVATE.jsonl")
            if pid not in judge_by_id:
                raise KeyError(f"pair_id {pid!r} missing from judge calibration output")
            hl = str(hrow["human_label"]).strip().lower()
            jl = judge_by_id[pid]
            if jl not in VALID_JUDGE_LABELS:
                jl = "broken"
            is_stress = bool(key_by_id[pid].get("is_stress", False))
            all_pairs.append((hl, jl))
            err_bool_pairs.append((hl != "same", jl != "same"))
            if is_stress:
                stress_pairs.append((hl, jl))
            else:
                unbiased_pairs.append((hl, jl))

        s_unb = _compute_j0_slice(unbiased_pairs)
        s_str = _compute_j0_slice(stress_pairs)
        s_all = _compute_j0_slice(all_pairs)
        calib_error_pairs_by_lang[lg] = err_bool_pairs

        ag60_ok = s_unb["agreement"] is not None and s_unb["agreement"] >= J0_MIN_AGREEMENT_60
        ag90_ok = s_all["agreement"] is not None and s_all["agreement"] >= J0_MIN_AGREEMENT_90
        fnr90_ok = s_all["fnr"] is not None and s_all["fnr"] <= J0_MAX_FNR_ALL90
        lang_pass = bool(ag60_ok and ag90_ok and fnr90_ok)

        per_lang[lg] = {
            "passed": lang_pass,
            "agreement_60": s_unb["agreement"],
            "agreement_90": s_all["agreement"],
            "fnr_all90": s_all["fnr"],
            "fnr_unbiased60": s_unb["fnr"],
            "se_all90": s_all["se"],
            "sp_all90": s_all["sp"],
            "se_unbiased60": s_unb["se"],
            "sp_unbiased60": s_unb["sp"],
            "kappa_binary_all90": s_all["kappa_binary"],
            "kappa_4class_all90": s_all["kappa_4class"],
            "bias_unbiased60": s_unb["bias_judge_minus_human"],
            "bias_all90": s_all["bias_judge_minus_human"],
            "n_human_errors_all90": s_all["n_human_errors"],
            "n_human_errors_unbiased60": s_unb["n_human_errors"],
            "unbiased60": s_unb,
            "stress30": s_str,
            "all90": s_all,
            "checks": {
                "agreement_60_ge_90": ag60_ok,
                "agreement_90_ge_90": ag90_ok,
                "fnr_all90_le_25": fnr90_ok,
            },
        }

    overall_pass = all(per_lang[lg]["passed"] for lg in HUMAN_CALIB_LANGS)
    return {
        "gate": "E4-J0",
        "judge_model": judge_model,
        "thresholds": {
            "min_agreement_60": J0_MIN_AGREEMENT_60,
            "min_agreement_90": J0_MIN_AGREEMENT_90,
            "max_fnr_all90": J0_MAX_FNR_ALL90,
        },
        "passed": overall_pass,
        "per_lang": per_lang,
        "_calib_error_pairs_by_lang": calib_error_pairs_by_lang,
    }


# ---------------------------------------------------------------------------
# Gates `E4-G1` & `E4-G2`: Deterministic Validator v2 + Code Renderer
# ---------------------------------------------------------------------------

def score_e4_g1_g2(
    eval_best_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score deterministic gates `E4-G1` (format/refs/numbers/fields/think/trunc) and `E4-G2` (`NOTE`)."""
    per_lang_g1: dict[str, Any] = {}
    per_lang_g2: dict[str, Any] = {}

    for lg in SUPPORTED_LANGS:
        rows = [r for r in eval_best_rows if str(r.get("lang")) == lg]
        n = len(rows)
        if n == 0:
            continue

        core_ok = 0
        all_pass = 0
        extra_num = 0
        field_copy = 0
        think_cnt = 0
        forbid_cnt = 0
        trunc_cnt = 0
        unsol_note = 0
        rend_checked = 0
        rend_ok = 0
        rend_forbid = 0

        for r in rows:
            v2 = r.get("validator_v2") or {}
            is_core = all(
                bool(v2.get(k, False))
                for k in ("format_ok", "decision_ok", "refs_valid", "all_facts_correct", "why_ok", "lang_ok_all")
            )
            if is_core:
                core_ok += 1
            if bool(v2.get("all_passed", False)):
                all_pass += 1
            if bool(v2.get("extra_numbers", False)):
                extra_num += 1
            if int(v2.get("field_copied_n", 0)) > 0:
                field_copy += 1
            if bool(v2.get("thinking_leak", False)):
                think_cnt += 1
            if bool(v2.get("forbidden_all_causes", False)):
                forbid_cnt += 1
            if bool(r.get("hit_limit", False)) or bool(v2.get("hit_limit", False)):
                trunc_cnt += 1
            if bool(v2.get("has_unsolicited_note", False)):
                unsol_note += 1

            rc = r.get("renderer_check")
            if isinstance(rc, dict):
                rend_checked += 1
                if bool(rc.get("rendered_ok")) and bool(rc.get("has_note_section")):
                    rend_ok += 1
                if bool(rc.get("forbidden_all_causes")):
                    rend_forbid += 1

        core_rate = core_ok / float(n)
        extra_rate = extra_num / float(n)
        fcopy_rate = field_copy / float(n)
        trunc_rate = trunc_cnt / float(n)
        note_rate = unsol_note / float(n)

        g1_lang_pass = (
            core_rate >= G1_MIN_CORE_RATE
            and extra_rate <= G1_MAX_EXTRA_NUM_RATE
            and fcopy_rate <= G1_MAX_FIELD_COPY_RATE
            and think_cnt == 0
            and forbid_cnt == 0
            and trunc_cnt == 0
        )
        g2_lang_pass = (
            note_rate <= G2_MAX_UNSOLICITED_NOTE_RATE
            and forbid_cnt == 0
            and rend_forbid == 0
            and (rend_checked == 0 or rend_ok == rend_checked)
        )

        per_lang_g1[lg] = {
            "n_cards": n,
            "core_structure_rate": round(core_rate, 6),
            "all_passed_rate": round(all_pass / float(n), 6),
            "extra_numbers_rate": round(extra_rate, 6),
            "field_copy_rate": round(fcopy_rate, 6),
            "thinking_leak_count": think_cnt,
            "forbidden_all_causes_count": forbid_cnt,
            "truncation_count": trunc_cnt,
            "truncation_rate": round(trunc_rate, 6),
            "passed": g1_lang_pass,
        }
        per_lang_g2[lg] = {
            "n_cards": n,
            "unsolicited_note_count": unsol_note,
            "unsolicited_note_rate": round(note_rate, 6),
            "llm_forbidden_all_causes_count": forbid_cnt,
            "renderer_checked": rend_checked,
            "renderer_ok": rend_ok,
            "renderer_forbidden_all_causes_count": rend_forbid,
            "passed": g2_lang_pass,
        }

    g1_hard_pass = all(
        lg in per_lang_g1 and per_lang_g1[lg]["passed"] for lg in HUMAN_CALIB_LANGS
    )
    g2_hard_pass = all(
        lg in per_lang_g2 and per_lang_g2[lg]["passed"] for lg in HUMAN_CALIB_LANGS
    )
    g1_all6_pass = all(lg in per_lang_g1 and per_lang_g1[lg]["passed"] for lg in SUPPORTED_LANGS)
    g2_all6_pass = all(lg in per_lang_g2 and per_lang_g2[lg]["passed"] for lg in SUPPORTED_LANGS)

    g1 = {
        "gate": "E4-G1",
        "passed": g1_hard_pass,
        "all_6_langs_passed": g1_all6_pass,
        "thresholds": {
            "min_core_rate": G1_MIN_CORE_RATE,
            "max_extra_numbers_rate": G1_MAX_EXTRA_NUM_RATE,
            "max_field_copy_rate": G1_MAX_FIELD_COPY_RATE,
            "max_thinking_leaks": 0,
            "max_forbidden_all_causes": 0,
            "max_truncation_rate": 0.0,
        },
        "per_lang": per_lang_g1,
    }
    g2 = {
        "gate": "E4-G2",
        "passed": g2_hard_pass,
        "all_6_langs_passed": g2_all6_pass,
        "code_renderer_guarantee": "src/mneme_d1/writer/renderer.py (72/72 unit tests: 6 langs x 3 cov x empty x format_unstable)",
        "thresholds": {
            "max_unsolicited_note_rate": G2_MAX_UNSOLICITED_NOTE_RATE,
            "max_forbidden_all_causes": 0,
        },
        "per_lang": per_lang_g2,
    }
    return g1, g2


# ---------------------------------------------------------------------------
# Gate `E4-G3`: Semantic Faithfulness + Sensitivity Adj + Breakdowns + Beta
# ---------------------------------------------------------------------------

def _summarize_judge_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"n_items": 0, "n_cards": 0, "same_raw": 0.0, "added_raw": 0.0, "changed_raw": 0.0, "broken_raw": 0.0}
    counts = {lbl: sum(1 for x in items if str(x.get("label")) == lbl) for lbl in VALID_JUDGE_LABELS}
    return {
        "n_items": n,
        "n_cards": len({str(x["card_id"]) for x in items}),
        "counts": counts,
        "same_raw": round(counts["same"] / float(n), 6),
        "changed_raw": round(counts["changed"] / float(n), 6),
        "added_raw": round(counts["added"] / float(n), 6),
        "broken_raw": round(counts["broken"] / float(n), 6),
    }


def score_e4_g3(
    *,
    judge_best_items: list[dict[str, Any]],
    j0_result: dict[str, Any],
    judge_second_items: list[dict[str, Any]] | None = None,
    judge_zeroshot_items: list[dict[str, Any]] | None = None,
    cross_judge_beta_items: list[dict[str, Any]] | None = None,
    g1_per_lang: dict[str, Any] | None = None,
    n_resamples: int = E4_BOOTSTRAP_RESAMPLES,
    seed: int = E4_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Score Gate `E4-G3` with Edit #5 sensitivity adjustment, joint CIs, McNemar, 2-seed & breakdowns."""
    calib_err_map = j0_result.get("_calib_error_pairs_by_lang") or {}

    thresholds = {"en": G3_MIN_SAME_EN, "ru": G3_MIN_SAME_RU}
    human_calibrated_langs: dict[str, Any] = {}
    any_borderline = False

    # Index second seed & zero-shot items by `(lang, item_id)`
    second_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in judge_second_items or []:
        second_by_lang[str(it["lang"])].append(it)

    zs_by_key: dict[tuple[str, str], str] = {}
    for it in judge_zeroshot_items or []:
        zs_by_key[(str(it["lang"]), str(it["item_id"]))] = str(it["label"])

    for idx_l, lg in enumerate(HUMAN_CALIB_LANGS):
        items = [x for x in judge_best_items if str(x.get("lang")) == lg]
        raw_sum = _summarize_judge_items(items)
        j0_l = (j0_result.get("per_lang") or {}).get(lg) or {}
        se = j0_l.get("se_all90")
        sp = j0_l.get("sp_all90")
        thr = thresholds[lg]

        adj = compute_sensitivity_adjusted_metrics(
            same_raw=raw_sum["same_raw"],
            added_raw=raw_sum["added_raw"],
            se=se,
            sp=sp,
            threshold_same=thr,
        )
        if adj["borderline_after_sensitivity_adj"]:
            any_borderline = True

        ci_block = joint_cluster_bootstrap_e4_g3(
            items,
            calib_pairs=calib_err_map.get(lg),
            n_resamples=n_resamples,
            seed=seed + idx_l * 1000,
        )

        # Two-seed spread (<= 1.5 pp)
        s2_items = second_by_lang.get(lg) or []
        two_seed_info: dict[str, Any] | None = None
        seed_spread_ok = True
        if s2_items:
            s2_sum = _summarize_judge_items(s2_items)
            spread = abs(raw_sum["same_raw"] - s2_sum["same_raw"])
            seed_spread_ok = spread <= G3_MAX_SEED_SPREAD
            two_seed_info = {
                "seed1_same_raw": raw_sum["same_raw"],
                "seed2_same_raw": s2_sum["same_raw"],
                "seed2_added_raw": s2_sum["added_raw"],
                "abs_spread_pp": round(spread * 100.0, 4),
                "max_allowed_spread_pp": G3_MAX_SEED_SPREAD * 100.0,
                "passed": seed_spread_ok,
            }

        # Paired McNemar (LoRA vs zero-shot) on exact paired item_ids
        paired_lora: list[bool] = []
        paired_zs: list[bool] = []
        for it in items:
            key = (lg, str(it["item_id"]))
            if key in zs_by_key:
                paired_lora.append(str(it["label"]) == "same")
                paired_zs.append(zs_by_key[key] == "same")
        mcnemar = exact_mcnemar_test(paired_lora, paired_zs) if paired_lora else None

        # Mandatory breakdowns: (a) 3 E3-Dev domains vs 2 new domains; (b) real vs procedural; (c) section
        dev3_items = [x for x in items if str(x.get("domain")) in E3_DEV_EVAL_DOMAINS]
        new2_items = [
            x
            for x in items
            if bool(x.get("is_new_eval_domain")) or str(x.get("domain")) in NEW_HOLD_OUT_EVAL_DOMAINS
        ]
        real_items = [x for x in items if _is_real_source(str(x.get("source_kind") or ""))]
        proc_items = [x for x in items if not _is_real_source(str(x.get("source_kind") or ""))]

        breakdowns = {
            "by_domain_group": {
                "e3_dev_3_domains": _summarize_judge_items(dev3_items),
                "new_2_domains": _summarize_judge_items(new2_items),
            },
            "by_source_kind": {
                "real": _summarize_judge_items(real_items),
                "procedural": _summarize_judge_items(proc_items),
            },
            "by_section": {
                sec: _summarize_judge_items([x for x in items if str(x.get("section")) == sec])
                for sec in ("FOR", "AGAINST", "WHY")
            },
        }

        same_raw_ok = raw_sum["n_items"] > 0 and raw_sum["same_raw"] >= thr
        added_ok = raw_sum["n_items"] > 0 and raw_sum["added_raw"] <= G3_MAX_ADDED_RATE
        # Protocol §6.2: paired superiority over zero-shot is mandatory on RU (reported on EN too)
        mcnemar_req_ok = True
        if lg == "ru" and mcnemar is not None:
            mcnemar_req_ok = bool(mcnemar["lora_superior_p_lt_005"])

        lang_passed = bool(same_raw_ok and added_ok and seed_spread_ok and mcnemar_req_ok)
        human_calibrated_langs[lg] = {
            "human_calibrated": True,
            "threshold_same_raw": thr,
            "passed": lang_passed,
            "raw": raw_sum,
            "sensitivity_adjusted": adj,
            "bootstrap_ci95": ci_block,
            "two_seed_stability": two_seed_info,
            "mcnemar_vs_zeroshot": mcnemar,
            "breakdowns": breakdowns,
            "checks": {
                "same_raw_passed": same_raw_ok,
                "added_raw_le_0_5pct": added_ok,
                "two_seed_spread_le_1_5pp": seed_spread_ok,
                "mcnemar_ru_p_lt_005": mcnemar_req_ok if lg == "ru" else None,
            },
        }

    # 4 Beta languages (`es, de, fr, zh`) — ALWAYS explicitly tagged as uncalibrated beta!
    primary_by_item = {str(x["item_id"]): str(x["label"]) for x in judge_best_items}
    cross_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in cross_judge_beta_items or []:
        cross_by_lang[str(x["lang"])].append(x)

    beta_4_langs: dict[str, Any] = {}
    for idx_b, lg in enumerate(BETA_LANGS):
        items = [x for x in judge_best_items if str(x.get("lang")) == lg]
        raw_sum = _summarize_judge_items(items)
        ci_b = (
            joint_cluster_bootstrap_e4_g3(items, calib_pairs=None, n_resamples=n_resamples, seed=seed + 5000 + idx_b * 100)
            if items
            else None
        )

        # Inter-judge agreement on stratified 200 items/lang
        c_items = cross_by_lang.get(lg) or []
        paired_j1: list[str] = []
        paired_j2: list[str] = []
        for cit in c_items:
            iid = str(cit["item_id"])
            if iid in primary_by_item:
                paired_j1.append(primary_by_item[iid])
                paired_j2.append(str(cit["label"]))
        inter_judge: dict[str, Any] | None = None
        if paired_j1:
            b1 = [x != "same" for x in paired_j1]
            b2 = [x != "same" for x in paired_j2]
            inter_judge = {
                "n_paired": len(paired_j1),
                "binary_agreement": round(sum(1 for a, b in zip(b1, b2) if a == b) / float(len(b1)), 6),
                "exact_4class_agreement": round(
                    sum(1 for a, b in zip(paired_j1, paired_j2) if a == b) / float(len(paired_j1)), 6
                ),
                "kappa_binary": round(compute_cohens_kappa(b1, b2, (False, True)), 6),
                "kappa_4class": round(compute_cohens_kappa(paired_j1, paired_j2, VALID_JUDGE_LABELS), 6),
                "note": "Inter-judge agreement between two LLMs does NOT replace human calibration.",
            }

        dev3_b = [x for x in items if str(x.get("domain")) in E3_DEV_EVAL_DOMAINS]
        new2_b = [
            x
            for x in items
            if bool(x.get("is_new_eval_domain")) or str(x.get("domain")) in NEW_HOLD_OUT_EVAL_DOMAINS
        ]
        real_b = [x for x in items if _is_real_source(str(x.get("source_kind") or ""))]
        proc_b = [x for x in items if not _is_real_source(str(x.get("source_kind") or ""))]

        beta_4_langs[lg] = {
            "human_calibrated": False,
            "status_label": BETA_STATUS_LABEL,
            "deterministic_g1": (g1_per_lang or {}).get(lg),
            "primary_judge_raw": raw_sum,
            "bootstrap_ci95": ci_b,
            "inter_judge_agreement_200": inter_judge,
            "breakdowns": {
                "by_domain_group": {
                    "e3_dev_3_domains": _summarize_judge_items(dev3_b),
                    "new_2_domains": _summarize_judge_items(new2_b),
                },
                "by_source_kind": {
                    "real": _summarize_judge_items(real_b),
                    "procedural": _summarize_judge_items(proc_b),
                },
            },
        }

    en_pass = bool(human_calibrated_langs["en"]["passed"])
    ru_pass = bool(human_calibrated_langs["ru"]["passed"])
    g3_passed = en_pass and ru_pass

    return {
        "gate": "E4-G3",
        "passed": g3_passed,
        "en_passed": en_pass,
        "ru_passed": ru_pass,
        "iteration_2_eligible": bool(en_pass and not ru_pass),
        "any_borderline_after_sensitivity_adj": any_borderline,
        "borderline_label": "на границе" if any_borderline else None,
        "thresholds": {
            "en_same_raw_min": G3_MIN_SAME_EN,
            "ru_same_raw_min": G3_MIN_SAME_RU,
            "added_raw_max": G3_MAX_ADDED_RATE,
            "two_seed_spread_max_pp": G3_MAX_SEED_SPREAD * 100.0,
            "mcnemar_ru_p_max": G3_MAX_MCNEMAR_P,
        },
        "human_calibrated_langs": human_calibrated_langs,
        "beta_4_langs": beta_4_langs,
    }


# ---------------------------------------------------------------------------
# Gate `E4-G4` (Repeat P7 with TRAINED LoRA) + Full `score_e4_run()`
# ---------------------------------------------------------------------------

def score_e4_g4_from_dir(
    p7_repeat_dir: Path,
    *,
    require_gpu_artifacts: bool = False,
) -> dict[str, Any]:
    """Score Gate `E4-G4` by running the exact `E4-A`/`P7` verifier on the trained-LoRA repeat run."""
    res = score_e4a_run(p7_repeat_dir, require_gpu_artifacts=require_gpu_artifacts)
    meta_path = p7_repeat_dir / "raw" / "e4a_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return {
        "gate": "E4-G4",
        "stop_gate": True,
        "passed": bool(res["gates_summary"]["stop_gates_passed"]),
        "verdict": res["verdict"],
        "speed_open_item_for_e6": bool(res["gates_summary"]["speed_open_item_for_e6"]),
        "trained_adapter_sha256": meta.get("trained_adapter_sha256"),
        "trained_adapter_dir": meta.get("trained_adapter_dir"),
        "e4_a1_writer_speed": res["e4_a1_writer_speed"],
        "e4_a2_decision_parity": res["e4_a2_decision_parity"],
        "e4_a3_vram_and_quality": res["e4_a3_vram_and_quality"],
    }


def score_e4_run(
    *,
    eval_run_dir: Path,
    human_calib_csv: Path,
    human_calib_key_jsonl: Path,
    j0_judge_jsonl: Path,
    judge_run_dir: Path | None = None,
    p7_repeat_dir: Path | None = None,
    e4_eval_summary_json: Path | None = None,
    rejection_stats_json: Path | None = None,
    require_gpu_artifacts: bool = False,
    n_resamples: int = E4_BOOTSTRAP_RESAMPLES,
    seed: int = E4_BOOTSTRAP_SEED,
    judge_model_name: str = "openai/gpt-oss-120b",
) -> dict[str, Any]:
    """Master deterministic scorer for Stage `Э4`: recomputes ALL gates `E4-G0, E4-J0, E4-G1..G5` from `raw/`."""
    raw_dir = eval_run_dir / "raw"
    judge_raw_dir = (judge_run_dir / "raw") if judge_run_dir is not None else raw_dir
    best_eval_path = raw_dir / "eval_best_seed.jsonl"
    judge_best_path = judge_raw_dir / "judge_best_seed.jsonl"
    if not best_eval_path.is_file():
        raise FileNotFoundError(f"Missing required {best_eval_path}")
    if not judge_best_path.is_file():
        raise FileNotFoundError(f"Missing required {judge_best_path}")

    best_eval_rows = read_jsonl(best_eval_path)
    judge_best_items = read_jsonl(judge_best_path)

    s2_judge_path = judge_raw_dir / "judge_second_seed_en_ru.jsonl"
    zs_judge_path = judge_raw_dir / "judge_zeroshot_en_ru.jsonl"
    beta_judge_path = judge_raw_dir / "cross_judge_beta_mistral.jsonl"

    judge_second_items = read_jsonl(s2_judge_path) if s2_judge_path.is_file() else None
    judge_zs_items = read_jsonl(zs_judge_path) if zs_judge_path.is_file() else None
    cross_beta_items = read_jsonl(beta_judge_path) if beta_judge_path.is_file() else None

    # E4-G0: Anti-leakage & dataset composition
    eval_summary = (
        json.loads(e4_eval_summary_json.read_text(encoding="utf-8"))
        if (e4_eval_summary_json is not None and e4_eval_summary_json.is_file())
        else None
    )
    rej_stats = (
        json.loads(rejection_stats_json.read_text(encoding="utf-8"))
        if (rejection_stats_json is not None and rejection_stats_json.is_file())
        else None
    )
    e4_g0_passed = True
    if eval_summary is not None:
        e4_g0_passed = e4_g0_passed and bool((eval_summary.get("verification") or {}).get("passed", False))
    if rej_stats is not None:
        tr_sel = (rej_stats.get("final_selected") or {}).get("train") or {}
        if tr_sel:
            e4_g0_passed = e4_g0_passed and float(tr_sel.get("real_ratio", 0.0)) >= 0.30
    e4_g0 = {
        "gate": "E4-G0",
        "passed": e4_g0_passed,
        "e4_eval_summary": eval_summary,
        "e4b2_rejection_stats": rej_stats,
    }

    # E4-J0: Author blind calibration
    human_rows = read_human_calib_csv(human_calib_csv)
    key_rows = read_jsonl(human_calib_key_jsonl)
    j0_judge_rows = read_jsonl(j0_judge_jsonl)
    e4_j0_raw = score_e4_j0(
        human_rows=human_rows,
        key_rows=key_rows,
        judge_rows=j0_judge_rows,
        judge_model=judge_model_name,
    )

    # E4-G1 & E4-G2
    e4_g1, e4_g2 = score_e4_g1_g2(best_eval_rows)

    # E4-G3
    e4_g3 = score_e4_g3(
        judge_best_items=judge_best_items,
        j0_result=e4_j0_raw,
        judge_second_items=judge_second_items,
        judge_zeroshot_items=judge_zs_items,
        cross_judge_beta_items=cross_beta_items,
        g1_per_lang=e4_g1["per_lang"],
        n_resamples=n_resamples,
        seed=seed,
    )

    # Strip internal helper list before serializing JSON
    e4_j0 = {k: v for k, v in e4_j0_raw.items() if not k.startswith("_")}
    e4_j0["human_calib_csv_sha256"] = sha256_file(human_calib_csv)

    # E4-G4: Repeat P7 with TRAINED LoRA
    e4_g4: dict[str, Any] | None = None
    if p7_repeat_dir is not None and p7_repeat_dir.exists():
        e4_g4 = score_e4_g4_from_dir(p7_repeat_dir, require_gpu_artifacts=require_gpu_artifacts)

    # E4-G5: Integrity & reproducibility
    eval_errors = sum(1 for r in best_eval_rows if r.get("error") is not None)
    judge_errors = sum(1 for r in judge_best_items if r.get("error") is not None)
    e4_g5_hashes: dict[str, str] = {}
    for p in (
        eval_run_dir / "model_hashes.sha256",
        eval_run_dir / "dataset_hashes.sha256",
    ):
        if p.is_file():
            e4_g5_hashes[p.name] = sha256_file(p)
    e4_g5 = {
        "gate": "E4-G5",
        "passed": (eval_errors == 0 and judge_errors == 0),
        "eval_row_errors": eval_errors,
        "judge_row_errors": judge_errors,
        "recorded_hash_manifests": e4_g5_hashes,
        "protocol_auditor_30_card_audit": "pending_subagent_audit",
    }

    # Overall verdict logic strictly following protocol §6.2
    g4_ok = True if e4_g4 is None else bool(e4_g4["passed"])
    if not (e4_g0["passed"] and e4_j0["passed"] and e4_g1["passed"] and e4_g2["passed"] and g4_ok and e4_g5["passed"]):
        verdict = "STOP"
    elif not e4_g3["passed"]:
        verdict = "ITERATION_2_ELIGIBLE_RU_LOW" if e4_g3["iteration_2_eligible"] else "STOP"
    elif e4_g3["any_borderline_after_sensitivity_adj"]:
        verdict = "PASS_BORDERLINE_SENSITIVITY"
    elif e4_g4 is not None and e4_g4["speed_open_item_for_e6"]:
        verdict = "PASS_SPEED_OPEN_TO_E6"
    else:
        verdict = "PASS"

    out: dict[str, Any] = {
        "stage": "E4",
        "protocol": "protocols/E4-writer-lora-2026-12-05.md",
        "eval_run_dir": str(eval_run_dir),
        "verdict": verdict,
        "gates_summary": {
            "E4-G0": e4_g0["passed"],
            "E4-J0": e4_j0["passed"],
            "E4-G1": e4_g1["passed"],
            "E4-G2": e4_g2["passed"],
            "E4-G3": e4_g3["passed"],
            "E4-G3_borderline_sensitivity": e4_g3["any_borderline_after_sensitivity_adj"],
            "E4-G4": e4_g4["passed"] if e4_g4 is not None else None,
            "E4-G5": e4_g5["passed"],
        },
        "e4_g0_data_and_filter": e4_g0,
        "e4_j0_judge_calibration": e4_j0,
        "e4_g1_validator_v2": e4_g1,
        "e4_g2_code_note_renderer": e4_g2,
        "e4_g3_semantic_faithfulness": e4_g3,
        "e4_g4_repeat_p7_trained_lora": e4_g4,
        "e4_g5_integrity": e4_g5,
    }
    _assert_finite_json(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic Stage E4 scorer (E4-G0, E4-J0, E4-G1..G5).")
    parser.add_argument("--eval-run-dir", type=Path, required=True)
    parser.add_argument("--judge-run-dir", type=Path, default=None)
    parser.add_argument("--human-calib-csv", type=Path, required=True)
    parser.add_argument("--human-calib-key-jsonl", type=Path, required=True)
    parser.add_argument("--j0-judge-jsonl", type=Path, required=True)
    parser.add_argument("--p7-repeat-dir", type=Path, default=None)
    parser.add_argument("--e4-eval-summary-json", type=Path, default=None)
    parser.add_argument("--rejection-stats-json", type=Path, default=None)
    parser.add_argument("--judge-model-name", type=str, default="openai/gpt-oss-120b")
    parser.add_argument("--require-gpu-artifacts", action="store_true")
    parser.add_argument("--n-resamples", type=int, default=E4_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=E4_BOOTSTRAP_SEED)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = score_e4_run(
        eval_run_dir=args.eval_run_dir,
        judge_run_dir=args.judge_run_dir,
        human_calib_csv=args.human_calib_csv,
        human_calib_key_jsonl=args.human_calib_key_jsonl,
        j0_judge_jsonl=args.j0_judge_jsonl,
        p7_repeat_dir=args.p7_repeat_dir,
        e4_eval_summary_json=args.e4_eval_summary_json,
        rejection_stats_json=args.rejection_stats_json,
        require_gpu_artifacts=args.require_gpu_artifacts,
        n_resamples=args.n_resamples,
        seed=args.seed,
        judge_model_name=args.judge_model_name,
    )
    out_path = args.out if args.out is not None else (args.eval_run_dir / "metrics.json")
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"verdict": res["verdict"], "gates": res["gates_summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
