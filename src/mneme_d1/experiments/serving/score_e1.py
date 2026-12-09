"""Deterministic Stage E1 scorer.

Reads ONLY raw JSONL artifacts in `runs/<run>/raw/` (plus oracle `raw/oracle_seq.jsonl`
when evaluating candidate engines) and computes `metrics.json` matching every formula,
gate (G1-G4), switch (S1-S3), diagnostic (E1.6), and winner-selection rule (§5.3) in
`protocols/E1-elephant-launch-2026-12-04.md`.

Usage:
  python -m mneme_d1.experiments.serving.score_e1 --run-dir runs/2026-12-04_E1_flide_inv_a100 \
      --oracle-jsonl runs/2026-12-04_E1_oracle_a100/raw/oracle_seq.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mneme_d1.experiments.serving.schema import entropy_nats, kl_divergence, logit_clipped, read_jsonl

REQUIRED_RUN_FILES = (
    "config.yaml",
    "cmd.txt",
    "env.txt",
    "seed.txt",
    "git_commit.txt",
    "model_hashes.sha256",
    "colab_usage.json",
    "stdout.log",
)


def _percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def _index_answers(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Map (case_id, question_id) -> canonical answer dict."""
    idx: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        cid = row["case_id"]
        for qid, ans in row.get("answers", {}).items():
            idx[(cid, qid)] = ans
    return idx


def compare_distributions(
    ref_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    margin_threshold: float = 0.005,
) -> dict[str, Any]:
    """Compare candidate answers against reference answers (G1 & pairwise fallback)."""
    ref = _index_answers(ref_rows)
    cand = _index_answers(cand_rows)

    common_keys = sorted(set(ref.keys()) & set(cand.keys()))
    missing_in_cand = sorted(set(ref.keys()) - set(cand.keys()))
    if not common_keys:
        raise ValueError("No overlapping (case_id, question_id) pairs between reference and candidate")

    all_abs_diffs: list[float] = []
    by_type_diffs: dict[str, list[float]] = defaultdict(list)
    long_diffs: list[float] = []
    kls: list[float] = []
    score_exp_diffs: list[float] = []

    top1_total = 0
    top1_match = 0
    top1_non_tie_total = 0
    top1_non_tie_match = 0
    tie_cases: list[dict[str, Any]] = []
    non_tie_mismatches: list[dict[str, Any]] = []
    by_type_top1: dict[str, list[int]] = defaultdict(list)

    for key in common_keys:
        cid, qid = key
        r_ans = ref[key]
        c_ans = cand[key]
        qtype = r_ans["type"]
        p_r = r_ans["probs"]
        p_c = c_ans["probs"]
        if set(p_r.keys()) != set(p_c.keys()):
            raise ValueError(f"Option mismatch for {key}: {sorted(p_r)} vs {sorted(p_c)}")

        diffs = [abs(float(p_c[o]) - float(p_r[o])) for o in p_r]
        all_abs_diffs.extend(diffs)
        by_type_diffs[qtype].extend(diffs)
        if cid.startswith("s5_len_"):
            long_diffs.extend(diffs)

        kls.append(kl_divergence(p_r, p_c, eps=1e-7))

        if qtype == "score" and r_ans.get("expected_score") is not None and c_ans.get("expected_score") is not None:
            score_exp_diffs.append(abs(float(c_ans["expected_score"]) - float(r_ans["expected_score"])))

        agree = int(r_ans["argmax"] == c_ans["argmax"])
        top1_total += 1
        top1_match += agree
        by_type_top1[qtype].append(agree)

        margin = float(r_ans["margin"])
        if margin > margin_threshold:
            top1_non_tie_total += 1
            top1_non_tie_match += agree
            if not agree:
                non_tie_mismatches.append({
                    "case_id": cid, "question_id": qid, "margin": margin,
                    "ref_argmax": r_ans["argmax"], "cand_argmax": c_ans["argmax"],
                    "max_diff": max(diffs),
                })
        else:
            tie_cases.append({
                "case_id": cid, "question_id": qid, "margin": margin,
                "agree": bool(agree), "max_diff": max(diffs),
            })

    stats = _percentiles(all_abs_diffs)
    max_diff = float(stats["max"]) if stats["max"] is not None else float("inf")
    non_tie_rate = (top1_non_tie_match / top1_non_tie_total) if top1_non_tie_total else 1.0

    if missing_in_cand:
        g1_status = "FAIL"
    elif max_diff <= 0.001:
        g1_status = "EXACT_MATCH"
    elif max_diff <= 0.005 and non_tie_rate == 1.0:
        g1_status = "ACCEPTED_WITH_NOTE"
    else:
        g1_status = "FAIL"

    return {
        "status": g1_status,
        "passed": g1_status in ("EXACT_MATCH", "ACCEPTED_WITH_NOTE"),
        "n_question_pairs": len(common_keys),
        "n_missing_in_candidate": len(missing_in_cand),
        "max_abs_prob_diff": stats["max"],
        "p99_abs_prob_diff": stats["p99"],
        "mean_abs_prob_diff": stats["mean"],
        "mean_kl_div": float(np.mean(kls)) if kls else None,
        "max_expected_score_diff": float(max(score_exp_diffs)) if score_exp_diffs else None,
        "top1_agreement_rate": top1_match / top1_total if top1_total else None,
        "top1_agreement_non_tie": non_tie_rate,
        "n_non_tie_questions": top1_non_tie_total,
        "n_tie_questions": len(tie_cases),
        "tie_cases": tie_cases,
        "non_tie_mismatches": non_tie_mismatches,
        "long_cases_max_abs_prob_diff": float(max(long_diffs)) if long_diffs else None,
        "by_type": {
            t: {
                "max_abs_prob_diff": float(max(ds)) if ds else None,
                "mean_abs_prob_diff": float(np.mean(ds)) if ds else None,
                "top1_agreement_rate": float(np.mean(by_type_top1[t])) if by_type_top1[t] else None,
            }
            for t, ds in sorted(by_type_diffs.items())
        },
    }


def score_noise_repeat(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """E1.3.1: full range max(p_r) - min(p_r) across 10 interleaved rounds."""
    series: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    rounds_seen: set[int] = set()
    for row in rows:
        rounds_seen.add(int(row["round"]))
        cid = row["case_id"]
        for qid, ans in row.get("answers", {}).items():
            for opt, prob in ans["probs"].items():
                series[(cid, qid, opt)].append(float(prob))

    ranges = [max(vals) - min(vals) for vals in series.values() if len(vals) >= 2]
    stats = _percentiles(ranges)
    return {
        "n_rounds": len(rounds_seen),
        "n_option_series": len(ranges),
        "max_repeat_abs_diff": stats["max"],
        "p99_repeat_abs_diff": stats["p99"],
        "mean_repeat_abs_diff": stats["mean"],
        "passed": (stats["max"] is not None) and (stats["max"] <= 0.001),
    }


def score_noise_batch(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """E1.3.2: max |p_b - p_{batch=1}| across heterogeneous-length batches (1/4/8, 3 seeds)."""
    base: dict[tuple[str, str, str], float] = {}
    batched_diffs: list[float] = []
    by_batch: dict[int, list[float]] = defaultdict(list)
    seeds_seen: set[int] = set()

    for row in rows:
        bs = int(row["batch_size"])
        if bs == 1:
            for qid, ans in row.get("answers", {}).items():
                for opt, prob in ans["probs"].items():
                    base[(row["case_id"], qid, opt)] = float(prob)

    for row in rows:
        bs = int(row["batch_size"])
        if bs == 1:
            continue
        if "perm_seed" in row:
            seeds_seen.add(int(row["perm_seed"]))
        for qid, ans in row.get("answers", {}).items():
            for opt, prob in ans["probs"].items():
                key = (row["case_id"], qid, opt)
                if key not in base:
                    raise ValueError(f"Missing batch=1 reference for {key}")
                d = abs(float(prob) - base[key])
                batched_diffs.append(d)
                by_batch[bs].append(d)

    stats = _percentiles(batched_diffs)
    return {
        "seeds_seen": sorted(seeds_seen),
        "max_batch_abs_diff": stats["max"],
        "p99_batch_abs_diff": stats["p99"],
        "mean_batch_abs_diff": stats["mean"],
        "by_batch_size": {str(bs): _percentiles(ds) for bs, ds in sorted(by_batch.items())},
        "passed": (stats["max"] is not None) and (stats["max"] <= 0.001),
    }


def score_noise_cosmetic(
    base_rows: list[dict[str, Any]],
    cosmetic_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """E1.3.3: cosmetic perturbations split by 4 slices (EN/RU x whitespace/json_key_reorder)."""
    base = _index_answers(base_rows)
    prob_slices: dict[str, list[float]] = defaultdict(list)
    logit_slices: dict[str, list[float]] = defaultdict(list)

    for row in cosmetic_rows:
        parent_id = row["parent_case_id"]
        slice_key = f"{row['lang']}_{row['cosmetic_subtype']}"
        for qid, ans in row.get("answers", {}).items():
            b_ans = base.get((parent_id, qid))
            if b_ans is None:
                raise ValueError(f"Missing parent answer for ({parent_id}, {qid})")
            for opt, p_pert in ans["probs"].items():
                p_base = float(b_ans["probs"][opt])
                prob_slices[slice_key].append(abs(float(p_pert) - p_base))
                logit_slices[slice_key].append(abs(logit_clipped(float(p_pert), 1e-6) - logit_clipped(p_base, 1e-6)))

    return {
        k: {
            "abs_prob_diff": _percentiles(prob_slices[k]),
            "delta_log_odds": _percentiles(logit_slices[k]),
        }
        for k in sorted(prob_slices.keys())
    }


def score_latency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """E1.4: latency percentiles (client_wall_ms & server_forward_ms), ablation batches, VRAM."""
    single_client: dict[str, list[float]] = defaultdict(list)
    single_server: dict[str, list[float]] = defaultdict(list)
    batch_total_ms: dict[str, list[float]] = defaultdict(list)
    batch_per_item_ms: dict[str, list[float]] = defaultdict(list)
    idle_vram: list[float] = []
    peak_vram: list[float] = []

    for row in rows:
        if row.get("warmup", False):
            continue
        if row.get("idle_vram_gib") is not None:
            idle_vram.append(float(row["idle_vram_gib"]))
        if row.get("peak_vram_gib") is not None:
            peak_vram.append(float(row["peak_vram_gib"]))

        mode = row["mode"]
        if mode == "single":
            key = f"len{row['target_state_tokens']}_q{row['n_questions']}"
            single_client[key].append(float(row["client_wall_ms"]))
            if row.get("server_forward_ms") is not None:
                single_server[key].append(float(row["server_forward_ms"]))
        elif mode == "ablation_batch":
            bs = int(row["batch_size"])
            key = f"len{row['target_state_tokens']}_batch{bs}"
            tot = float(row["client_wall_ms"])
            batch_total_ms[key].append(tot)
            batch_per_item_ms[key].append(tot / max(bs, 1))

    single_summary = {
        k: {
            "client_wall_ms": _percentiles(single_client[k]),
            "server_forward_ms": _percentiles(single_server[k]),
        }
        for k in sorted(single_client.keys())
    }
    batch_summary = {
        k: {
            "total_ms": _percentiles(batch_total_ms[k]),
            "per_ablation_ms": _percentiles(batch_per_item_ms[k]),
        }
        for k in sorted(batch_total_ms.keys())
    }

    gate_key = "len2000_q1"
    p50_2000 = single_summary.get(gate_key, {}).get("client_wall_ms", {}).get("p50")
    g3_passed = (p50_2000 is not None) and (p50_2000 <= 250.0)

    return {
        "g3_len2000_q1_p50_ms": p50_2000,
        "g3_passed": g3_passed,
        "single_pass": single_summary,
        "ablation_batches": batch_summary,
        "vram": {
            "idle_vram_gib_max": float(max(idle_vram)) if idle_vram else None,
            "peak_vram_gib_max": float(max(peak_vram)) if peak_vram else None,
        },
    }


def score_multiq(rows: list[dict[str, Any]], margin_threshold: float = 0.002) -> dict[str, Any]:
    """E1.5 (Switch S1): 1 q / req vs 5 q / req interference + exact median speedup_5q."""
    single_ans: dict[tuple[str, str], dict[str, Any]] = {}
    bundled_ans: dict[tuple[str, str], dict[str, Any]] = {}
    single_times: dict[str, list[float]] = defaultdict(list)
    bundled_times: dict[str, float] = {}

    for row in rows:
        cid = row["case_id"]
        mode = row["mode"]
        if mode == "single_q":
            single_times[cid].append(float(row["client_wall_ms"]))
            for qid, ans in row.get("answers", {}).items():
                single_ans[(cid, qid)] = ans
        elif mode == "bundled_5q":
            bundled_times[cid] = float(row["client_wall_ms"])
            for qid, ans in row.get("answers", {}).items():
                bundled_ans[(cid, qid)] = ans

    common = sorted(set(single_ans.keys()) & set(bundled_ans.keys()))
    diffs: list[float] = []
    flips_all = 0
    non_tie_total = 0
    flips_non_tie = 0
    tie_flips: list[dict[str, Any]] = []

    for key in common:
        s = single_ans[key]
        b = bundled_ans[key]
        q_diffs = [abs(float(b["probs"][o]) - float(s["probs"][o])) for o in s["probs"]]
        diffs.extend(q_diffs)
        flipped = s["argmax"] != b["argmax"]
        if flipped:
            flips_all += 1
        margin = float(s["margin"])
        if margin > margin_threshold:
            non_tie_total += 1
            if flipped:
                flips_non_tie += 1
        elif flipped:
            tie_flips.append({"case_id": key[0], "question_id": key[1], "margin": margin, "max_diff": max(q_diffs)})

    speedups: list[float] = []
    for cid, t5 in bundled_times.items():
        if cid in single_times and len(single_times[cid]) == 5 and t5 > 0:
            speedups.append(sum(single_times[cid]) / t5)

    stats = _percentiles(diffs)
    flip_non_tie_rate = (flips_non_tie / non_tie_total) if non_tie_total else 0.0
    s1_passed = (stats["max"] is not None) and (stats["max"] <= 0.001) and (flip_non_tie_rate == 0.0)

    return {
        "n_question_pairs": len(common),
        "max_abs_diff_multiq": stats["max"],
        "p99_abs_diff_multiq": stats["p99"],
        "argmax_flip_rate_all": (flips_all / len(common)) if common else None,
        "argmax_flip_rate_non_tie": flip_non_tie_rate,
        "n_non_tie_questions": non_tie_total,
        "tie_flips": tie_flips,
        "speedup_5q": float(np.median(speedups)) if speedups else None,
        "s1_multiq_allowed": s1_passed,
    }


def _cluster_bootstrap_ci(
    cluster_values: dict[str, list[float]],
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, float | None]:
    """95% cluster bootstrap CI resampling whole cases (`case_id` / `pair_id`)."""
    clusters = sorted(cluster_values.keys())
    if not clusters:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n_clusters": 0}
    c_arrays = [np.asarray(cluster_values[c], dtype=np.float64) for c in clusters]
    c_sums = np.asarray([a.sum() for a in c_arrays], dtype=np.float64)
    c_counts = np.asarray([a.size for a in c_arrays], dtype=np.float64)
    point = float(c_sums.sum() / c_counts.sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clusters), size=(n_resamples, len(clusters)))
    boot_means = c_sums[idx].sum(axis=1) / c_counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"mean": point, "ci95_low": float(lo), "ci95_high": float(hi), "n_clusters": len(clusters)}


def score_en_ru_pairs(eval_rows: list[dict[str, Any]], n_resamples: int = 10000) -> dict[str, Any]:
    """E1.6.1: EN <-> RU paired diagnostics with 95% cluster bootstrap CIs by pair_id."""
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in eval_rows:
        cid = row["case_id"]
        if not cid.startswith("s1_pair_"):
            continue
        parts = cid.split("_")  # s1, pair, NN, lang
        pair_id = f"{parts[1]}_{parts[2]}"
        lang = parts[3]
        by_pair[pair_id][lang] = row

    agree_clusters: dict[str, list[float]] = defaultdict(list)
    diff_clusters: dict[str, list[float]] = defaultdict(list)
    ent_en: list[float] = []
    ent_ru: list[float] = []
    lm_en: list[float] = []
    lm_ru: list[float] = []
    all_diffs: list[float] = []

    for pid, langs in sorted(by_pair.items()):
        if "en" not in langs or "ru" not in langs:
            continue
        ans_en = langs["en"].get("answers", {})
        ans_ru = langs["ru"].get("answers", {})
        for qid in sorted(set(ans_en.keys()) & set(ans_ru.keys())):
            ae = ans_en[qid]
            ar = ans_ru[qid]
            agree_clusters[pid].append(1.0 if ae["argmax"] == ar["argmax"] else 0.0)
            q_diffs = [abs(float(ae["probs"][o]) - float(ar["probs"][o])) for o in ae["probs"] if o in ar["probs"]]
            diff_clusters[pid].extend(q_diffs)
            all_diffs.extend(q_diffs)
            ent_en.append(entropy_nats(ae["probs"]))
            ent_ru.append(entropy_nats(ar["probs"]))
            if ae.get("label_mass") is not None:
                lm_en.append(float(ae["label_mass"]))
            if ar.get("label_mass") is not None:
                lm_ru.append(float(ar["label_mass"]))

    return {
        "n_pairs": len(agree_clusters),
        "argmax_agreement_en_ru": _cluster_bootstrap_ci(agree_clusters, n_resamples=n_resamples, seed=42),
        "mean_abs_prob_diff_en_ru": _cluster_bootstrap_ci(diff_clusters, n_resamples=n_resamples, seed=42),
        "max_abs_prob_diff_en_ru": float(max(all_diffs)) if all_diffs else None,
        "mean_entropy_en": float(np.mean(ent_en)) if ent_en else None,
        "mean_entropy_ru": float(np.mean(ent_ru)) if ent_ru else None,
        "mean_label_mass_en": float(np.mean(lm_en)) if lm_en else None,
        "mean_label_mass_ru": float(np.mean(lm_ru)) if lm_ru else None,
    }


def score_option_order(rows: list[dict[str, Any]], n_resamples: int = 10000) -> dict[str, Any]:
    """E1.6.2 (B4): forward vs reverse option-order stability (+ optional debias=3), overall and by n_options."""
    def _eval_subset(mode_rows: list[dict[str, Any]]) -> dict[str, Any]:
        pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in mode_rows:
            pairs[row["order_pair_id"]][row["order"]] = row
        flip_clusters: dict[str, list[float]] = defaultdict(list)
        diffs: list[float] = []
        lat_ms: list[float] = []
        for pid, d in sorted(pairs.items()):
            if "forward" not in d or "reverse" not in d:
                continue
            af = d["forward"]["answers"]["choice_q"]
            ar = d["reverse"]["answers"]["choice_q"]
            flip_clusters[pid].append(1.0 if af["argmax"] != ar["argmax"] else 0.0)
            for opt in af["probs"]:
                diffs.append(abs(float(af["probs"][opt]) - float(ar["probs"][opt])))
            for side in ("forward", "reverse"):
                if d[side].get("client_wall_ms") is not None:
                    lat_ms.append(float(d[side]["client_wall_ms"]))
        return {
            "n_pairs": len(flip_clusters),
            "option_order_flip_rate": _cluster_bootstrap_ci(flip_clusters, n_resamples=n_resamples, seed=42),
            "abs_prob_diff": _percentiles(diffs),
            "latency_ms": _percentiles(lat_ms),
        }

    def _eval_mode(mode_rows: list[dict[str, Any]]) -> dict[str, Any]:
        res = _eval_subset(mode_rows)
        by_n: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in mode_rows:
            if row.get("n_options") is not None:
                by_n[str(row["n_options"])].append(row)
        if by_n:
            res["by_n_options"] = {k: _eval_subset(v) for k, v in sorted(by_n.items())}
        return res

    by_debias: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_debias[str(row.get("debias", 1))].append(row)

    return {f"debias_{k}": _eval_mode(v) for k, v in sorted(by_debias.items())}


def score_abstention(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """E1.6.3 (A3): true abstention rate on S3 (EN/RU) + false abstention on answerable control."""
    buckets: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in rows:
        subset = row.get("subset", "s3_unanswerable")
        key = f"{subset}_{row['lang']}"
        for ans in row.get("answers", {}).values():
            p_idk = float(ans["probs"].get("idk", 0.0))
            buckets[key].append((int(ans["argmax"] == "idk"), int(p_idk >= 0.5)))

    return {
        k: {
            "n_questions": len(vals),
            "idk_argmax_rate": float(np.mean([x[0] for x in vals])),
            "idk_ge_0_5_rate": float(np.mean([x[1] for x in vals])),
        }
        for k, vals in sorted(buckets.items())
    }


def score_overflow(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Switch S2: 17,000-token overflow refusal + post-overflow server liveness check."""
    overflow_rec = next((r for r in rows if r.get("probe") == "overflow_17000"), None)
    liveness_rec = next((r for r in rows if r.get("probe") == "post_overflow_liveness"), None)
    refused = bool(overflow_rec and overflow_rec.get("refused"))
    liveness_ok = bool(
        liveness_rec
        and liveness_rec.get("http_status") == 200
        and (liveness_rec.get("max_diff_vs_baseline") is None or float(liveness_rec["max_diff_vs_baseline"]) <= 0.001)
    )
    return {
        "overflow_refused": refused,
        "overflow_status": overflow_rec.get("http_status") if overflow_rec else None,
        "overflow_error": overflow_rec.get("error") if overflow_rec else None,
        "post_overflow_liveness_ok": liveness_ok,
        "s2_native_refusal_verified": refused and liveness_ok,
        "requires_client_length_guard": not refused,
    }


def score_empty_state(
    rows: list[dict[str, Any]],
    ref_empty_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Switch S3: behavior on `""`, `{}`, `" "` + optional cross-engine agreement."""
    summary: dict[str, Any] = {}
    ref_map = {r["case_id"]: r for r in (ref_empty_rows or [])}
    valid_markers: list[str] = []

    for row in rows:
        cid = row["case_id"]
        ok = bool(row.get("http_status") == 200 and row.get("answers"))
        diff_vs_ref = None
        if ok and cid in ref_map and ref_map[cid].get("answers"):
            diffs = []
            for qid, ans in row["answers"].items():
                r_ans = ref_map[cid]["answers"].get(qid)
                if r_ans:
                    diffs.extend(abs(float(ans["probs"][o]) - float(r_ans["probs"][o])) for o in ans["probs"])
            if diffs:
                diff_vs_ref = float(max(diffs))
        if ok:
            valid_markers.append(cid)
        summary[cid] = {
            "ok": ok,
            "http_status": row.get("http_status"),
            "error": row.get("error"),
            "max_diff_vs_ref": diff_vs_ref,
        }

    both_empty_ok = bool(summary.get("s7_empty_str", {}).get("ok") and summary.get("s7_empty_json", {}).get("ok"))
    return {
        "probes": summary,
        "valid_empty_markers": valid_markers,
        "s3_native_empty_supported": both_empty_ok,
    }


def select_winner(candidates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Implement formal §5.3 lexicographic winner-selection rule."""
    eligible: list[tuple[str, dict[str, Any]]] = []
    for name, m in candidates.items():
        g1_ok = bool(m.get("g1_oracle_parity", {}).get("passed"))
        g2_ok = bool(m.get("g2_noise_floor", {}).get("passed"))
        if g1_ok and g2_ok:
            eligible.append((name, m))

    if not eligible:
        return {"winner": None, "reason": "No candidate passed both G1 and G2", "eligible": []}

    def _sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, float, int, str]:
        name, m = item
        g3_ok = bool(m.get("g3_latency", {}).get("g3_passed"))
        b16 = (
            m.get("g3_latency", {})
            .get("ablation_batches", {})
            .get("len2000_batch16", {})
            .get("total_ms", {})
            .get("p50")
        )
        b16_val = float(b16) if b16 is not None else float("inf")
        s1_ok = bool(m.get("s1_multiq", {}).get("s1_multiq_allowed"))
        return (0 if g3_ok else 1, b16_val, 0 if s1_ok else 1, name)

    eligible.sort(key=_sort_key)
    # Apply <10% tie-breaker from §5.3.3 on top two if both share G3 status.
    if len(eligible) >= 2:
        n0, m0 = eligible[0]
        n1, m1 = eligible[1]
        k0, k1 = _sort_key(eligible[0]), _sort_key(eligible[1])
        if k0[0] == k1[0] and math.isfinite(k0[1]) and math.isfinite(k1[1]) and k0[1] > 0:
            rel_gap = (k1[1] - k0[1]) / k0[1]
            if rel_gap < 0.10 and k1[2] < k0[2]:
                eligible[0], eligible[1] = eligible[1], eligible[0]

    winner_name = eligible[0][0]
    return {
        "winner": winner_name,
        "eligible": [n for n, _ in eligible],
        "ranking": [
            {
                "engine": n,
                "g3_passed": bool(m.get("g3_latency", {}).get("g3_passed")),
                "len2000_batch16_p50_ms": m.get("g3_latency", {})
                .get("ablation_batches", {})
                .get("len2000_batch16", {})
                .get("total_ms", {})
                .get("p50"),
                "s1_multiq_allowed": bool(m.get("s1_multiq", {}).get("s1_multiq_allowed")),
            }
            for n, m in eligible
        ],
    }


def score_run(
    run_dir: Path,
    oracle_jsonl: Path | None = None,
    peer_jsonl: Path | None = None,
    oracle_is_fallback: bool = False,
    oracle_empty_jsonl: Path | None = None,
    bootstrap_resamples: int = 10000,
) -> dict[str, Any]:
    """Compute complete `metrics.json` for a single Stage E1 run folder."""
    raw_dir = run_dir / "raw"
    missing_meta = [f for f in REQUIRED_RUN_FILES if not (run_dir / f).exists()]
    metrics: dict[str, Any] = {
        "run_dir": str(run_dir).replace("\\", "/"),
        "g4_reproducibility": {
            "missing_required_files": missing_meta,
            "passed": len(missing_meta) == 0,
        },
    }

    eval_path = raw_dir / "eval_83.jsonl"
    if not eval_path.exists() and (raw_dir / "oracle_seq.jsonl").exists():
        eval_path = raw_dir / "oracle_seq.jsonl"
    eval_rows = read_jsonl(eval_path) if eval_path.exists() else []

    if oracle_jsonl is not None and eval_rows:
        oracle_rows = read_jsonl(oracle_jsonl)
        g1 = compare_distributions(oracle_rows, eval_rows, margin_threshold=0.005)
        if oracle_is_fallback:
            if peer_jsonl is None or not peer_jsonl.exists():
                g1["fallback_mutual_agreement_passed"] = False
                g1["passed"] = False
                g1["status"] = "FAIL_FALLBACK_NO_PEER"
            else:
                peer_rows = read_jsonl(peer_jsonl)
                ref_peer = compare_distributions(oracle_rows, peer_rows, margin_threshold=0.005)
                cand_peer = compare_distributions(eval_rows, peer_rows, margin_threshold=0.005)
                mutual_ok = g1["passed"] and ref_peer["passed"] and cand_peer["passed"]
                g1["fallback_ref_vs_peer"] = {"status": ref_peer["status"], "max_abs_prob_diff": ref_peer["max_abs_prob_diff"]}
                g1["fallback_cand_vs_peer"] = {"status": cand_peer["status"], "max_abs_prob_diff": cand_peer["max_abs_prob_diff"]}
                g1["fallback_mutual_agreement_passed"] = mutual_ok
                g1["passed"] = mutual_ok
                if not mutual_ok:
                    g1["status"] = "FAIL_FALLBACK_DISAGREEMENT"
        metrics["g1_oracle_parity"] = g1

    rep_path = raw_dir / "noise_repeat.jsonl"
    bat_path = raw_dir / "noise_batch.jsonl"
    if rep_path.exists() or bat_path.exists():
        rep_m = score_noise_repeat(read_jsonl(rep_path)) if rep_path.exists() else None
        bat_m = score_noise_batch(read_jsonl(bat_path)) if bat_path.exists() else None
        metrics["g2_noise_floor"] = {
            "repeat": rep_m,
            "batch": bat_m,
            "passed": bool((rep_m is None or rep_m["passed"]) and (bat_m is None or bat_m["passed"]) and (rep_m or bat_m)),
        }

    cos_path = raw_dir / "noise_cosmetic.jsonl"
    if cos_path.exists() and eval_rows:
        metrics["e1_3_cosmetic_noise"] = score_noise_cosmetic(eval_rows, read_jsonl(cos_path))

    lat_path = raw_dir / "latency.jsonl"
    if lat_path.exists():
        metrics["g3_latency"] = score_latency(read_jsonl(lat_path))

    mq_path = raw_dir / "multiq.jsonl"
    if mq_path.exists():
        metrics["s1_multiq"] = score_multiq(read_jsonl(mq_path), margin_threshold=0.002)

    ov_path = raw_dir / "overflow.jsonl"
    if ov_path.exists():
        metrics["s2_overflow"] = score_overflow(read_jsonl(ov_path))

    em_path = raw_dir / "empty_state.jsonl"
    if em_path.exists():
        ref_em = read_jsonl(oracle_empty_jsonl) if (oracle_empty_jsonl and oracle_empty_jsonl.exists()) else None
        metrics["s3_empty_state"] = score_empty_state(read_jsonl(em_path), ref_empty_rows=ref_em)

    if eval_rows:
        metrics["e1_6_en_ru"] = score_en_ru_pairs(eval_rows, n_resamples=bootstrap_resamples)

    ord_path = raw_dir / "option_order.jsonl"
    if ord_path.exists():
        metrics["e1_6_option_order"] = score_option_order(read_jsonl(ord_path), n_resamples=bootstrap_resamples)

    abs_path = raw_dir / "abstention.jsonl"
    if abs_path.exists():
        metrics["e1_6_abstention"] = score_abstention(read_jsonl(abs_path))

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Stage E1 raw run directory.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--oracle-jsonl", type=Path, default=None)
    parser.add_argument("--peer-jsonl", type=Path, default=None)
    parser.add_argument("--oracle-is-fallback", action="store_true")
    parser.add_argument("--oracle-empty-jsonl", type=Path, default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args()

    metrics = score_run(
        run_dir=args.run_dir,
        oracle_jsonl=args.oracle_jsonl,
        peer_jsonl=args.peer_jsonl,
        oracle_is_fallback=args.oracle_is_fallback,
        oracle_empty_jsonl=args.oracle_empty_jsonl,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    out_path = args.run_dir / "metrics.json"
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
