"""Deterministic Probe P7 scorer (`protocols/P7-single-process-elephant-2026-12-05.md` §4).

Reads ONLY `runs/<run>/raw/*` + run metadata files + repo P4b card definitions,
evaluates all 5 gates (`P7-G1..P7-G5`) and artifact integrity deterministically,
enforces zero `NaN`/`Inf`, and writes `runs/<run>/metrics.json`.

CLI usage:
  python -m mneme_d1.experiments.pilot_single_process.score_p7 --run-dir runs/<run> --repo-root . [--require-gpu-artifacts]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl
from mneme_d1.experiments.attribution.score_e2 import (
    EXPECTED_MODEL_SAFETENSORS_SHA256,
    _assert_finite_json,
    _percentiles_ext,
    linear_quantile,
)
from mneme_d1.experiments.pilot_single_process.runner_p7 import EXPECTED_P4_CARDS_SHA

EXPECTED_DECISION_ROWS: int = 103
EXPECTED_SPEED_TIMED_RUNS: int = 5
EXPECTED_CAUSAL_CARDS: int = 20
E1_REF_SPEED_DIAGNOSTIC_MS: float = 2618.0

P7_G2_MAX_RATIO: float = 1.05
P7_G4_MIN_LOGIT_DIFF: float = 0.05
P7_G5_MAX_VRAM_GIB: float = 28.0
L4_FIT_THRESHOLD_GIB: float = 23.0

REQUIRED_VRAM_CHECKPOINTS: tuple[str, ...] = (
    "after_flide_load",
    "after_ablation_batch",
    "after_causal_base",
    "after_lora_attach",
    "after_s3_post_gen",
)

REQUIRED_P7_META_FILES: tuple[str, ...] = (
    "config.yaml",
    "cmd.txt",
    "env.txt",
    "seed.txt",
    "git_commit.txt",
    "stdout.log",
)

EXPECTED_DECISION_FILES: tuple[str, ...] = (
    "ref_decisions.jsonl",
    "s1_pre_decisions.jsonl",
    "s2_lora_idle_decisions.jsonl",
    "s3_post_gen_decisions.jsonl",
)


def _compare_decision_runs(
    ref_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    label: str,
) -> dict[str, Any]:
    """Compare two 103-case decision sweeps for exact bitwise probability & argmax parity."""
    ref_by_id = {str(r["case_id"]): r for r in ref_rows}
    cand_by_id = {str(r["case_id"]): r for r in cand_rows}

    missing_in_cand = sorted(set(ref_by_id) - set(cand_by_id))
    extra_in_cand = sorted(set(cand_by_id) - set(ref_by_id))
    ref_errors = sum(1 for r in ref_rows if r.get("error") is not None)
    cand_errors = sum(1 for r in cand_rows if r.get("error") is not None)

    common_ids = sorted(set(ref_by_id) & set(cand_by_id))
    max_diff = 0.0
    max_diff_e1 = 0.0
    max_diff_e2b = 0.0
    argmax_flips = 0
    argmax_flips_e1 = 0
    argmax_flips_e2b = 0
    n_questions_compared = 0
    n_probs_compared = 0
    schema_mismatches: list[str] = []
    worst_witness: dict[str, Any] | None = None

    for cid in common_ids:
        r_ref = ref_by_id[cid]
        r_cnd = cand_by_id[cid]
        if r_ref.get("error") is not None or r_cnd.get("error") is not None:
            continue
        ans_ref = r_ref.get("answers") or {}
        ans_cnd = r_cnd.get("answers") or {}
        if set(ans_ref.keys()) != set(ans_cnd.keys()):
            schema_mismatches.append(f"{cid}:qids_mismatch")
            continue

        is_e2b = str(r_ref.get("source", "")) == "e2b_multilang_debias3"
        for qid in sorted(ans_ref.keys()):
            a_ref = ans_ref[qid]
            a_cnd = ans_cnd[qid]
            p_ref = a_ref.get("probs") or {}
            p_cnd = a_cnd.get("probs") or {}
            if set(p_ref.keys()) != set(p_cnd.keys()):
                schema_mismatches.append(f"{cid}:{qid}:opts_mismatch")
                continue

            n_questions_compared += 1
            if str(a_ref.get("argmax")) != str(a_cnd.get("argmax")):
                argmax_flips += 1
                if is_e2b:
                    argmax_flips_e2b += 1
                else:
                    argmax_flips_e1 += 1

            for opt in sorted(p_ref.keys()):
                n_probs_compared += 1
                v_ref = float(p_ref[opt])
                v_cnd = float(p_cnd[opt])
                diff = abs(v_cnd - v_ref)
                if diff > max_diff:
                    max_diff = diff
                    worst_witness = {
                        "case_id": cid,
                        "qid": qid,
                        "option": opt,
                        "ref_prob": v_ref,
                        "cand_prob": v_cnd,
                        "abs_diff": diff,
                    }
                if is_e2b:
                    if diff > max_diff_e2b:
                        max_diff_e2b = diff
                else:
                    if diff > max_diff_e1:
                        max_diff_e1 = diff

    exact_bitwise_zero = bool(
        len(ref_rows) == EXPECTED_DECISION_ROWS
        and len(cand_rows) == EXPECTED_DECISION_ROWS
        and len(common_ids) == EXPECTED_DECISION_ROWS
        and len(missing_in_cand) == 0
        and len(extra_in_cand) == 0
        and len(schema_mismatches) == 0
        and ref_errors == 0
        and cand_errors == 0
        and n_probs_compared > 0
        and max_diff == 0.0
        and argmax_flips == 0
    )

    return {
        "comparison": label,
        "n_ref_rows": len(ref_rows),
        "n_cand_rows": len(cand_rows),
        "n_compared_cases": len(common_ids),
        "n_questions_compared": n_questions_compared,
        "n_probs_compared": n_probs_compared,
        "ref_errors": ref_errors,
        "cand_errors": cand_errors,
        "missing_case_ids": missing_in_cand,
        "extra_case_ids": extra_in_cand,
        "schema_mismatches": schema_mismatches,
        "max_abs_prob_diff": max_diff,
        "max_abs_prob_diff_e1_83": max_diff_e1,
        "max_abs_prob_diff_e2b_20": max_diff_e2b,
        "argmax_flips": argmax_flips,
        "argmax_flips_e1_83": argmax_flips_e1,
        "argmax_flips_e2b_20": argmax_flips_e2b,
        "worst_witness": worst_witness,
        "exact_bitwise_zero": exact_bitwise_zero,
    }


def score_p7_g1(
    ref_rows: list[dict[str, Any]],
    s1_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """P7-G1: Bitwise decision parity (`S1_pre` vs `Ref`, 103 cases): `max_abs_prob_diff == 0.0` and `0` flips."""
    cmp_res = _compare_decision_runs(ref_rows, s1_rows, "S1_pre_vs_Ref")
    return {
        "gate": "P7-G1",
        "stop_gate": True,
        "threshold_max_abs_prob_diff": 0.0,
        "threshold_argmax_flips": 0,
        "passed": bool(cmp_res["exact_bitwise_zero"]),
        **cmp_res,
    }


def _speed_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    timed = [r for r in rows if not bool(r.get("warmup", False))]
    ok_timed = [r for r in timed if r.get("error") is None and r.get("client_wall_ms") is not None]
    n_errors = sum(1 for r in rows if r.get("error") is not None)
    wall_ms = [float(r["client_wall_ms"]) for r in ok_timed]
    srv_ms = [float(r["server_time_ms"]) for r in ok_timed if r.get("server_time_ms") is not None]
    return {
        "n_total_rows": len(rows),
        "n_warmup_rows": sum(1 for r in rows if bool(r.get("warmup", False))),
        "n_timed_rows": len(timed),
        "n_timed_ok": len(ok_timed),
        "n_errors": n_errors,
        "wall_ms": _percentiles_ext(wall_ms),
        "server_time_ms": _percentiles_ext(srv_ms) if srv_ms else None,
    }


def score_p7_g2(
    ref_speed_rows: list[dict[str, Any]],
    single_speed_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """P7-G2: `single_process_p50 <= 1.05 * ref_flide_p50` on 16 ablations @ ~2000 tokens (same GPU)."""
    ref_s = _speed_summary(ref_speed_rows)
    sng_s = _speed_summary(single_speed_rows)
    ref_p50 = ref_s["wall_ms"]["p50"]
    sng_p50 = sng_s["wall_ms"]["p50"]

    ratio: float | None = None
    if ref_p50 is not None and sng_p50 is not None and float(ref_p50) > 0.0:
        ratio = float(sng_p50) / float(ref_p50)

    vs_e1_ratio: float | None = (
        float(sng_p50) / E1_REF_SPEED_DIAGNOSTIC_MS if sng_p50 is not None else None
    )
    passed = bool(
        ref_s["n_timed_ok"] == EXPECTED_SPEED_TIMED_RUNS
        and sng_s["n_timed_ok"] == EXPECTED_SPEED_TIMED_RUNS
        and ref_s["n_errors"] == 0
        and sng_s["n_errors"] == 0
        and ref_p50 is not None
        and sng_p50 is not None
        and float(ref_p50) > 0.0
        and float(sng_p50) <= P7_G2_MAX_RATIO * float(ref_p50)
    )
    return {
        "gate": "P7-G2",
        "stop_gate": True,
        "threshold_max_ratio": P7_G2_MAX_RATIO,
        "ref_flide_p50_ms": ref_p50,
        "single_process_p50_ms": sng_p50,
        "p50_ratio_single_over_ref": ratio,
        "diagnostic_e1_ref_ms": E1_REF_SPEED_DIAGNOSTIC_MS,
        "diagnostic_ratio_vs_e1": vs_e1_ratio,
        "passed": passed,
        "ref_speed": ref_s,
        "single_speed": sng_s,
    }


def _aggregate_p4b_scored(scored: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(scored)
    facts_n = sum(int(s["facts_n"]) for s in scored)
    trap_n = sum(int(s["trap_n"]) for s in scored)
    bullets_n = sum(int(s["bullets_n"]) for s in scored)

    format_rate = (sum(int(s["format_ok"]) for s in scored) / n) if n else 0.0
    refs_rate = (sum(int(s["refs_valid"]) for s in scored) / n) if n else 0.0
    decision_ok_rate = (sum(int(s["decision_ok"]) for s in scored) / n) if n else 0.0
    placement_rate = (sum(int(s["facts_correct"]) for s in scored) / facts_n) if facts_n else 0.0
    all_facts_rate = (sum(int(s["all_facts_correct"]) for s in scored) / n) if n else 0.0
    traps_rate = (sum(int(s["trap_correct"]) for s in scored) / trap_n) if trap_n else 1.0
    contrast_rate = (sum(int(s["contrast_ok"]) for s in scored) / n) if n else 0.0
    note_rate = (sum(int(s["note_ok"]) for s in scored) / n) if n else 0.0
    lang_rate = (sum(int(s["lang_ok_n"]) for s in scored) / bullets_n) if bullets_n else 0.0
    extra_num_rate = (sum(int(s["extra_numbers"]) for s in scored) / n) if n else 1.0
    thinking_leaks = sum(int(s["thinking_leak"]) for s in scored)

    checks_8 = {
        "format_ge_95": bool(n > 0 and format_rate >= 0.95),
        "refs_ge_95": bool(n > 0 and refs_rate >= 0.95),
        "placement_ge_98": bool(facts_n > 0 and placement_rate >= 0.98),
        "traps_ge_95": bool(traps_rate >= 0.95),
        "contrast_ge_95": bool(n > 0 and contrast_rate >= 0.95),
        "note_ge_95": bool(n > 0 and note_rate >= 0.95),
        "lang_ge_95": bool(bullets_n > 0 and lang_rate >= 0.95),
        "extra_num_le_5": bool(n > 0 and extra_num_rate <= 0.05),
    }
    return {
        "n_cards": n,
        "format_rate": format_rate,
        "refs_valid_rate": refs_rate,
        "decision_ok_rate": decision_ok_rate,
        "placement_rate": placement_rate,
        "all_facts_correct_rate": all_facts_rate,
        "trap_n": trap_n,
        "traps_rate": traps_rate,
        "contrast_rate": contrast_rate,
        "note_rate": note_rate,
        "lang_rate": lang_rate,
        "extra_numbers_rate": extra_num_rate,
        "thinking_leak_count": thinking_leaks,
        "checks_8_passed_count": sum(int(v) for v in checks_8.values()),
        "checks_8": checks_8,
    }


def score_p7_g3(
    causal_base_rows: list[dict[str, Any]],
    repo_root: Path,
) -> dict[str, Any]:
    """P7-G3: 20/20 causal generations without errors and 8/8 deterministic P4b checks (10 EN + 10 RU)."""
    p4_dir = repo_root / "eval" / "p4-writer-pilot-2026-12-03"
    p4b_dir = repo_root / "eval" / "p4b-writer-rerun-2026-12-03"
    card_by_id: dict[str, dict[str, Any]] = {}
    p4b_score_mod: Any = None
    cards_sha_ok: bool | None = None

    if p4_dir.exists() and p4b_dir.exists():
        for d in (str(p4_dir.resolve()), str(p4b_dir.resolve())):
            if d not in sys.path:
                sys.path.insert(0, d)
        import p4_cards
        import p4b_score

        cards = p4_cards.build()
        cards_sha_ok = p4_cards.cards_sha(cards) == EXPECTED_P4_CARDS_SHA
        card_by_id = {str(c["card_id"]): c for c in cards}
        p4b_score_mod = p4b_score

    n_errors = sum(1 for r in causal_base_rows if r.get("error") is not None)
    ok_rows = [r for r in causal_base_rows if r.get("error") is None]
    n_en = sum(1 for r in ok_rows if str(r.get("lang")) == "en")
    n_ru = sum(1 for r in ok_rows if str(r.get("lang")) == "ru")

    scored_all: list[dict[str, Any]] = []
    scored_en: list[dict[str, Any]] = []
    scored_ru: list[dict[str, Any]] = []

    gen_ms_list: list[float] = []
    tok_per_s_list: list[float] = []
    total_gen_tokens = 0
    hit_limit_count = 0
    exact_match_p6_flags: list[bool] = []

    for r in ok_rows:
        lang = str(r["lang"])
        cid = str(r["card_id"])
        text = str(r.get("text", ""))
        if p4b_score_mod is not None and cid in card_by_id:
            sc = p4b_score_mod.score_b(card_by_id[cid], text, lang)
        elif isinstance(r.get("p4b_checks"), dict):
            sc = dict(r["p4b_checks"])
        else:
            raise ValueError(f"Cannot score causal card {cid}: P4b cards missing and no stored p4b_checks")
        scored_all.append(sc)
        if lang == "en":
            scored_en.append(sc)
        elif lang == "ru":
            scored_ru.append(sc)

        if r.get("gen_ms") is not None:
            gen_ms_list.append(float(r["gen_ms"]))
        if r.get("tok_per_s") is not None:
            tok_per_s_list.append(float(r["tok_per_s"]))
        if r.get("gen_tokens") is not None:
            total_gen_tokens += int(r["gen_tokens"])
        if bool(r.get("hit_limit", False)):
            hit_limit_count += 1
        if r.get("exact_match_p6") is not None:
            exact_match_p6_flags.append(bool(r["exact_match_p6"]))

    agg_all = _aggregate_p4b_scored(scored_all)
    agg_en = _aggregate_p4b_scored(scored_en)
    agg_ru = _aggregate_p4b_scored(scored_ru)

    passed = bool(
        len(causal_base_rows) == EXPECTED_CAUSAL_CARDS
        and len(ok_rows) == EXPECTED_CAUSAL_CARDS
        and n_en == 10
        and n_ru == 10
        and n_errors == 0
        and agg_all["checks_8_passed_count"] == 8
        and agg_all["thinking_leak_count"] == 0
    )

    return {
        "gate": "P7-G3",
        "stop_gate": True,
        "passed": passed,
        "cards_sha_ok": cards_sha_ok,
        "n_rows": len(causal_base_rows),
        "n_ok": len(ok_rows),
        "n_en": n_en,
        "n_ru": n_ru,
        "n_errors": n_errors,
        "total_gen_tokens": total_gen_tokens,
        "hit_limit_count": hit_limit_count,
        "gen_ms": _percentiles_ext(gen_ms_list),
        "tok_per_s": _percentiles_ext(tok_per_s_list),
        "exact_match_p6_compared": len(exact_match_p6_flags),
        "exact_match_p6_count": sum(int(x) for x in exact_match_p6_flags),
        "exact_match_p6_rate": (
            sum(int(x) for x in exact_match_p6_flags) / len(exact_match_p6_flags)
            if exact_match_p6_flags
            else None
        ),
        "overall": agg_all,
        "en": agg_en,
        "ru": agg_ru,
    }


def score_p7_g4(
    ref_rows: list[dict[str, Any]],
    s2_rows: list[dict[str, Any]],
    s3_rows: list[dict[str, Any]],
    causal_lora_rows: list[dict[str, Any]],
    p7_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """P7-G4: LoRA ON changes causal logits (`>= 0.05`) AND LoRA OFF/post-gen has `0.0` decision drift."""
    s2_cmp = _compare_decision_runs(ref_rows, s2_rows, "S2_lora_idle_vs_Ref")
    s3_cmp = _compare_decision_runs(ref_rows, s3_rows, "S3_post_gen_vs_Ref")

    lora_errors = sum(1 for r in causal_lora_rows if r.get("error") is not None)
    ok_lora = [
        r
        for r in causal_lora_rows
        if r.get("error") is None and r.get("first_step_max_abs_logit_diff") is not None
    ]
    diffs = [float(r["first_step_max_abs_logit_diff"]) for r in ok_lora]
    max_logit_diff = max(diffs) if diffs else 0.0
    min_logit_diff = min(diffs) if diffs else 0.0
    med_logit_diff = linear_quantile(diffs, 0.50) if diffs else 0.0
    n_text_changed = sum(1 for r in ok_lora if bool(r.get("text_changed_vs_base", False)))

    lora_active_ok = bool(
        len(causal_lora_rows) == EXPECTED_CAUSAL_CARDS
        and len(ok_lora) == EXPECTED_CAUSAL_CARDS
        and lora_errors == 0
        and max_logit_diff >= P7_G4_MIN_LOGIT_DIFF
    )
    ptrs_unchanged = bool(p7_meta is not None and p7_meta.get("base_weight_ptrs_unchanged") is True)
    merge_not_called = bool(p7_meta is not None and p7_meta.get("merge_adapter_called") is False)

    passed = bool(
        lora_active_ok
        and s2_cmp["exact_bitwise_zero"]
        and s3_cmp["exact_bitwise_zero"]
        and ptrs_unchanged
        and merge_not_called
    )

    return {
        "gate": "P7-G4",
        "stop_gate": True,
        "threshold_min_causal_logit_diff": P7_G4_MIN_LOGIT_DIFF,
        "threshold_max_decision_prob_diff": 0.0,
        "passed": passed,
        "lora_active_effect": {
            "passed": lora_active_ok,
            "n_rows": len(causal_lora_rows),
            "n_ok": len(ok_lora),
            "n_errors": lora_errors,
            "max_abs_logit_diff_causal": max_logit_diff,
            "min_abs_logit_diff_causal": min_logit_diff,
            "median_abs_logit_diff_causal": med_logit_diff,
            "n_cards_text_changed": n_text_changed,
        },
        "base_weight_ptrs_unchanged": ptrs_unchanged,
        "merge_adapter_called": None if p7_meta is None else p7_meta.get("merge_adapter_called"),
        "s2_lora_idle_vs_ref": s2_cmp,
        "s3_post_gen_vs_ref": s3_cmp,
    }


def score_p7_g5(
    vram_payload: dict[str, Any] | None,
    require_gpu_artifacts: bool = False,
) -> dict[str, Any]:
    """P7-G5: Single-process VRAM peak `<= 28.0 GiB` across all 5 checkpoints."""
    if not isinstance(vram_payload, dict):
        return {
            "gate": "P7-G5",
            "stop_gate": False,
            "threshold_max_vram_gib": P7_G5_MAX_VRAM_GIB,
            "passed": False,
            "missing_checkpoints": list(REQUIRED_VRAM_CHECKPOINTS),
            "peak_torch_max_allocated_gib": None,
            "peak_nvidia_smi_used_gib": None,
            "effective_peak_gib": None,
            "fits_l4_24gb_diagnostic": False,
            "checkpoints": [],
        }

    cps = list(vram_payload.get("checkpoints") or [])
    present_labels = {str(c.get("checkpoint")) for c in cps}
    missing_cps = [lbl for lbl in REQUIRED_VRAM_CHECKPOINTS if lbl not in present_labels]

    torch_peaks = [
        float(c["torch_max_allocated_gib"])
        for c in cps
        if c.get("torch_max_allocated_gib") is not None
    ]
    nv_peaks = [
        float(c["nvidia_smi_used_gib"])
        for c in cps
        if c.get("nvidia_smi_used_gib") is not None
    ]

    peak_torch = max(torch_peaks) if torch_peaks else None
    peak_nv = max(nv_peaks) if nv_peaks else None

    eff_candidates = [x for x in (peak_torch, peak_nv) if x is not None]
    eff_peak = max(eff_candidates) if eff_candidates else None

    torch_ok = peak_torch is not None and peak_torch <= P7_G5_MAX_VRAM_GIB
    nv_ok = (peak_nv is not None and peak_nv <= P7_G5_MAX_VRAM_GIB) if require_gpu_artifacts else (
        peak_nv is None or peak_nv <= P7_G5_MAX_VRAM_GIB
    )

    passed = bool(len(missing_cps) == 0 and torch_ok and nv_ok)
    return {
        "gate": "P7-G5",
        "stop_gate": False,
        "threshold_max_vram_gib": P7_G5_MAX_VRAM_GIB,
        "passed": passed,
        "missing_checkpoints": missing_cps,
        "peak_torch_max_allocated_gib": peak_torch,
        "peak_nvidia_smi_used_gib": peak_nv,
        "effective_peak_gib": eff_peak,
        "fits_l4_24gb_diagnostic": bool(eff_peak is not None and eff_peak <= L4_FIT_THRESHOLD_GIB),
        "checkpoints": cps,
    }


def score_p7_integrity(
    run_dir: Path,
    loaded_rows: dict[str, list[dict[str, Any]]],
    vram_payload: dict[str, Any] | None,
    p7_meta: dict[str, Any] | None,
    require_gpu_artifacts: bool = False,
) -> dict[str, Any]:
    """Verify required metadata files, exact raw row counts, SHA-256 of elephant-1 weights, and zero errors."""
    missing_meta = [f for f in REQUIRED_P7_META_FILES if not (run_dir / f).exists()]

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
        ref_srv_log = run_dir / "ref_server.log"
        if not (ref_srv_log.exists() and ref_srv_log.stat().st_size > 0):
            missing_gpu_artifacts.append("ref_server.log")

    row_counts: dict[str, int] = {}
    errors_by_file: dict[str, int] = {}
    row_count_mismatches: list[str] = []
    total_errors = 0

    for fname, rows in sorted(loaded_rows.items()):
        row_counts[fname] = len(rows)
        n_err = sum(1 for r in rows if r.get("error") is not None)
        errors_by_file[fname] = n_err
        total_errors += n_err

    for fname in EXPECTED_DECISION_FILES:
        got = row_counts.get(fname, 0)
        if got != EXPECTED_DECISION_ROWS:
            row_count_mismatches.append(f"{fname}:expected={EXPECTED_DECISION_ROWS},got={got}")

    for fname in ("ref_speed.jsonl", "single_speed.jsonl"):
        timed_n = sum(1 for r in loaded_rows.get(fname, []) if not bool(r.get("warmup", False)))
        if timed_n != EXPECTED_SPEED_TIMED_RUNS:
            row_count_mismatches.append(f"{fname}:expected_timed={EXPECTED_SPEED_TIMED_RUNS},got_timed={timed_n}")

    for fname in ("causal_base.jsonl", "causal_lora_on.jsonl"):
        got = row_counts.get(fname, 0)
        if got != EXPECTED_CAUSAL_CARDS:
            row_count_mismatches.append(f"{fname}:expected={EXPECTED_CAUSAL_CARDS},got={got}")

    if vram_payload is None:
        row_count_mismatches.append("vram_checkpoints.json:missing")
    if p7_meta is None:
        row_count_mismatches.append("p7_meta.json:missing")

    model_hash_ok = (model_hash_verified is True) if require_gpu_artifacts else (model_hash_verified is not False)
    passed = bool(
        len(missing_meta) == 0
        and len(missing_gpu_artifacts) == 0
        and model_hash_ok
        and len(row_count_mismatches) == 0
        and total_errors == 0
    )

    return {
        "passed": passed,
        "require_gpu_artifacts": bool(require_gpu_artifacts),
        "missing_metadata_files": missing_meta,
        "missing_gpu_artifacts": missing_gpu_artifacts,
        "model_hash_present": model_hash_present,
        "model_hash_verified": model_hash_verified,
        "observed_model_safetensors_sha256": observed_model_sha,
        "raw_row_counts": row_counts,
        "row_count_mismatches": row_count_mismatches,
        "errors_by_file": errors_by_file,
        "total_errors": total_errors,
    }


def score_p7_run(
    run_dir: Path,
    repo_root: Path = Path("."),
    require_gpu_artifacts: bool = False,
) -> dict[str, Any]:
    """Compute complete Probe P7 `metrics.json` deterministically from `run_dir/raw/`."""
    raw_dir = run_dir / "raw"
    raw_jsonl_names = (
        *EXPECTED_DECISION_FILES,
        "ref_speed.jsonl",
        "single_speed.jsonl",
        "causal_base.jsonl",
        "causal_lora_on.jsonl",
    )
    loaded: dict[str, list[dict[str, Any]]] = {}
    for fname in raw_jsonl_names:
        p = raw_dir / fname
        loaded[fname] = read_jsonl(p) if p.exists() else []

    vram_path = raw_dir / "vram_checkpoints.json"
    vram_payload = json.loads(vram_path.read_text(encoding="utf-8")) if vram_path.exists() else None
    meta_path = raw_dir / "p7_meta.json"
    p7_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None

    g1 = score_p7_g1(loaded["ref_decisions.jsonl"], loaded["s1_pre_decisions.jsonl"])
    g2 = score_p7_g2(loaded["ref_speed.jsonl"], loaded["single_speed.jsonl"])
    g3 = score_p7_g3(loaded["causal_base.jsonl"], repo_root=repo_root)
    g4 = score_p7_g4(
        loaded["ref_decisions.jsonl"],
        loaded["s2_lora_idle_decisions.jsonl"],
        loaded["s3_post_gen_decisions.jsonl"],
        loaded["causal_lora_on.jsonl"],
        p7_meta,
    )
    g5 = score_p7_g5(vram_payload, require_gpu_artifacts=require_gpu_artifacts)
    integrity = score_p7_integrity(
        run_dir,
        loaded,
        vram_payload,
        p7_meta,
        require_gpu_artifacts=require_gpu_artifacts,
    )

    stop_gates_passed = bool(g1["passed"] and g2["passed"] and g3["passed"] and g4["passed"])
    all_gates_passed = bool(stop_gates_passed and g5["passed"] and integrity["passed"])

    gates_summary = {
        "P7-G1": bool(g1["passed"]),
        "P7-G2": bool(g2["passed"]),
        "P7-G3": bool(g3["passed"]),
        "P7-G4": bool(g4["passed"]),
        "P7-G5": bool(g5["passed"]),
        "integrity": bool(integrity["passed"]),
        "stop_gates_passed": stop_gates_passed,
        "all_gates_passed": all_gates_passed,
        "architecture_recommendation": (
            "SINGLE_MODEL_ELEPHANT1_PLUS_LORA"
            if all_gates_passed
            else "FALLBACK_ADR024_QWEN35_4B"
            if not stop_gates_passed
            else "REVIEW_ENGINEERING_OR_INTEGRITY"
        ),
    }

    metrics: dict[str, Any] = {
        "stage": "P7",
        "run_dir": str(run_dir).replace("\\", "/"),
        "chosen_path": None if p7_meta is None else p7_meta.get("chosen_path"),
        "gates_summary": gates_summary,
        "p7_g1_decision_parity": g1,
        "p7_g2_ablation_speed": g2,
        "p7_g3_causal_writing": g3,
        "p7_g4_lora_isolation": g4,
        "p7_g5_vram_peak": g5,
        "integrity": integrity,
        "p7_meta": p7_meta,
    }
    _assert_finite_json(metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Probe P7 run directory strictly from raw/.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--require-gpu-artifacts",
        action="store_true",
        help="Require verified elephant-1 model_hashes.sha256, ref_server.log, and nvidia-smi VRAM telemetry.",
    )
    args = parser.parse_args()

    metrics = score_p7_run(
        run_dir=args.run_dir,
        repo_root=args.repo_root,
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
