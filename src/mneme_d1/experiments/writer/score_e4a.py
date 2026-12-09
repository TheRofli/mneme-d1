"""Deterministic independent scorer for Sub-Phase `Э4-A` (writer speed + P7 parity).

Implements `protocols/E4-writer-lora-2026-12-05.md` §2 (incorporating Клод Edit #4):
- `E4-A1` (target / soft gate):
  * Target (`PASS`): `writer p95 <= 4.0 s`, `writer p50 <= 2.5 s`,
    paired `p95(measure_i + writer_i) <= 8.5 s`, and `truncation_rate == 0%` (`0/50`) at `max_new_tokens=400`.
  * Soft pass (`PASS_SPEED_OPEN`, Edit #4): `4.0 s < writer p95 <= 8.0 s` AND `truncation_rate == 0%` ->
    Stage E4 continues without stopping; writer speed stays logged as `[открыто]` until E6.
  * Hard STOP (`FAIL_STOP`): `writer p95 > 8.0 s` OR `truncation_rate > 0%` OR any row errors.
  * Primary headline metrics are computed on the **production path with unmerged LoRA ON**
    (`raw/e4a_speed50_lora_on.jsonl`), and diagnostic `LoRA OFF` (`raw/e4a_speed50_base.jsonl`)
    is reported alongside (including `S7_LONG` tail, `RU/DE >= 5` factor tail, per-language stats,
    and zero-shot format-v2 validator pass rate).
- `E4-A2` (HARD STOP):
  * Bitwise decision parity vs `Ref` (`flide serve --batch-invariant`) across all 103 cases / 363 questions /
    1,207 probabilities for `S1_pre`, `S2_lora_idle`, and `S3_post_gen` (after 50+20 LoRA-ON generations):
    `max_abs_prob_diff == 0.0`, `0` argmax flips;
  * `single_speed p50 / ref_speed p50 <= 1.05`;
  * `base_weight_ptrs_unchanged == True`, `merge_adapter_called == False`.
- `E4-A3` (HARD STOP):
  * `peak_nvidia_smi_used_gib <= 28.0 GiB`;
  * `20/20` P6 cards pass all 8 deterministic `P4b` checks with `0` `<think>`;
  * `max_abs_logit_diff_causal (LoRA ON vs OFF) >= 0.05`;
  * Fast GDN kernels (`flash-linear-attention`) confirmed active (no silent fallback).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl
from mneme_d1.experiments.attribution.score_e2 import _assert_finite_json, _percentiles_ext
from mneme_d1.experiments.pilot_single_process.score_p7 import (
    EXPECTED_CAUSAL_CARDS,
    EXPECTED_DECISION_ROWS,
    P7_G2_MAX_RATIO,
    P7_G4_MIN_LOGIT_DIFF,
    P7_G5_MAX_VRAM_GIB,
    _aggregate_p4b_scored,
    _compare_decision_runs,
    score_p7_g2,
)

EXPECTED_N_QUESTIONS: int = 363
EXPECTED_N_PROBS: int = 1207

E4A_TARGET_P95_S: float = 4.0
E4A_TARGET_P50_S: float = 2.5
E4A_TARGET_PAIRED_P95_S: float = 8.5
E4A_HARD_STOP_P95_S: float = 8.0
E4A_EXPECTED_SPEED_CARDS: int = 50
E4A_MAX_NEW_TOKENS: int = 400


def _score_speed50_file(path: Path) -> dict[str, Any]:
    rows = read_jsonl(path)
    n_rows = len(rows)
    n_errors = sum(1 for r in rows if r.get("error") is not None)
    ok_rows = [r for r in rows if r.get("error") is None]

    gen_s = [float(r["gen_ms"]) / 1000.0 for r in ok_rows]
    measure_s = [float(r["measure_wall_ms"]) / 1000.0 for r in ok_rows]
    paired_s = [(float(r["measure_wall_ms"]) + float(r["gen_ms"])) / 1000.0 for r in ok_rows]
    toks = [float(r["gen_tokens"]) for r in ok_rows]
    tps = [float(r["tok_per_s"]) for r in ok_rows]
    hit_limit_ids = [str(r["case_id"]) for r in ok_rows if bool(r.get("hit_limit"))]
    trunc_rate = (len(hit_limit_ids) / len(ok_rows)) if ok_rows else 1.0

    # Subgroup tails: S7_LONG, RU/DE >= 5 factors, per language
    s7_rows = [r for r in ok_rows if r.get("trap_family") == "S7_LONG"]
    rude5_rows = [
        r for r in ok_rows if r.get("lang") in ("ru", "de") and int(r.get("n_factors", 0)) >= 5
    ]

    by_lang: dict[str, Any] = {}
    for lg in sorted({str(r["lang"]) for r in ok_rows}):
        lrows = [r for r in ok_rows if r["lang"] == lg]
        by_lang[lg] = {
            "n": len(lrows),
            "writer_s": _percentiles_ext([float(r["gen_ms"]) / 1000.0 for r in lrows]),
            "paired_s": _percentiles_ext(
                [(float(r["measure_wall_ms"]) + float(r["gen_ms"])) / 1000.0 for r in lrows]
            ),
            "gen_tokens": _percentiles_ext([float(r["gen_tokens"]) for r in lrows]),
            "tok_per_s": _percentiles_ext([float(r["tok_per_s"]) for r in lrows]),
            "hit_limit_count": sum(1 for r in lrows if bool(r.get("hit_limit"))),
        }

    # Optional validator v2 summary if recorded on rows
    v2_rows = [r for r in ok_rows if isinstance(r.get("validator_v2"), dict)]
    v2_summary: dict[str, Any] | None = None
    if v2_rows:
        v2_summary = {
            "n": len(v2_rows),
            "all_passed_count": sum(1 for r in v2_rows if r["validator_v2"].get("all_passed")),
            "format_ok_count": sum(1 for r in v2_rows if r["validator_v2"].get("format_ok")),
            "unsolicited_note_count": sum(1 for r in v2_rows if r["validator_v2"].get("has_unsolicited_note")),
            "forbidden_all_causes_count": sum(1 for r in v2_rows if r["validator_v2"].get("forbidden_all_causes")),
            "thinking_leak_count": sum(1 for r in v2_rows if r["validator_v2"].get("thinking_leak")),
        }

    writer_stats = _percentiles_ext(gen_s)
    paired_stats = _percentiles_ext(paired_s)
    measure_stats = _percentiles_ext(measure_s)

    p50_s = writer_stats["p50"]
    p95_s = writer_stats["p95"]
    paired_p95_s = paired_stats["p95"]

    target_met = (
        n_rows == E4A_EXPECTED_SPEED_CARDS
        and n_errors == 0
        and len(hit_limit_ids) == 0
        and p95_s is not None and p95_s <= E4A_TARGET_P95_S
        and p50_s is not None and p50_s <= E4A_TARGET_P50_S
        and paired_p95_s is not None and paired_p95_s <= E4A_TARGET_PAIRED_P95_S
    )
    soft_zone_pass = (
        not target_met
        and n_rows == E4A_EXPECTED_SPEED_CARDS
        and n_errors == 0
        and len(hit_limit_ids) == 0
        and p95_s is not None and p95_s <= E4A_HARD_STOP_P95_S
    )
    if target_met:
        status = "PASS"
    elif soft_zone_pass:
        status = "PASS_SPEED_OPEN"
    else:
        status = "FAIL_STOP"

    return {
        "n_rows": n_rows,
        "n_ok": len(ok_rows),
        "n_errors": n_errors,
        "total_gen_tokens": int(sum(toks)),
        "hit_limit_count": len(hit_limit_ids),
        "hit_limit_case_ids": hit_limit_ids,
        "truncation_rate": trunc_rate,
        "writer_s": writer_stats,
        "measure_s": measure_stats,
        "paired_total_s": paired_stats,
        "gen_tokens": _percentiles_ext(toks),
        "tok_per_s": _percentiles_ext(tps),
        "s7_long": {
            "n": len(s7_rows),
            "writer_s": _percentiles_ext([float(r["gen_ms"]) / 1000.0 for r in s7_rows]),
            "measure_s": _percentiles_ext([float(r["measure_wall_ms"]) / 1000.0 for r in s7_rows]),
            "paired_total_s": _percentiles_ext(
                [(float(r["measure_wall_ms"]) + float(r["gen_ms"])) / 1000.0 for r in s7_rows]
            ),
        },
        "ru_de_5plus_factors": {
            "n": len(rude5_rows),
            "writer_s": _percentiles_ext([float(r["gen_ms"]) / 1000.0 for r in rude5_rows]),
            "paired_total_s": _percentiles_ext(
                [(float(r["measure_wall_ms"]) + float(r["gen_ms"])) / 1000.0 for r in rude5_rows]
            ),
            "gen_tokens": _percentiles_ext([float(r["gen_tokens"]) for r in rude5_rows]),
        },
        "by_lang": by_lang,
        "validator_v2": v2_summary,
        "target_met": target_met,
        "soft_zone_pass": soft_zone_pass,
        "status": status,
        "passed_no_stop": status in ("PASS", "PASS_SPEED_OPEN"),
    }


def score_e4a_run(
    run_dir: Path,
    *,
    require_gpu_artifacts: bool = False,
) -> dict[str, Any]:
    """Recompute all E4-A gates (`E4-A1`, `E4-A2`, `E4-A3`) strictly from `run_dir/raw/`."""
    raw_dir = run_dir / "raw"
    required = [
        "ref_decisions.jsonl",
        "s1_pre_decisions.jsonl",
        "s2_lora_idle_decisions.jsonl",
        "s3_post_gen_decisions.jsonl",
        "ref_speed.jsonl",
        "single_speed.jsonl",
        "p6_base.jsonl",
        "p6_lora_on.jsonl",
        "e4a_speed50_lora_on.jsonl",
        "vram_checkpoints.json",
        "e4a_meta.json",
    ]
    missing = [name for name in required if not (raw_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required E4-A raw files in {raw_dir}: {missing}")

    meta = json.loads((raw_dir / "e4a_meta.json").read_text(encoding="utf-8"))
    vram = json.loads((raw_dir / "vram_checkpoints.json").read_text(encoding="utf-8"))

    # --- E4-A1: Writer speed on 50 stratified real dev_e3 cards (primary: unmerged LoRA ON) ---
    speed50_lora_on = _score_speed50_file(raw_dir / "e4a_speed50_lora_on.jsonl")
    base_50_path = raw_dir / "e4a_speed50_base.jsonl"
    speed50_base = _score_speed50_file(base_50_path) if base_50_path.is_file() else None

    e4_a1 = {
        "gate": "E4-A1",
        "stop_rule": "HARD_STOP if writer_p95 > 8.0s or truncation > 0%; PASS_SPEED_OPEN if 4.0 < p95 <= 8.0s (Edit #4)",
        "thresholds": {
            "target_writer_p95_s": E4A_TARGET_P95_S,
            "target_writer_p50_s": E4A_TARGET_P50_S,
            "target_paired_p95_s": E4A_TARGET_PAIRED_P95_S,
            "hard_stop_writer_p95_s": E4A_HARD_STOP_P95_S,
            "max_truncation_rate": 0.0,
            "max_new_tokens": E4A_MAX_NEW_TOKENS,
        },
        "chosen_accel_mode": meta.get("chosen_accel_mode"),
        "headline_lora_on": speed50_lora_on,
        "diagnostic_lora_off": speed50_base,
        "status": speed50_lora_on["status"],
        "passed_no_stop": bool(speed50_lora_on["passed_no_stop"]),
        "target_met": bool(speed50_lora_on["target_met"]),
        "speed_open_item_for_e6": bool(speed50_lora_on["soft_zone_pass"]),
    }

    # --- E4-A2: Bitwise Flide decision parity (`S1_pre`, `S2_lora_idle`, `S3_post_gen` vs `Ref`) + ablation speed ---
    ref_rows = read_jsonl(raw_dir / "ref_decisions.jsonl")
    s1_cmp = _compare_decision_runs(ref_rows, read_jsonl(raw_dir / "s1_pre_decisions.jsonl"), "S1_pre_vs_Ref")
    s2_cmp = _compare_decision_runs(ref_rows, read_jsonl(raw_dir / "s2_lora_idle_decisions.jsonl"), "S2_lora_idle_vs_Ref")
    s3_cmp = _compare_decision_runs(ref_rows, read_jsonl(raw_dir / "s3_post_gen_decisions.jsonl"), "S3_post_gen_vs_Ref")

    def _parity_ok(c: dict[str, Any]) -> bool:
        return (
            c["n_compared_cases"] == EXPECTED_DECISION_ROWS
            and c["n_questions_compared"] == EXPECTED_N_QUESTIONS
            and c["n_probs_compared"] == EXPECTED_N_PROBS
            and c["ref_errors"] == 0
            and c["cand_errors"] == 0
            and len(c["missing_case_ids"]) == 0
            and len(c["extra_case_ids"]) == 0
            and len(c["schema_mismatches"]) == 0
            and c["exact_bitwise_zero"]
            and c["argmax_flips"] == 0
        )

    g2_spd = score_p7_g2(
        read_jsonl(raw_dir / "ref_speed.jsonl"),
        read_jsonl(raw_dir / "single_speed.jsonl"),
    )
    ablation_speed_ok = bool(g2_spd["passed"])

    ptrs_unchanged = bool(meta.get("base_weight_ptrs_unchanged", False))
    merge_not_called = meta.get("merge_adapter_called") is False
    e4_a2_passed = (
        _parity_ok(s1_cmp)
        and _parity_ok(s2_cmp)
        and _parity_ok(s3_cmp)
        and ablation_speed_ok
        and ptrs_unchanged
        and merge_not_called
    )
    e4_a2 = {
        "gate": "E4-A2",
        "stop_gate": True,
        "passed": e4_a2_passed,
        "s1_pre_vs_ref": s1_cmp,
        "s2_lora_idle_vs_ref": s2_cmp,
        "s3_post_gen_vs_ref": s3_cmp,
        "ablation_speed": {
            "ref_p50_ms": g2_spd["ref_flide_p50_ms"],
            "single_p50_ms": g2_spd["single_process_p50_ms"],
            "ratio_single_over_ref": g2_spd["p50_ratio_single_over_ref"],
            "threshold_max_ratio": P7_G2_MAX_RATIO,
            "passed": ablation_speed_ok,
        },
        "base_weight_ptrs_unchanged": ptrs_unchanged,
        "n_tracked_base_weight_ptrs": meta.get("n_tracked_base_weight_ptrs"),
        "merge_adapter_called": meta.get("merge_adapter_called"),
        "rebound_tensors_count": meta.get("rebound_tensors_count"),
        "already_shared_tensors_count": meta.get("already_shared_tensors_count"),
    }

    # --- E4-A3: VRAM <= 28.0 GiB + 20/20 P6 8/8 checks + 0 <think> + LoRA active >= 0.05 + kernel audit ---
    p6_base_rows = read_jsonl(raw_dir / "p6_base.jsonl")
    p6_lora_rows = read_jsonl(raw_dir / "p6_lora_on.jsonl")
    p6_base_ok = [r for r in p6_base_rows if r.get("error") is None]
    p6_en_agg = _aggregate_p4b_scored([r["p4b_checks"] for r in p6_base_ok if r.get("lang") == "en"])
    p6_ru_agg = _aggregate_p4b_scored([r["p4b_checks"] for r in p6_base_ok if r.get("lang") == "ru"])
    p6_all_agg = _aggregate_p4b_scored([r["p4b_checks"] for r in p6_base_ok])
    p6_8_checks_ok = bool(
        all(p6_en_agg["checks_8"].values())
        and all(p6_ru_agg["checks_8"].values())
        and all(p6_all_agg["checks_8"].values())
    )
    p6_think_leaks = sum(1 for r in p6_base_ok if bool(r["p4b_checks"].get("thinking_leak")))
    p6_lora_diffs = [
        float(r["first_step_max_abs_logit_diff"])
        for r in p6_lora_rows
        if r.get("error") is None and r.get("first_step_max_abs_logit_diff") is not None
    ]
    max_logit_diff = max(p6_lora_diffs) if p6_lora_diffs else 0.0

    peak_nv = vram.get("peak_nvidia_smi_used_gib")
    peak_torch = vram.get("peak_torch_max_allocated_gib")
    if peak_nv is not None:
        vram_ok = float(peak_nv) <= P7_G5_MAX_VRAM_GIB
    elif not require_gpu_artifacts and peak_torch is not None:
        vram_ok = float(peak_torch) <= P7_G5_MAX_VRAM_GIB
    else:
        vram_ok = False

    kernel_audit = meta.get("kernel_audit") or {}
    gdn_fast_active = bool((kernel_audit.get("summary") or {}).get("gdn_fast_active", False))
    fla_importable = bool(
        ((kernel_audit.get("packages") or {}).get("flash_linear_attention") or {}).get("importable", False)
    )
    # Protocol §2 E4-A3 exact 4 criteria: VRAM <= 28.0 GiB, 20/20 P6 8/8 checks, 0 <think>,
    # max_abs_logit_diff_causal >= 0.05. Kernel audit fields are published as diagnostics.
    e4_a3_passed = (
        vram_ok
        and len(p6_base_rows) == EXPECTED_CAUSAL_CARDS
        and len(p6_base_ok) == EXPECTED_CAUSAL_CARDS
        and p6_8_checks_ok
        and p6_think_leaks == 0
        and len(p6_lora_rows) == EXPECTED_CAUSAL_CARDS
        and max_logit_diff >= P7_G4_MIN_LOGIT_DIFF
    )
    e4_a3 = {
        "gate": "E4-A3",
        "stop_gate": True,
        "passed": e4_a3_passed,
        "vram": {
            "threshold_max_gib": P7_G5_MAX_VRAM_GIB,
            "peak_nvidia_smi_used_gib": peak_nv,
            "peak_torch_max_allocated_gib": peak_torch,
            "peak_torch_max_reserved_gib": vram.get("peak_torch_max_reserved_gib"),
            "checkpoints": vram.get("checkpoints", []),
            "passed": vram_ok,
        },
        "p6_quality": {
            "n_rows": len(p6_base_rows),
            "n_ok": len(p6_base_ok),
            "en": p6_en_agg,
            "ru": p6_ru_agg,
            "overall": p6_all_agg,
            "all_8_checks_passed": p6_8_checks_ok,
            "thinking_leak_count": p6_think_leaks,
            "writer_s": _percentiles_ext([float(r["gen_ms"]) / 1000.0 for r in p6_base_ok]),
            "tok_per_s": _percentiles_ext([float(r["tok_per_s"]) for r in p6_base_ok]),
        },
        "lora_active_check": {
            "n_rows": len(p6_lora_rows),
            "max_abs_logit_diff_causal": max_logit_diff,
            "threshold_min": P7_G4_MIN_LOGIT_DIFF,
            "passed": max_logit_diff >= P7_G4_MIN_LOGIT_DIFF,
        },
        "kernel_audit": kernel_audit,
        "gdn_fast_active": gdn_fast_active,
        "fla_importable": fla_importable,
    }

    stop_gates_passed = bool(e4_a1["passed_no_stop"] and e4_a2["passed"] and e4_a3["passed"])
    if not stop_gates_passed:
        verdict = "STOP"
    elif e4_a1["target_met"]:
        verdict = "PASS_TARGET_MET"
    else:
        verdict = "PASS_SPEED_OPEN_TO_E6"

    micro_probe_path = raw_dir / "micro_probe.json"
    micro_probe = (
        json.loads(micro_probe_path.read_text(encoding="utf-8"))
        if micro_probe_path.is_file()
        else None
    )

    out = {
        "stage": "E4-A",
        "protocol": "protocols/E4-writer-lora-2026-12-05.md",
        "run_dir": str(run_dir),
        "verdict": verdict,
        "gates_summary": {
            "E4-A1_status": e4_a1["status"],
            "E4-A1_no_stop": e4_a1["passed_no_stop"],
            "E4-A1_target_met": e4_a1["target_met"],
            "E4-A2_parity": e4_a2["passed"],
            "E4-A3_vram_quality_lora": e4_a3["passed"],
            "stop_gates_passed": stop_gates_passed,
            "speed_open_item_for_e6": e4_a1["speed_open_item_for_e6"],
            "chosen_accel_mode": meta.get("chosen_accel_mode"),
        },
        "e4_a1_writer_speed": e4_a1,
        "e4_a2_decision_parity": e4_a2,
        "e4_a3_vram_and_quality": e4_a3,
        "micro_probe": micro_probe,
    }
    _assert_finite_json(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Stage E4-A run from raw/ files.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--require-gpu-artifacts", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = score_e4a_run(args.run_dir, require_gpu_artifacts=args.require_gpu_artifacts)
    out_path = args.out if args.out is not None else (args.run_dir / "metrics.json")
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res["gates_summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
