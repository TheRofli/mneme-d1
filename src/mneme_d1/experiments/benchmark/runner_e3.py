"""Stage E3 execution runner against a live OmniJev/Flide `/v1/systemone` endpoint.

STRICTLY QUARANTINED TO `calib.jsonl`, `dev.jsonl`, AND `tabular_dev.jsonl` — NEVER opens `test.jsonl`!

Executes all 4 Stage E3 tasks (`calib_e3`, `dev_e3`, `dev_s7_flat_loo`, `dev_baselines`)
strictly following `protocols/E3-benchmark-2026-12-05.md` §§2–6:
1. `calib_e3` (240 cases): disputed-only `log_odds` calibration (`theta_min_logit`,
   `theta_logit_q99`) + per-`(lang, inert_template_id)` lexical collision audit
   -> `raw/calib_e3.jsonl` & `raw/calibrated_thresholds_e3.json`.
2. `dev_e3` (360 cases): `AttributionEngine` (`selection_rule="relative_bg_cap"`,
   `completeness_version="v3"`, `auto_debias_multichoice=True`, `check_format_stability=True`,
   `run_shapley5_on_incomplete=False`) + untimed value-substitution ground-truth probes
   (`state_sub_k`, `state_sub_all`) + extra uncapped `Rule B` `p_{-T_rule_b}` probe whenever
   `T_rule_b != T_rule_bcap` -> `raw/dev_e3.jsonl`.
3. `dev_s7_flat_loo` (36 `S7_LONG` cases): flat LOO control -> `raw/dev_s7_flat_loo.jsonl`.
4. `dev_baselines`: runs all 4 mandatory baselines from `baselines.py` (including MIT
   `LightGBM` + exact `TreeSHAP` on `tabular_dev.jsonl`) -> `raw/dev_baselines_summary.json`.

CLI usage:
  python -m mneme_d1.experiments.benchmark.runner_e3 \
      --base-url http://127.0.0.1:8001 \
      --data-dir data/raw/e3_staging \
      --run-dir runs/2026-12-05_E3_benchmark_a100 \
      --git-commit <sha>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mneme_d1.decision.flide_client import MAX_CONTEXT_TOKENS, FlideClient
from mneme_d1.experiments.serving.runner_client import query_nvidia_vram_gib
from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.attribution.runner import (
    _RunLogger,
    _append_jsonl,
    _capture_cmd,
    _load_tokenizer_from_model_dir,
    _write_model_hashes,
)
from mneme_d1.experiments.benchmark.baselines import (
    FORBIDDEN_ALL_CAUSES_PHRASES,
    build_unmeasured_writer_prompt,
    render_raw_factor_table,
    render_template_explanation,
    run_tabular_gbdt_shap_baseline,
)
from mneme_d1.experiments.benchmark.build_e3_suite import build_substituted_state
from mneme_d1.experiments.benchmark.score_e3 import (
    BOOTSTRAP_SEED_E3,
    K_SEL_E3,
    K_WARN_E3,
    THETA_MIN_FLOOR_E3,
    THETA_WARN_FLOOR_E3,
    WARN_CAP_RATIO_E3,
    calibrate_e3_from_calib_rows,
)
from mneme_d1.experiments.benchmark.verify_test_health_blind import (
    THETA_EMPTY_E3,
    evaluate_value_substitution_gt,
)
from mneme_d1.measure.engine import AttributionConfig, AttributionEngine
from mneme_d1.measure.fragments import ablate_state, empty_state_for, fragment_state
from mneme_d1.measure.metrics import select_factors_relative_bg

DEFAULT_E3_TASKS: tuple[str, ...] = (
    "calib_e3",
    "dev_e3",
    "dev_s7_flat_loo",
    "dev_baselines",
)

ALL_E3_TASKS: tuple[str, ...] = (
    "calib_e3",
    "dev_e3",
    "dev_s7_flat_loo",
    "dev_baselines",
    "dev_placeholder_diag",
)

# Strictly NON-TEST files hashed by runner_e3 (test.jsonl is NEVER opened by runner_e3!)
NON_TEST_DATASET_FILES: tuple[str, ...] = (
    "calib.jsonl",
    "dev.jsonl",
    "tabular_dev.jsonl",
)


def _write_non_test_dataset_hashes(
    data_dir: Path,
    out_path: Path,
    logger: _RunLogger,
) -> dict[str, str]:
    """Hash ONLY calib/dev/tabular_dev and cross-check against `manifest.sha256` (NEVER opens `test.jsonl`)."""
    hashes: dict[str, str] = {}
    lines: list[str] = []
    for fname in NON_TEST_DATASET_FILES:
        p = data_dir / fname
        if p.exists():
            digest = sha256_file(p)
            hashes[fname] = digest
            lines.append(f"{digest}  {fname}")

    if not hashes:
        raise FileNotFoundError(f"No E3 non-test JSONL files found in {data_dir}")

    manifest = data_dir / "manifest.sha256"
    if manifest.exists():
        for raw_line in manifest.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                exp_hex, fname = parts[0], parts[1]
                if fname in hashes and hashes[fname] != exp_hex:
                    raise RuntimeError(
                        f"Dataset SHA-256 mismatch for {fname}: expected {exp_hex}, got {hashes[fname]}"
                    )
        logger.log(f"Verified {len(hashes)} non-test dataset files against {manifest}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return hashes


def _write_e3_metadata(
    *,
    run_dir: Path,
    data_dir: Path,
    git_commit: str,
    seed: int,
    cmd_str: str,
    config_payload: dict[str, Any],
    logger: _RunLogger,
    model_dir: Path | None = None,
    config_src: Path | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)

    if config_src is not None and config_src.exists():
        shutil.copy2(config_src, run_dir / "config.yaml")
    else:
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(config_payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
            newline="\n",
        )

    (run_dir / "cmd.txt").write_text(cmd_str + "\n", encoding="utf-8", newline="\n")
    (run_dir / "seed.txt").write_text(f"{seed}\n", encoding="utf-8", newline="\n")
    (run_dir / "git_commit.txt").write_text(git_commit.strip() + "\n", encoding="utf-8", newline="\n")

    uv_bin = shutil.which("uv")
    freeze_out = (
        _capture_cmd([uv_bin, "pip", "freeze", "--python", sys.executable])
        if uv_bin
        else _capture_cmd([sys.executable, "-m", "pip", "freeze"])
    )
    env_sections = [
        "=== platform ===",
        f"{platform.platform()} | python={sys.version}",
        "=== nvidia-smi ===",
        _capture_cmd(["nvidia-smi"]),
        "=== pip freeze ===",
        freeze_out,
    ]
    (run_dir / "env.txt").write_text("\n".join(env_sections) + "\n", encoding="utf-8", newline="\n")

    _write_non_test_dataset_hashes(data_dir, run_dir / "dataset_hashes.sha256", logger)
    if model_dir is not None and model_dir.exists():
        _write_model_hashes(model_dir, run_dir / "model_hashes.sha256", logger)


def adapt_tabular_rows_for_gbdt_baseline(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map `build_e3_suite.py` tabular schema keys (`ground_truth_top_features`, `noise_features`) to `baselines.py`."""
    adapted: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        if "planted_feature_names" not in item:
            item["planted_feature_names"] = list(item.get("ground_truth_top_features") or [])
        if "inert_feature_names" not in item:
            item["inert_feature_names"] = list(item.get("noise_features") or [])
        adapted.append(item)
    return adapted


def run_dev_baselines_task(
    *,
    dev_rows: list[dict[str, Any]],
    dev_cases_by_id: dict[str, dict[str, Any]],
    tabular_dev_path: Path,
    seed: int = BOOTSTRAP_SEED_E3,
) -> dict[str, Any]:
    """Run all 4 mandatory Stage E3 baselines on `dev_e3` + `tabular_dev.jsonl`."""
    ok_dev = [r for r in dev_rows if r.get("error") is None and r.get("card")]

    b1_ok = 0
    b1_err = 0
    b2_ok = 0
    b2_err = 0
    b2_forbidden_hits = 0
    b2_forbidden_samples: list[dict[str, str]] = []
    b2_langs: set[str] = set()
    b3_ok = 0
    b3_err = 0

    for r in ok_dev:
        cid = str(r["case_id"])
        case = dev_cases_by_id[cid]
        lang = str(r["lang"])
        card = r["card"]
        pqid = str(case["primary_qid"])

        try:
            tbl = render_raw_factor_table(card, lang=lang)
            if tbl.strip():
                b1_ok += 1
            else:
                b1_err += 1
        except Exception:
            b1_err += 1

        try:
            txt = render_template_explanation(card, lang=lang)
            if txt.strip():
                b2_ok += 1
                b2_langs.add(lang)
                low = txt.lower()
                for phrase in FORBIDDEN_ALL_CAUSES_PHRASES:
                    if phrase in low:
                        b2_forbidden_hits += 1
                        if len(b2_forbidden_samples) < 5:
                            b2_forbidden_samples.append({"case_id": cid, "lang": lang, "phrase": phrase})
            else:
                b2_err += 1
        except Exception:
            b2_err += 1

        try:
            msgs = build_unmeasured_writer_prompt(
                case["state"],
                case["questions"][pqid],
                card["options"],
                card["chosen"],
                lang=lang,
            )
            if len(msgs) == 2 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user":
                b3_ok += 1
            else:
                b3_err += 1
        except Exception:
            b3_err += 1

    # Baseline 4: MIT LightGBM + exact TreeSHAP per domain on tabular_dev.jsonl
    tab_rows = adapt_tabular_rows_for_gbdt_baseline(read_jsonl(tabular_dev_path))
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tr in tab_rows:
        by_dom[str(tr["domain"])].append(tr)

    dom_results: dict[str, Any] = {}
    total_rows = 0
    total_correct = 0.0
    max_eff_err = 0.0
    recalls_w: list[float] = []
    any_top_w: list[float] = []
    inert_top_w: list[float] = []

    for dom_idx, (dom, d_rows) in enumerate(sorted(by_dom.items())):
        n_folds = min(5, max(2, len(d_rows) // 4))
        res = run_tabular_gbdt_shap_baseline(d_rows, seed=seed + dom_idx * 100, n_folds=n_folds, top_k=3)
        n_d = int(res["n_rows"])
        total_rows += n_d
        total_correct += float(res["cv_accuracy"]) * n_d
        max_eff_err = max(max_eff_err, float(res["max_treeshap_efficiency_err"]))
        recalls_w.append(float(res["mean_planted_recall_topk"]) * n_d)
        any_top_w.append(float(res["any_planted_in_topk"]) * n_d)
        inert_top_w.append(float(res["inert_in_topk_rate"]) * n_d)
        dom_results[dom] = {
            "n_rows": n_d,
            "n_features": int(res["n_features"]),
            "n_classes": int(res["n_classes"]),
            "cv_accuracy": float(res["cv_accuracy"]),
            "max_treeshap_efficiency_err": float(res["max_treeshap_efficiency_err"]),
            "mean_planted_recall_topk": float(res["mean_planted_recall_topk"]),
            "any_planted_in_topk": float(res["any_planted_in_topk"]),
            "inert_in_topk_rate": float(res["inert_in_topk_rate"]),
        }

    b4_summary = {
        "model": "lightgbm_exact_treeshap",
        "license": "MIT",
        "n_rows": total_rows,
        "n_domains": len(dom_results),
        "cv_accuracy": (total_correct / total_rows) if total_rows else 0.0,
        "max_treeshap_efficiency_err": max_eff_err,
        "mean_planted_recall_topk": (sum(recalls_w) / total_rows) if total_rows else 0.0,
        "any_planted_in_topk": (sum(any_top_w) / total_rows) if total_rows else 0.0,
        "inert_in_topk_rate": (sum(inert_top_w) / total_rows) if total_rows else 0.0,
        "by_domain": dom_results,
    }

    return {
        "baseline_1_raw_table": {"n_rendered": b1_ok, "n_errors": b1_err},
        "baseline_2_template_6langs": {
            "n_rendered": b2_ok,
            "n_errors": b2_err,
            "langs_covered": sorted(b2_langs),
            "forbidden_phrase_hits": b2_forbidden_hits,
            "forbidden_samples": b2_forbidden_samples,
        },
        "baseline_3_unmeasured_prompt": {"n_rendered": b3_ok, "n_errors": b3_err},
        "baseline_4_gbdt_treeshap": b4_summary,
    }


async def run_e3_suite(
    *,
    base_url: str,
    data_dir: Path,
    run_dir: Path,
    git_commit: str,
    model_dir: Path | None = None,
    config_src: Path | None = None,
    tasks: list[str] | None = None,
    max_batch_size: int = 16,
    timeout_s: float = 120.0,
    seed: int = BOOTSTRAP_SEED_E3,
    budget_limit_s: float | None = None,
    cmd_str: str | None = None,
    theta_min_quantile: float = 0.90,
    theta_warn_floor: float = THETA_WARN_FLOOR_E3,
    warn_on_unopened_groups: bool = False,
    reuse_from_run: Path | None = None,
) -> dict[str, Any]:
    """Run selected Stage E3 tasks (`calib_e3`, `dev_e3`, `dev_s7_flat_loo`, `dev_baselines`, `dev_placeholder_diag`) — NEVER reads `test.jsonl`."""
    selected_tasks = list(DEFAULT_E3_TASKS) if not tasks else list(tasks)
    unknown = [t for t in selected_tasks if t not in ALL_E3_TASKS]
    if unknown:
        raise ValueError(f"Unknown E3 tasks: {unknown}; valid: {ALL_E3_TASKS}")

    run_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger = _RunLogger(run_dir / "stdout.log")
    t_run_start = time.perf_counter()

    def _budget_exceeded(stage_label: str) -> bool:
        if budget_limit_s is None:
            return False
        elapsed = time.perf_counter() - t_run_start
        if elapsed >= 0.80 * budget_limit_s:
            logger.log(
                f"BUDGET WATCHDOG: elapsed {elapsed:.1f}s >= 80% of limit {budget_limit_s:.1f}s "
                f"at {stage_label}. Stopping gracefully with all raw/ flushed."
            )
            return True
        return False

    try:
        cfg_payload = {
            "stage": "E3",
            "protocol": "protocols/E3-benchmark-2026-12-05.md",
            "base_url": base_url,
            "data_dir": str(data_dir).replace("\\", "/"),
            "run_dir": str(run_dir).replace("\\", "/"),
            "model_dir": str(model_dir).replace("\\", "/") if model_dir else None,
            "git_commit": git_commit,
            "seed": seed,
            "tasks": selected_tasks,
            "max_batch_size": max_batch_size,
            "max_context_tokens": MAX_CONTEXT_TOKENS,
            "timeout_s": timeout_s,
            "budget_limit_s": budget_limit_s,
            "selection_rule": "relative_bg_cap",
            "k_sel": K_SEL_E3,
            "theta_min_floor": THETA_MIN_FLOOR_E3,
            "theta_min_quantile": float(theta_min_quantile),
            "completeness_version": "v3",
            "k_warn": K_WARN_E3,
            "theta_warn_floor": float(theta_warn_floor),
            "warn_cap_ratio": WARN_CAP_RATIO_E3,
            "warn_on_unopened_groups": bool(warn_on_unopened_groups),
            "theta_empty": THETA_EMPTY_E3,
            "reuse_from_run": str(reuse_from_run).replace("\\", "/") if reuse_from_run else None,
            "auto_debias_multichoice": True,
            "check_format_stability": True,
            "run_shapley5_on_incomplete": False,
        }
        reused_provenance: dict[str, str] = {}
        if reuse_from_run is not None:
            src_raw = reuse_from_run / "raw" if (reuse_from_run / "raw").is_dir() else reuse_from_run
            for fname in (
                "calib_e3.jsonl",
                "dev_s7_flat_loo.jsonl",
                "test_gt_elephant1.jsonl",
                "test_health_summary.json",
            ):
                src_f = src_raw / fname
                if src_f.is_file():
                    dst_f = raw_dir / fname
                    if dst_f.resolve() != src_f.resolve():
                        shutil.copy2(src_f, dst_f)
                    reused_provenance[fname] = sha256_file(dst_f)
            cfg_payload["reused_raw_sha256"] = reused_provenance
            logger.log(
                f"Reused {len(reused_provenance)} verified untouched raw files from {src_raw}: "
                + ", ".join(sorted(reused_provenance))
            )
        effective_cmd = cmd_str or (" ".join(sys.argv))
        _write_e3_metadata(
            run_dir=run_dir,
            data_dir=data_dir,
            git_commit=git_commit,
            seed=seed,
            cmd_str=effective_cmd,
            config_payload=cfg_payload,
            logger=logger,
            model_dir=model_dir,
            config_src=config_src,
        )

        token_counter = _load_tokenizer_from_model_dir(model_dir, logger)
        idle_vram = query_nvidia_vram_gib()
        peak_vram = idle_vram

        def _update_vram() -> None:
            nonlocal peak_vram
            cur = query_nvidia_vram_gib()
            if cur is not None and (peak_vram is None or cur > peak_vram):
                peak_vram = cur

        calib_cases = read_jsonl(data_dir / "calib.jsonl")
        dev_cases = read_jsonl(data_dir / "dev.jsonl")
        calib_by_id = {str(c["case_id"]): c for c in calib_cases}
        dev_by_id = {str(c["case_id"]): c for c in dev_cases}

        theta_min_logit = THETA_MIN_FLOOR_E3
        theta_logit_q99 = THETA_MIN_FLOOR_E3
        calib_path = raw_dir / "calibrated_thresholds_e3.json"
        calib_raw_p = raw_dir / "calib_e3.jsonl"
        if "calib_e3" not in selected_tasks and calib_raw_p.exists():
            reused_calib_rows = read_jsonl(calib_raw_p)
            cal_summary = calibrate_e3_from_calib_rows(
                reused_calib_rows,
                calib_by_id,
                theta_min_quantile=theta_min_quantile,
                theta_warn_floor=theta_warn_floor,
            )
            theta_min_logit = float(cal_summary["theta_min_logit"])
            theta_logit_q99 = float(cal_summary["theta_logit_q99"])
            calib_path.write_text(
                json.dumps(cal_summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            logger.log(
                f"Recomputed E3 calibration from reused calib_e3.jsonl "
                f"(q_min={theta_min_quantile}): theta_min_logit={theta_min_logit:.6f}, "
                f"theta_logit_q99={theta_logit_q99:.6f}, theta_warn_floor={theta_warn_floor:.4f}"
            )
        elif calib_path.exists():
            saved_cal = json.loads(calib_path.read_text(encoding="utf-8"))
            theta_min_logit = float(saved_cal["theta_min_logit"])
            theta_logit_q99 = float(saved_cal["theta_logit_q99"])

        summary: dict[str, Any] = {
            "stage": "E3",
            "tasks_requested": selected_tasks,
            "tasks_completed": [],
            "budget_stopped": False,
            "idle_vram_gib": idle_vram,
        }

        dev_rows_cache: list[dict[str, Any]] = []
        dev_out_p = raw_dir / "dev_e3.jsonl"

        async with FlideClient(
            base_url=base_url,
            timeout_s=timeout_s,
            token_counter=token_counter,
            max_context_tokens=MAX_CONTEXT_TOKENS,
        ) as client:
            engine = AttributionEngine(client)

            # ---------------------------------------------------------------
            # Task 1: calib_e3 (240 cases -> disputed log_odds calibration + Nebelgrau audit)
            # ---------------------------------------------------------------
            if "calib_e3" in selected_tasks and not _budget_exceeded("calib_e3"):
                out_p = raw_dir / "calib_e3.jsonl"
                if out_p.exists():
                    out_p.unlink()
                calib_rows: list[dict[str, Any]] = []
                logger.log(f"Starting task 'calib_e3' ({len(calib_cases)} cases)...")
                for idx, case in enumerate(calib_cases, 1):
                    if _budget_exceeded(f"calib_e3[{idx}/{len(calib_cases)}]"):
                        summary["budget_stopped"] = True
                        break
                    pqid = str(case["primary_qid"])
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="delete",
                        ranking_scale="log_odds",
                        selection_rule="relative_bg_cap",
                        theta_min_logit=THETA_MIN_FLOOR_E3,
                        theta_logit=THETA_MIN_FLOOR_E3,
                        relative_bg_multiplier=K_SEL_E3,
                        theta_cap_logit=None,
                        warn_multiplier=K_WARN_E3,
                        theta_warn_floor=theta_warn_floor,
                        warn_cap_ratio=WARN_CAP_RATIO_E3,
                        warn_on_unopened_groups=warn_on_unopened_groups,
                        theta_empty=THETA_EMPTY_E3,
                        completeness_version="v3",
                        force_explain=True,
                        force_flat_loo=False,
                        run_shapley5_on_incomplete=False,
                        auto_debias_multichoice=True,
                        check_format_stability=False,
                        max_batch_size=max_batch_size,
                        debias=1,
                    )
                    eff_db = AttributionEngine._effective_debias(case["questions"], cfg)
                    t0 = time.perf_counter()
                    try:
                        cards = await engine.explain(
                            case["state"], case["questions"], cfg, decision_id=case["case_id"]
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "split": "calib",
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "template_id": case.get("template_id"),
                            "primary_qid": pqid,
                            "effective_debias": eff_db,
                            "card": cards[pqid].to_dict(),
                            "explain_wall_ms": dt_ms,
                            "error": None,
                        }
                    except Exception as exc:
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "split": "calib",
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "template_id": case.get("template_id"),
                            "primary_qid": pqid,
                            "effective_debias": eff_db,
                            "card": None,
                            "explain_wall_ms": dt_ms,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(out_p, row)
                    calib_rows.append(row)
                    if idx % 30 == 0 or idx == len(calib_cases):
                        logger.log(f"  calib_e3 progress: {idx}/{len(calib_cases)}")

                if not summary["budget_stopped"] and calib_rows:
                    cal_summary = calibrate_e3_from_calib_rows(
                        calib_rows,
                        calib_by_id,
                        theta_min_quantile=theta_min_quantile,
                        theta_warn_floor=theta_warn_floor,
                    )
                    theta_min_logit = float(cal_summary["theta_min_logit"])
                    theta_logit_q99 = float(cal_summary["theta_logit_q99"])
                    calib_path.write_text(
                        json.dumps(cal_summary, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
                    n_col = cal_summary["inert_template_audit"]["n_lexical_collisions"]
                    logger.log(
                        f"Calibrated E3 thresholds saved: theta_min_logit={theta_min_logit:.6f}, "
                        f"theta_logit_q99={theta_logit_q99:.6f}, "
                        f"n_inert_disputed={cal_summary['n_inert_disputed']}/{cal_summary['n_inert_total']}, "
                        f"n_lexical_collisions={n_col}"
                    )
                    summary["calibration"] = cal_summary
                    summary["tasks_completed"].append("calib_e3")
                _update_vram()

            # ---------------------------------------------------------------
            # Task 2: dev_e3 (360 cases -> Rule B-cap + sufficiency v3 + value-sub GT + Rule B wo_ans)
            # ---------------------------------------------------------------
            if (
                "dev_e3" in selected_tasks
                and not summary["budget_stopped"]
                and not _budget_exceeded("dev_e3")
            ):
                if dev_out_p.exists():
                    dev_out_p.unlink()
                logger.log(
                    f"Starting task 'dev_e3' ({len(dev_cases)} cases; "
                    f"theta_min_logit={theta_min_logit:.4f}, theta_cap={theta_logit_q99:.4f})..."
                )
                n_rule_b_diff = 0
                for idx, case in enumerate(dev_cases, 1):
                    if _budget_exceeded(f"dev_e3[{idx}/{len(dev_cases)}]"):
                        summary["budget_stopped"] = True
                        break
                    pqid = str(case["primary_qid"])
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="delete",
                        ranking_scale="log_odds",
                        selection_rule="relative_bg_cap",
                        theta_min_logit=theta_min_logit,
                        theta_logit=theta_logit_q99,
                        relative_bg_multiplier=K_SEL_E3,
                        theta_cap_logit=theta_logit_q99,
                        warn_multiplier=K_WARN_E3,
                        theta_warn_floor=theta_warn_floor,
                        warn_cap_ratio=WARN_CAP_RATIO_E3,
                        warn_on_unopened_groups=warn_on_unopened_groups,
                        theta_empty=THETA_EMPTY_E3,
                        completeness_version="v3",
                        force_explain=True,
                        force_flat_loo=False,
                        run_shapley5_on_incomplete=False,
                        auto_debias_multichoice=True,
                        check_format_stability=True,
                        max_batch_size=max_batch_size,
                        debias=1,
                    )
                    eff_db = AttributionEngine._effective_debias(case["questions"], cfg)
                    t0 = time.perf_counter()
                    try:
                        cards = await engine.explain(
                            case["state"], case["questions"], cfg, decision_id=case["case_id"]
                        )
                        explain_ms = (time.perf_counter() - t0) * 1000.0
                        card = cards[pqid]
                        card_dict = card.to_dict()

                        # Offline untimed batch: value-substitution probes + optional Rule B p_{-T_rule_b}
                        specs = case.get("planted_specs") or []
                        k_n = len(specs)
                        untimed_states: list[Any] = []
                        for k in range(k_n):
                            untimed_states.append(build_substituted_state(case, [k]))
                        has_sub_all = k_n >= 2
                        if has_sub_all:
                            untimed_states.append(build_substituted_state(case, list(range(k_n))))

                        # Determine whether uncapped Rule B selects a different set T_rule_b != T_rule_bcap
                        measured = card_dict["all_measured_fragments"]
                        sel_b, _ = select_factors_relative_bg(
                            measured,
                            theta_min_logit=theta_min_logit,
                            multiplier=K_SEL_E3,
                            theta_cap_logit=None,
                            max_factors=cfg.max_factors,
                        )
                        sel_b_ids = [str(m["id"]) for m in sel_b]
                        sel_bcap_ids = [
                            str(m["id"])
                            for m in list(card_dict["for_factors"]) + list(card_dict["against_factors"])
                        ]
                        rule_b_differs = set(sel_b_ids) != set(sel_bcap_ids)
                        empty_idx: int | None = None
                        wo_b_idx: int | None = None
                        if rule_b_differs:
                            n_rule_b_diff += 1
                            empty_idx = len(untimed_states)
                            untimed_states.append(empty_state_for(case["state"]))
                            if sel_b_ids:
                                frags = fragment_state(case["state"], lang=case["lang"])
                                wo_b_state = ablate_state(
                                    case["state"],
                                    frags,
                                    set(sel_b_ids),
                                    method="delete",
                                    lang=case["lang"],
                                )
                                wo_b_idx = len(untimed_states)
                                untimed_states.append(wo_b_state)

                        untimed_answers: list[dict[str, dict[str, Any]]] = []
                        if untimed_states:
                            untimed_answers = await client.evaluate_batch(
                                [(st, case["questions"]) for st in untimed_states],
                                debias=eff_db,
                                max_batch_size=max_batch_size,
                            )

                        base_ans = {
                            "type": case["questions"][pqid]["type"],
                            "probs": dict(card.options),
                            "argmax": str(card.chosen),
                            "margin": float(card.margin),
                        }
                        sub_solo = [untimed_answers[k][pqid] for k in range(k_n)]
                        sub_all = (
                            untimed_answers[k_n][pqid]
                            if has_sub_all
                            else (sub_solo[0] if k_n == 1 else None)
                        )
                        gt_sub = evaluate_value_substitution_gt(case, base_ans, sub_solo, sub_all)

                        empty_ans_out = untimed_answers[empty_idx][pqid] if empty_idx is not None else None
                        if rule_b_differs:
                            wo_b_ans_out = (
                                untimed_answers[wo_b_idx][pqid] if wo_b_idx is not None else base_ans
                            )
                        else:
                            wo_b_ans_out = None

                        row = {
                            "case_id": case["case_id"],
                            "split": "dev",
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "template_id": case.get("template_id"),
                            "primary_qid": pqid,
                            "expected_empty_flag": case.get("expected_empty_flag"),
                            "effective_debias": eff_db,
                            "card": card_dict,
                            "explain_wall_ms": explain_ms,
                            "gt_sub": gt_sub,
                            "rule_b_selected_ids": sel_b_ids,
                            "rule_b_differs_from_bcap": rule_b_differs,
                            "empty_ans": empty_ans_out,
                            "without_selected_rule_b_ans": wo_b_ans_out,
                            "error": None,
                        }
                    except Exception as exc:
                        explain_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "split": "dev",
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "template_id": case.get("template_id"),
                            "primary_qid": pqid,
                            "expected_empty_flag": case.get("expected_empty_flag"),
                            "effective_debias": eff_db,
                            "card": None,
                            "explain_wall_ms": explain_ms,
                            "gt_sub": None,
                            "rule_b_selected_ids": None,
                            "rule_b_differs_from_bcap": None,
                            "empty_ans": None,
                            "without_selected_rule_b_ans": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(dev_out_p, row)
                    dev_rows_cache.append(row)
                    if idx % 30 == 0 or idx == len(dev_cases):
                        logger.log(
                            f"  dev_e3 progress: {idx}/{len(dev_cases)} "
                            f"(rule_b_diff_cases={n_rule_b_diff})"
                        )

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("dev_e3")
            elif dev_out_p.exists():
                dev_rows_cache = read_jsonl(dev_out_p)

            # ---------------------------------------------------------------
            # Task 3: dev_s7_flat_loo (36 S7_LONG cases with force_flat_loo=True)
            # ---------------------------------------------------------------
            if (
                "dev_s7_flat_loo" in selected_tasks
                and not summary["budget_stopped"]
                and not _budget_exceeded("dev_s7_flat_loo")
            ):
                s7_cases = [c for c in dev_cases if c["trap_family"] == "S7_LONG"]
                out_p = raw_dir / "dev_s7_flat_loo.jsonl"
                if out_p.exists():
                    out_p.unlink()
                logger.log(f"Starting task 'dev_s7_flat_loo' ({len(s7_cases)} S7_LONG cases)...")
                for idx, case in enumerate(s7_cases, 1):
                    if _budget_exceeded(f"dev_s7_flat_loo[{idx}/{len(s7_cases)}]"):
                        summary["budget_stopped"] = True
                        break
                    pqid = str(case["primary_qid"])
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="delete",
                        ranking_scale="log_odds",
                        selection_rule="relative_bg_cap",
                        theta_min_logit=theta_min_logit,
                        theta_logit=theta_logit_q99,
                        relative_bg_multiplier=K_SEL_E3,
                        theta_cap_logit=theta_logit_q99,
                        warn_multiplier=K_WARN_E3,
                        theta_warn_floor=theta_warn_floor,
                        warn_cap_ratio=WARN_CAP_RATIO_E3,
                        warn_on_unopened_groups=warn_on_unopened_groups,
                        theta_empty=THETA_EMPTY_E3,
                        completeness_version="v3",
                        force_explain=True,
                        force_flat_loo=True,
                        run_shapley5_on_incomplete=False,
                        auto_debias_multichoice=True,
                        check_format_stability=False,
                        max_batch_size=max_batch_size,
                        debias=1,
                    )
                    eff_db = AttributionEngine._effective_debias(case["questions"], cfg)
                    t0 = time.perf_counter()
                    try:
                        cards = await engine.explain(
                            case["state"], case["questions"], cfg, decision_id=case["case_id"]
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "split": "dev",
                            "trap_family": "S7_LONG",
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "template_id": case.get("template_id"),
                            "primary_qid": pqid,
                            "effective_debias": eff_db,
                            "card": cards[pqid].to_dict(),
                            "explain_wall_ms": dt_ms,
                            "error": None,
                        }
                    except Exception as exc:
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "split": "dev",
                            "trap_family": "S7_LONG",
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "template_id": case.get("template_id"),
                            "primary_qid": pqid,
                            "effective_debias": eff_db,
                            "card": None,
                            "explain_wall_ms": dt_ms,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(out_p, row)
                    if idx % 6 == 0 or idx == len(s7_cases):
                        logger.log(f"  dev_s7_flat_loo progress: {idx}/{len(s7_cases)}")

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("dev_s7_flat_loo")

            # ---------------------------------------------------------------
            # Task 5 (Diagnostic, ADR-032 Condition #3): dev_placeholder_diag
            # Runs method="placeholder" on all 342 non-S6_EMPTY Dev cases (252 MF + 90 S1+S2+S3)
            # ---------------------------------------------------------------
            if (
                "dev_placeholder_diag" in selected_tasks
                and not summary["budget_stopped"]
                and not _budget_exceeded("dev_placeholder_diag")
            ):
                if not dev_rows_cache and dev_out_p.exists():
                    dev_rows_cache = read_jsonl(dev_out_p)
                gt_sub_by_id = {
                    str(r["case_id"]): r.get("gt_sub")
                    for r in dev_rows_cache
                    if r.get("gt_sub") is not None
                }
                ph_cases = [c for c in dev_cases if c["trap_family"] != "S6_EMPTY"]
                ph_out_p = raw_dir / "dev_placeholder_diag.jsonl"
                if ph_out_p.exists():
                    ph_out_p.unlink()
                logger.log(
                    f"Starting diagnostic task 'dev_placeholder_diag' ({len(ph_cases)} cases; "
                    f"method='placeholder', theta_min={theta_min_logit:.4f}, cap={theta_logit_q99:.4f})..."
                )
                n_ph_rule_b_diff = 0
                for idx, case in enumerate(ph_cases, 1):
                    if _budget_exceeded(f"dev_placeholder_diag[{idx}/{len(ph_cases)}]"):
                        summary["budget_stopped"] = True
                        break
                    pqid = str(case["primary_qid"])
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="placeholder",
                        ranking_scale="log_odds",
                        selection_rule="relative_bg_cap",
                        theta_min_logit=theta_min_logit,
                        theta_logit=theta_logit_q99,
                        relative_bg_multiplier=K_SEL_E3,
                        theta_cap_logit=theta_logit_q99,
                        warn_multiplier=K_WARN_E3,
                        theta_warn_floor=theta_warn_floor,
                        warn_cap_ratio=WARN_CAP_RATIO_E3,
                        warn_on_unopened_groups=warn_on_unopened_groups,
                        theta_empty=THETA_EMPTY_E3,
                        completeness_version="v3",
                        force_explain=True,
                        force_flat_loo=False,
                        run_shapley5_on_incomplete=False,
                        auto_debias_multichoice=True,
                        check_format_stability=False,
                        max_batch_size=max_batch_size,
                        debias=1,
                    )
                    eff_db = AttributionEngine._effective_debias(case["questions"], cfg)
                    t0 = time.perf_counter()
                    try:
                        cards = await engine.explain(
                            case["state"], case["questions"], cfg, decision_id=case["case_id"]
                        )
                        explain_ms = (time.perf_counter() - t0) * 1000.0
                        card = cards[pqid]
                        card_dict = card.to_dict()

                        measured = card_dict["all_measured_fragments"]
                        sel_b, _ = select_factors_relative_bg(
                            measured,
                            theta_min_logit=theta_min_logit,
                            multiplier=K_SEL_E3,
                            theta_cap_logit=None,
                            max_factors=cfg.max_factors,
                        )
                        sel_b_ids = [str(m["id"]) for m in sel_b]
                        sel_bcap_ids = [
                            str(m["id"])
                            for m in list(card_dict["for_factors"]) + list(card_dict["against_factors"])
                        ]
                        rule_b_differs = set(sel_b_ids) != set(sel_bcap_ids)
                        empty_ans_out = None
                        wo_b_ans_out = None
                        if rule_b_differs:
                            n_ph_rule_b_diff += 1
                            extra_states: list[Any] = [empty_state_for(case["state"])]
                            if sel_b_ids:
                                frags = fragment_state(case["state"], lang=case["lang"])
                                extra_states.append(
                                    ablate_state(
                                        case["state"],
                                        frags,
                                        set(sel_b_ids),
                                        method="placeholder",
                                        lang=case["lang"],
                                    )
                                )
                            extra_res = await client.evaluate_batch(
                                [(st, case["questions"]) for st in extra_states],
                                debias=eff_db,
                                max_batch_size=max_batch_size,
                            )
                            empty_ans_out = extra_res[0][pqid]
                            if sel_b_ids:
                                wo_b_ans_out = extra_res[1][pqid]
                            else:
                                wo_b_ans_out = {
                                    "type": case["questions"][pqid]["type"],
                                    "probs": dict(card.options),
                                    "argmax": str(card.chosen),
                                    "margin": float(card.margin),
                                }

                        row = {
                            "case_id": case["case_id"],
                            "split": "dev",
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "template_id": case.get("template_id"),
                            "primary_qid": pqid,
                            "ablation_method": "placeholder",
                            "effective_debias": eff_db,
                            "card": card_dict,
                            "explain_wall_ms": explain_ms,
                            "gt_sub": gt_sub_by_id.get(str(case["case_id"])),
                            "rule_b_selected_ids": sel_b_ids,
                            "rule_b_differs_from_bcap": rule_b_differs,
                            "empty_ans": empty_ans_out,
                            "without_selected_rule_b_ans": wo_b_ans_out,
                            "error": None,
                        }
                    except Exception as exc:
                        explain_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "split": "dev",
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "template_id": case.get("template_id"),
                            "primary_qid": pqid,
                            "ablation_method": "placeholder",
                            "effective_debias": eff_db,
                            "card": None,
                            "explain_wall_ms": explain_ms,
                            "gt_sub": gt_sub_by_id.get(str(case["case_id"])),
                            "rule_b_selected_ids": None,
                            "rule_b_differs_from_bcap": None,
                            "empty_ans": None,
                            "without_selected_rule_b_ans": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(ph_out_p, row)
                    if idx % 30 == 0 or idx == len(ph_cases):
                        logger.log(
                            f"  dev_placeholder_diag progress: {idx}/{len(ph_cases)} "
                            f"(rule_b_diff={n_ph_rule_b_diff})"
                        )

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("dev_placeholder_diag")

        # ---------------------------------------------------------------
        # Task 4: dev_baselines (4 baselines on dev_e3 + tabular_dev.jsonl)
        # ---------------------------------------------------------------
        if (
            "dev_baselines" in selected_tasks
            and not summary["budget_stopped"]
            and not _budget_exceeded("dev_baselines")
        ):
            if not dev_rows_cache and dev_out_p.exists():
                dev_rows_cache = read_jsonl(dev_out_p)
            logger.log("Starting task 'dev_baselines' (4 mandatory baselines)...")
            bl_summary = run_dev_baselines_task(
                dev_rows=dev_rows_cache,
                dev_cases_by_id=dev_by_id,
                tabular_dev_path=data_dir / "tabular_dev.jsonl",
                seed=seed,
            )
            (raw_dir / "dev_baselines_summary.json").write_text(
                json.dumps(bl_summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            logger.log(
                f"Baselines complete: forbidden_hits={bl_summary['baseline_2_template_6langs']['forbidden_phrase_hits']}, "
                f"max_treeshap_err={bl_summary['baseline_4_gbdt_treeshap']['max_treeshap_efficiency_err']:.2e}"
            )
            summary["baselines"] = bl_summary
            summary["tasks_completed"].append("dev_baselines")

        summary["peak_vram_gib"] = peak_vram
        summary["total_wall_s"] = time.perf_counter() - t_run_start
        logger.log(
            f"Stage E3 runner finished in {summary['total_wall_s']:.1f}s "
            f"(completed={summary['tasks_completed']}, budget_stopped={summary['budget_stopped']})."
        )
        return summary
    finally:
        logger.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute Stage E3 calib+dev+baselines suite (strictly NEVER opens test.jsonl)."
    )
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--tasks", nargs="*", default=None, choices=list(ALL_E3_TASKS))
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED_E3)
    parser.add_argument(
        "--budget-limit-s",
        type=float,
        default=None,
        help="Optional total stage wall-clock budget in seconds; stops gracefully at 80%%.",
    )
    parser.add_argument("--theta-min-quantile", type=float, default=0.90)
    parser.add_argument("--theta-warn-floor", type=float, default=THETA_WARN_FLOOR_E3)
    parser.add_argument("--warn-on-unopened-groups", action="store_true")
    parser.add_argument("--reuse-from-run", type=Path, default=None)
    args = parser.parse_args()

    asyncio.run(
        run_e3_suite(
            base_url=args.base_url,
            data_dir=args.data_dir,
            run_dir=args.run_dir,
            git_commit=args.git_commit,
            model_dir=args.model_dir,
            config_src=args.config,
            tasks=args.tasks,
            max_batch_size=args.max_batch_size,
            timeout_s=args.timeout_s,
            seed=args.seed,
            budget_limit_s=args.budget_limit_s,
            cmd_str=" ".join(sys.argv),
            theta_min_quantile=args.theta_min_quantile,
            theta_warn_floor=args.theta_warn_floor,
            warn_on_unopened_groups=args.warn_on_unopened_groups,
            reuse_from_run=args.reuse_from_run,
        )
    )


if __name__ == "__main__":
    main()
