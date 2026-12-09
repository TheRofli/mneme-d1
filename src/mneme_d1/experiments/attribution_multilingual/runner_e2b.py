"""Stage E2b execution runner against a live OmniJev/Flide `/v1/systemone` endpoint.

Executes all 3 Stage E2b tasks sequentially (`calib_e2b`, `eval_e2b`, `eval_t7_flat_loo`)
strictly following `protocols/E2b-attribution-rerun-2026-12-04.md` §§2–5:
- Disputed-only `log_odds` calibration (`theta_min_logit = max(0.20, Q_0.90)`,
  `theta_logit_q99 = max(0.20, Q_0.99)`) saved to `raw/calibrated_thresholds_e2b.json`.
- Primary selection rule Rule B (`relative_bg_logit`, `k=4.0`), `completeness v2`,
  auto-`Shapley-5` on incomplete short (`flat_loo`) non-empty inputs, `?debias=3` on
  multi-choice (`>= 3` options), and 1-pass `format_unstable` probe.
- Line-by-line flushing to `runs/<run>/raw/*.jsonl` + full reproducibility metadata
  (`config.yaml`, `cmd.txt`, `env.txt`, `seed.txt`, `git_commit.txt`,
  `dataset_hashes.sha256`, optional `model_hashes.sha256`, `stdout.log`) + 80% budget watchdog.

CLI usage:
  python -m mneme_d1.experiments.attribution_multilingual.runner_e2b \
      --base-url http://127.0.0.1:8001 \
      --data-dir data/raw/e2b_dev \
      --run-dir runs/2026-12-04_E2b_multilang_a100 \
      --git-commit <sha>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from mneme_d1.decision.flide_client import MAX_CONTEXT_TOKENS, FlideClient
from mneme_d1.experiments.serving.runner_client import query_nvidia_vram_gib
from mneme_d1.experiments.serving.schema import read_jsonl
from mneme_d1.experiments.attribution.runner import (
    _RunLogger,
    _append_jsonl,
    _load_tokenizer_from_model_dir,
    write_e2_metadata,
)
from mneme_d1.experiments.attribution.score_e2 import VALID_TRAP_SHIFT_MIN
from mneme_d1.experiments.attribution_multilingual.score_e2b import (
    BOOTSTRAP_SEED_E2B,
    THETA_EMPTY_E2B,
    THETA_LOGIT_FLOOR_E2B,
    calibrate_e2b_from_calib_rows,
)
from mneme_d1.measure.engine import AttributionConfig, AttributionEngine
from mneme_d1.measure.metrics import total_variation

ALL_E2B_TASKS: tuple[str, ...] = (
    "calib_e2b",
    "eval_e2b",
    "eval_t7_flat_loo",
)


async def run_e2b_suite(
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
    seed: int = BOOTSTRAP_SEED_E2B,
    budget_limit_s: float | None = None,
    cmd_str: str | None = None,
) -> dict[str, Any]:
    """Run selected Stage E2b tasks against `base_url/v1/systemone` and write `raw/*.jsonl`."""
    selected_tasks = list(ALL_E2B_TASKS) if not tasks else list(tasks)
    unknown = [t for t in selected_tasks if t not in ALL_E2B_TASKS]
    if unknown:
        raise ValueError(f"Unknown E2b tasks: {unknown}; valid: {ALL_E2B_TASKS}")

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
            "stage": "E2b",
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
            "ranking_scale": "log_odds",
            "selection_rule": "relative_bg",
            "relative_bg_multiplier": 4.0,
            "theta_logit_floor": THETA_LOGIT_FLOOR_E2B,
            "completeness_version": "v2",
            "theta_empty_v2": THETA_EMPTY_E2B,
            "auto_debias_multichoice": True,
            "run_shapley5_on_incomplete": True,
            "check_format_stability": True,
            "valid_trap_shift_min": VALID_TRAP_SHIFT_MIN,
        }
        effective_cmd = cmd_str or (" ".join(sys.argv))
        write_e2_metadata(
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

        calib_cases = read_jsonl(data_dir / "calib_e2b.jsonl")
        eval_cases = read_jsonl(data_dir / "eval_e2b.jsonl")
        calib_by_id = {c["case_id"]: c for c in calib_cases}

        theta_min_logit = THETA_LOGIT_FLOOR_E2B
        theta_logit_q99 = THETA_LOGIT_FLOOR_E2B
        calib_path = raw_dir / "calibrated_thresholds_e2b.json"
        if calib_path.exists():
            saved_cal = json.loads(calib_path.read_text(encoding="utf-8"))
            theta_min_logit = float(saved_cal["theta_min_logit"])
            theta_logit_q99 = float(saved_cal["theta_logit_q99"])

        summary: dict[str, Any] = {
            "stage": "E2b",
            "tasks_requested": selected_tasks,
            "tasks_completed": [],
            "budget_stopped": False,
            "idle_vram_gib": idle_vram,
        }

        async with FlideClient(
            base_url=base_url,
            timeout_s=timeout_s,
            token_counter=token_counter,
            max_context_tokens=MAX_CONTEXT_TOKENS,
        ) as client:
            engine = AttributionEngine(client)

            # ---------------------------------------------------------------
            # Task 1: calib_e2b (240 cases, disputed-only log_odds calibration)
            # ---------------------------------------------------------------
            if "calib_e2b" in selected_tasks and not _budget_exceeded("calib_e2b"):
                out_p = raw_dir / "calib_e2b.jsonl"
                if out_p.exists():
                    out_p.unlink()
                calib_rows: list[dict[str, Any]] = []
                logger.log(f"Starting task 'calib_e2b' ({len(calib_cases)} cases)...")
                for idx, case in enumerate(calib_cases, 1):
                    if _budget_exceeded(f"calib_e2b[{idx}/{len(calib_cases)}]"):
                        summary["budget_stopped"] = True
                        break
                    pqid = case["primary_qid"]
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="delete",
                        ranking_scale="log_odds",
                        selection_rule="relative_bg",
                        theta_min_logit=THETA_LOGIT_FLOOR_E2B,
                        theta_logit=THETA_LOGIT_FLOOR_E2B,
                        relative_bg_multiplier=4.0,
                        theta_empty=THETA_EMPTY_E2B,
                        completeness_version="v2",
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
                            "split": "calib_e2b",
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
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
                            "split": "calib_e2b",
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "primary_qid": pqid,
                            "effective_debias": eff_db,
                            "card": None,
                            "explain_wall_ms": dt_ms,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(out_p, row)
                    calib_rows.append(row)
                    if idx % 30 == 0 or idx == len(calib_cases):
                        logger.log(f"  calib_e2b progress: {idx}/{len(calib_cases)}")

                if not summary["budget_stopped"] and calib_rows:
                    cal_summary = calibrate_e2b_from_calib_rows(calib_rows, calib_by_id)
                    theta_min_logit = float(cal_summary["theta_min_logit"])
                    theta_logit_q99 = float(cal_summary["theta_logit_q99"])
                    calib_path.write_text(
                        json.dumps(cal_summary, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
                    logger.log(
                        f"Calibrated E2b thresholds saved: theta_min_logit={theta_min_logit:.6f}, "
                        f"theta_logit_q99={theta_logit_q99:.6f} "
                        f"(n_inert_disputed={cal_summary['n_inert_disputed']}/"
                        f"{cal_summary['n_inert_total']}, "
                        f"n_cases_disputed={cal_summary['n_cases_disputed']}/"
                        f"{cal_summary['n_cases_total']}, "
                        f"fallback={cal_summary['calibration_fallback']})"
                    )
                    summary["calibration"] = cal_summary
                    summary["tasks_completed"].append("calib_e2b")
                _update_vram()

            # ---------------------------------------------------------------
            # Task 2: eval_e2b (252 cases: Rule B, completeness v2, auto-Shapley-5,
            #                   auto debias=3, format_unstable + untimed validity probe)
            # ---------------------------------------------------------------
            if (
                "eval_e2b" in selected_tasks
                and not summary["budget_stopped"]
                and not _budget_exceeded("eval_e2b")
            ):
                eval_out_p = raw_dir / "eval_e2b.jsonl"
                if eval_out_p.exists():
                    eval_out_p.unlink()
                logger.log(
                    f"Starting task 'eval_e2b' ({len(eval_cases)} cases; "
                    f"theta_min_logit={theta_min_logit:.4f}, "
                    f"theta_logit_q99={theta_logit_q99:.4f})..."
                )
                for idx, case in enumerate(eval_cases, 1):
                    if _budget_exceeded(f"eval_e2b[{idx}/{len(eval_cases)}]"):
                        summary["budget_stopped"] = True
                        break
                    pqid = case["primary_qid"]
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="delete",
                        ranking_scale="log_odds",
                        selection_rule="relative_bg",
                        theta_min_logit=theta_min_logit,
                        theta_logit=theta_logit_q99,
                        relative_bg_multiplier=4.0,
                        theta_empty=THETA_EMPTY_E2B,
                        completeness_version="v2",
                        force_explain=True,
                        force_flat_loo=False,
                        run_shapley5_on_incomplete=True,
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

                        # Offline untimed dynamic trap-validity probe using the EXACT same debias!
                        wo_ans_q: dict[str, Any] | None = None
                        valid_shift: float | None = None
                        valid_shift_target: float | None = None
                        valid_tv: float | None = None
                        valid_active: bool | None = None
                        if case["state_without_planted"] is not None:
                            wo_all = await client.evaluate_one(
                                case["state_without_planted"],
                                case["questions"],
                                debias=eff_db,
                            )
                            wo_ans_q = wo_all[pqid]
                            chosen = card.chosen
                            valid_shift = abs(
                                float(card.options[chosen]) - float(wo_ans_q["probs"][chosen])
                            )
                            target_opt = (case.get("trap_meta") or {}).get("expected_target_option")
                            if target_opt in card.options and target_opt in wo_ans_q["probs"]:
                                valid_shift_target = abs(
                                    float(card.options[target_opt])
                                    - float(wo_ans_q["probs"][target_opt])
                                )
                            valid_tv = total_variation(card.options, wo_ans_q["probs"])
                            valid_active = bool(valid_shift >= VALID_TRAP_SHIFT_MIN)

                        row = {
                            "case_id": case["case_id"],
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "primary_qid": pqid,
                            "expected_empty_flag": case["expected_empty_flag"],
                            "effective_debias": eff_db,
                            "card": card_dict,
                            "explain_wall_ms": explain_ms,
                            "without_planted_answer": wo_ans_q,
                            "valid_trap_shift": valid_shift,
                            "valid_trap_shift_target_opt": valid_shift_target,
                            "valid_trap_tv": valid_tv,
                            "valid_trap_active": valid_active,
                            "error": None,
                        }
                    except Exception as exc:
                        explain_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "primary_qid": pqid,
                            "expected_empty_flag": case["expected_empty_flag"],
                            "effective_debias": eff_db,
                            "card": None,
                            "explain_wall_ms": explain_ms,
                            "without_planted_answer": None,
                            "valid_trap_shift": None,
                            "valid_trap_shift_target_opt": None,
                            "valid_trap_tv": None,
                            "valid_trap_active": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(eval_out_p, row)
                    if idx % 30 == 0 or idx == len(eval_cases):
                        logger.log(f"  eval_e2b progress: {idx}/{len(eval_cases)}")

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("eval_e2b")

            # ---------------------------------------------------------------
            # Task 3: eval_t7_flat_loo (24 T7 cases with force_flat_loo=True)
            # ---------------------------------------------------------------
            if (
                "eval_t7_flat_loo" in selected_tasks
                and not summary["budget_stopped"]
                and not _budget_exceeded("eval_t7_flat_loo")
            ):
                t7_cases = [c for c in eval_cases if c["trap_family"] == "T7"]
                out_p = raw_dir / "eval_t7_flat_loo.jsonl"
                if out_p.exists():
                    out_p.unlink()
                logger.log(f"Starting task 'eval_t7_flat_loo' ({len(t7_cases)} T7 cases)...")
                for idx, case in enumerate(t7_cases, 1):
                    if _budget_exceeded(f"eval_t7_flat_loo[{idx}/{len(t7_cases)}]"):
                        summary["budget_stopped"] = True
                        break
                    pqid = case["primary_qid"]
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="delete",
                        ranking_scale="log_odds",
                        selection_rule="relative_bg",
                        theta_min_logit=theta_min_logit,
                        theta_logit=theta_logit_q99,
                        relative_bg_multiplier=4.0,
                        theta_empty=THETA_EMPTY_E2B,
                        completeness_version="v2",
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
                            "trap_family": "T7",
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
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
                            "trap_family": "T7",
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "primary_qid": pqid,
                            "effective_debias": eff_db,
                            "card": None,
                            "explain_wall_ms": dt_ms,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(out_p, row)
                    if idx % 6 == 0 or idx == len(t7_cases):
                        logger.log(f"  eval_t7_flat_loo progress: {idx}/{len(t7_cases)}")

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("eval_t7_flat_loo")

        summary["peak_vram_gib"] = peak_vram
        summary["total_wall_s"] = time.perf_counter() - t_run_start
        logger.log(
            f"Stage E2b runner finished in {summary['total_wall_s']:.1f}s "
            f"(completed={summary['tasks_completed']}, budget_stopped={summary['budget_stopped']}, "
            f"peak_vram_gib={peak_vram})."
        )
        return summary
    finally:
        logger.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Stage E2b suite against Flide /v1/systemone.")
    parser.add_argument("--base-url", required=True, help="Flide server URL, e.g. http://127.0.0.1:8001")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/e2b_dev"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config file to copy to run_dir.")
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        choices=list(ALL_E2B_TASKS),
        help="Optional subset of Stage E2b tasks to run (default: all 3).",
    )
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED_E2B)
    parser.add_argument(
        "--budget-limit-s",
        type=float,
        default=None,
        help="Optional total stage wall-clock budget in seconds; stops gracefully at 80%%.",
    )
    args = parser.parse_args()

    asyncio.run(
        run_e2b_suite(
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
        )
    )


if __name__ == "__main__":
    main()
