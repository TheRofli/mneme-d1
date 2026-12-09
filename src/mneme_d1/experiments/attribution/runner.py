"""Stage E2 execution runner against a live OmniJev/Flide `/v1/systemone` endpoint.

Executes all 8 Stage E2 tasks sequentially (`calib`, `eval_delete`, `eval_placeholder`,
`eval_t7_flat_loo`, `eval_shapley5`, `eval_b4_order`, `eval_b7_multiq`, `eval_cosmetic`),
flushing every record line-by-line to `runs/<run>/raw/*.jsonl` and writing full
reproducibility metadata (`config.yaml`, `cmd.txt`, `env.txt`, `seed.txt`,
`git_commit.txt`, `dataset_hashes.sha256`, optional `model_hashes.sha256`, `stdout.log`).

CLI usage:
  python -m mneme_d1.experiments.attribution.runner \
      --base-url http://127.0.0.1:8001 \
      --data-dir data/raw/e2_dev \
      --run-dir runs/2026-12-04_E2_attribution_a100 \
      --git-commit <sha>
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from mneme_d1.decision.flide_client import MAX_CONTEXT_TOKENS, FlideClient
from mneme_d1.experiments.serving.runner_client import query_nvidia_vram_gib
from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.attribution.score_e2 import (
    THETA_EMPTY_PROTOCOL,
    THETA_LOGIT_FLOOR,
    THETA_PROB_FLOOR,
    VALID_TRAP_SHIFT_MIN,
    calibrate_thresholds_from_calib_rows,
)
from mneme_d1.measure.engine import AttributionConfig, AttributionEngine
from mneme_d1.measure.fragments import fragment_state
from mneme_d1.measure.metrics import total_variation

ALL_E2_TASKS: tuple[str, ...] = (
    "calib",
    "eval_delete",
    "eval_placeholder",
    "eval_t7_flat_loo",
    "eval_shapley5",
    "eval_b4_order",
    "eval_b7_multiq",
    "eval_cosmetic",
)

COSMETIC_VARIANTS: tuple[str, ...] = ("cosmetic_ws", "cosmetic_order")

MODEL_HASH_TARGETS: tuple[str, ...] = (
    "model.safetensors",
    "config.json",
    "readout.json",
    "serve.patch",
    "setup.sh",
    "constraints.txt",
)


class _RunLogger:
    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = log_path.open("a", encoding="utf-8", newline="\n")

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _frag_id_num(fid: str) -> int:
    """Numeric sort key for fragment IDs like 'F1'..'F35' (avoids 'F10' < 'F2')."""
    if fid.startswith("F") and fid[1:].isdigit():
        return int(fid[1:])
    return 10**9


def _permute_dict_keys(obj: Any, rng: random.Random) -> Any:
    """Deterministically permute dictionary key order without altering any values."""
    if isinstance(obj, dict):
        keys = list(obj.keys())
        if len(keys) > 1:
            orig = list(keys)
            for _ in range(16):
                rng.shuffle(keys)
                if keys != orig:
                    break
        return {k: _permute_dict_keys(obj[k], rng) for k in keys}
    if isinstance(obj, list):
        return [_permute_dict_keys(v, rng) for v in obj]
    return copy.deepcopy(obj)


def make_cosmetic_variant(
    state: dict[str, Any] | str,
    lang: str,
    variant: str,
    case_idx: int,
    seed: int = 20261204,
) -> tuple[dict[str, Any] | str, int | None]:
    """Return `(variant_state, serialize_json_indent)` preserving 100% of fragments & meaning.

    - `cosmetic_ws`:
      - dict (JSON/mixed): keeps exact dict for JSON leaf fragmentation while sending
        pretty-printed indented JSON (`indent=2`) on the Flide wire (`serialize_json_indent=2`).
      - str (plain text): double-spaces sentence boundaries + outer whitespace padding.
    - `cosmetic_order`:
      - dict (JSON/mixed): deterministic key permutation (`random.Random(seed + case_idx)`).
      - str (plain text): regroups identical sentences into blank-line-separated paragraphs (`\\n\\n`).
    """
    if variant == "cosmetic_ws":
        if isinstance(state, dict):
            return copy.deepcopy(state), 2
        frags = fragment_state(state, lang=lang)
        sents = [f.raw_text for f in frags]
        return ("  " + "  ".join(sents) + "\n"), None

    if variant == "cosmetic_order":
        if isinstance(state, dict):
            return _permute_dict_keys(state, random.Random(seed + case_idx)), None
        frags = fragment_state(state, lang=lang)
        sents = [f.raw_text for f in frags]
        chunk = max(1, (len(sents) + 2) // 3)
        paras = [" ".join(sents[i : i + chunk]) for i in range(0, len(sents), chunk)]
        return "\n\n".join(paras), None

    raise ValueError(f"Unsupported cosmetic variant: {variant!r}")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _capture_cmd(cmd: list[str], timeout: int = 30) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = res.stdout or ""
        if res.stderr:
            out += ("\n" if out else "") + res.stderr
        return out.strip()
    except Exception as exc:
        return f"<unavailable: {exc}>"


def _load_tokenizer_from_model_dir(model_dir: Path | None, logger: _RunLogger) -> Any | None:
    if model_dir is None:
        logger.log("No --model-dir provided; using FlideClient deterministic UTF-8 token estimator.")
        return None
    tok_json = model_dir / "tokenizer.json"
    if tok_json.exists():
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tok_json))
            logger.log(f"Loaded fast Rust tokenizer from {tok_json}")
            return tok
        except Exception as exc:
            logger.log(f"Warning: failed loading {tok_json} ({exc}); falling back to UTF-8 estimator.")
    else:
        logger.log(f"No tokenizer.json at {tok_json}; using FlideClient deterministic UTF-8 token estimator.")
    return None


def _write_dataset_hashes(data_dir: Path, out_path: Path, logger: _RunLogger) -> dict[str, str]:
    jsonl_files = sorted(p for p in data_dir.glob("*.jsonl") if p.is_file())
    if not jsonl_files:
        raise FileNotFoundError(f"No JSONL dataset files found in {data_dir}")

    hashes: dict[str, str] = {}
    lines: list[str] = []
    for p in jsonl_files:
        digest = sha256_file(p)
        hashes[p.name] = digest
        lines.append(f"{digest}  {p.name}")

    # Cross-check against manifest.sha256 if present in data_dir
    manifest = data_dir / "manifest.sha256"
    if manifest.exists():
        for raw_line in manifest.read_text(encoding="utf-8").splitlines():
            raw_line = raw_line.strip()
            if not raw_line or raw_line.startswith("#"):
                continue
            parts = raw_line.split()
            if len(parts) >= 2:
                exp_hex, fname = parts[0], parts[1]
                if fname in hashes and hashes[fname] != exp_hex:
                    raise RuntimeError(
                        f"Dataset SHA-256 mismatch for {fname}: expected {exp_hex}, got {hashes[fname]}"
                    )
        logger.log(f"Verified {len(hashes)} dataset files against {manifest}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return hashes


def _write_model_hashes(model_dir: Path, out_path: Path, logger: _RunLogger) -> None:
    precomputed = model_dir.parent / "model_hashes.sha256"
    if precomputed.exists() and precomputed.stat().st_size > 0:
        shutil.copy2(precomputed, out_path)
        logger.log(f"Copied precomputed model hashes from {precomputed}")
        return
    lines: list[str] = [f"# model_dir={model_dir}"]
    for name in MODEL_HASH_TARGETS:
        p = model_dir / name
        if p.exists():
            lines.append(f"{sha256_file(p)}  {name}")
    if len(lines) > 1:
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        logger.log(f"Computed {len(lines) - 1} model file SHA-256 hashes in {out_path}")


def write_e2_metadata(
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
    """Write all mandatory Stage E2 run metadata files."""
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

    _write_dataset_hashes(data_dir, run_dir / "dataset_hashes.sha256", logger)
    if model_dir is not None and model_dir.exists():
        _write_model_hashes(model_dir, run_dir / "model_hashes.sha256", logger)


async def run_e2_suite(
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
    seed: int = 20261204,
    budget_limit_s: float | None = None,
    cmd_str: str | None = None,
) -> dict[str, Any]:
    """Run selected Stage E2 tasks against `base_url/v1/systemone` and write `raw/*.jsonl`."""
    selected_tasks = list(ALL_E2_TASKS) if not tasks else list(tasks)
    unknown = [t for t in selected_tasks if t not in ALL_E2_TASKS]
    if unknown:
        raise ValueError(f"Unknown E2 tasks: {unknown}; valid: {ALL_E2_TASKS}")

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
            "stage": "E2",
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
            "theta_prob_floor": THETA_PROB_FLOOR,
            "theta_logit_floor": THETA_LOGIT_FLOOR,
            "theta_empty_protocol": THETA_EMPTY_PROTOCOL,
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

        calib_cases = read_jsonl(data_dir / "calib.jsonl")
        eval_main_cases = read_jsonl(data_dir / "eval_main.jsonl")
        b4_cases = read_jsonl(data_dir / "eval_b4_order.jsonl")
        b7_cases = read_jsonl(data_dir / "eval_b7_multiq.jsonl")

        calib_by_id = {c["case_id"]: c for c in calib_cases}
        eval_by_id = {c["case_id"]: c for c in eval_main_cases}

        theta_prob = THETA_PROB_FLOOR
        theta_logit = THETA_LOGIT_FLOOR
        calib_path = raw_dir / "calibrated_thresholds.json"
        if calib_path.exists():
            saved_cal = json.loads(calib_path.read_text(encoding="utf-8"))
            theta_prob = float(saved_cal["theta_prob"])
            theta_logit = float(saved_cal["theta_logit"])

        summary: dict[str, Any] = {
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
            # Task 1: calib (40 cases, flat LOO, delete -> calibrated_thresholds.json)
            # ---------------------------------------------------------------
            if "calib" in selected_tasks and not _budget_exceeded("calib"):
                out_p = raw_dir / "calib.jsonl"
                if out_p.exists():
                    out_p.unlink()
                calib_rows: list[dict[str, Any]] = []
                logger.log(f"Starting task 'calib' ({len(calib_cases)} cases)...")
                for idx, case in enumerate(calib_cases, 1):
                    pqid = case["primary_qid"]
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="delete",
                        ranking_scale="prob",
                        theta_prob=THETA_PROB_FLOOR,
                        theta_logit=THETA_LOGIT_FLOOR,
                        theta_empty=THETA_EMPTY_PROTOCOL,
                        force_explain=True,
                        force_flat_loo=True,
                        max_batch_size=max_batch_size,
                        debias=1,
                    )
                    t0 = time.perf_counter()
                    try:
                        cards = await engine.explain(
                            case["state"], case["questions"], cfg, decision_id=case["case_id"]
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "split": "calib",
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "primary_qid": pqid,
                            "card": cards[pqid].to_dict(),
                            "explain_wall_ms": dt_ms,
                            "error": None,
                        }
                    except Exception as exc:
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "split": "calib",
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "primary_qid": pqid,
                            "card": None,
                            "explain_wall_ms": dt_ms,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(out_p, row)
                    calib_rows.append(row)
                    if idx % 10 == 0 or idx == len(calib_cases):
                        logger.log(f"  calib progress: {idx}/{len(calib_cases)}")

                cal_summary = calibrate_thresholds_from_calib_rows(calib_rows, calib_by_id)
                theta_prob = float(cal_summary["theta_prob"])
                theta_logit = float(cal_summary["theta_logit"])
                calib_path.write_text(
                    json.dumps(cal_summary, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                logger.log(
                    f"Calibrated thresholds saved: theta_prob={theta_prob:.6f}, "
                    f"theta_logit={theta_logit:.6f} (n_inert={cal_summary['n_inert_fragments']})"
                )
                _update_vram()
                summary["calibration"] = cal_summary
                summary["tasks_completed"].append("calib")

            # ---------------------------------------------------------------
            # Task 2: eval_delete (180 cases: T1-T6 flat LOO, T7 group_drilldown + validity probe)
            # ---------------------------------------------------------------
            eval_delete_rows: list[dict[str, Any]] = []
            eval_del_path = raw_dir / "eval_delete.jsonl"
            if "eval_delete" in selected_tasks and not _budget_exceeded("eval_delete"):
                if eval_del_path.exists():
                    eval_del_path.unlink()
                logger.log(
                    f"Starting task 'eval_delete' ({len(eval_main_cases)} cases; "
                    f"theta_prob={theta_prob:.4f}, theta_logit={theta_logit:.4f})..."
                )
                for idx, case in enumerate(eval_main_cases, 1):
                    if _budget_exceeded(f"eval_delete[{idx}/{len(eval_main_cases)}]"):
                        summary["budget_stopped"] = True
                        break
                    pqid = case["primary_qid"]
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="delete",
                        ranking_scale="prob",
                        theta_prob=theta_prob,
                        theta_logit=theta_logit,
                        theta_empty=THETA_EMPTY_PROTOCOL,
                        force_explain=True,
                        force_flat_loo=False,
                        max_batch_size=max_batch_size,
                        debias=1,
                    )
                    t0 = time.perf_counter()
                    try:
                        cards = await engine.explain(
                            case["state"], case["questions"], cfg, decision_id=case["case_id"]
                        )
                        explain_ms = (time.perf_counter() - t0) * 1000.0
                        card = cards[pqid]
                        card_dict = card.to_dict()

                        # Separate offline dynamic trap-validity probe (excluded from explain_wall_ms!)
                        wo_ans_q: dict[str, Any] | None = None
                        valid_shift: float | None = None
                        valid_shift_target: float | None = None
                        valid_tv: float | None = None
                        valid_active: bool | None = None
                        if case["state_without_planted"] is not None:
                            wo_all = await client.evaluate_one(
                                case["state_without_planted"], case["questions"], debias=1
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
                            "card": None,
                            "explain_wall_ms": explain_ms,
                            "without_planted_answer": None,
                            "valid_trap_shift": None,
                            "valid_trap_shift_target_opt": None,
                            "valid_trap_tv": None,
                            "valid_trap_active": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(eval_del_path, row)
                    eval_delete_rows.append(row)
                    if idx % 30 == 0 or idx == len(eval_main_cases):
                        logger.log(f"  eval_delete progress: {idx}/{len(eval_main_cases)}")

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("eval_delete")
            elif eval_del_path.exists():
                eval_delete_rows = read_jsonl(eval_del_path)

            # ---------------------------------------------------------------
            # Task 3: eval_placeholder (all 148 T1-T5 cases, method="placeholder", flat LOO)
            # ---------------------------------------------------------------
            if "eval_placeholder" in selected_tasks and not summary["budget_stopped"] and not _budget_exceeded("eval_placeholder"):
                t1_t5 = [c for c in eval_main_cases if c["trap_family"] in ("T1", "T2", "T3", "T4", "T5")]
                out_p = raw_dir / "eval_placeholder.jsonl"
                if out_p.exists():
                    out_p.unlink()
                logger.log(f"Starting task 'eval_placeholder' ({len(t1_t5)} T1-T5 cases)...")
                for idx, case in enumerate(t1_t5, 1):
                    if _budget_exceeded(f"eval_placeholder[{idx}/{len(t1_t5)}]"):
                        summary["budget_stopped"] = True
                        break
                    pqid = case["primary_qid"]
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="placeholder",
                        ranking_scale="prob",
                        theta_prob=theta_prob,
                        theta_logit=theta_logit,
                        theta_empty=THETA_EMPTY_PROTOCOL,
                        force_explain=True,
                        force_flat_loo=False,
                        max_batch_size=max_batch_size,
                        debias=1,
                    )
                    t0 = time.perf_counter()
                    try:
                        cards = await engine.explain(
                            case["state"], case["questions"], cfg, decision_id=case["case_id"]
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "primary_qid": pqid,
                            "card": cards[pqid].to_dict(),
                            "explain_wall_ms": dt_ms,
                            "error": None,
                        }
                    except Exception as exc:
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": case["case_id"],
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "primary_qid": pqid,
                            "card": None,
                            "explain_wall_ms": dt_ms,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(out_p, row)
                    if idx % 30 == 0 or idx == len(t1_t5):
                        logger.log(f"  eval_placeholder progress: {idx}/{len(t1_t5)}")

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("eval_placeholder")

            # ---------------------------------------------------------------
            # Task 4: eval_t7_flat_loo (all 16 T7 cases with force_flat_loo=True)
            # ---------------------------------------------------------------
            if "eval_t7_flat_loo" in selected_tasks and not summary["budget_stopped"] and not _budget_exceeded("eval_t7_flat_loo"):
                t7_cases = [c for c in eval_main_cases if c["trap_family"] == "T7"]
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
                        ranking_scale="prob",
                        theta_prob=theta_prob,
                        theta_logit=theta_logit,
                        theta_empty=THETA_EMPTY_PROTOCOL,
                        force_explain=True,
                        force_flat_loo=True,
                        max_batch_size=max_batch_size,
                        debias=1,
                    )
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
                            "card": None,
                            "explain_wall_ms": dt_ms,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(out_p, row)
                    if idx % 4 == 0 or idx == len(t7_cases):
                        logger.log(f"  eval_t7_flat_loo progress: {idx}/{len(t7_cases)}")

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("eval_t7_flat_loo")

            # ---------------------------------------------------------------
            # Task 5: eval_shapley5 (all 24 T4 + all 24 T5 + incomplete T1-T3, BLIND top-5 by |delta_logit|)
            # ---------------------------------------------------------------
            if "eval_shapley5" in selected_tasks and not summary["budget_stopped"] and not _budget_exceeded("eval_shapley5"):
                if not eval_delete_rows and eval_del_path.exists():
                    eval_delete_rows = read_jsonl(eval_del_path)
                shap_targets: list[tuple[dict[str, Any], str]] = []
                for del_row in eval_delete_rows:
                    if del_row.get("error") is not None or not del_row.get("card"):
                        continue
                    fam = del_row["trap_family"]
                    is_incomplete = not bool(del_row["card"]["completeness"].get("complete", True))
                    if fam == "T4":
                        shap_targets.append((del_row, "T4_OR"))
                    elif fam == "T5":
                        shap_targets.append((del_row, "T5_AND"))
                    elif fam in ("T1", "T2", "T3") and is_incomplete:
                        shap_targets.append((del_row, "incomplete_T1_T3"))

                out_p = raw_dir / "eval_shapley5.jsonl"
                if out_p.exists():
                    out_p.unlink()
                logger.log(f"Starting task 'eval_shapley5' ({len(shap_targets)} cases; blind top-5 by |delta_logit|)...")
                for idx, (del_row, reason) in enumerate(shap_targets, 1):
                    if _budget_exceeded(f"eval_shapley5[{idx}/{len(shap_targets)}]"):
                        summary["budget_stopped"] = True
                        break
                    cid = del_row["case_id"]
                    case = eval_by_id[cid]
                    pqid = case["primary_qid"]
                    card_d = del_row["card"]

                    # STRICTLY BLIND candidate selection: top-5 purely by |delta_logit| from eval_delete!
                    measured = card_d["all_measured_fragments"]
                    ranked_blind = sorted(
                        measured,
                        key=lambda m: (
                            -abs(float(m["delta_logit"])),
                            -abs(float(m["delta_prob"])),
                            _frag_id_num(str(m["id"])),
                            str(m["id"]),
                        ),
                    )
                    candidate_ids = [str(m["id"]) for m in ranked_blind[:5]]

                    frags = fragment_state(case["state"], lang=case["lang"])
                    base_ans = {
                        "type": case["questions"][pqid]["type"],
                        "probs": dict(card_d["options"]),
                        "argmax": str(card_d["chosen"]),
                        "margin": float(card_d["margin"]),
                    }
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="delete",
                        ranking_scale="log_odds",
                        theta_prob=theta_prob,
                        theta_logit=theta_logit,
                        theta_empty=THETA_EMPTY_PROTOCOL,
                        max_batch_size=max_batch_size,
                        debias=1,
                    )
                    t0 = time.perf_counter()
                    try:
                        shap_res = await engine.compute_shapley_top5(
                            case["state"],
                            case["questions"],
                            pqid,
                            frags,
                            candidate_ids,
                            base_ans,
                            empty_ans=None,
                            config=cfg,
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": cid,
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "primary_qid": pqid,
                            "trigger_reason": reason,
                            "candidate_ids": candidate_ids,
                            "shapley_top5": shap_res,
                            "shapley_wall_ms": dt_ms,
                            "error": None,
                        }
                    except Exception as exc:
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        row = {
                            "case_id": cid,
                            "trap_family": case["trap_family"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "primary_qid": pqid,
                            "trigger_reason": reason,
                            "candidate_ids": candidate_ids,
                            "shapley_top5": None,
                            "shapley_wall_ms": dt_ms,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(out_p, row)
                    if idx % 12 == 0 or idx == len(shap_targets):
                        logger.log(f"  eval_shapley5 progress: {idx}/{len(shap_targets)}")

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("eval_shapley5")

            # ---------------------------------------------------------------
            # Task 6: eval_b4_order (60 records x debias in (1, 3) = 120 rows)
            # ---------------------------------------------------------------
            if "eval_b4_order" in selected_tasks and not summary["budget_stopped"] and not _budget_exceeded("eval_b4_order"):
                out_p = raw_dir / "eval_b4_order.jsonl"
                if out_p.exists():
                    out_p.unlink()
                total_b4 = len(b4_cases) * 2
                logger.log(f"Starting task 'eval_b4_order' ({total_b4} runs: {len(b4_cases)} x debias=1,3)...")
                done_b4 = 0
                for db in (1, 3):
                    if summary["budget_stopped"]:
                        break
                    for case in b4_cases:
                        if _budget_exceeded(f"eval_b4_order[{done_b4}/{total_b4}]"):
                            summary["budget_stopped"] = True
                            break
                        pqid = case["primary_qid"]
                        cfg = AttributionConfig(
                            lang=case["lang"],
                            method="delete",
                            ranking_scale="prob",
                            theta_prob=theta_prob,
                            theta_logit=theta_logit,
                            theta_empty=THETA_EMPTY_PROTOCOL,
                            force_explain=True,
                            force_flat_loo=True,
                            max_batch_size=max_batch_size,
                            debias=db,
                        )
                        t0 = time.perf_counter()
                        try:
                            cards = await engine.explain(
                                case["state"],
                                case["questions"],
                                cfg,
                                decision_id=f"{case['case_id']}_d{db}",
                            )
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            row = {
                                "case_id": case["case_id"],
                                "order_pair_id": case["order_pair_id"],
                                "order": case["order"],
                                "n_options": case["n_options"],
                                "lang": case["lang"],
                                "format": case["format"],
                                "domain": case["domain"],
                                "primary_qid": pqid,
                                "debias": db,
                                "card": cards[pqid].to_dict(),
                                "explain_wall_ms": dt_ms,
                                "error": None,
                            }
                        except Exception as exc:
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            row = {
                                "case_id": case["case_id"],
                                "order_pair_id": case["order_pair_id"],
                                "order": case["order"],
                                "n_options": case["n_options"],
                                "lang": case["lang"],
                                "format": case["format"],
                                "domain": case["domain"],
                                "primary_qid": pqid,
                                "debias": db,
                                "card": None,
                                "explain_wall_ms": dt_ms,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        _append_jsonl(out_p, row)
                        done_b4 += 1
                        if done_b4 % 30 == 0 or done_b4 == total_b4:
                            logger.log(f"  eval_b4_order progress: {done_b4}/{total_b4}")

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("eval_b4_order")

            # ---------------------------------------------------------------
            # Task 7: eval_b7_multiq (20 cases: bundled 3q vs 3x single_q)
            # ---------------------------------------------------------------
            if "eval_b7_multiq" in selected_tasks and not summary["budget_stopped"] and not _budget_exceeded("eval_b7_multiq"):
                out_p = raw_dir / "eval_b7_multiq.jsonl"
                if out_p.exists():
                    out_p.unlink()
                logger.log(f"Starting task 'eval_b7_multiq' ({len(b7_cases)} cases x 3 questions)...")
                for idx, case in enumerate(b7_cases, 1):
                    if _budget_exceeded(f"eval_b7_multiq[{idx}/{len(b7_cases)}]"):
                        summary["budget_stopped"] = True
                        break
                    qids = list(case["questions"].keys())
                    cfg = AttributionConfig(
                        lang=case["lang"],
                        method="delete",
                        ranking_scale="prob",
                        theta_prob=theta_prob,
                        theta_logit=theta_logit,
                        theta_empty=THETA_EMPTY_PROTOCOL,
                        force_explain=True,
                        force_flat_loo=True,
                        max_batch_size=max_batch_size,
                        debias=1,
                    )
                    try:
                        t_b0 = time.perf_counter()
                        b_cards = await engine.explain(
                            case["state"],
                            case["questions"],
                            cfg,
                            decision_id=f"{case['case_id']}_bundled",
                        )
                        bundled_ms = (time.perf_counter() - t_b0) * 1000.0

                        single_cards: dict[str, dict[str, Any]] = {}
                        single_per_q_ms: dict[str, float] = {}
                        for qid in qids:
                            t_s0 = time.perf_counter()
                            s_res = await engine.explain(
                                case["state"],
                                {qid: case["questions"][qid]},
                                cfg,
                                decision_id=f"{case['case_id']}_single_{qid}",
                            )
                            single_per_q_ms[qid] = (time.perf_counter() - t_s0) * 1000.0
                            single_cards[qid] = s_res[qid].to_dict()

                        row = {
                            "case_id": case["case_id"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "question_ids": qids,
                            "bundled_wall_ms": bundled_ms,
                            "single_total_wall_ms": sum(single_per_q_ms.values()),
                            "single_per_q_ms": single_per_q_ms,
                            "bundled_cards": {qid: b_cards[qid].to_dict() for qid in qids},
                            "single_cards": single_cards,
                            "error": None,
                        }
                    except Exception as exc:
                        row = {
                            "case_id": case["case_id"],
                            "lang": case["lang"],
                            "format": case["format"],
                            "domain": case["domain"],
                            "question_ids": qids,
                            "bundled_wall_ms": None,
                            "single_total_wall_ms": None,
                            "single_per_q_ms": None,
                            "bundled_cards": None,
                            "single_cards": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    _append_jsonl(out_p, row)
                    if idx % 5 == 0 or idx == len(b7_cases):
                        logger.log(f"  eval_b7_multiq progress: {idx}/{len(b7_cases)}")

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("eval_b7_multiq")

            # ---------------------------------------------------------------
            # Task 8: eval_cosmetic (T1 + T3 = 70 cases x 2 variants = 140 rows)
            # ---------------------------------------------------------------
            if "eval_cosmetic" in selected_tasks and not summary["budget_stopped"] and not _budget_exceeded("eval_cosmetic"):
                t1_t3 = [c for c in eval_main_cases if c["trap_family"] in ("T1", "T3")]
                out_p = raw_dir / "eval_cosmetic.jsonl"
                if out_p.exists():
                    out_p.unlink()
                total_cos = len(t1_t3) * len(COSMETIC_VARIANTS)
                logger.log(
                    f"Starting task 'eval_cosmetic' ({total_cos} runs: {len(t1_t3)} T1+T3 cases x 2 variants)..."
                )
                done_cos = 0
                for c_idx, case in enumerate(t1_t3):
                    if summary["budget_stopped"]:
                        break
                    pqid = case["primary_qid"]
                    for variant in COSMETIC_VARIANTS:
                        if _budget_exceeded(f"eval_cosmetic[{done_cos}/{total_cos}]"):
                            summary["budget_stopped"] = True
                            break
                        var_state, json_indent = make_cosmetic_variant(
                            case["state"], case["lang"], variant, c_idx, seed=seed
                        )
                        cfg = AttributionConfig(
                            lang=case["lang"],
                            method="delete",
                            ranking_scale="prob",
                            theta_prob=theta_prob,
                            theta_logit=theta_logit,
                            theta_empty=THETA_EMPTY_PROTOCOL,
                            force_explain=True,
                            force_flat_loo=False,
                            serialize_json_indent=json_indent,
                            max_batch_size=max_batch_size,
                            debias=1,
                        )
                        t0 = time.perf_counter()
                        try:
                            cards = await engine.explain(
                                var_state,
                                case["questions"],
                                cfg,
                                decision_id=f"{case['case_id']}_{variant}",
                            )
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            row = {
                                "case_id": case["case_id"],
                                "trap_family": case["trap_family"],
                                "lang": case["lang"],
                                "format": case["format"],
                                "domain": case["domain"],
                                "primary_qid": pqid,
                                "cosmetic_variant": variant,
                                "serialize_json_indent": json_indent,
                                "card": cards[pqid].to_dict(),
                                "explain_wall_ms": dt_ms,
                                "error": None,
                            }
                        except Exception as exc:
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            row = {
                                "case_id": case["case_id"],
                                "trap_family": case["trap_family"],
                                "lang": case["lang"],
                                "format": case["format"],
                                "domain": case["domain"],
                                "primary_qid": pqid,
                                "cosmetic_variant": variant,
                                "serialize_json_indent": json_indent,
                                "card": None,
                                "explain_wall_ms": dt_ms,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        _append_jsonl(out_p, row)
                        done_cos += 1
                        if done_cos % 28 == 0 or done_cos == total_cos:
                            logger.log(f"  eval_cosmetic progress: {done_cos}/{total_cos}")

                _update_vram()
                if not summary["budget_stopped"]:
                    summary["tasks_completed"].append("eval_cosmetic")

            summary["total_forward_passes"] = client.total_forward_passes
            summary["total_http_calls"] = client.total_http_calls
            summary["total_client_wall_ms"] = client.total_client_wall_ms

        summary["peak_vram_gib"] = peak_vram
        summary["elapsed_s"] = time.perf_counter() - t_run_start
        logger.log(
            f"Stage E2 runner finished in {summary['elapsed_s']:.1f}s "
            f"(passes={summary['total_forward_passes']}, http_calls={summary['total_http_calls']}, "
            f"tasks={summary['tasks_completed']})"
        )
        return summary
    finally:
        logger.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Stage E2 attribution suite against Flide.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/e2_dev"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--budget-limit-s", type=float, default=None)
    args = parser.parse_args()

    res = asyncio.run(
        run_e2_suite(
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
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
