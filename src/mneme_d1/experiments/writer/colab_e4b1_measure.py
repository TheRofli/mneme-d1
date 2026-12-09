"""Stage `Э4-B1` Colab A100 GPU pipeline: massive real `baselabs/elephant-1` measurements.

Implements `protocols/E4-writer-lora-2026-12-05.md` §3.1:
- Measures up to `3 984` fresh real decision cases (`real_inputs_train.jsonl`,
  `real_inputs_val.jsonl`, `real_inputs_eval.jsonl`) on `OmniJev/Flide 0.2.2 --batch-invariant`
  using pinned `baselabs/elephant-1@2e80345f1e41b2c1eaff8ae2538c0ac657210c44`
  (verified `model.safetensors` SHA-256 `682f0234...81d0ba`).
- Uses frozen `Rule B-cap` from `data/frozen/e3_v0/frozen_eval_contract.json`:
  `theta_min_logit=0.23090345917310373`, `theta_cap_logit=0.3514776872580585`,
  `sufficiency v3`, `format_stability=True`, `?debias=3` for >= 3 options;
  NO `gt_sub` and NO `placeholder` for maximum throughput.
- Streams unified Stage E4 cards (`measured_card` + `build_writer_card_v2(measured_card)`)
  line-by-line into `raw/real_train.jsonl`, `raw/real_val.jsonl`, `raw/real_eval.jsonl`.
- Supports concurrent dispatch (`--concurrency 4|8` via `asyncio.Semaphore` so Flide's
  `Batcher` packs concurrent requests under `--batch-invariant`), full `--resume` skipping
  already-written `card_id`s, fail-fast `E3-Test` quarantine guard, and 80% budget watchdog.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

from mneme_d1.decision.flide_client import MAX_CONTEXT_TOKENS, FlideClient
from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.attribution.runner import _load_tokenizer_from_model_dir
from mneme_d1.experiments.writer.colab_e4a import (
    QUARANTINED_TEST_FILES,
    _assert_no_quarantined_test_files,
    _run_with_stderr_log,
)
from mneme_d1.experiments.pilot_single_process.colab_p7 import (
    ELEPHANT_REPO,
    ELEPHANT_REV,
    EXPECTED_MODEL_SAFETENSORS_SHA256,
    FLIDE_VERSION,
    OTEL_API_VERSION,
    _capture,
    _ensure_uv,
    _log,
    _query_vram_gib,
    _run,
    _set_log_file,
    _verify_cached_model_hashes,
    _wait_for_server_and_warmup,
    ensure_elephant_downloaded,
)
from mneme_d1.measure.engine import AttributionConfig, AttributionEngine
from mneme_d1.writer.format_v2 import build_writer_card_v2

E4B1_SEED: int = 20261205
DEFAULT_E4B1_BUDGET_LIMIT_S: float = 7200.0  # 80% auto-stop at 5760s (~15.4 CU on A100)

# Frozen `Rule B-cap` constants from `data/frozen/e3_v0/frozen_eval_contract.json` (ADR-032)
E4B1_THETA_MIN_LOGIT: float = 0.23090345917310373
E4B1_THETA_CAP_LOGIT: float = 0.3514776872580585
E4B1_K_SEL: float = 4.0
E4B1_K_WARN: float = 2.8
E4B1_THETA_WARN_FLOOR: float = 0.20
E4B1_WARN_CAP_RATIO: float = 0.70
E4B1_THETA_EMPTY: float = 0.15

NEW_EVAL_DOMAINS: frozenset[str] = frozenset({"patent_screening", "fleet_maintenance"})
QUARANTINED_TEST_DOMAINS: frozenset[str] = frozenset(
    {"insurance_claim", "clinical_triage", "procurement_approval"}
)

SPLIT_INPUT_FILES: dict[str, str] = {
    "train": "real_inputs_train.jsonl",
    "val": "real_inputs_val.jsonl",
    "eval": "real_inputs_eval.jsonl",
}
SPLIT_OUTPUT_FILES: dict[str, str] = {
    "train": "real_train.jsonl",
    "val": "real_val.jsonl",
    "eval": "real_eval.jsonl",
}


def _assert_no_quarantined_domains(cases: list[dict[str, Any]], split_name: str) -> None:
    bad = sorted(
        {str(c.get("domain")) for c in cases if str(c.get("domain") or "") in QUARANTINED_TEST_DOMAINS}
    )
    if bad:
        raise RuntimeError(
            f"QUARANTINE VIOLATION in E4-B1 split={split_name!r}: "
            f"found forbidden E3-Test domains {bad}!"
        )


def build_e4b1_attribution_config(
    lang: str,
    *,
    max_batch_size: int = 16,
) -> AttributionConfig:
    """Return frozen `Rule B-cap` + `sufficiency v3` + `format_stability` config (no placeholder/gt_sub)."""
    return AttributionConfig(
        lang=lang,
        method="delete",
        ranking_scale="log_odds",
        selection_rule="relative_bg_cap",
        theta_min_logit=E4B1_THETA_MIN_LOGIT,
        theta_logit=E4B1_THETA_MIN_LOGIT,
        relative_bg_multiplier=E4B1_K_SEL,
        theta_cap_logit=E4B1_THETA_CAP_LOGIT,
        warn_multiplier=E4B1_K_WARN,
        theta_warn_floor=E4B1_THETA_WARN_FLOOR,
        warn_cap_ratio=E4B1_WARN_CAP_RATIO,
        warn_on_unopened_groups=True,
        theta_empty=E4B1_THETA_EMPTY,
        completeness_version="v3",
        force_explain=True,
        force_flat_loo=False,
        run_shapley5_on_incomplete=False,
        auto_debias_multichoice=True,
        check_format_stability=True,
        max_batch_size=max_batch_size,
        debias=1,
    )


def load_completed_card_ids(jsonl_path: Path) -> set[str]:
    """Read successfully written `card_id`s from an existing output JSONL for `--resume`."""
    done: set[str] = set()
    if not jsonl_path.is_file():
        return done
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                isinstance(row, dict)
                and row.get("error") is None
                and row.get("card_id")
                and row.get("measured_card") is not None
                and row.get("writer_card") is not None
            ):
                done.add(str(row["card_id"]))
    return done


def format_e4_real_card_record(
    case: dict[str, Any],
    split_name: str,
    measured_card: dict[str, Any],
    *,
    primary_qid: str,
    effective_debias: int,
    explain_wall_ms: float,
) -> dict[str, Any]:
    """Format one measured `elephant-1` FactCard into the unified Stage E4 card schema."""
    domain = str(case["domain"])
    is_new_eval = bool(case.get("is_new_eval_domain", domain in NEW_EVAL_DOMAINS))
    fmt = str(case.get("format") or ("json" if isinstance(case.get("state"), dict) else "text"))
    writer_card = build_writer_card_v2(measured_card)
    return {
        "card_id": str(case["case_id"]),
        "split": str(case.get("split") or split_name),
        "source_kind": "real_elephant1",
        "lang": str(case["lang"]),
        "domain": domain,
        "format": fmt,
        "template_id": case.get("template_id"),
        "is_new_eval_domain": is_new_eval,
        "has_reversed_sign": False,
        "primary_qid": str(primary_qid),
        "effective_debias": int(effective_debias),
        "explain_wall_ms": round(float(explain_wall_ms), 2),
        "measured_card": measured_card,
        "writer_card": writer_card,
        "error": None,
    }


def _append_jsonl_sync(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


async def measure_e4b1_splits(
    *,
    base_url: str,
    inputs_dir: Path,
    run_dir: Path,
    splits: tuple[str, ...] = ("train", "val", "eval"),
    concurrency: int = 4,
    max_batch_size: int = 16,
    resume: bool = False,
    budget_limit_s: float | None = None,
    timeout_s: float = 180.0,
    model_dir: Path | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    allow_missing_splits: bool = False,
) -> dict[str, Any]:
    """Measure all requested Stage E4-B1 splits concurrently against Flide `/v1/systemone`."""
    _assert_no_quarantined_test_files(inputs_dir)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    concurrency = max(1, int(concurrency))

    class _LoggerAdapter:
        def log(self, msg: str) -> None:
            _log(msg)

    token_counter = (
        _load_tokenizer_from_model_dir(model_dir, _LoggerAdapter())
        if model_dir is not None
        else None
    )

    t_start = time.perf_counter()
    soft_stop_s = (0.80 * float(budget_limit_s)) if budget_limit_s else None
    stop_event = asyncio.Event()

    def _check_budget(tag: str) -> bool:
        if stop_event.is_set():
            return True
        if soft_stop_s is not None and (time.perf_counter() - t_start) >= soft_stop_s:
            _log(
                f"BUDGET WATCHDOG (80%): elapsed {time.perf_counter() - t_start:.1f}s >= "
                f"{soft_stop_s:.1f}s (limit={budget_limit_s:.1f}s) at {tag}. Stopping dispatch cleanly."
            )
            stop_event.set()
            return True
        return False

    split_stats: dict[str, dict[str, Any]] = {}
    peak_vram_gib = _query_vram_gib()
    total_written = 0
    total_skipped = 0
    total_errors = 0

    limits = httpx.Limits(
        max_connections=max(32, concurrency * 4),
        max_keepalive_connections=max(32, concurrency * 4),
    )

    async with httpx.AsyncClient(
        timeout=timeout_s,
        limits=limits,
        transport=transport,
    ) as shared_http:
        for split_name in splits:
            if split_name not in SPLIT_INPUT_FILES:
                raise ValueError(f"Unknown split {split_name!r}; expected one of {tuple(SPLIT_INPUT_FILES)}")
            in_path = inputs_dir / SPLIT_INPUT_FILES[split_name]
            out_path = raw_dir / SPLIT_OUTPUT_FILES[split_name]
            err_path = raw_dir / f"real_{split_name}_errors.jsonl"

            if not in_path.is_file():
                if allow_missing_splits:
                    _log(f"Skipping missing optional split {split_name!r}: {in_path}")
                    continue
                raise FileNotFoundError(f"Missing required E4-B1 input file: {in_path}")

            cases = read_jsonl(in_path)
            _assert_no_quarantined_domains(cases, split_name)

            if resume:
                done_ids = load_completed_card_ids(out_path)
            else:
                done_ids = set()
                if out_path.exists():
                    out_path.unlink()
                if err_path.exists():
                    err_path.unlink()

            pending = [c for c in cases if str(c["case_id"]) not in done_ids]
            skipped = len(cases) - len(pending)
            total_skipped += skipped
            _log(
                f"Split {split_name!r}: total={len(cases)}, resumed_skip={skipped}, "
                f"pending={len(pending)}, concurrency={concurrency}"
            )

            sem = asyncio.Semaphore(concurrency)
            write_lock = asyncio.Lock()
            split_t0 = time.perf_counter()
            s_ok = 0
            s_err = 0
            s_processed = 0
            wall_ms_sum = 0.0

            async def _run_one(case: dict[str, Any]) -> None:
                nonlocal s_ok, s_err, s_processed, wall_ms_sum, peak_vram_gib
                if _check_budget(f"{split_name}:{case['case_id']}"):
                    return
                async with sem:
                    if _check_budget(f"{split_name}:{case['case_id']}"):
                        return
                    pqid = str(case["primary_qid"])
                    cfg = build_e4b1_attribution_config(
                        str(case["lang"]),
                        max_batch_size=max_batch_size,
                    )
                    eff_db = AttributionEngine._effective_debias(case["questions"], cfg)
                    # Per-task FlideClient sharing one HTTP connection pool -> isolated forward-pass stats
                    client = FlideClient(
                        base_url=base_url,
                        timeout_s=timeout_s,
                        token_counter=token_counter,
                        max_context_tokens=MAX_CONTEXT_TOKENS,
                        http_client=shared_http,
                    )
                    engine = AttributionEngine(client)
                    t0 = time.perf_counter()
                    try:
                        cards = await engine.explain(
                            case["state"],
                            case["questions"],
                            cfg,
                            decision_id=str(case["case_id"]),
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        if pqid not in cards:
                            raise KeyError(f"primary_qid {pqid!r} missing from engine output {list(cards)}")
                        measured_card = cards[pqid].to_dict()
                        rec = format_e4_real_card_record(
                            case,
                            split_name,
                            measured_card,
                            primary_qid=pqid,
                            effective_debias=eff_db,
                            explain_wall_ms=dt_ms,
                        )
                        async with write_lock:
                            _append_jsonl_sync(out_path, rec)
                            s_ok += 1
                            s_processed += 1
                            wall_ms_sum += dt_ms
                            if s_processed % 50 == 0 or s_processed == len(pending):
                                elapsed = max(time.perf_counter() - split_t0, 1e-6)
                                rate = s_processed / elapsed
                                rem = (len(pending) - s_processed) / max(rate, 1e-6)
                                cur_vram = _query_vram_gib()
                                if cur_vram is not None:
                                    peak_vram_gib = max(peak_vram_gib or 0.0, cur_vram)
                                _log(
                                    f"  [{split_name}] {s_processed}/{len(pending)} "
                                    f"(ok={s_ok}, err={s_err}, {rate:.2f} cards/s, "
                                    f"mean_card={wall_ms_sum / max(s_ok, 1):.0f}ms, "
                                    f"ETA={rem / 60.0:.1f}m, vram={cur_vram})"
                                )
                    except Exception as exc:
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        err_row = {
                            "card_id": str(case["case_id"]),
                            "split": split_name,
                            "lang": str(case.get("lang")),
                            "domain": str(case.get("domain")),
                            "primary_qid": pqid,
                            "explain_wall_ms": round(dt_ms, 2),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                        async with write_lock:
                            _append_jsonl_sync(err_path, err_row)
                            s_err += 1
                            s_processed += 1
                            _log(
                                f"  [{split_name}] ERROR on {case['case_id']}: "
                                f"{type(exc).__name__}: {exc}"
                            )

            if pending and not stop_event.is_set():
                tasks = [asyncio.create_task(_run_one(c)) for c in pending]
                await asyncio.gather(*tasks)

            split_elapsed = time.perf_counter() - split_t0
            total_written += s_ok
            total_errors += s_err
            completed_now = skipped + s_ok
            split_stats[split_name] = {
                "input_file": str(in_path),
                "output_file": str(out_path),
                "total_cases": len(cases),
                "resumed_skipped": skipped,
                "newly_measured_ok": s_ok,
                "newly_failed": s_err,
                "completed_total": completed_now,
                "remaining": len(cases) - completed_now,
                "elapsed_s": round(split_elapsed, 2),
                "throughput_cards_per_s": round(s_ok / max(split_elapsed, 1e-6), 3) if s_ok else 0.0,
                "mean_card_wall_ms": round(wall_ms_sum / s_ok, 2) if s_ok else 0.0,
            }
            if stop_event.is_set():
                break

    summary: dict[str, Any] = {
        "stage": "E4-B1",
        "protocol": "protocols/E4-writer-lora-2026-12-05.md",
        "rule": "rule_bcap",
        "theta_min_logit": E4B1_THETA_MIN_LOGIT,
        "theta_cap_logit": E4B1_THETA_CAP_LOGIT,
        "completeness_version": "v3",
        "check_format_stability": True,
        "auto_debias_multichoice": True,
        "concurrency": concurrency,
        "max_batch_size": max_batch_size,
        "resume": bool(resume),
        "budget_stopped": stop_event.is_set(),
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "total_resumed_skipped": total_skipped,
        "total_newly_measured_ok": total_written,
        "total_newly_failed": total_errors,
        "peak_vram_gib": round(peak_vram_gib, 4) if peak_vram_gib is not None else None,
        "splits": split_stats,
    }
    (raw_dir / "e4b1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


def setup_e4b1_venv(venv_dir: Path, src_root: Path) -> tuple[Path, Path]:
    """Ensure `/content/venvs/flide` has `flide==0.2.2`, `opentelemetry-api==1.45.3`, and `mneme-d1`."""
    uv = _ensure_uv()
    py = venv_dir / "bin" / "python"
    flide_bin = venv_dir / "bin" / "flide"

    if not py.exists():
        _run([uv, "venv", "--seed", str(venv_dir)])

    pin_file = venv_dir / "image-torch.txt"
    pin_args: list[str] = []
    if not pin_file.exists():
        base_torch = _capture(
            [sys.executable, "-c", "import torch; print(torch.__version__.split('+')[0])"]
        ).strip()
        base_tv = _capture(
            [sys.executable, "-c", "import torchvision; print(torchvision.__version__.split('+')[0])"]
        ).strip()
        pin_lines: list[str] = []
        if base_torch and not base_torch.startswith("<error"):
            pin_lines.append(f"torch=={base_torch}")
        if base_tv and not base_tv.startswith("<error"):
            pin_lines.append(f"torchvision=={base_tv}")
        if pin_lines:
            pin_file.write_text("\n".join(pin_lines) + "\n", encoding="utf-8", newline="\n")
    if pin_file.exists():
        pin_args = ["-c", str(pin_file)]

    check_cmd = (
        "import flide, httpx, yaml, numpy, tokenizers, importlib.metadata as m; "
        f"assert flide.__version__ == {FLIDE_VERSION!r}, flide.__version__; "
        f"assert m.version('opentelemetry-api') == {OTEL_API_VERSION!r}, m.version('opentelemetry-api')"
    )
    need_install = (not flide_bin.exists()) or (
        subprocess.run([str(py), "-c", check_cmd], capture_output=True).returncode != 0
    )
    if need_install:
        _run(
            [uv, "pip", "install", "--python", str(py)]
            + pin_args
            + [
                f"flide=={FLIDE_VERSION}",
                f"opentelemetry-api=={OTEL_API_VERSION}",
                "torch",
                "torchvision",
                "httpx>=0.27",
                "pyyaml>=6.0",
                "numpy>=1.26",
                "tokenizers>=0.20",
                "huggingface_hub>=0.25",
            ]
        )

    _run([uv, "pip", "install", "--python", str(py), "-e", str(src_root), "--no-deps"])
    return py, flide_bin


def _write_e4b1_metadata(
    *,
    run_dir: Path,
    py: Path,
    model_dir: Path,
    inputs_dir: Path,
    src_root: Path,
    git_commit: str,
    splits: tuple[str, ...],
    concurrency: int,
    max_batch_size: int,
    resume: bool,
    budget_limit_s: float | None,
    cmd_str: str,
) -> dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)

    cfg = {
        "stage": "E4-B1",
        "protocol": "protocols/E4-writer-lora-2026-12-05.md",
        "model_repo": ELEPHANT_REPO,
        "model_revision": ELEPHANT_REV,
        "expected_model_safetensors_sha256": EXPECTED_MODEL_SAFETENSORS_SHA256,
        "engine": f"flide=={FLIDE_VERSION}",
        "batch_invariant": True,
        "selection_rule": "relative_bg_cap",
        "theta_min_logit": E4B1_THETA_MIN_LOGIT,
        "theta_cap_logit": E4B1_THETA_CAP_LOGIT,
        "completeness_version": "v3",
        "format_stability": True,
        "auto_debias_multichoice": True,
        "splits": list(splits),
        "concurrency": concurrency,
        "max_batch_size": max_batch_size,
        "resume": bool(resume),
        "seed": E4B1_SEED,
        "inputs_dir": str(inputs_dir),
        "model_dir": str(model_dir),
        "src_root": str(src_root),
        "budget_limit_s": budget_limit_s,
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    (run_dir / "cmd.txt").write_text(cmd_str + "\n", encoding="utf-8", newline="\n")
    (run_dir / "seed.txt").write_text(f"{E4B1_SEED}\n", encoding="utf-8", newline="\n")
    (run_dir / "git_commit.txt").write_text(git_commit.strip() + "\n", encoding="utf-8", newline="\n")

    uv_bin = shutil.which("uv")
    freeze_out = (
        _capture([uv_bin, "pip", "freeze", "--python", str(py)])
        if uv_bin
        else _capture([str(py), "-m", "pip", "freeze"])
    )
    env_sections = [
        "=== platform ===",
        f"{platform.platform()} | python={sys.version}",
        "=== nvidia-smi ===",
        _capture(["nvidia-smi"]),
        "=== pip freeze ===",
        freeze_out,
    ]
    (run_dir / "env.txt").write_text("\n".join(env_sections) + "\n", encoding="utf-8", newline="\n")

    input_hashes: dict[str, str] = {}
    hash_lines: list[str] = []
    for sp in splits:
        fname = SPLIT_INPUT_FILES[sp]
        p = inputs_dir / fname
        if p.is_file():
            digest = sha256_file(p)
            input_hashes[fname] = digest
            hash_lines.append(f"{digest}  {fname}")
    (run_dir / "dataset_hashes.sha256").write_text(
        "\n".join(hash_lines) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return input_hashes


def run_e4b1_on_colab(
    *,
    model_dir: Path,
    src_root: Path,
    inputs_dir: Path,
    run_dir: Path,
    git_commit: str,
    venv_dir: Path = Path("/content/venvs/flide"),
    port: int = 8001,
    splits: tuple[str, ...] = ("train", "val", "eval"),
    concurrency: int = 4,
    max_batch_size: int = 16,
    resume: bool = False,
    budget_limit_s: float | None = DEFAULT_E4B1_BUDGET_LIMIT_S,
    timeout_s: float = 180.0,
    allow_missing_splits: bool = False,
) -> None:
    """Full Colab A100 orchestrator: Flide `--batch-invariant` server + concurrent E4-B1 worker."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    _set_log_file(run_dir / "stdout.log")
    t_start = time.perf_counter()

    try:
        _log(f"=== Stage E4-B1 Colab Orchestrator | run_dir={run_dir} | resume={resume} ===")
        _assert_no_quarantined_test_files(src_root)
        _assert_no_quarantined_test_files(inputs_dir)
        for sp in splits:
            p = inputs_dir / SPLIT_INPUT_FILES[sp]
            if not p.is_file() and not allow_missing_splits:
                raise FileNotFoundError(f"Missing required E4-B1 input before GPU start: {p}")
        _log(f"Fail-fast E4-B1 input & test-quarantine check PASS (splits={list(splits)}).")

        hash_file = model_dir.parent / "model_hashes.sha256"
        if not hash_file.exists() or not (model_dir / "model.safetensors").exists():
            ensure_elephant_downloaded(model_dir, hash_file)
        else:
            _verify_cached_model_hashes(hash_file)
            _log(f"Reusing verified model snapshot at {model_dir}")
        shutil.copy2(hash_file, run_dir / "model_hashes.sha256")

        py, flide_bin = setup_e4b1_venv(venv_dir, src_root)
        _write_e4b1_metadata(
            run_dir=run_dir,
            py=py,
            model_dir=model_dir,
            inputs_dir=inputs_dir,
            src_root=src_root,
            git_commit=git_commit,
            splits=splits,
            concurrency=concurrency,
            max_batch_size=max_batch_size,
            resume=resume,
            budget_limit_s=budget_limit_s,
            cmd_str=" ".join(sys.argv),
        )

        serve_cmd = [
            str(flide_bin),
            "serve",
            "--model",
            str(model_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--batch-invariant",
        ]
        _log("Launching Flide server: " + " ".join(serve_cmd))
        srv_log = (run_dir / "server.log").open("w", encoding="utf-8", newline="\n")
        proc = subprocess.Popen(serve_cmd, stdout=srv_log, stderr=subprocess.STDOUT)
        base_url = f"http://127.0.0.1:{port}"
        vram_before = _query_vram_gib()
        vram_after_warmup: float | None = None
        vram_after_run: float | None = None
        try:
            _wait_for_server_and_warmup(base_url, timeout_s=360)
            vram_after_warmup = _query_vram_gib()
            rem_budget = (
                max(60.0, float(budget_limit_s) - (time.perf_counter() - t_start))
                if budget_limit_s is not None
                else None
            )
            worker_cmd = [
                str(py),
                "-m",
                "mneme_d1.experiments.writer.colab_e4b1_measure",
                "--mode",
                "measure",
                "--base-url",
                base_url,
                "--inputs-dir",
                str(inputs_dir),
                "--run-dir",
                str(run_dir),
                "--model-dir",
                str(model_dir),
                "--concurrency",
                str(concurrency),
                "--max-batch-size",
                str(max_batch_size),
                "--timeout-s",
                str(timeout_s),
                "--splits",
                *splits,
            ]
            if resume:
                worker_cmd.append("--resume")
            if allow_missing_splits:
                worker_cmd.append("--allow-missing-splits")
            if rem_budget is not None:
                worker_cmd.extend(["--budget-limit-s", f"{rem_budget:.1f}"])

            _log("Running E4-B1 measurement worker (stderr -> measure_stderr.log)...")
            _log("$ " + " ".join(worker_cmd))
            _set_log_file(None)
            try:
                _run_with_stderr_log(
                    worker_cmd,
                    stderr_log_path=run_dir / "measure_stderr.log",
                    timeout=int(rem_budget + 120) if rem_budget is not None else None,
                )
            finally:
                _set_log_file(run_dir / "stdout.log")
            vram_after_run = _query_vram_gib()
        finally:
            _log("Stopping Flide server...")
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            srv_log.close()
            _log("Flide server stopped.")

        vram_summary = {
            "stage": "E4-B1",
            "vram_before_load_gib": vram_before,
            "vram_after_warmup_gib": vram_after_warmup,
            "vram_after_run_gib": vram_after_run,
            "batch_invariant": True,
            "flide_version": FLIDE_VERSION,
            "concurrency": concurrency,
        }
        (run_dir / "raw" / "vram_summary.json").write_text(
            json.dumps(vram_summary, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        _log(f"Stage E4-B1 Colab orchestration finished in {time.perf_counter() - t_start:.1f}s.")
    finally:
        _set_log_file(None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage E4-B1: massive real elephant-1 attribution measurement pipeline."
    )
    parser.add_argument(
        "--mode",
        choices=("colab", "measure"),
        default="colab",
        help="'colab' launches Flide server + worker; 'measure' targets an existing --base-url.",
    )
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--src-root", type=Path, default=Path("/content/e4b1/repo"))
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/elephant-1"))
    parser.add_argument("--venv-dir", type=Path, default=Path("/content/venvs/flide"))
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8001")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--git-commit", type=str, default="unknown")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "eval"),
        default=["train", "val", "eval"],
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Concurrent cases dispatched into Flide Batcher via asyncio.Semaphore (default: 4).",
    )
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing raw/real_*.jsonl by skipping already-written card_ids.",
    )
    parser.add_argument(
        "--budget-limit-s",
        type=float,
        default=DEFAULT_E4B1_BUDGET_LIMIT_S,
        help="Total wall budget in seconds; auto-stops cleanly at 80%% of this limit.",
    )
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--allow-missing-splits", action="store_true")
    args = parser.parse_args()

    if args.mode == "measure":
        args.run_dir.mkdir(parents=True, exist_ok=True)
        _set_log_file(args.run_dir / "stdout.log")
        try:
            summary = asyncio.run(
                measure_e4b1_splits(
                    base_url=args.base_url,
                    inputs_dir=args.inputs_dir,
                    run_dir=args.run_dir,
                    splits=tuple(args.splits),
                    concurrency=args.concurrency,
                    max_batch_size=args.max_batch_size,
                    resume=args.resume,
                    budget_limit_s=args.budget_limit_s,
                    timeout_s=args.timeout_s,
                    model_dir=args.model_dir if args.model_dir.exists() else None,
                    allow_missing_splits=args.allow_missing_splits,
                )
            )
            _log(
                f"Measure worker finished: ok={summary['total_newly_measured_ok']}, "
                f"skip={summary['total_resumed_skipped']}, err={summary['total_newly_failed']}, "
                f"budget_stopped={summary['budget_stopped']}"
            )
        finally:
            _set_log_file(None)
    else:
        run_e4b1_on_colab(
            model_dir=args.model_dir,
            src_root=args.src_root,
            inputs_dir=args.inputs_dir,
            run_dir=args.run_dir,
            git_commit=args.git_commit,
            venv_dir=args.venv_dir,
            port=args.port,
            splits=tuple(args.splits),
            concurrency=args.concurrency,
            max_batch_size=args.max_batch_size,
            resume=args.resume,
            budget_limit_s=args.budget_limit_s,
            timeout_s=args.timeout_s,
            allow_missing_splits=args.allow_missing_splits,
        )


if __name__ == "__main__":
    main()
