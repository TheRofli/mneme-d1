"""Colab A100 GPU orchestrator for Stage `Э4-A` (causal writer speed + P7 parity).

Implements `protocols/E4-writer-lora-2026-12-05.md` §2:
- Strictly enforces test quarantine: fails fast if any `test.jsonl`, `tabular_test.jsonl`,
  or `test_gt_elephant1.jsonl` file exists under `--src-root`!
- Downloads/verifies pinned `baselabs/elephant-1@2e80345f1e41b2c1eaff8ae2538c0ac657210c44`
  with exact `model.safetensors` SHA-256 (`682f0234...81d0ba`).
- Sets up isolated `/content/venvs/flide` with host CUDA-matched `torch`, `flide==0.2.2`,
  `opentelemetry-api==1.45.3`, `peft>=0.13`, and pure-Triton **`flash-linear-attention==0.6.1`**
  (+ `einops`, `fla-core==0.6.1`) — zero 16-minute C++ source build unless explicitly requested.
- Phase 1 (`Ref`): clean `flide serve --batch-invariant` subprocess (`103` decisions + `16x2k` speed),
  terminates server and waits for VRAM `< 1.0 GiB`.
- Phase 2 (`SingleProc`): fresh Python process executing `runner_e4a --phase single_process`.
- Scores all `E4-A1..A3` gates via `score_e4a --require-gpu-artifacts`.
- Budget ceiling: `8.0 CU` (`80%` auto-stop at `2400 s` = `40 min` ~ `6.4 CU` on A100).
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from mneme_d1.experiments.writer.sample_e4a import E4A_SEED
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
    _wait_for_gpu_release,
    _wait_for_server_and_warmup,
    ensure_elephant_downloaded,
)

FLA_VERSION: str = "0.6.1"
DEFAULT_E4A_BUDGET_LIMIT_S: float = 3000.0  # 80% auto-stop at 2400s (~6.4 CU on A100)
QUARANTINED_TEST_FILES: tuple[str, ...] = (
    "test.jsonl",
    "tabular_test.jsonl",
    "test_gt_elephant1.jsonl",
)


def _assert_no_quarantined_test_files(src_root: Path) -> None:
    found: list[str] = []
    for name in QUARANTINED_TEST_FILES:
        for p in src_root.rglob(name):
            found.append(str(p))
    if found:
        raise RuntimeError(
            "QUARANTINE VIOLATION: E3-Test files MUST NEVER be uploaded to Colab in Stage E4! "
            f"Found: {found}"
        )


def _run_with_stderr_log(
    cmd: list[str],
    *,
    stderr_log_path: Path,
    cwd: Path | None = None,
    timeout: int | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run child process streaming stdout to console and teeing ALL stderr to `stderr_log_path`.

    Preserves `transformers`/`torch`/runtime warnings on disk even when exit code == 0
    (resolves DEVIATIONS.md row 15) without duplicating lines already written by the child
    runner to `stdout.log`.
    """
    stderr_log_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []

    with (
        subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        ) as proc,
        stderr_log_path.open("a", encoding="utf-8", newline="\n") as err_fh,
    ):
        assert proc.stdout is not None
        assert proc.stderr is not None

        def _pump_stdout() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                stdout_lines.append(line)

        def _pump_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                sys.stderr.write(line)
                sys.stderr.flush()
                err_fh.write(line)
                err_fh.flush()
                stderr_lines.append(line)

        t_out = threading.Thread(target=_pump_stdout, daemon=True)
        t_err = threading.Thread(target=_pump_stderr, daemon=True)
        t_out.start()
        t_err.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            t_out.join(timeout=5.0)
            t_err.join(timeout=5.0)
            raise subprocess.TimeoutExpired(
                cmd,
                timeout or 0,
                output="".join(stdout_lines),
                stderr="".join(stderr_lines),
            )
        t_out.join(timeout=5.0)
        t_err.join(timeout=5.0)

    out_str = "".join(stdout_lines)
    err_str = "".join(stderr_lines)
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output=out_str, stderr=err_str)
    return subprocess.CompletedProcess(cmd, rc, stdout=out_str, stderr=err_str)


def setup_e4a_venv(venv_dir: Path, src_root: Path) -> tuple[Path, Path]:
    """Create/update `/content/venvs/flide` with `flide==0.2.2`, `peft`, and `flash-linear-attention==0.6.1`."""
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
            _log(f"Pinned host torch constraints: {', '.join(pin_lines)}")
    if pin_file.exists():
        pin_args = ["-c", str(pin_file)]

    check_cmd = (
        "import peft, flide, fla, fla.ops.gated_delta_rule, einops, importlib.metadata as m; "
        f"assert flide.__version__ == {FLIDE_VERSION!r}, flide.__version__; "
        f"assert m.version('opentelemetry-api') == {OTEL_API_VERSION!r}, m.version('opentelemetry-api')"
    )
    need_install = (not flide_bin.exists()) or (subprocess.run([str(py), "-c", check_cmd], capture_output=True).returncode != 0)
    if need_install:
        _run(
            [uv, "pip", "install", "--python", str(py)]
            + pin_args
            + [
                f"flide=={FLIDE_VERSION}",
                f"opentelemetry-api=={OTEL_API_VERSION}",
                f"flash-linear-attention=={FLA_VERSION}",
                "einops>=0.8",
                "peft>=0.13",
                "accelerate>=0.34",
                "safetensors>=0.4",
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


def _write_e4a_metadata(
    *,
    run_dir: Path,
    py: Path,
    model_dir: Path,
    data_root: Path,
    dev_e3_path: Path,
    src_root: Path,
    git_commit: str,
    budget_limit_s: float | None,
    cmd_str: str,
) -> dict[str, Any]:
    pkg_vers = _capture(
        [
            str(py),
            "-c",
            "import json, torch, transformers, flide, peft, importlib.metadata as m; "
            "print(json.dumps({'torch': torch.__version__, 'cuda': str(torch.version.cuda), "
            "'transformers': transformers.__version__, 'flide': flide.__version__, 'peft': peft.__version__, "
            "'flash-linear-attention': m.version('flash-linear-attention'), "
            "'fla-core': m.version('fla-core')}))",
        ]
    ).strip()
    try:
        vers_dict = json.loads(pkg_vers.splitlines()[-1])
    except Exception:
        vers_dict = {"raw": pkg_vers}

    cfg = {
        "stage": "E4-A",
        "protocol": "protocols/E4-writer-lora-2026-12-05.md",
        "model": ELEPHANT_REPO,
        "revision": ELEPHANT_REV,
        "expected_safetensors_sha256": EXPECTED_MODEL_SAFETENSORS_SHA256,
        "model_dir": str(model_dir),
        "data_root": str(data_root),
        "dev_e3_path": str(dev_e3_path),
        "src_root": str(src_root),
        "git_commit": git_commit,
        "seed": E4A_SEED,
        "batch_invariant": True,
        "budget_limit_s": budget_limit_s,
        "versions": vers_dict,
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n"
    )
    (run_dir / "cmd.txt").write_text(cmd_str + "\n", encoding="utf-8", newline="\n")
    (run_dir / "seed.txt").write_text(f"{E4A_SEED}\n", encoding="utf-8", newline="\n")
    (run_dir / "git_commit.txt").write_text(git_commit.strip() + "\n", encoding="utf-8", newline="\n")

    uv_bin = shutil.which("uv")
    freeze_out = (
        _capture([uv_bin, "pip", "freeze", "--python", str(py)])
        if uv_bin
        else _capture([str(py), "-m", "pip", "freeze"])
    )
    env_sections = [
        "=== platform ===",
        f"{platform.platform()} | host_python={sys.version}",
        "=== packages ===",
        json.dumps(vers_dict, indent=2),
        "=== nvidia-smi ===",
        _capture(["nvidia-smi"]),
        "=== pip freeze ===",
        freeze_out,
    ]
    (run_dir / "env.txt").write_text("\n".join(env_sections) + "\n", encoding="utf-8", newline="\n")
    return vers_dict


def run_e4a_on_colab(
    *,
    model_dir: Path,
    src_root: Path,
    run_dir: Path,
    git_commit: str,
    data_root: Path | None = None,
    dev_e3_path: Path | None = None,
    p6_run_dir: Path | None = None,
    venv_dir: Path = Path("/content/venvs/flide"),
    ref_port: int = 8001,
    single_port: int = 8002,
    budget_limit_s: float | None = DEFAULT_E4A_BUDGET_LIMIT_S,
    skip_score: bool = False,
) -> None:
    t_start = time.perf_counter()
    eff_data_root = data_root if data_root is not None else (src_root / "data" / "raw")
    eff_dev_e3 = (
        dev_e3_path
        if dev_e3_path is not None
        else (src_root / "runs" / "2026-12-05_E3_benchmark_a100_r2" / "raw" / "dev_e3.jsonl")
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    _set_log_file(run_dir / "stdout.log")

    def _remaining_timeout_s(phase_name: str) -> int | None:
        if budget_limit_s is None:
            return None
        stop_at = 0.80 * budget_limit_s
        elapsed = time.perf_counter() - t_start
        rem = stop_at - elapsed
        if rem <= 30.0:
            raise RuntimeError(
                f"BUDGET WATCHDOG: elapsed {elapsed:.1f}s reached 80% of {budget_limit_s:.1f}s "
                f"before {phase_name}; stopping cleanly."
            )
        _log(f"Budget watchdog before {phase_name}: elapsed={elapsed:.1f}s, remaining_before_80pct={rem:.1f}s")
        return int(rem)

    try:
        _assert_no_quarantined_test_files(src_root)
        required_inputs = [
            eff_dev_e3,
            eff_data_root / "e1_probe_suite.jsonl",
            eff_data_root / "e1_typed_decisions_smoke20.jsonl",
            eff_data_root / "e2b_dev" / "eval_e2b.jsonl",
            src_root / "eval" / "p4-writer-pilot-2026-12-03" / "p4_cards.py",
            src_root / "eval" / "p4-writer-pilot-2026-12-03" / "p4_score.py",
            src_root / "eval" / "p4b-writer-rerun-2026-12-03" / "p4b_cards.py",
            src_root / "eval" / "p4b-writer-rerun-2026-12-03" / "p4b_score.py",
        ]
        missing = [str(p) for p in required_inputs if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing required E4-A input files before GPU start:\n  " + "\n  ".join(missing))
        _log("Fail-fast E4-A input & test-quarantine check PASS (8/8 inputs present, 0 test files).")

        hash_file = model_dir.parent / "model_hashes.sha256"
        if not hash_file.exists() or not (model_dir / "model.safetensors").exists():
            ensure_elephant_downloaded(model_dir, hash_file)
        else:
            _verify_cached_model_hashes(hash_file)
            _log(f"Reusing verified model snapshot at {model_dir}")
        shutil.copy2(hash_file, run_dir / "model_hashes.sha256")

        py, flide_bin = setup_e4a_venv(venv_dir, src_root)
        vers = _write_e4a_metadata(
            run_dir=run_dir,
            py=py,
            model_dir=model_dir,
            data_root=eff_data_root,
            dev_e3_path=eff_dev_e3,
            src_root=src_root,
            git_commit=git_commit,
            budget_limit_s=budget_limit_s,
            cmd_str=" ".join(sys.argv),
        )
        _log(f"Environment versions: {json.dumps(vers)}")

        # Phase 1: Reference `flide serve --batch-invariant`
        rem_p1 = _remaining_timeout_s("Phase 1 (Ref)")
        serve_cmd = [
            str(flide_bin),
            "serve",
            "--model",
            str(model_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(ref_port),
            "--batch-invariant",
        ]
        _log("Launching Phase 1 Ref Flide server: " + " ".join(serve_cmd))
        ref_log_fh = (run_dir / "ref_server.log").open("w", encoding="utf-8", newline="\n")
        proc = subprocess.Popen(serve_cmd, stdout=ref_log_fh, stderr=subprocess.STDOUT)
        ref_url = f"http://127.0.0.1:{ref_port}"
        vram_before_ref = _query_vram_gib()
        vram_ref_after_warmup: float | None = None
        vram_ref_after_run: float | None = None
        try:
            _wait_for_server_and_warmup(ref_url, timeout_s=360)
            vram_ref_after_warmup = _query_vram_gib()
            ref_cmd = [
                str(py),
                "-m",
                "mneme_d1.experiments.writer.runner_e4a",
                "--phase",
                "ref",
                "--base-url",
                ref_url,
                "--data-root",
                str(eff_data_root),
                "--repo-root",
                str(src_root),
                "--run-dir",
                str(run_dir),
            ]
            _log("$ " + " ".join(ref_cmd) + " (stderr -> phase1_stderr.log)")
            _set_log_file(None)
            try:
                _run_with_stderr_log(
                    ref_cmd,
                    stderr_log_path=run_dir / "phase1_stderr.log",
                    timeout=rem_p1,
                )
            finally:
                _set_log_file(run_dir / "stdout.log")
            vram_ref_after_run = _query_vram_gib()
        finally:
            _log("Stopping Phase 1 Ref Flide server...")
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            ref_log_fh.close()
            _log("Phase 1 Ref Flide server stopped.")

        vram_after_ref_release = _wait_for_gpu_release(max_gib=1.0, timeout_s=45.0)
        _log(f"GPU VRAM after Phase 1 release: {vram_after_ref_release} GiB")

        # Phase 2: Accelerated Single-Process
        rem_p2 = _remaining_timeout_s("Phase 2 (SingleProc)")
        p2_cmd = [
            str(py),
            "-m",
            "mneme_d1.experiments.writer.runner_e4a",
            "--phase",
            "single_process",
            "--model-dir",
            str(model_dir),
            "--data-root",
            str(eff_data_root),
            "--dev-e3-path",
            str(eff_dev_e3),
            "--repo-root",
            str(src_root),
            "--run-dir",
            str(run_dir),
            "--port",
            str(single_port),
        ]
        if p6_run_dir is not None:
            p2_cmd.extend(["--p6-run-dir", str(p6_run_dir)])
        _log("Launching Phase 2 Single-Process Python subprocess (stderr -> phase2_stderr.log)...")
        _log("$ " + " ".join(p2_cmd))
        _set_log_file(None)
        try:
            _run_with_stderr_log(
                p2_cmd,
                stderr_log_path=run_dir / "phase2_stderr.log",
                timeout=rem_p2,
            )
        finally:
            _set_log_file(run_dir / "stdout.log")

        vram_summary = {
            "vram_before_ref_gib": vram_before_ref,
            "vram_ref_after_warmup_gib": vram_ref_after_warmup,
            "vram_ref_after_run_gib": vram_ref_after_run,
            "vram_after_ref_release_gib": vram_after_ref_release,
            "versions": vers,
            "batch_invariant": True,
            "single_process_checkpoints_file": "raw/vram_checkpoints.json",
            "phase1_stderr_log": "phase1_stderr.log",
            "phase2_stderr_log": "phase2_stderr.log",
        }
        (run_dir / "raw" / "vram_summary.json").write_text(
            json.dumps(vram_summary, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        if not skip_score:
            _run(
                [
                    str(py),
                    "-m",
                    "mneme_d1.experiments.writer.score_e4a",
                    "--run-dir",
                    str(run_dir),
                    "--require-gpu-artifacts",
                ]
            )
        _log(f"E4-A Colab orchestration completed in {time.perf_counter() - t_start:.1f}s.")
    finally:
        _set_log_file(None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU orchestrator for Stage E4-A.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/elephant-1"))
    parser.add_argument("--src-root", type=Path, default=Path("/content/e4a/repo"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--dev-e3-path", type=Path, default=None)
    parser.add_argument("--p6-run-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--venv-dir", type=Path, default=Path("/content/venvs/flide"))
    parser.add_argument("--ref-port", type=int, default=8001)
    parser.add_argument("--single-port", type=int, default=8002)
    parser.add_argument("--budget-limit-s", type=float, default=DEFAULT_E4A_BUDGET_LIMIT_S)
    parser.add_argument("--skip-score", action="store_true")
    args = parser.parse_args()

    run_e4a_on_colab(
        model_dir=args.model_dir,
        src_root=args.src_root,
        data_root=args.data_root,
        dev_e3_path=args.dev_e3_path,
        p6_run_dir=args.p6_run_dir,
        run_dir=args.run_dir,
        git_commit=args.git_commit,
        venv_dir=args.venv_dir,
        ref_port=args.ref_port,
        single_port=args.single_port,
        budget_limit_s=args.budget_limit_s,
        skip_score=args.skip_score,
    )


if __name__ == "__main__":
    main()
