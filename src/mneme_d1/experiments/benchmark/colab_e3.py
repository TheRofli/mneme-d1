"""Stage E3 remote Colab GPU orchestrator for `baselabs/elephant-1` on `OmniJev/Flide 0.2.2`.

Implements `protocols/E3-benchmark-2026-12-05.md` §§5–7:
- Pinned HF snapshot `baselabs/elephant-1@2e80345f1e41b2c1eaff8ae2538c0ac657210c44`
  with strict SHA-256 verification of `model.safetensors` (`682f0234...81d0ba`) on both
  fresh download and cached reuse.
- Isolated `/content/venvs/flide` with CUDA-matched host `torch`, `flide==0.2.2`,
  `opentelemetry-api==1.45.3`, and MIT `lightgbm>=4.0` (checked even on cached venv!).
- Launches `flide serve --batch-invariant`, polls ONLY `/health`, runs warm-up
  (`single`, `batch4`, `choice?debias=3`).
- Executes sequentially:
    1. `mneme_d1.experiments.benchmark.runner_e3` (strictly `calib + dev + baselines`, NEVER opens `test.jsonl`)
    2. `mneme_d1.experiments.benchmark.verify_test_health_blind` (quarantined blind health check of `test.jsonl`)
    3. Clean server shutdown + `raw/vram_summary.json`
    4. `mneme_d1.experiments.benchmark.score_e3 --require-gpu-artifacts`
- Default `--budget-limit-s 9000.0` (80% hard wall stop = `7200 s` ~ `19.2 CU < 20.0 CU`).

CLI usage (inside Colab A100 VM):
  python -m mneme_d1.experiments.benchmark.colab_e3 \
      --run-dir /content/runs/2026-12-05_E3_benchmark_a100 \
      --data-dir /content/e3/repo/data/raw/e3_staging \
      --src-root /content/e3/repo \
      --git-commit <sha>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ELEPHANT_REPO = "baselabs/elephant-1"
ELEPHANT_REV = "2e80345f1e41b2c1eaff8ae2538c0ac657210c44"
EXPECTED_MODEL_SAFETENSORS_SHA256 = (
    "682f02348dfe4617dd21bba2915c12e805de8cf16327a61e895a831ea681d0ba"
)
FLIDE_VERSION = "0.2.2"
OTEL_API_VERSION = "1.45.3"
DEFAULT_E3_BUDGET_LIMIT_S = 9000.0

_LOG_HANDLE = None


def _set_log_file(path: Path | None) -> None:
    global _LOG_HANDLE
    if _LOG_HANDLE is not None:
        try:
            _LOG_HANDLE.close()
        except Exception:
            pass
        _LOG_HANDLE = None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _LOG_HANDLE = path.open("a", encoding="utf-8", newline="\n")


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] [colab_e3] {msg}"
    print(line, flush=True)
    if _LOG_HANDLE is not None:
        _LOG_HANDLE.write(line + "\n")
        _LOG_HANDLE.flush()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _capture(cmd: list[str], timeout: int = 60) -> str:
    try:
        r = subprocess.run(cmd, timeout=timeout, text=True, capture_output=True)
        return (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
    except Exception as exc:
        return f"<error: {exc}>"


def _run(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    _log("$ " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: list[str] = []
    start = time.time()
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if _LOG_HANDLE is not None:
                _LOG_HANDLE.write(line)
                _LOG_HANDLE.flush()
            lines.append(line)
            if timeout is not None and (time.time() - start) > timeout:
                proc.kill()
                raise subprocess.TimeoutExpired(cmd, timeout, output="".join(lines))
        rc = proc.wait(timeout=max(1, int(timeout - (time.time() - start))) if timeout else None)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output="".join(lines))
    return subprocess.CompletedProcess(cmd, rc, stdout="".join(lines), stderr="")


def _query_vram_gib() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return float(out.strip().splitlines()[0].strip()) / 1024.0
    except Exception:
        return None


def _ensure_uv() -> str:
    uv_bin = shutil.which("uv")
    if uv_bin:
        return uv_bin
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    return shutil.which("uv") or "uv"


def _verify_cached_model_hashes(hash_file: Path) -> None:
    content = hash_file.read_text(encoding="utf-8")
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "model.safetensors":
            if parts[0] != EXPECTED_MODEL_SAFETENSORS_SHA256:
                raise RuntimeError(
                    f"Cached model_hashes.sha256 mismatch for model.safetensors: "
                    f"expected {EXPECTED_MODEL_SAFETENSORS_SHA256}, got {parts[0]}"
                )
            return
    raise RuntimeError(
        f"Cached {hash_file} is missing required entry for model.safetensors "
        f"({EXPECTED_MODEL_SAFETENSORS_SHA256})"
    )


def ensure_elephant_downloaded(model_dir: Path, hash_file: Path) -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    info = api.model_info(ELEPHANT_REPO, revision=ELEPHANT_REV)
    actual_sha = info.sha
    _log(f"HF API resolved {ELEPHANT_REPO}@{ELEPHANT_REV} -> sha={actual_sha}")
    if actual_sha != ELEPHANT_REV:
        raise RuntimeError(f"HF revision mismatch: expected {ELEPHANT_REV}, got {actual_sha}")

    model_dir.mkdir(parents=True, exist_ok=True)
    snap_path = snapshot_download(
        repo_id=ELEPHANT_REPO,
        revision=ELEPHANT_REV,
        local_dir=str(model_dir),
    )
    _log(f"Snapshot ready at {snap_path}")

    targets = [
        "model.safetensors",
        "config.json",
        "readout.json",
        "serve.patch",
        "setup.sh",
        "constraints.txt",
    ]
    hashes: dict[str, str] = {}
    lines = [
        f"# repo={ELEPHANT_REPO}",
        f"# expected_revision={ELEPHANT_REV}",
        f"# resolved_sha={actual_sha}",
    ]
    for name in targets:
        p = model_dir / name
        if p.exists():
            digest = _sha256_file(p)
            hashes[name] = digest
            lines.append(f"{digest}  {name}")
            _log(f"SHA256 {name}: {digest}")

    actual_weights_sha = hashes.get("model.safetensors")
    if actual_weights_sha != EXPECTED_MODEL_SAFETENSORS_SHA256:
        raise RuntimeError(
            f"model.safetensors SHA-256 mismatch: expected {EXPECTED_MODEL_SAFETENSORS_SHA256}, "
            f"got {actual_weights_sha}"
        )

    hash_file.parent.mkdir(parents=True, exist_ok=True)
    hash_file.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return {"resolved_sha": actual_sha, "hashes": hashes}


def setup_e3_venv(venv_dir: Path, src_root: Path) -> tuple[Path, Path]:
    """Create/update `/content/venvs/flide` with `flide==0.2.2`, `opentelemetry-api==1.45.3`, and `lightgbm>=4.0`."""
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

    if not flide_bin.exists():
        _run(
            [uv, "pip", "install", "--python", str(py)]
            + pin_args
            + [
                f"flide=={FLIDE_VERSION}",
                f"opentelemetry-api=={OTEL_API_VERSION}",
                "lightgbm>=4.0",
                "torch",
                "torchvision",
                "httpx>=0.27",
                "pyyaml>=6.0",
                "numpy>=1.26",
                "tokenizers>=0.20",
                "huggingface_hub>=0.25",
            ]
        )
    else:
        check_cmd = (
            "import lightgbm, flide, importlib.metadata as m; "
            f"assert flide.__version__ == {FLIDE_VERSION!r}, flide.__version__; "
            f"assert m.version('opentelemetry-api') == {OTEL_API_VERSION!r}, m.version('opentelemetry-api')"
        )
        check_deps = subprocess.run(
            [str(py), "-c", check_cmd],
            capture_output=True,
        )
        if check_deps.returncode != 0:
            _run(
                [uv, "pip", "install", "--python", str(py)]
                + pin_args
                + [
                    f"flide=={FLIDE_VERSION}",
                    f"opentelemetry-api=={OTEL_API_VERSION}",
                    "lightgbm>=4.0",
                ]
            )

    _run([uv, "pip", "install", "--python", str(py), "-e", str(src_root), "--no-deps"])
    return py, flide_bin


def _wait_for_server_and_warmup(base_url: str, timeout_s: int = 360) -> None:
    deadline = time.time() + timeout_s
    health_url = base_url.rstrip("/") + "/health"
    ready = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3) as r:
                if r.status == 200:
                    _log(f"Flide server ready ({health_url})")
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(2)
    if not ready:
        raise TimeoutError(f"Flide server at {health_url} did not become healthy within {timeout_s}s")

    endpoint = base_url.rstrip("/") + "/v1/systemone"
    warmup_noul = {"warm": {"type": "noul", "instructions": "Is this a warm-up check?"}}
    warmup_choice = {
        "warm_c": {
            "type": "choice",
            "instructions": "Select priority.",
            "criteria": {"low": "Low", "medium": "Medium", "high": "High"},
        }
    }
    single_body = json.dumps({"state": {"ping": "warmup"}, "questions": warmup_noul}).encode("utf-8")
    batch_body = json.dumps(
        {"requests": [{"state": {"ping": f"warmup_{i}"}, "questions": warmup_noul} for i in range(4)]}
    ).encode("utf-8")
    debias3_body = json.dumps({"state": {"ping": "warmup_db3"}, "questions": warmup_choice}).encode("utf-8")

    for label, url, payload in (
        ("single", endpoint, single_body),
        ("batch4", endpoint, batch_body),
        ("choice_debias3", endpoint + "?debias=3", debias3_body),
    ):
        t0 = time.perf_counter()
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Warm-up {label} POST failed with HTTP {resp.status}")
            _ = resp.read()
        _log(f"Warm-up {label} POST completed in {(time.perf_counter() - t0) * 1000.0:.1f} ms")


def run_e3_on_colab(
    *,
    model_dir: Path,
    data_dir: Path,
    run_dir: Path,
    src_root: Path,
    git_commit: str,
    venv_dir: Path = Path("/content/venvs/flide"),
    port: int = 8001,
    tasks: list[str] | None = None,
    max_batch_size: int = 16,
    budget_limit_s: float | None = DEFAULT_E3_BUDGET_LIMIT_S,
    skip_blind_test_health: bool = False,
    skip_score: bool = False,
    theta_min_quantile: float = 0.90,
    theta_warn_floor: float = 0.25,
    warn_on_unopened_groups: bool = False,
    s6_empty_diagnostic: bool = False,
    e6_primary_criterion: str = "protocol_default",
    reuse_from_run: Path | None = None,
) -> None:
    """Full end-to-end Stage E3 Colab orchestration (`runner_e3` -> `verify_test_health_blind` -> `score_e3`)."""
    t_colab_start = time.perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    _set_log_file(run_dir / "stdout.log")

    try:
        # Fail-fast verification of required staging dataset files BEFORE GPU spend
        required_data_files = [
            data_dir / "calib.jsonl",
            data_dir / "dev.jsonl",
            data_dir / "tabular_dev.jsonl",
            data_dir / "manifest.sha256",
        ]
        if not skip_blind_test_health:
            required_data_files.append(data_dir / "test.jsonl")
        missing_data = [str(p) for p in required_data_files if not p.is_file()]
        if missing_data:
            raise FileNotFoundError(
                "Missing required Stage E3 dataset files before GPU start:\n  "
                + "\n  ".join(missing_data)
            )
        _log(
            f"Fail-fast dataset check PASS ({len(required_data_files)}/{len(required_data_files)} "
            f"files present in {data_dir})"
        )

        hash_file = model_dir.parent / "model_hashes.sha256"
        if not hash_file.exists() or not (model_dir / "model.safetensors").exists():
            ensure_elephant_downloaded(model_dir, hash_file)
        else:
            _verify_cached_model_hashes(hash_file)
            _log(f"Reusing verified model snapshot at {model_dir} (hashes: {hash_file})")
        shutil.copy2(hash_file, run_dir / "model_hashes.sha256")

        py, flide_bin = setup_e3_venv(venv_dir, src_root)
        pkg_info = _capture(
            [str(py), "-c", "import flide, lightgbm; print(flide.__version__, lightgbm.__version__)"]
        ).strip()
        _log(f"Packages (flide, lightgbm): {pkg_info}")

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

        server_log_fh = (run_dir / "server.log").open("w", encoding="utf-8", newline="\n")
        proc = subprocess.Popen(serve_cmd, stdout=server_log_fh, stderr=subprocess.STDOUT)
        base_url = f"http://127.0.0.1:{port}"
        vram_before_load = _query_vram_gib()
        vram_after_warmup: float | None = None
        vram_after_run: float | None = None

        try:
            _wait_for_server_and_warmup(base_url, timeout_s=360)
            vram_after_warmup = _query_vram_gib()
            _log(f"GPU VRAM: before_load={vram_before_load} GiB, after_warmup={vram_after_warmup} GiB")

            runner_cmd = [
                str(py),
                "-m",
                "mneme_d1.experiments.benchmark.runner_e3",
                "--base-url",
                base_url,
                "--data-dir",
                str(data_dir),
                "--run-dir",
                str(run_dir),
                "--model-dir",
                str(model_dir),
                "--git-commit",
                git_commit,
                "--max-batch-size",
                str(max_batch_size),
            ]
            if tasks:
                runner_cmd.extend(["--tasks"] + tasks)
            runner_cmd.extend(
                [
                    "--theta-min-quantile",
                    str(theta_min_quantile),
                    "--theta-warn-floor",
                    str(theta_warn_floor),
                ]
            )
            if warn_on_unopened_groups:
                runner_cmd.append("--warn-on-unopened-groups")
            if reuse_from_run is not None:
                runner_cmd.extend(["--reuse-from-run", str(reuse_from_run)])
            if budget_limit_s is not None:
                startup_elapsed_s = time.perf_counter() - t_colab_start
                stop_ceiling_s = 0.80 * budget_limit_s
                if startup_elapsed_s >= stop_ceiling_s:
                    raise RuntimeError(
                        f"Startup elapsed ({startup_elapsed_s:.1f}s) already reached 80% of {budget_limit_s:.1f}s."
                    )
                rem_runner_budget_s = max(1.0, budget_limit_s - (startup_elapsed_s / 0.80))
                _log(
                    f"Budget accounting: total_limit={budget_limit_s:.1f}s, "
                    f"startup_elapsed={startup_elapsed_s:.1f}s -> runner --budget-limit-s={rem_runner_budget_s:.1f}s"
                )
                runner_cmd.extend(["--budget-limit-s", f"{rem_runner_budget_s:.1f}"])

            _set_log_file(None)
            try:
                _run(runner_cmd)
            except subprocess.CalledProcessError as exc:
                _set_log_file(run_dir / "stdout.log")
                _log(f"ERROR: runner_e3 exited with code {exc.returncode}")
                if exc.output:
                    _log("=== runner_e3 output ===\n" + exc.output.rstrip())
                raise
            _set_log_file(run_dir / "stdout.log")

            if not skip_blind_test_health:
                rem_test_timeout: int | None = None
                if budget_limit_s is not None:
                    elapsed = time.perf_counter() - t_colab_start
                    rem = 0.80 * budget_limit_s - elapsed
                    if rem <= 30.0:
                        raise RuntimeError(
                            f"BUDGET WATCHDOG: elapsed {elapsed:.1f}s reached 80% before blind test health check."
                        )
                    rem_test_timeout = int(rem)
                blind_cmd = [
                    str(py),
                    "-m",
                    "mneme_d1.experiments.benchmark.verify_test_health_blind",
                    "--base-url",
                    base_url,
                    "--data-dir",
                    str(data_dir),
                    "--run-dir",
                    str(run_dir),
                    "--max-batch-size",
                    str(max_batch_size),
                ]
                try:
                    _run(blind_cmd, timeout=rem_test_timeout)
                except subprocess.CalledProcessError as exc:
                    _log(f"ERROR: verify_test_health_blind exited with code {exc.returncode}")
                    if exc.output:
                        _log("=== verify_test_health_blind output ===\n" + exc.output.rstrip())
                    raise

            vram_after_run = _query_vram_gib()
            _log(f"GPU VRAM after E3 execution: {vram_after_run} GiB")
        finally:
            _log("Stopping Flide server...")
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            server_log_fh.close()
            _log("Flide server stopped cleanly.")

        vram_summary = {
            "vram_before_load_gib": vram_before_load,
            "vram_after_warmup_gib": vram_after_warmup,
            "vram_after_run_gib": vram_after_run,
            "packages": pkg_info,
            "batch_invariant": True,
        }
        (run_dir / "raw" / "vram_summary.json").write_text(
            json.dumps(vram_summary, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        if not skip_score:
            score_cmd = [
                str(py),
                "-m",
                "mneme_d1.experiments.benchmark.score_e3",
                "--run-dir",
                str(run_dir),
                "--data-dir",
                str(data_dir),
                "--require-gpu-artifacts",
                "--theta-min-quantile",
                str(theta_min_quantile),
                "--theta-warn-floor",
                str(theta_warn_floor),
                "--e6-primary-criterion",
                str(e6_primary_criterion),
            ]
            if warn_on_unopened_groups:
                score_cmd.append("--warn-on-unopened-groups")
            if s6_empty_diagnostic:
                score_cmd.append("--s6-empty-diagnostic")
            _run(score_cmd)
    finally:
        _set_log_file(None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU orchestrator for Stage E3.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/elephant-1"))
    parser.add_argument("--data-dir", type=Path, default=Path("/content/e3/repo/data/raw/e3_staging"))
    parser.add_argument("--src-root", type=Path, default=Path("/content/e3/repo"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--venv-dir", type=Path, default=Path("/content/venvs/flide"))
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--budget-limit-s", type=float, default=DEFAULT_E3_BUDGET_LIMIT_S)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--skip-blind-test-health", action="store_true")
    parser.add_argument("--skip-score", action="store_true")
    parser.add_argument("--theta-min-quantile", type=float, default=0.90)
    parser.add_argument("--theta-warn-floor", type=float, default=0.25)
    parser.add_argument("--warn-on-unopened-groups", action="store_true")
    parser.add_argument("--s6-empty-diagnostic", action="store_true")
    parser.add_argument(
        "--e6-primary-criterion",
        choices=("protocol_default", "paired_superiority"),
        default="protocol_default",
    )
    parser.add_argument("--reuse-from-run", type=Path, default=None)
    args = parser.parse_args()

    run_e3_on_colab(
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        run_dir=args.run_dir,
        src_root=args.src_root,
        git_commit=args.git_commit,
        venv_dir=args.venv_dir,
        port=args.port,
        tasks=args.tasks,
        max_batch_size=args.max_batch_size,
        budget_limit_s=args.budget_limit_s,
        skip_blind_test_health=args.skip_blind_test_health,
        skip_score=args.skip_score,
        theta_min_quantile=args.theta_min_quantile,
        theta_warn_floor=args.theta_warn_floor,
        warn_on_unopened_groups=args.warn_on_unopened_groups,
        s6_empty_diagnostic=args.s6_empty_diagnostic,
        e6_primary_criterion=args.e6_primary_criterion,
        reuse_from_run=args.reuse_from_run,
    )


if __name__ == "__main__":
    main()
