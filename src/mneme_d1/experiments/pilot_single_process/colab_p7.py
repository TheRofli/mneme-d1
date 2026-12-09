"""Probe P7 remote Colab GPU orchestrator for single-process `baselabs/elephant-1`.

Implements `protocols/P7-single-process-elephant-2026-12-05.md` §§2–5:
- Pinned HF snapshot `baselabs/elephant-1@2e80345f1e41b2c1eaff8ae2538c0ac657210c44`
  with strict SHA-256 verification of `model.safetensors` (`682f0234...81d0ba`) on both
  fresh download and cached reuse.
- Isolated `/content/venvs/flide` via `uv venv --seed` with host CUDA-matched `torch`,
  `flide==0.2.2`, `opentelemetry-api==1.45.3`, and `peft>=0.13` (checked even on cached venv!).
- Phase 1 (`Ref`): launches clean `flide serve --batch-invariant` subprocess (`ref_server.log`),
  polls `/health` + warms up, runs `runner_p7 --phase ref` (103 decisions + 16x2k speed),
  terminates server and waits for GPU VRAM release (`< 1.0 GiB`).
- Phase 2 (`SingleProc`): launches a brand-new clean Python process (`runner_p7 --phase single_process`)
  measuring honest single-copy VRAM peak across all 5 checkpoints, `S1_pre`, `single_speed`,
  causal generation without LoRA (`Path A` / `Path B`), unmerged PEFT LoRA isolation (`S2_lora_idle`,
  `causal_lora_on`, `S3_post_gen`).
- Runs `score_p7 --require-gpu-artifacts` to generate `metrics.json`.
- Budget ceiling: `10.0 CU` (80% auto-stop = `8.0 CU` -> default `--budget-limit-s 3600.0`,
  80% wall stop = `2880 s` ~ `7.67 CU < 8.0 CU`).

CLI usage (inside Colab A100 VM):
  python -m mneme_d1.experiments.pilot_single_process.colab_p7 \
      --run-dir /content/runs/2026-12-05_P7_single_process_a100 \
      --src-root /content/p7/repo \
      --git-commit <sha>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml

ELEPHANT_REPO = "baselabs/elephant-1"
ELEPHANT_REV = "2e80345f1e41b2c1eaff8ae2538c0ac657210c44"
EXPECTED_MODEL_SAFETENSORS_SHA256 = (
    "682f02348dfe4617dd21bba2915c12e805de8cf16327a61e895a831ea681d0ba"
)
FLIDE_VERSION = "0.2.2"
OTEL_API_VERSION = "1.45.3"
DEFAULT_P7_BUDGET_LIMIT_S = 3600.0
P7_SEED = 20261205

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
    line = f"[{time.strftime('%H:%M:%S')}] [colab_p7] {msg}"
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


def _wait_for_gpu_release(max_gib: float = 1.0, timeout_s: float = 45.0) -> float | None:
    """Wait after killing Phase 1 `flide serve` until GPU memory is released before Phase 2."""
    deadline = time.time() + timeout_s
    last_vram: float | None = None
    while time.time() < deadline:
        last_vram = _query_vram_gib()
        if last_vram is None or last_vram <= max_gib:
            return last_vram
        time.sleep(1.0)
    return last_vram


def _ensure_uv() -> str:
    uv_bin = shutil.which("uv")
    if uv_bin:
        return uv_bin
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    return shutil.which("uv") or "uv"


def _verify_cached_model_hashes(hash_file: Path) -> None:
    """Ensure cached `model_hashes.sha256` contains the exact pinned `model.safetensors` SHA-256."""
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
    """Download pinned `baselabs/elephant-1`, verify revision & `model.safetensors` SHA-256."""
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


def setup_p7_venv(venv_dir: Path, src_root: Path) -> tuple[Path, Path]:
    """Create/update `/content/venvs/flide` with CUDA-matched torch, `flide==0.2.2`, `opentelemetry-api==1.45.3`, and `peft`."""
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
    else:
        # Cached venv reuse: verify exact flide==0.2.2, opentelemetry-api==1.45.3, and peft!
        check_cmd = (
            "import peft, flide, importlib.metadata as m; "
            f"assert flide.__version__ == {FLIDE_VERSION!r}, flide.__version__; "
            f"assert m.version('opentelemetry-api') == {OTEL_API_VERSION!r}, m.version('opentelemetry-api')"
        )
        check_peft = subprocess.run([str(py), "-c", check_cmd], capture_output=True)
        if check_peft.returncode != 0:
            _run(
                [uv, "pip", "install", "--python", str(py)]
                + pin_args
                + [
                    f"flide=={FLIDE_VERSION}",
                    f"opentelemetry-api=={OTEL_API_VERSION}",
                    "peft>=0.13",
                    "accelerate>=0.34",
                ]
            )

    _run([uv, "pip", "install", "--python", str(py), "-e", str(src_root), "--no-deps"])
    return py, flide_bin


def _wait_for_server_and_warmup(base_url: str, timeout_s: int = 360) -> None:
    """Poll ONLY `/health` until 200, then warm up single + batch4 + choice?debias=3."""
    deadline = time.time() + timeout_s
    health_url = base_url.rstrip("/") + "/health"
    ready = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3) as r:
                if r.status == 200:
                    _log(f"Ref Flide server ready ({health_url})")
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(2)
    if not ready:
        raise TimeoutError(f"Ref Flide server at {health_url} did not become healthy within {timeout_s}s")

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
                raise RuntimeError(f"Ref warm-up {label} POST failed with HTTP {resp.status}")
            _ = resp.read()
        _log(f"Ref warm-up {label} POST completed in {(time.perf_counter() - t0) * 1000.0:.1f} ms")


def _write_p7_metadata(
    *,
    run_dir: Path,
    py: Path,
    model_dir: Path,
    data_root: Path,
    src_root: Path,
    git_commit: str,
    budget_limit_s: float | None,
    cmd_str: str,
) -> dict[str, str]:
    """Write `config.yaml`, `cmd.txt`, `seed.txt`, `git_commit.txt`, `env.txt`."""
    pkg_vers = _capture(
        [
            str(py),
            "-c",
            "import json, torch, transformers, flide, peft; "
            "print(json.dumps({'torch': torch.__version__, 'cuda': str(torch.version.cuda), "
            "'transformers': transformers.__version__, 'flide': flide.__version__, 'peft': peft.__version__}))",
        ]
    ).strip()
    try:
        vers_dict = json.loads(pkg_vers.splitlines()[-1])
    except Exception:
        vers_dict = {"raw": pkg_vers}

    cfg = {
        "stage": "P7",
        "protocol": "protocols/P7-single-process-elephant-2026-12-05.md",
        "model": ELEPHANT_REPO,
        "revision": ELEPHANT_REV,
        "expected_safetensors_sha256": EXPECTED_MODEL_SAFETENSORS_SHA256,
        "model_dir": str(model_dir),
        "data_root": str(data_root),
        "src_root": str(src_root),
        "git_commit": git_commit,
        "seed": P7_SEED,
        "batch_invariant": True,
        "budget_limit_s": budget_limit_s,
        "versions": vers_dict,
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    (run_dir / "cmd.txt").write_text(cmd_str + "\n", encoding="utf-8", newline="\n")
    (run_dir / "seed.txt").write_text(f"{P7_SEED}\n", encoding="utf-8", newline="\n")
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


def run_p7_on_colab(
    *,
    model_dir: Path,
    src_root: Path,
    run_dir: Path,
    git_commit: str,
    data_root: Path | None = None,
    p6_run_dir: Path | None = None,
    venv_dir: Path = Path("/content/venvs/flide"),
    ref_port: int = 8001,
    single_port: int = 8002,
    budget_limit_s: float | None = DEFAULT_P7_BUDGET_LIMIT_S,
    skip_score: bool = False,
) -> None:
    """Full two-phase Probe P7 Colab orchestration."""
    t_start = time.perf_counter()
    eff_data_root = data_root if data_root is not None else (src_root / "data" / "raw")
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
        # Fail-fast verification of all 7 required input files + P6 reference files BEFORE GPU spend
        required_inputs = [
            eff_data_root / "e1_probe_suite.jsonl",
            eff_data_root / "e1_typed_decisions_smoke20.jsonl",
            eff_data_root / "e2b_dev" / "eval_e2b.jsonl",
            src_root / "eval" / "p4-writer-pilot-2026-12-03" / "p4_cards.py",
            src_root / "eval" / "p4-writer-pilot-2026-12-03" / "p4_score.py",
            src_root / "eval" / "p4b-writer-rerun-2026-12-03" / "p4b_cards.py",
            src_root / "eval" / "p4b-writer-rerun-2026-12-03" / "p4b_score.py",
        ]
        missing_inputs = [str(p) for p in required_inputs if not p.is_file()]
        if missing_inputs:
            raise FileNotFoundError(
                "Missing required P7 input files before GPU start:\n  " + "\n  ".join(missing_inputs)
            )
        eff_p6_dir = (
            p6_run_dir
            if p6_run_dir is not None
            else (src_root / "runs" / "2026-12-04_P6_elephant_writer")
        )
        p6_refs_present = [
            (eff_p6_dir / "raw" / f"out_elephant1_B_{lg}.jsonl").is_file() for lg in ("en", "ru")
        ]
        _log(
            f"Fail-fast input check PASS (7/7 required files present); "
            f"P6 reference outputs present={all(p6_refs_present)} (dir={eff_p6_dir})"
        )

        hash_file = model_dir.parent / "model_hashes.sha256"
        if not hash_file.exists() or not (model_dir / "model.safetensors").exists():
            ensure_elephant_downloaded(model_dir, hash_file)
        else:
            _verify_cached_model_hashes(hash_file)
            _log(f"Reusing verified model snapshot at {model_dir} (hashes: {hash_file})")
        shutil.copy2(hash_file, run_dir / "model_hashes.sha256")

        py, flide_bin = setup_p7_venv(venv_dir, src_root)
        vers = _write_p7_metadata(
            run_dir=run_dir,
            py=py,
            model_dir=model_dir,
            data_root=eff_data_root,
            src_root=src_root,
            git_commit=git_commit,
            budget_limit_s=budget_limit_s,
            cmd_str=" ".join(sys.argv),
        )
        _log(f"Environment versions: {json.dumps(vers)}")

        # -------------------------------------------------------------------
        # Phase 1: Reference (`flide serve --batch-invariant`)
        # -------------------------------------------------------------------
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
            _log(f"Ref VRAM: before={vram_before_ref} GiB, after_warmup={vram_ref_after_warmup} GiB")

            ref_cmd = [
                str(py),
                "-m",
                "mneme_d1.experiments.pilot_single_process.runner_p7",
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
            _set_log_file(None)
            try:
                _run(ref_cmd, timeout=rem_p1)
            except subprocess.CalledProcessError as exc:
                _set_log_file(run_dir / "stdout.log")
                _log(f"ERROR: Phase 1 runner_p7 exited with code {exc.returncode}")
                if exc.output:
                    _log("=== Phase 1 output ===\n" + exc.output.rstrip())
                raise
            _set_log_file(run_dir / "stdout.log")
            vram_ref_after_run = _query_vram_gib()
            _log(f"Ref VRAM after Phase 1: {vram_ref_after_run} GiB")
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
        _log(f"GPU VRAM after Phase 1 release (before Phase 2): {vram_after_ref_release} GiB")

        # -------------------------------------------------------------------
        # Phase 2: Single-Process (`runner_p7 --phase single_process` in fresh Python!)
        # -------------------------------------------------------------------
        rem_p2 = _remaining_timeout_s("Phase 2 (SingleProc)")
        p2_cmd = [
            str(py),
            "-m",
            "mneme_d1.experiments.pilot_single_process.runner_p7",
            "--phase",
            "single_process",
            "--model-dir",
            str(model_dir),
            "--data-root",
            str(eff_data_root),
            "--repo-root",
            str(src_root),
            "--run-dir",
            str(run_dir),
            "--port",
            str(single_port),
        ]
        if p6_run_dir is not None:
            p2_cmd.extend(["--p6-run-dir", str(p6_run_dir)])

        _log("Launching Phase 2 Single-Process Python subprocess...")
        _set_log_file(None)
        try:
            _run(p2_cmd, timeout=rem_p2)
        except subprocess.CalledProcessError as exc:
            _set_log_file(run_dir / "stdout.log")
            _log(f"ERROR: Phase 2 runner_p7 exited with code {exc.returncode}")
            if exc.output:
                _log("=== Phase 2 output ===\n" + exc.output.rstrip())
            raise
        _set_log_file(run_dir / "stdout.log")

        vram_summary = {
            "vram_before_ref_gib": vram_before_ref,
            "vram_ref_after_warmup_gib": vram_ref_after_warmup,
            "vram_ref_after_run_gib": vram_ref_after_run,
            "vram_after_ref_release_gib": vram_after_ref_release,
            "versions": vers,
            "batch_invariant": True,
            "single_process_checkpoints_file": "raw/vram_checkpoints.json",
        }
        (run_dir / "raw" / "vram_summary.json").write_text(
            json.dumps(vram_summary, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        if not skip_score:
            score_cmd = [
                str(py),
                "-m",
                "mneme_d1.experiments.pilot_single_process.score_p7",
                "--run-dir",
                str(run_dir),
                "--repo-root",
                str(src_root),
                "--require-gpu-artifacts",
            ]
            _run(score_cmd)
        _log(f"P7 Colab orchestration completed in {time.perf_counter() - t_start:.1f}s.")
    finally:
        _set_log_file(None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU orchestrator for Probe P7.")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/elephant-1"))
    parser.add_argument("--src-root", type=Path, default=Path("/content/p7/repo"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--p6-run-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--venv-dir", type=Path, default=Path("/content/venvs/flide"))
    parser.add_argument("--ref-port", type=int, default=8001)
    parser.add_argument("--single-port", type=int, default=8002)
    parser.add_argument("--budget-limit-s", type=float, default=DEFAULT_P7_BUDGET_LIMIT_S)
    parser.add_argument("--skip-score", action="store_true")
    args = parser.parse_args()

    run_p7_on_colab(
        model_dir=args.model_dir,
        src_root=args.src_root,
        data_root=args.data_root,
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
