"""Stage E1 remote Colab VM orchestrator.

Runs inside a Colab GPU session (A100 / L4 / H100). Handles:
  - Downloading `baselabs/elephant-1` at pinned revision `2e80345f1e41b2c1eaff8ae2538c0ac657210c44`,
    verifying the actual snapshot commit SHA matches the pinned SHA, and computing `model_hashes.sha256`.
  - Setting up isolated venvs (`/content/venvs/oracle`, `/content/venvs/flide`, `/content/venvs/vllm`).
  - Running E1.1 (OneJev qev @81ce62f + serve.patch sequential oracle, with pre-registered
    fallback + mandatory 5-probe `block_bidirectional` vs `causal` self-check).
  - Running E1.2–E1.6 on `Flide` (including `flide verify --help` check + `flide verify --batch-invariant`)
    and `vLLM` (with `VLLM_BATCH_INVARIANT=1`), plus diagnostic non-invariant runs in separate folders.
  - Recording `env.txt`, `cmd.txt`, `seed.txt`, `git_commit.txt`, `config.yaml`, `stdout.log`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ELEPHANT_REPO = "baselabs/elephant-1"
ELEPHANT_REV = "2e80345f1e41b2c1eaff8ae2538c0ac657210c44"
ONEJEV_COMMIT = "81ce62f1597c91e46767d4d02d6ac2e18534fe94"


_LOG_FILE_HANDLE = None


def _set_log_file(path: Path | None) -> None:
    global _LOG_FILE_HANDLE
    if _LOG_FILE_HANDLE is not None:
        try:
            _LOG_FILE_HANDLE.close()
        except Exception:
            pass
        _LOG_FILE_HANDLE = None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _LOG_FILE_HANDLE = path.open("a", encoding="utf-8", newline="\n")


def _log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG_FILE_HANDLE is not None:
        _LOG_FILE_HANDLE.write(line + "\n")
        _LOG_FILE_HANDLE.flush()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    _log("$ " + " ".join(cmd))
    if _LOG_FILE_HANDLE is None:
        return subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout, text=True, capture_output=False, check=check)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    out_lines: list[str] = []
    start = time.time()
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            _LOG_FILE_HANDLE.write(line)
            _LOG_FILE_HANDLE.flush()
            out_lines.append(line)
            if timeout is not None and (time.time() - start) > timeout:
                proc.kill()
                raise subprocess.TimeoutExpired(cmd, timeout, output="".join(out_lines))
        rc = proc.wait(timeout=max(1, int(timeout - (time.time() - start))) if timeout else None)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output="".join(out_lines))
    return subprocess.CompletedProcess(cmd, rc, stdout="".join(out_lines), stderr="")


def _capture(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None, timeout: int = 60) -> str:
    try:
        r = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout, text=True, capture_output=True)
        return (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
    except Exception as exc:
        return f"<error: {exc}>"


def _read_jsonl_local(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_model_downloaded(model_dir: Path, hash_file: Path) -> dict[str, Any]:
    """Download pinned elephant-1 revision, verify actual commit SHA, and hash weights."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    info = api.model_info(ELEPHANT_REPO, revision=ELEPHANT_REV)
    actual_sha = info.sha
    _log(f"HF API resolved {ELEPHANT_REPO}@{ELEPHANT_REV} -> sha={actual_sha}")
    sha_match = actual_sha == ELEPHANT_REV
    if not sha_match:
        raise RuntimeError(f"HF revision mismatch: expected {ELEPHANT_REV}, got {actual_sha}")

    model_dir.mkdir(parents=True, exist_ok=True)
    snap_path = snapshot_download(
        repo_id=ELEPHANT_REPO,
        revision=ELEPHANT_REV,
        local_dir=str(model_dir),
    )
    _log(f"Snapshot ready at {snap_path}")

    targets = ["model.safetensors", "config.json", "readout.json", "serve.patch", "setup.sh", "constraints.txt"]
    hashes: dict[str, str] = {}
    lines = [f"# repo={ELEPHANT_REPO}", f"# expected_revision={ELEPHANT_REV}", f"# resolved_sha={actual_sha}"]
    for name in targets:
        p = model_dir / name
        if p.exists():
            digest = _sha256(p)
            hashes[name] = digest
            lines.append(f"{digest}  {name}")
            _log(f"SHA256 {name}: {digest}")
    hash_file.parent.mkdir(parents=True, exist_ok=True)
    hash_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"resolved_sha": actual_sha, "sha_match": sha_match, "hashes": hashes}


def write_run_metadata(
    run_dir: Path,
    venv_python: Path,
    config_src: Path | None,
    cmd_str: str,
    git_commit: str,
    seed: int,
    model_hash_file: Path,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    if config_src and config_src.exists():
        shutil.copy2(config_src, run_dir / "config.yaml")
    (run_dir / "cmd.txt").write_text(cmd_str + "\n", encoding="utf-8")
    (run_dir / "seed.txt").write_text(f"{seed}\n", encoding="utf-8")
    (run_dir / "git_commit.txt").write_text(git_commit + "\n", encoding="utf-8")
    if model_hash_file.exists():
        shutil.copy2(model_hash_file, run_dir / "model_hashes.sha256")

    env_parts = [
        "=== nvidia-smi ===",
        _capture(["nvidia-smi"]),
        "=== python --version ===",
        _capture([str(venv_python), "--version"]),
        "=== torch / cuda ===",
        _capture([str(venv_python), "-c", "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', torch.cuda.is_available(), 'dev:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"]),
        "=== pip freeze ===",
        _capture([shutil.which("uv") or "uv", "pip", "freeze", "--python", str(venv_python)])
        if shutil.which("uv")
        else _capture([str(venv_python), "-m", "pip", "freeze"]),
    ]
    (run_dir / "env.txt").write_text("\n".join(env_parts) + "\n", encoding="utf-8")


def _ensure_uv() -> str:
    uv_bin = shutil.which("uv")
    if uv_bin:
        return uv_bin
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    return shutil.which("uv") or "uv"


def _create_venv(venv_dir: Path, system_site_packages: bool = False) -> Path:
    py = venv_dir / "bin" / "python"
    if py.exists():
        return py
    uv = _ensure_uv()
    cmd = [uv, "venv", "--seed", str(venv_dir)]
    if system_site_packages:
        cmd.append("--system-site-packages")
    _run(cmd)
    return py


def _uv_pip(venv_py: Path, args: list[str], timeout: int | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    uv = _ensure_uv()
    return _run([uv, "pip", "install", "--python", str(venv_py)] + args, timeout=timeout, check=check)


def run_oracle(
    model_dir: Path,
    suite_path: Path,
    smoke_path: Path,
    run_dir: Path,
    src_root: Path,
    config_src: Path | None,
    git_commit: str,
    model_hash_file: Path,
) -> None:
    """E1.1: Install OneJev @81ce62f + serve.patch in isolated venv and run sequential oracle."""
    venv_dir = Path("/content/venvs/oracle")
    py = _create_venv(venv_dir, system_site_packages=False)

    work_dir = Path("/content/oracle_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    onejev_dir = work_dir / "OneJev"
    if not onejev_dir.exists():
        _run(["git", "clone", "-q", "https://github.com/OmniJev/OneJev.git", str(onejev_dir)])
    _run(["git", "-C", str(onejev_dir), "checkout", "-q", "-f", ONEJEV_COMMIT])
    _run(["git", "-C", str(onejev_dir), "clean", "-fdq"])
    _run(["git", "-C", str(onejev_dir), "apply", str(model_dir / "serve.patch")])

    # Pin torch/torchvision base version matching the host image's CUDA driver (e.g. 2.14.1 -> cu130),
    # stripping any +cuXXX local suffix so PyPI cu13 wheels resolve cleanly in the isolated venv.
    base_torch = _capture([sys.executable, "-c", "import torch; print(torch.__version__.split('+')[0])"]).strip()
    base_tv = _capture([sys.executable, "-c", "import torchvision; print(torchvision.__version__.split('+')[0])"]).strip()
    torch_pin = work_dir / "image-torch.txt"
    pin_lines = []
    if base_torch and not base_torch.startswith("<error"):
        pin_lines.append(f"torch=={base_torch}")
    if base_tv and not base_tv.startswith("<error"):
        pin_lines.append(f"torchvision=={base_tv}")
    torch_pin.write_text("\n".join(pin_lines) + "\n", encoding="utf-8")
    _log(f"Pinned torch matching host CUDA driver:\n{torch_pin.read_text(encoding='utf-8').strip()}")

    # Install OneJev + exact transformers/flash-linear-attention from constraints.txt in isolated venv.
    constraints = model_dir / "constraints.txt"
    _uv_pip(
        py,
        [
            "-c", str(constraints), "-c", str(torch_pin),
            "-e", str(onejev_dir),
            "torch", "torchvision", "accelerate", "huggingface_hub", "hf_xet",
            "flash-linear-attention", "httpx", "pyyaml", "numpy", "wheel", "setuptools", "ninja",
        ],
    )
    _uv_pip(py, ["-e", str(src_root), "--no-deps"])

    # Try prebuilt causal-conv1d wheel first; if missing, try source build with 15-min hard timeout.
    fallback_used = False
    causal_conv_status = "not_tried"
    r_wheel = _uv_pip(
        py,
        ["-c", str(constraints), "-c", str(torch_pin), "--only-binary", "causal-conv1d", "causal-conv1d"],
        timeout=180,
        check=False,
    )
    if r_wheel.returncode == 0:
        causal_conv_status = "prebuilt_wheel_ok"
    else:
        _log("Prebuilt causal-conv1d wheel unavailable; attempting source build with 15-min timeout...")
        try:
            r_build = _run(
                [str(py), "-m", "pip", "install", "-q", "-c", str(constraints), "-c", str(torch_pin), "--no-build-isolation", "causal-conv1d"],
                timeout=900,
                check=False,
            )
            if r_build.returncode == 0:
                causal_conv_status = "source_build_ok"
            else:
                causal_conv_status = f"source_build_failed_rc_{r_build.returncode}"
                fallback_used = True
        except subprocess.TimeoutExpired:
            causal_conv_status = "source_build_timeout_900s"
            fallback_used = True

    _log(f"causal-conv1d status: {causal_conv_status}, fallback_used={fallback_used}")

    # Inline worker executed inside venv_oracle so imports match oracle packages exactly.
    worker_script = work_dir / "oracle_worker.py"
    worker_script.write_text(
        '''import importlib, json, sys, time
from pathlib import Path
import torch
from qev.engine import DecisionEngine
from qev.schema import SystemOneRequest
from mneme_d1.experiments.serving.schema import normalize_answer, read_jsonl

def _to_dict(ans):
    if hasattr(ans, "model_dump"):
        return ans.model_dump()
    if hasattr(ans, "dict"):
        return ans.dict()
    return dict(ans)

model_dir = Path(sys.argv[1])
suite_path = Path(sys.argv[2])
smoke_path = Path(sys.argv[3])
raw_dir = Path(sys.argv[4])
causal_conv_status = sys.argv[5]
fallback_used = sys.argv[6] == "true"

print("Loading DecisionEngine (fork_mode=sequential, dtype=bfloat16)...", flush=True)
t0 = time.perf_counter()
torch.cuda.reset_peak_memory_stats()
engine = DecisionEngine(str(model_dir), device="cuda:0", dtype="bfloat16", fork_mode="sequential")
idle_alloc_gib = torch.cuda.memory_allocated() / (1024 ** 3)
print(f"Loaded in {time.perf_counter()-t0:.1f}s; idle_alloc_gib={idle_alloc_gib:.2f}; info={engine.info}", flush=True)
assert "bfloat16" in str(engine.info.dtype), f"Expected bfloat16, got {engine.info.dtype}"

suite_rows = read_jsonl(suite_path)
smoke_rows = read_jsonl(smoke_path)
s1 = [r for r in suite_rows if r["section"] == "S1"]
s5_oracle = [r for r in suite_rows if r["section"] == "S5" and r.get("in_oracle_eval")]
eval_83 = s1 + smoke_rows + s5_oracle
assert len(eval_83) == 83

# Mandatory 5-probe block_bidirectional vs causal self-check!
mod = importlib.import_module(type(engine.model).__module__)
noncausal_flag = bool(getattr(mod, "_qev_noncausal", False))
cfg_noncausal = bool(engine.readout.config.noncausal)
selfcheck_diffs = []
for c in s1[:5]:
    qid = next(iter(c["questions"]))
    req = SystemOneRequest(state=c["state"], questions={qid: c["questions"][qid]})
    resp_bi, _ = engine.decide(req)
    ans_bi = normalize_answer(c["questions"][qid], _to_dict(resp_bi.answers[qid]))
    orig_nc = engine.readout.config.attention
    engine.readout.config.attention = "causal"
    try:
        resp_ca, _ = engine.decide(req)
    finally:
        engine.readout.config.attention = orig_nc
    ans_ca = normalize_answer(c["questions"][qid], _to_dict(resp_ca.answers[qid]))
    d = max(abs(ans_bi["probs"][o] - ans_ca["probs"][o]) for o in ans_bi["probs"])
    selfcheck_diffs.append({"case_id": c["case_id"], "question_id": qid, "max_abs_diff_bi_vs_causal": d})

max_sc = max(x["max_abs_diff_bi_vs_causal"] for x in selfcheck_diffs)
sc_report = {
    "causal_conv1d_status": causal_conv_status,
    "fallback_used": fallback_used,
    "engine_info": str(engine.info),
    "idle_alloc_gib": idle_alloc_gib,
    "module_qev_noncausal": noncausal_flag,
    "readout_config_noncausal": cfg_noncausal,
    "max_abs_diff_bi_vs_causal": max_sc,
    "passed": bool(noncausal_flag and cfg_noncausal and max_sc > 0.01),
    "probes": selfcheck_diffs,
}
(raw_dir / "oracle_selfcheck.json").write_text(json.dumps(sc_report, indent=2) + "\\n", encoding="utf-8")
print("Oracle self-check:", json.dumps(sc_report), flush=True)
if not sc_report["passed"]:
    raise RuntimeError(f"Oracle block_bidirectional self-check FAILED: {sc_report}")

# Run 83 eval cases strictly 1 q / req sequentially.
out_p = raw_dir / "oracle_seq.jsonl"
if out_p.exists():
    out_p.unlink()
for idx, c in enumerate(eval_83, 1):
    answers = {}
    q_ms = {}
    tot_ms = 0.0
    for qid, qspec in c["questions"].items():
        t1 = time.perf_counter()
        resp, _ = engine.decide(SystemOneRequest(state=c["state"], questions={qid: qspec}))
        dt = (time.perf_counter() - t1) * 1000.0
        tot_ms += dt
        q_ms[qid] = dt
        raw_a = _to_dict(resp.answers[qid])
        answers[qid] = normalize_answer(qspec, raw_a)
    rec = {
        "case_id": c["case_id"], "section": c["section"],
        "http_status": 200, "client_wall_ms": tot_ms,
        "per_question_ms": q_ms, "answers": answers,
    }
    with out_p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\\n")
    if idx % 15 == 0 or idx == len(eval_83):
        print(f"Oracle eval_83 progress: {idx}/{len(eval_83)}", flush=True)

# S7 empty-state probes on oracle
s7_cases = [r for r in suite_rows if r["section"] == "S7"]
em_p = raw_dir / "empty_state.jsonl"
if em_p.exists():
    em_p.unlink()
for c in s7_cases:
    t1 = time.perf_counter()
    try:
        resp, _ = engine.decide(SystemOneRequest(state=c["state"], questions=c["questions"]))
        dt = (time.perf_counter() - t1) * 1000.0
        ans = {qid: normalize_answer(qspec, _to_dict(resp.answers[qid])) for qid, qspec in c["questions"].items()}
        rec = {"case_id": c["case_id"], "state_repr": repr(c["state"]), "http_status": 200, "client_wall_ms": dt, "answers": ans, "error": None}
    except Exception as exc:
        dt = (time.perf_counter() - t1) * 1000.0
        rec = {"case_id": c["case_id"], "state_repr": repr(c["state"]), "http_status": 400, "client_wall_ms": dt, "answers": None, "error": f"{type(exc).__name__}: {exc}"}
    with em_p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\\n")

peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
sc_report["peak_alloc_gib"] = peak_alloc_gib
(raw_dir / "oracle_selfcheck.json").write_text(json.dumps(sc_report, indent=2) + "\\n", encoding="utf-8")
print(f"Oracle run complete. peak_alloc_gib={peak_alloc_gib:.2f}", flush=True)
''',
        encoding="utf-8",
    )

    cmd_list = [str(py), str(worker_script), str(model_dir), str(suite_path), str(smoke_path), str(run_dir / "raw"), causal_conv_status, "true" if fallback_used else "false"]
    write_run_metadata(run_dir, py, config_src, " ".join(cmd_list), git_commit, 42, model_hash_file)
    _run(cmd_list)


def _wait_for_server(base_url: str, timeout_s: int = 300) -> None:
    import urllib.request

    deadline = time.time() + timeout_s
    health_urls = [base_url.rstrip("/") + "/health", base_url.rstrip("/") + "/v1/models"]
    while time.time() < deadline:
        for u in health_urls:
            try:
                with urllib.request.urlopen(u, timeout=3) as r:
                    if r.status == 200:
                        _log(f"Server ready ({u})")
                        return
            except Exception:
                pass
        time.sleep(2)
    raise TimeoutError(f"Server at {base_url} did not become healthy within {timeout_s}s")


def run_flide(
    model_dir: Path,
    suite_path: Path,
    smoke_path: Path,
    run_dir: Path,
    src_root: Path,
    config_src: Path | None,
    git_commit: str,
    model_hash_file: Path,
    batch_invariant: bool = True,
    tasks: list[str] | None = None,
    port: int = 8001,
) -> None:
    """Install Flide in isolated venv, run `flide verify` (when invariant), serve, and benchmark."""
    venv_dir = Path("/content/venvs/flide")
    py = _create_venv(venv_dir, system_site_packages=False)
    flide_bin = venv_dir / "bin" / "flide"
    if not flide_bin.exists():
        _uv_pip(py, ["flide", "torchvision", "httpx", "pyyaml", "numpy"])
        _uv_pip(py, ["-e", str(src_root), "--no-deps"])

    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Check exact `flide verify --help` syntax per reviewer condition #2 before running verify.
    if batch_invariant and (tasks is None or "eval_83" in tasks):
        help_txt = _capture([str(flide_bin), "verify", "--help"])
        (raw_dir / "flide_verify_help.txt").write_text(help_txt, encoding="utf-8")
        _log("Saved flide verify --help:\n" + help_txt[:1200])

        # Build 32-request JSONL subset from S1 for `flide verify`.
        s1_32 = [r for r in _read_jsonl_local(suite_path) if r["section"] == "S1"][:32]
        req_file = Path("/content/flide_verify_32.jsonl")
        with req_file.open("w", encoding="utf-8") as f:
            for r in s1_32:
                f.write(json.dumps({"state": r["state"], "questions": r["questions"]}, ensure_ascii=False) + "\n")

        verify_cmd = [str(flide_bin), "verify"]
        if "--model" in help_txt:
            verify_cmd.extend(["--model", str(model_dir)])
        else:
            verify_cmd.append(str(model_dir))
        if "--requests" in help_txt:
            verify_cmd.extend(["--requests", str(req_file)])
        if "--limit" in help_txt:
            verify_cmd.extend(["--limit", "32"])
        if "--batch-invariant" in help_txt:
            verify_cmd.append("--batch-invariant")
        _log("Running flide verify: " + " ".join(verify_cmd))
        v_out = _capture(verify_cmd, timeout=600)
        (raw_dir / "flide_verify.log").write_text(v_out, encoding="utf-8")
        _log("flide verify output:\n" + v_out[:1200])

    serve_cmd = [str(flide_bin), "serve", "--model", str(model_dir), "--host", "127.0.0.1", "--port", str(port)]
    if batch_invariant:
        serve_cmd.append("--batch-invariant")

    client_cmd = [
        str(py), "-m", "mneme_d1.experiments.serving.runner_client",
        "--base-url", f"http://127.0.0.1:{port}",
        "--suite", str(suite_path),
        "--smoke20", str(smoke_path),
        "--raw-dir", str(raw_dir),
        "--engine-kind", "flide",
        "--multi-request-body",
    ]
    if batch_invariant and (tasks is None or "option_order" in tasks):
        client_cmd.append("--run-debias3")
    if tasks:
        client_cmd.extend(["--tasks"] + tasks)

    write_run_metadata(run_dir, py, config_src, " ".join(serve_cmd) + " && " + " ".join(client_cmd), git_commit, 42, model_hash_file)

    server_log = (run_dir / "server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(serve_cmd, stdout=server_log, stderr=subprocess.STDOUT)
    try:
        _wait_for_server(f"http://127.0.0.1:{port}", timeout_s=300)
        _run(client_cmd)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        server_log.close()


def run_vllm(
    model_dir: Path,
    suite_path: Path,
    smoke_path: Path,
    run_dir: Path,
    src_root: Path,
    config_src: Path | None,
    git_commit: str,
    model_hash_file: Path,
    batch_invariant: bool = True,
    gpu_mem_util: float = 0.90,
    tasks: list[str] | None = None,
    port: int = 8002,
) -> None:
    """Install vLLM in isolated venv, serve elephant-1 Structured Decisions, and benchmark."""
    venv_dir = Path("/content/venvs/vllm")
    py = _create_venv(venv_dir, system_site_packages=False)
    vllm_bin = venv_dir / "bin" / "vllm"
    if not vllm_bin.exists():
        _uv_pip(py, ["vllm", "httpx", "pyyaml", "numpy"])
        _uv_pip(py, ["-e", str(src_root), "--no-deps"])

    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    serve_env = os.environ.copy()
    if batch_invariant:
        serve_env["VLLM_BATCH_INVARIANT"] = "1"
    else:
        serve_env.pop("VLLM_BATCH_INVARIANT", None)

    serve_cmd = [
        str(vllm_bin), "serve", str(model_dir),
        "--served-model-name", "elephant-1",
        "--dtype", "bfloat16",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    client_cmd = [
        str(py), "-m", "mneme_d1.experiments.serving.runner_client",
        "--base-url", f"http://127.0.0.1:{port}",
        "--suite", str(suite_path),
        "--smoke20", str(smoke_path),
        "--raw-dir", str(raw_dir),
        "--engine-kind", "vllm",
        "--model-name", "elephant-1",
    ]
    if tasks:
        client_cmd.extend(["--tasks"] + tasks)

    prefix = "VLLM_BATCH_INVARIANT=1 " if batch_invariant else ""
    write_run_metadata(run_dir, py, config_src, prefix + " ".join(serve_cmd) + " && " + " ".join(client_cmd), git_commit, 42, model_hash_file)

    server_log = (run_dir / "server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(serve_cmd, env=serve_env, stdout=server_log, stderr=subprocess.STDOUT)
    try:
        _wait_for_server(f"http://127.0.0.1:{port}", timeout_s=420)
        _run(client_cmd)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        server_log.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU VM runner for Stage E1.")
    parser.add_argument("--mode", choices=["download", "oracle", "flide_inv", "flide_noninv", "vllm_inv", "vllm_noninv"], required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/elephant-1"))
    parser.add_argument("--suite", type=Path, default=Path("/content/e1/e1_probe_suite.jsonl"))
    parser.add_argument("--smoke20", type=Path, default=Path("/content/e1/e1_typed_decisions_smoke20.jsonl"))
    parser.add_argument("--src-root", type=Path, default=Path("/content/e1/repo"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--gpu-mem-util", type=float, default=0.90)
    parser.add_argument("--tasks", nargs="*", default=None)
    args = parser.parse_args()

    args.run_dir.mkdir(parents=True, exist_ok=True)
    _set_log_file(args.run_dir / "stdout.log")
    try:
        hash_file = args.model_dir.parent / "model_hashes.sha256"
        if args.mode == "download" or not hash_file.exists():
            ensure_model_downloaded(args.model_dir, hash_file)
            if args.mode == "download":
                return

        if args.mode == "oracle":
            run_oracle(args.model_dir, args.suite, args.smoke20, args.run_dir, args.src_root, args.config, args.git_commit, hash_file)
        elif args.mode == "flide_inv":
            run_flide(args.model_dir, args.suite, args.smoke20, args.run_dir, args.src_root, args.config, args.git_commit, hash_file, batch_invariant=True, tasks=args.tasks)
        elif args.mode == "flide_noninv":
            run_flide(args.model_dir, args.suite, args.smoke20, args.run_dir, args.src_root, args.config, args.git_commit, hash_file, batch_invariant=False, tasks=args.tasks or ["eval_83", "noise_repeat", "noise_batch"])
        elif args.mode == "vllm_inv":
            run_vllm(args.model_dir, args.suite, args.smoke20, args.run_dir, args.src_root, args.config, args.git_commit, hash_file, batch_invariant=True, gpu_mem_util=args.gpu_mem_util, tasks=args.tasks)
        elif args.mode == "vllm_noninv":
            run_vllm(args.model_dir, args.suite, args.smoke20, args.run_dir, args.src_root, args.config, args.git_commit, hash_file, batch_invariant=False, gpu_mem_util=args.gpu_mem_util, tasks=args.tasks or ["eval_83", "noise_repeat", "noise_batch"])
    finally:
        _set_log_file(None)


if __name__ == "__main__":
    main()
