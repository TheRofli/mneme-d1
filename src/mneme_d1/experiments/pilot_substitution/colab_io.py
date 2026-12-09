"""Local helper for pilot P8: bundle code + blind inputs, upload to / download from a Colab runtime.

Usage (from repo root, local venv):
  python -m mneme_d1.experiments.pilot_substitution.colab_io bundle  <stage_dir>
  python -m mneme_d1.experiments.pilot_substitution.colab_io upload  <runtime_url> <token> <local_file> <remote_abs_path>
  python -m mneme_d1.experiments.pilot_substitution.colab_io download <runtime_url> <token> <remote_abs_path> <local_file>
"""
import base64, io, json, subprocess, sys, tarfile
from pathlib import Path

import httpx


def bundle(stage: Path) -> None:
    from mneme_d1.experiments.pilot_substitution.build_inputs import DEV_STORED_DEFAULT, TEST_STORED_DEFAULT, build_inputs
    from mneme_d1.experiments.serving.schema import sha256_file, write_jsonl

    stage.mkdir(parents=True, exist_ok=True)
    inp = stage / "inputs"
    inp.mkdir(exist_ok=True)
    rows, meta = build_inputs(Path("data/frozen/e3_v0"), Path(DEV_STORED_DEFAULT), Path(TEST_STORED_DEFAULT))
    write_jsonl(inp / "p8_inputs.jsonl", rows)
    meta["inputs_sha256"] = sha256_file(inp / "p8_inputs.jsonl")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--short", "--", "src", "pyproject.toml"], capture_output=True, text=True).stdout.strip()
    meta["git_commit"] = commit
    meta["git_dirty_src"] = dirty
    (inp / "p8_inputs.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    tar_path = stage / "p8_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(Path("src").rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and ".egg-info" not in str(p):
                tf.add(p, arcname=f"repo/{p.as_posix()}")
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            tf.add(name, arcname=f"repo/{name}")
        tf.add(inp / "p8_inputs.jsonl", arcname="inputs/p8_inputs.jsonl")
        tf.add(inp / "p8_inputs.meta.json", arcname="inputs/p8_inputs.meta.json")
    print(json.dumps({"tar": str(tar_path), "bytes": tar_path.stat().st_size, "sha256": sha256_file(tar_path), "meta": meta}, ensure_ascii=False, indent=1))


def upload(url: str, token: str, local: Path, remote: str) -> None:
    data = local.read_bytes()
    body = {"type": "file", "format": "base64", "content": base64.b64encode(data).decode("ascii")}
    r = httpx.put(f"{url.rstrip('/')}/api/contents/{remote.lstrip('/')}", headers={"X-Colab-Runtime-Proxy-Token": token}, json=body, timeout=300)
    print("upload", r.status_code, len(data), r.text[:200])
    r.raise_for_status()


def download(url: str, token: str, remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", f"{url.rstrip('/')}/files/{remote.lstrip('/')}", headers={"X-Colab-Runtime-Proxy-Token": token}, timeout=600, follow_redirects=True) as r:
        r.raise_for_status()
        with local.open("wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    print("download", local, local.stat().st_size)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "bundle":
        bundle(Path(sys.argv[2]))
    elif cmd == "upload":
        upload(sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5])
    elif cmd == "download":
        download(sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]))
