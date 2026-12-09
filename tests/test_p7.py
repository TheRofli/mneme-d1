"""Offline unit & integration tests for Probe P7 (`protocols/P7-single-process-elephant-2026-12-05.md`).

Covers (100% CPU / zero GPU weight downloads):
1. Exact dataset builders: 103 decision cases (83 E1 `eval_83` + 20 multilingual `?debias=3`
   across all 6 languages `en, ru, es, de, fr, zh`), 16x2k speed batch, and 20 P6 cards
   (`10 EN + 10 RU`, SHA verified).
2. Zero-copy slice view rebinding (`rebind_fused_weights_zerocopy`), pointer invariance
   (`snapshot_backbone_weight_ptrs` across unmerged LoRA wrapping), and imperative PEFT
   adapter toggle (`set_peft_adapters_enabled`).
3. End-to-end Phase 1 (`run_ref_phase`) over a real local `ThreadingHTTPServer` implementing
   `POST /v1/systemone` (single + `{"requests": [...]}` batch + `?debias=1|3`).
4. Full `score_p7.py` validation:
   - PASS case (all 5 gates `P7-G1..P7-G5` + `integrity` + `--require-gpu-artifacts`,
     deterministic re-scoring `m1 == m2`, zero `NaN`/`Inf`).
   - FAIL cases:
     * `1e-6` probability drift in `P7-G1` (`S1_pre`).
     * `1e-6` probability drift in `P7-G4` (`S2_lora_idle` and `S3_post_gen`).
     * `1.06x` slowdown in `P7-G2` (`single_process_p50 > 1.05 * ref_flide_p50`).
     * Zero / sub-threshold LoRA causal logit effect in `P7-G4` (`0.0` and `0.01 < 0.05`).
     * `29.0 GiB` VRAM peak in `P7-G5` (both `torch_max_allocated_gib` and `nvidia_smi_used_gib`).
     * `P7-G3` causal check failure (`<think>` leak / broken format) and `integrity`
       checks (`--require-gpu-artifacts`, tampered SHA-256, truncated rows).
5. `colab_p7._verify_cached_model_hashes` positive and negative checks.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from mneme_d1.experiments.serving.schema import read_jsonl
from mneme_d1.experiments.pilot_single_process.colab_p7 import (
    EXPECTED_MODEL_SAFETENSORS_SHA256,
    _verify_cached_model_hashes,
)
from mneme_d1.experiments.pilot_single_process.runner_p7 import (
    EXPECTED_P4_CARDS_SHA,
    P7_E2B_LANGS,
    build_p7_causal_cards,
    build_p7_decision_suite,
    build_p7_speed_batch,
    evaluate_p4b_card,
    rebind_fused_weights_zerocopy,
    run_ref_phase,
    set_peft_adapters_enabled,
    snapshot_backbone_weight_ptrs,
)
from mneme_d1.experiments.pilot_single_process.score_p7 import (
    REQUIRED_VRAM_CHECKPOINTS,
    score_p7_run,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data" / "raw"
E1_RUN_EVAL83 = REPO_ROOT / "runs" / "2026-12-04_E1_flide_inv_a100_r2" / "raw" / "eval_83.jsonl"
P6_RUN_DIR = REPO_ROOT / "runs" / "2026-12-04_P6_elephant_writer"


# ---------------------------------------------------------------------------
# 1. Dataset builders (103 decisions, 16x2k speed batch, 20 P6 cards)
# ---------------------------------------------------------------------------

def test_p7_dataset_builders() -> None:
    suite = build_p7_decision_suite(DATA_ROOT)
    assert len(suite) == 103
    e1_part = [c for c in suite if c["source"] == "e1_eval_83"]
    e2b_part = [c for c in suite if c["source"] == "e2b_multilang_debias3"]
    assert len(e1_part) == 83
    assert len(e2b_part) == 20
    assert all(c["debias"] == 1 and c["single_q_per_req"] is True for c in e1_part)
    assert all(c["debias"] == 3 and c["single_q_per_req"] is False for c in e2b_part)
    assert set(c["lang"] for c in e2b_part) == set(P7_E2B_LANGS)

    if E1_RUN_EVAL83.exists():
        e1_saved = read_jsonl(E1_RUN_EVAL83)
        assert [c["case_id"] for c in e1_part] == [r["case_id"] for r in e1_saved]

    speed_items, speed_ids, speed_toks = build_p7_speed_batch(DATA_ROOT)
    assert len(speed_items) == 16
    assert len(set(speed_ids)) == 16
    assert all(1800 <= t <= 2200 for t in speed_toks)

    cards = build_p7_causal_cards(REPO_ROOT, p6_run_dir=P6_RUN_DIR if P6_RUN_DIR.exists() else None)
    assert len(cards) == 20
    assert sum(1 for c in cards if c["lang"] == "en") == 10
    assert sum(1 for c in cards if c["lang"] == "ru") == 10
    assert any(not c["card"]["complete"] for c in cards)
    assert any(any(f["trap"] for f in c["card"]["facts"]) for c in cards)
    if P6_RUN_DIR.exists():
        for item in cards:
            assert item["p6_reference_text"]
            sc = evaluate_p4b_card(item["card"], item["p6_reference_text"], item["lang"], REPO_ROOT)
            assert sc["format_ok"] is True
            assert sc["refs_valid"] is True
            assert sc["all_facts_correct"] is True
            assert sc["contrast_ok"] is True
            assert sc["note_ok"] is True
            assert sc["thinking_leak"] is False


# ---------------------------------------------------------------------------
# 2. Zero-copy slice view rebinding, pointer snapshot & PEFT LoRA toggle
# ---------------------------------------------------------------------------

class _FakeStorage:
    def __init__(self, base_ptr: int) -> None:
        self._ptr = base_ptr

    def data_ptr(self) -> int:
        return self._ptr


class _FakeTensor:
    """Real NumPy-backed contiguous buffer emulating PyTorch Tensor zero-copy slicing & `data_ptr()`."""

    def __init__(self, arr: np.ndarray, *, is_meta: bool = False, storage_ptr: int | None = None) -> None:
        self._arr = arr
        self.is_meta = is_meta
        self._storage_ptr = int(arr.ctypes.data) if storage_ptr is None else storage_ptr

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._arr.shape)

    @property
    def ndim(self) -> int:
        return int(self._arr.ndim)

    def numel(self) -> int:
        return int(self._arr.size)

    def data_ptr(self) -> int:
        return int(self._arr.ctypes.data)

    def untyped_storage(self) -> _FakeStorage:
        return _FakeStorage(self._storage_ptr)

    def __getitem__(self, item: Any) -> "_FakeTensor":
        sub = self._arr[item]
        assert np.shares_memory(sub, self._arr)
        return _FakeTensor(sub, is_meta=self.is_meta, storage_ptr=self._storage_ptr)


class _FakeLinear:
    def __init__(self, out_features: int, in_features: int, weight: _FakeTensor | None) -> None:
        self.out_features = out_features
        self.in_features = in_features
        self.weight = weight


class _FakePeftLoraWrapper:
    """Simulates PEFT `LoraLinear` wrapping `.base_layer` in-place without touching base weights."""

    def __init__(self, base_layer: _FakeLinear) -> None:
        self.base_layer = base_layer
        self.lora_A = {"default": object()}
        self.lora_B = {"default": object()}
        self.disable_adapters = False


class _FakePeftModel:
    def __init__(self, lora_wrappers: list[_FakePeftLoraWrapper]) -> None:
        self._wrappers = lora_wrappers
        self.enable_calls = 0
        self.disable_calls = 0

    def enable_adapter_layers(self) -> None:
        self.enable_calls += 1
        for w in self._wrappers:
            w.disable_adapters = False

    def disable_adapter_layers(self) -> None:
        self.disable_calls += 1
        for w in self._wrappers:
            w.disable_adapters = True

    def modules(self):
        return [self, *self._wrappers]


def _make_mock_backbone(corrupt_weights: bool) -> Any:
    d_in = 8
    # Layer 0: linear_attention (in = qkv[12] + z[6] + b[2] + a[2] = 22, out = 8, gate_up = 10+10 = 20, down = 8)
    w0_in = _FakeTensor(np.arange(22 * d_in, dtype=np.float32).reshape(22, d_in))
    w0_out = _FakeTensor(np.arange(8 * 6, dtype=np.float32).reshape(8, 6))
    w0_gu = _FakeTensor(np.arange(20 * d_in, dtype=np.float32).reshape(20, d_in))
    w0_dn = _FakeTensor(np.arange(8 * 10, dtype=np.float32).reshape(8, 10))

    # Layer 1: full_attention (qkv = q[16] + k[4] + v[4] = 24, o = 8, gate_up = 10+10 = 20, down = 8)
    w1_qkv = _FakeTensor(np.arange(24 * d_in, dtype=np.float32).reshape(24, d_in))
    w1_o = _FakeTensor(np.arange(8 * 8, dtype=np.float32).reshape(8, 8))
    w1_gu = _FakeTensor(np.arange(20 * d_in, dtype=np.float32).reshape(20, d_in))
    w1_dn = _FakeTensor(np.arange(8 * 10, dtype=np.float32).reshape(8, 10))

    if corrupt_weights:
        empty = _FakeTensor(np.empty((0, d_in), dtype=np.float32))
        meta = _FakeTensor(np.zeros((10, d_in), dtype=np.float32), is_meta=True)
        detached_copy = _FakeTensor(w1_qkv._arr[:16].copy())
        layer0 = SimpleNamespace(
            mlp=SimpleNamespace(
                gate_proj=_FakeLinear(10, d_in, empty),  # freed empty tensor
                up_proj=_FakeLinear(10, d_in, None),  # deleted weight
                down_proj=_FakeLinear(8, 10, w0_dn),  # already shared
            ),
            linear_attn=SimpleNamespace(
                in_proj_qkv=_FakeLinear(12, d_in, empty),
                in_proj_z=_FakeLinear(6, d_in, empty),
                in_proj_b=_FakeLinear(2, d_in, None),
                in_proj_a=_FakeLinear(2, d_in, meta),
                out_proj=_FakeLinear(8, 6, None),
            ),
        )
        layer1 = SimpleNamespace(
            mlp=SimpleNamespace(
                gate_proj=_FakeLinear(10, d_in, meta),
                up_proj=_FakeLinear(10, d_in, w1_gu[10:20]),  # already shared
                down_proj=_FakeLinear(8, 10, w1_dn),
            ),
            self_attn=SimpleNamespace(
                q_proj=_FakeLinear(16, d_in, detached_copy),  # detached copy -> must rebind zero-copy!
                k_proj=_FakeLinear(4, d_in, empty),
                v_proj=_FakeLinear(4, d_in, None),
                o_proj=_FakeLinear(8, 8, w1_o),
            ),
        )
    else:
        layer0 = SimpleNamespace(
            mlp=SimpleNamespace(
                gate_proj=_FakeLinear(10, d_in, w0_gu[0:10]),
                up_proj=_FakeLinear(10, d_in, w0_gu[10:20]),
                down_proj=_FakeLinear(8, 10, w0_dn),
            ),
            linear_attn=SimpleNamespace(
                in_proj_qkv=_FakeLinear(12, d_in, w0_in[0:12]),
                in_proj_z=_FakeLinear(6, d_in, w0_in[12:18]),
                in_proj_b=_FakeLinear(2, d_in, w0_in[18:20]),
                in_proj_a=_FakeLinear(2, d_in, w0_in[20:22]),
                out_proj=_FakeLinear(8, 6, w0_out),
            ),
        )
        layer1 = SimpleNamespace(
            mlp=SimpleNamespace(
                gate_proj=_FakeLinear(10, d_in, w1_gu[0:10]),
                up_proj=_FakeLinear(10, d_in, w1_gu[10:20]),
                down_proj=_FakeLinear(8, 10, w1_dn),
            ),
            self_attn=SimpleNamespace(
                q_proj=_FakeLinear(16, d_in, w1_qkv[0:16]),
                k_proj=_FakeLinear(4, d_in, w1_qkv[16:20]),
                v_proj=_FakeLinear(4, d_in, w1_qkv[20:24]),
                o_proj=_FakeLinear(8, 8, w1_o),
            ),
        )

    return SimpleNamespace(
        layers=[layer0, layer1],
        layer_types=["linear_attention", "full_attention"],
        _w=[
            {"gate_up": w0_gu, "down": w0_dn, "in": w0_in, "out": w0_out},
            {"gate_up": w1_gu, "down": w1_dn, "qkv": w1_qkv, "o": w1_o},
        ],
    )


def test_zerocopy_rebind_and_pointer_invariance() -> None:
    # Case A: Already Flide-shared zero-copy views -> 0 tensors rebound
    bb_clean = _make_mock_backbone(corrupt_weights=False)
    res_clean = rebind_fused_weights_zerocopy(bb_clean)
    assert res_clean["checked"] is True
    assert res_clean["total_checked_tensors"] == 15
    assert res_clean["already_shared_tensors_count"] == 15
    assert res_clean["rebound_tensors_count"] == 0
    assert res_clean["delta_vram_after_rebind_mib"] == 0.0

    # Case B: Freed/empty/None/meta/detached weights -> rebound as true zero-copy views!
    bb_corrupt = _make_mock_backbone(corrupt_weights=True)
    res_fix = rebind_fused_weights_zerocopy(bb_corrupt)
    assert res_fix["checked"] is True
    assert res_fix["total_checked_tensors"] == 15
    assert res_fix["rebound_tensors_count"] == 11
    assert res_fix["already_shared_tensors_count"] == 4
    assert res_fix["delta_vram_after_rebind_mib"] == 0.0

    # Verify exact data_ptr + storage identity + in-place mutation reflection (0 copies!)
    w0_gu = bb_corrupt._w[0]["gate_up"]
    g0 = bb_corrupt.layers[0].mlp.gate_proj.weight
    u0 = bb_corrupt.layers[0].mlp.up_proj.weight
    assert g0.data_ptr() == w0_gu[0:10].data_ptr()
    assert u0.data_ptr() == w0_gu[10:20].data_ptr()
    assert g0.untyped_storage().data_ptr() == w0_gu.untyped_storage().data_ptr()
    assert u0.untyped_storage().data_ptr() == w0_gu.untyped_storage().data_ptr()
    w0_gu._arr[12, 3] = -999.5
    assert float(u0._arr[2, 3]) == -999.5

    w1_qkv = bb_corrupt._w[1]["qkv"]
    q1 = bb_corrupt.layers[1].self_attn.q_proj.weight
    k1 = bb_corrupt.layers[1].self_attn.k_proj.weight
    v1 = bb_corrupt.layers[1].self_attn.v_proj.weight
    assert q1.data_ptr() == w1_qkv[0:16].data_ptr()
    assert k1.data_ptr() == w1_qkv[16:20].data_ptr()
    assert v1.data_ptr() == w1_qkv[20:24].data_ptr()

    # Second pass must be idempotent (0 rebound)
    res_second = rebind_fused_weights_zerocopy(bb_corrupt)
    assert res_second["rebound_tensors_count"] == 0
    assert res_second["already_shared_tensors_count"] == 15

    # Pointer snapshot must stay 100% invariant when unmerged PEFT wraps Linear -> LoraLinear(.base_layer)
    ptrs_before = snapshot_backbone_weight_ptrs(bb_corrupt)
    assert len(ptrs_before) == 8 + 15
    wrapped_q = _FakePeftLoraWrapper(bb_corrupt.layers[1].self_attn.q_proj)
    wrapped_g = _FakePeftLoraWrapper(bb_corrupt.layers[0].mlp.gate_proj)
    bb_corrupt.layers[1].self_attn.q_proj = wrapped_q
    bb_corrupt.layers[0].mlp.gate_proj = wrapped_g
    ptrs_after = snapshot_backbone_weight_ptrs(bb_corrupt)
    assert ptrs_after == ptrs_before

    # Imperative PEFT adapter toggle test
    peft_mock = _FakePeftModel([wrapped_q, wrapped_g])
    assert set_peft_adapters_enabled(peft_mock, False) == 2
    assert peft_mock.disable_calls == 1
    assert all(w.disable_adapters is True for w in (wrapped_q, wrapped_g))
    assert set_peft_adapters_enabled(peft_mock, True) == 2
    assert peft_mock.enable_calls == 1
    assert all(w.disable_adapters is False for w in (wrapped_q, wrapped_g))


# ---------------------------------------------------------------------------
# 3. Phase 1 (`run_ref_phase`) over localhost mock HTTP server
# ---------------------------------------------------------------------------

def _answer_mock_request(questions: dict[str, Any], debias: int) -> dict[str, Any]:
    answers: dict[str, Any] = {}
    for qid, qspec in questions.items():
        qtype = qspec["type"]
        if qtype == "noul":
            answers[qid] = {"noul": 0.625}
        elif qtype == "choice":
            opts = list(qspec["criteria"].keys())
            n = len(opts)
            base = 1.0 / n
            probs = {o: base + (0.04 if i == 0 else -0.04 / (n - 1)) for i, o in enumerate(opts)}
            if debias > 1:
                probs = {o: base + (0.02 if i == 0 else -0.02 / (n - 1)) for i, o in enumerate(opts)}
            answers[qid] = {"probabilities": probs}
        elif qtype == "score":
            crit = qspec["criteria"]
            n = len(crit)
            probs = {str(c): 1.0 / n for c in crit}
            answers[qid] = {"probabilities": probs}
        else:
            raise ValueError(f"Unexpected question type: {qtype!r}")
    return {"answers": answers}


def _start_p7_mock_server() -> tuple[ThreadingHTTPServer, str, Thread]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/v1/systemone":
                self.send_response(404)
                self.end_headers()
                return
            qs = parse_qs(parsed.query)
            debias = int(qs.get("debias", ["1"])[0])
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            payload = json.loads(raw.decode("utf-8"))
            if "requests" in payload:
                res = {"results": [_answer_mock_request(r["questions"], debias) for r in payload["requests"]]}
            else:
                res = _answer_mock_request(payload["questions"], debias)
            body = json.dumps(res, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("x-flide-server-time-ms", "12.5")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", thread


def test_p7_phase1_ref_http_roundtrip(tmp_path: Path) -> None:
    server, base_url, thread = _start_p7_mock_server()
    run_dir = tmp_path / "p7_ref_mock"
    try:
        summary = asyncio.run(
            run_ref_phase(base_url=base_url, data_root=DATA_ROOT, run_dir=run_dir, timeout_s=30.0)
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert summary["decisions"]["n_cases"] == 103
    assert summary["decisions"]["n_errors"] == 0
    assert summary["speed"]["n_errors"] == 0
    assert len(summary["speed"]["timed_ms"]) == 5

    ref_dec = read_jsonl(run_dir / "raw" / "ref_decisions.jsonl")
    ref_spd = read_jsonl(run_dir / "raw" / "ref_speed.jsonl")
    assert len(ref_dec) == 103
    assert len(ref_spd) == 7
    assert sum(1 for r in ref_spd if not r["warmup"]) == 5
    assert all(r["server_time_ms"] == 12.5 for r in ref_spd)


# ---------------------------------------------------------------------------
# 4. `score_p7.py` PASS + all protocol FAIL conditions
# ---------------------------------------------------------------------------

def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _make_passing_p7_run(run_dir: Path) -> None:
    """Create a complete synthetic P7 run directory that passes ALL 5 gates + strict GPU artifacts."""
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Required metadata + strict GPU artifacts
    (run_dir / "config.yaml").write_text("stage: P7\n", encoding="utf-8")
    (run_dir / "cmd.txt").write_text("python -m mneme_d1.experiments.pilot_single_process.colab_p7\n", encoding="utf-8")
    (run_dir / "env.txt").write_text("flide==0.2.2\n", encoding="utf-8")
    (run_dir / "seed.txt").write_text("20261205\n", encoding="utf-8")
    (run_dir / "git_commit.txt").write_text("ca4ea01\n", encoding="utf-8")
    (run_dir / "stdout.log").write_text("P7 complete\n", encoding="utf-8")
    (run_dir / "ref_server.log").write_text("Flide 0.2.2 serving --batch-invariant\n", encoding="utf-8")
    (run_dir / "model_hashes.sha256").write_text(
        f"{EXPECTED_MODEL_SAFETENSORS_SHA256}  model.safetensors\n", encoding="utf-8"
    )

    # 103 decision rows (identical across Ref, S1_pre, S2_lora_idle, S3_post_gen)
    decision_rows: list[dict[str, Any]] = []
    for i in range(83):
        decision_rows.append(
            {
                "tag": "Ref",
                "case_id": f"e1_case_{i:03d}",
                "source": "e1_eval_83",
                "section": "S1",
                "lang": "en" if i % 2 == 0 else "ru",
                "debias": 1,
                "client_wall_ms": 14.0,
                "answers": {
                    "q1": {"type": "noul", "probs": {"yes": 0.65, "no": 0.35}, "argmax": "yes", "margin": 0.30}
                },
                "error": None,
            }
        )
    for i in range(20):
        decision_rows.append(
            {
                "tag": "Ref",
                "case_id": f"e2b_case_{i:03d}",
                "source": "e2b_multilang_debias3",
                "section": "T1",
                "lang": P7_E2B_LANGS[i % len(P7_E2B_LANGS)],
                "debias": 3,
                "client_wall_ms": 28.0,
                "answers": {
                    "action": {
                        "type": "choice",
                        "probs": {"approve": 0.50, "escalate": 0.30, "deny": 0.20},
                        "argmax": "approve",
                        "margin": 0.20,
                    }
                },
                "error": None,
            }
        )

    for fname, tag in (
        ("ref_decisions.jsonl", "Ref"),
        ("s1_pre_decisions.jsonl", "S1_pre"),
        ("s2_lora_idle_decisions.jsonl", "S2_lora_idle"),
        ("s3_post_gen_decisions.jsonl", "S3_post_gen"),
    ):
        _write_jsonl(raw_dir / fname, [{**r, "tag": tag} for r in decision_rows])

    # Speed runs (2 warmup + 5 timed; single_p50 = 2640 ms vs ref_p50 = 2600 ms -> ratio 1.015 <= 1.05)
    ref_speed = [
        {"tag": "Ref", "run_idx": 0, "warmup": True, "client_wall_ms": 2900.0, "server_time_ms": 2890.0, "error": None},
        {"tag": "Ref", "run_idx": 1, "warmup": True, "client_wall_ms": 2700.0, "server_time_ms": 2690.0, "error": None},
        *[
            {"tag": "Ref", "run_idx": 2 + k, "warmup": False, "client_wall_ms": 2580.0 + k * 10.0, "server_time_ms": 2575.0 + k * 10.0, "error": None}
            for k in range(5)
        ],
    ]
    single_speed = [
        {"tag": "SingleProc", "run_idx": 0, "warmup": True, "client_wall_ms": 2920.0, "server_time_ms": 2910.0, "error": None},
        {"tag": "SingleProc", "run_idx": 1, "warmup": True, "client_wall_ms": 2720.0, "server_time_ms": 2710.0, "error": None},
        *[
            {"tag": "SingleProc", "run_idx": 2 + k, "warmup": False, "client_wall_ms": 2620.0 + k * 10.0, "server_time_ms": 2615.0 + k * 10.0, "error": None}
            for k in range(5)
        ],
    ]
    _write_jsonl(raw_dir / "ref_speed.jsonl", ref_speed)
    _write_jsonl(raw_dir / "single_speed.jsonl", single_speed)

    # 20 real P6 causal writing cards (10 EN + 10 RU)
    cards = build_p7_causal_cards(REPO_ROOT, p6_run_dir=P6_RUN_DIR if P6_RUN_DIR.exists() else None)
    causal_base_rows: list[dict[str, Any]] = []
    causal_lora_rows: list[dict[str, Any]] = []
    for item in cards:
        txt = item["p6_reference_text"]
        assert txt, f"Missing P6 reference text for {item['item_id']}"
        causal_base_rows.append(
            {
                "item_id": item["item_id"],
                "card_id": item["card_id"],
                "lang": item["lang"],
                "path": "path_a_hf_zerocopy",
                "gen_tokens": 90,
                "gen_ms": 1450.0,
                "tok_per_s": 62.07,
                "hit_limit": False,
                "exact_match_p6": True,
                "text": txt,
                "error": None,
            }
        )
        causal_lora_rows.append(
            {
                "item_id": item["item_id"],
                "card_id": item["card_id"],
                "lang": item["lang"],
                "path": "path_a_hf_zerocopy",
                "gen_tokens": 95,
                "gen_ms": 1510.0,
                "tok_per_s": 62.91,
                "first_step_max_abs_logit_diff": 0.42,
                "text_changed_vs_base": True,
                "text": txt + "\n(lora shifted)",
                "error": None,
            }
        )
    _write_jsonl(raw_dir / "causal_base.jsonl", causal_base_rows)
    _write_jsonl(raw_dir / "causal_lora_on.jsonl", causal_lora_rows)

    # 5 VRAM checkpoints (peak 21.4 GiB <= 28.0 GiB and <= 23.0 GiB L4 fit)
    vram_cps = [
        {
            "checkpoint": lbl,
            "torch_allocated_gib": 18.2 + idx * 0.2,
            "torch_reserved_gib": 19.5 + idx * 0.2,
            "torch_max_allocated_gib": 19.0 + idx * 0.5,
            "nvidia_smi_used_gib": 19.4 + idx * 0.5,
        }
        for idx, lbl in enumerate(REQUIRED_VRAM_CHECKPOINTS)
    ]
    (raw_dir / "vram_checkpoints.json").write_text(
        json.dumps({"checkpoints": vram_cps}, indent=2) + "\n", encoding="utf-8"
    )
    (raw_dir / "p7_meta.json").write_text(
        json.dumps(
            {
                "chosen_path": "path_a_hf_zerocopy",
                "rebound_tensors_count": 0,
                "already_shared_tensors_count": 224,
                "delta_vram_after_rebind_mib": 0.0,
                "base_weight_ptrs_unchanged": True,
                "merge_adapter_called": False,
                "n_lora_modules": 128,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def test_score_p7_all_pass_and_deterministic(tmp_path: Path) -> None:
    run_dir = tmp_path / "p7_pass"
    _make_passing_p7_run(run_dir)

    m1 = score_p7_run(run_dir, repo_root=REPO_ROOT, require_gpu_artifacts=True)
    m2 = score_p7_run(run_dir, repo_root=REPO_ROOT, require_gpu_artifacts=True)
    assert m1 == m2

    # Ensure strict JSON serialization without NaN/Inf
    serialized = json.dumps(m1, ensure_ascii=False, allow_nan=False)
    assert serialized

    gs = m1["gates_summary"]
    assert gs["P7-G1"] is True
    assert gs["P7-G2"] is True
    assert gs["P7-G3"] is True
    assert gs["P7-G4"] is True
    assert gs["P7-G5"] is True
    assert gs["integrity"] is True
    assert gs["stop_gates_passed"] is True
    assert gs["all_gates_passed"] is True
    assert gs["architecture_recommendation"] == "SINGLE_MODEL_ELEPHANT1_PLUS_LORA"
    assert m1["p7_g1_decision_parity"]["max_abs_prob_diff"] == 0.0
    assert m1["p7_g2_ablation_speed"]["p50_ratio_single_over_ref"] == pytest.approx(2640.0 / 2600.0)
    assert m1["p7_g3_causal_writing"]["overall"]["checks_8_passed_count"] == 8
    assert m1["p7_g5_vram_peak"]["fits_l4_24gb_diagnostic"] is True


def test_score_p7_fail_1e6_drift_in_g1_and_g4(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    _make_passing_p7_run(base_dir)

    # 1. 1e-6 drift in S1_pre -> P7-G1 FAILS
    d_g1 = tmp_path / "fail_g1"
    shutil.copytree(base_dir, d_g1)
    rows = read_jsonl(d_g1 / "raw" / "s1_pre_decisions.jsonl")
    rows[0]["answers"]["q1"]["probs"]["yes"] += 1e-6
    _write_jsonl(d_g1 / "raw" / "s1_pre_decisions.jsonl", rows)
    m_g1 = score_p7_run(d_g1, repo_root=REPO_ROOT, require_gpu_artifacts=True)
    assert m_g1["gates_summary"]["P7-G1"] is False
    assert m_g1["p7_g1_decision_parity"]["max_abs_prob_diff"] == pytest.approx(1e-6)
    assert m_g1["gates_summary"]["stop_gates_passed"] is False
    assert m_g1["gates_summary"]["architecture_recommendation"] == "FALLBACK_ADR024_QWEN35_4B"

    # 2. 1e-6 drift in S2_lora_idle -> P7-G4 FAILS
    d_s2 = tmp_path / "fail_g4_s2"
    shutil.copytree(base_dir, d_s2)
    rows2 = read_jsonl(d_s2 / "raw" / "s2_lora_idle_decisions.jsonl")
    rows2[-1]["answers"]["action"]["probs"]["approve"] += 1e-6
    _write_jsonl(d_s2 / "raw" / "s2_lora_idle_decisions.jsonl", rows2)
    m_s2 = score_p7_run(d_s2, repo_root=REPO_ROOT, require_gpu_artifacts=True)
    assert m_s2["gates_summary"]["P7-G4"] is False
    assert m_s2["p7_g4_lora_isolation"]["s2_lora_idle_vs_ref"]["max_abs_prob_diff"] == pytest.approx(1e-6)

    # 3. 1e-6 drift in S3_post_gen -> P7-G4 FAILS
    d_s3 = tmp_path / "fail_g4_s3"
    shutil.copytree(base_dir, d_s3)
    rows3 = read_jsonl(d_s3 / "raw" / "s3_post_gen_decisions.jsonl")
    rows3[10]["answers"]["q1"]["probs"]["no"] -= 1e-6
    _write_jsonl(d_s3 / "raw" / "s3_post_gen_decisions.jsonl", rows3)
    m_s3 = score_p7_run(d_s3, repo_root=REPO_ROOT, require_gpu_artifacts=True)
    assert m_s3["gates_summary"]["P7-G4"] is False
    assert m_s3["p7_g4_lora_isolation"]["s3_post_gen_vs_ref"]["max_abs_prob_diff"] == pytest.approx(1e-6)


def test_score_p7_fail_g2_speed_g4_zero_lora_and_g5_vram(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    _make_passing_p7_run(base_dir)

    # 1. 1.06x slowdown in P7-G2 (single_p50 = 1.06 * 2600 = 2756 ms > 1.05 * 2600)
    d_g2 = tmp_path / "fail_g2"
    shutil.copytree(base_dir, d_g2)
    spd = read_jsonl(d_g2 / "raw" / "single_speed.jsonl")
    for r in spd:
        if not r["warmup"]:
            r["client_wall_ms"] = 2756.0
    _write_jsonl(d_g2 / "raw" / "single_speed.jsonl", spd)
    m_g2 = score_p7_run(d_g2, repo_root=REPO_ROOT, require_gpu_artifacts=True)
    assert m_g2["gates_summary"]["P7-G2"] is False
    assert m_g2["p7_g2_ablation_speed"]["p50_ratio_single_over_ref"] == pytest.approx(1.06)
    assert m_g2["gates_summary"]["stop_gates_passed"] is False

    # 2. Zero LoRA effect in P7-G4 (silently ignored adapter!)
    d_g4_zero = tmp_path / "fail_g4_zero_lora"
    shutil.copytree(base_dir, d_g4_zero)
    lora_rows = read_jsonl(d_g4_zero / "raw" / "causal_lora_on.jsonl")
    for r in lora_rows:
        r["first_step_max_abs_logit_diff"] = 0.0
    _write_jsonl(d_g4_zero / "raw" / "causal_lora_on.jsonl", lora_rows)
    m_g4z = score_p7_run(d_g4_zero, repo_root=REPO_ROOT, require_gpu_artifacts=True)
    assert m_g4z["gates_summary"]["P7-G4"] is False
    assert m_g4z["p7_g4_lora_isolation"]["lora_active_effect"]["passed"] is False
    assert m_g4z["p7_g4_lora_isolation"]["lora_active_effect"]["max_abs_logit_diff_causal"] == 0.0

    # 3. 29.0 GiB VRAM peak in P7-G5 (> 28.0 GiB)
    d_g5 = tmp_path / "fail_g5_vram"
    shutil.copytree(base_dir, d_g5)
    vp = d_g5 / "raw" / "vram_checkpoints.json"
    vjson = json.loads(vp.read_text(encoding="utf-8"))
    vjson["checkpoints"][-1]["torch_max_allocated_gib"] = 29.0
    vjson["checkpoints"][-1]["nvidia_smi_used_gib"] = 29.2
    vp.write_text(json.dumps(vjson, indent=2) + "\n", encoding="utf-8")
    m_g5 = score_p7_run(d_g5, repo_root=REPO_ROOT, require_gpu_artifacts=True)
    assert m_g5["gates_summary"]["P7-G5"] is False
    assert m_g5["p7_g5_vram_peak"]["effective_peak_gib"] == pytest.approx(29.2)
    assert m_g5["p7_g5_vram_peak"]["fits_l4_24gb_diagnostic"] is False
    assert m_g5["gates_summary"]["stop_gates_passed"] is True
    assert m_g5["gates_summary"]["all_gates_passed"] is False


def test_score_p7_fail_g3_and_integrity_and_colab_hashes(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    _make_passing_p7_run(base_dir)

    # 1. Thinking leak in causal_base -> P7-G3 FAILS
    d_g3 = tmp_path / "fail_g3"
    shutil.copytree(base_dir, d_g3)
    c_rows = read_jsonl(d_g3 / "raw" / "causal_base.jsonl")
    c_rows[0]["text"] = "<think>oops</think>\n" + c_rows[0]["text"]
    _write_jsonl(d_g3 / "raw" / "causal_base.jsonl", c_rows)
    m_g3 = score_p7_run(d_g3, repo_root=REPO_ROOT, require_gpu_artifacts=True)
    assert m_g3["gates_summary"]["P7-G3"] is False
    assert m_g3["p7_g3_causal_writing"]["overall"]["thinking_leak_count"] == 1

    # 2. Missing ref_server.log + bad model hash -> integrity FAILS under --require-gpu-artifacts
    d_int = tmp_path / "fail_integrity"
    shutil.copytree(base_dir, d_int)
    (d_int / "ref_server.log").unlink()
    (d_int / "model_hashes.sha256").write_text("0" * 64 + "  model.safetensors\n", encoding="utf-8")
    m_int = score_p7_run(d_int, repo_root=REPO_ROOT, require_gpu_artifacts=True)
    assert m_int["gates_summary"]["integrity"] is False
    assert "ref_server.log" in m_int["integrity"]["missing_gpu_artifacts"]
    assert m_int["integrity"]["model_hash_verified"] is False

    # 3. Cached model hash check in colab_p7
    good = tmp_path / "good.sha256"
    good.write_text(f"{EXPECTED_MODEL_SAFETENSORS_SHA256}  model.safetensors\n", encoding="utf-8")
    _verify_cached_model_hashes(good)

    bad = tmp_path / "bad.sha256"
    bad.write_text("1" * 64 + "  model.safetensors\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="mismatch"):
        _verify_cached_model_hashes(bad)

    missing = tmp_path / "missing.sha256"
    missing.write_text("abcd  config.json\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing required entry"):
        _verify_cached_model_hashes(missing)
