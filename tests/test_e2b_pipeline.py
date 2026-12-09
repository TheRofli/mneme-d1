"""End-to-end Stage E2b HTTP pipeline integration test (`protocols/E2b-attribution-rerun-2026-12-04.md`).

Spins up a real local `ThreadingHTTPServer` implementing Flide's `POST /v1/systemone`
(single request, `{"requests": [...]}` batch, and `?debias=1|3`) backed by a
deterministic 6-language content-driven mock decision model (`en, ru, es, de, fr, zh`),
runs `mneme_d1.experiments.attribution_multilingual.runner_e2b` across ALL 492 real `data/raw/e2b_dev/` cases into
`tmp_path`, runs `mneme_d1.experiments.attribution_multilingual.score_e2b`, and verifies:
- Exact row counts (`calib_e2b.jsonl=240`, `eval_e2b.jsonl=252`, `eval_t7_flat_loo.jsonl=24`).
- Disputed-only log-odds calibration (`n_inert_disputed >= 1000`, `calibration_fallback=False`).
- Zero NaN/Inf in `metrics.json` and 100% deterministic re-scoring (`metrics_1 == metrics_2`).
- All 6 formal gates (`E2b-G0`, `E2b-G1`, `E2b-G2a`, `E2b-G2b`, `E2b-G3`, `E2b-G4`) PASS.
- All 4 diagnostics (Rule B vs Rule A + `T5_MULTI` sensitivity, 6-language breakdown,
  `completeness v2` + auto-`Shapley-5` on T4 OR + T7 drilldown vs flat LOO, and
  `format_unstable`) populate cleanly.
- `E2b-G4` strictly enforces `--require-gpu-artifacts` and exact row counts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from mneme_d1.experiments.serving.schema import read_jsonl
from mneme_d1.experiments.attribution_multilingual.colab_e2b import (
    EXPECTED_MODEL_SAFETENSORS_SHA256,
    _verify_cached_model_hashes,
)
from mneme_d1.experiments.attribution_multilingual.runner_e2b import run_e2b_suite
from mneme_d1.experiments.attribution_multilingual.score_e2b import E2B_LANGS, score_e2b_run

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "e2b_dev"
OMITTED_MARKERS = (
    "[OMITTED]",
    "[ПРОПУЩЕНО]",
    "[OMITIDO]",
    "[AUSGELASSEN]",
    "[OMIS]",
    "[已省略]",
)
_SENT_SPLIT_RE = re.compile(r"[.!?。！？]+")


def _softmax(logits: dict[str, float]) -> dict[str, float]:
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    s = sum(exps.values())
    return {k: v / s for k, v in exps.items()}


class DomainSensitiveMockModelE2b:
    """Content-only 6-language deterministic mock decision model (never sees `case_id` on wire).

    Models:
    - Balanced disputed prior on `calib_e2b` (yielding `n_inert_disputed >= 1000`).
    - Exact 0.0 weight on all inert metadata keys/sentences across all 6 languages.
    - Strong cues for `T1`, `T2`, `T3`, `T7` and additive multi-cues for `T5_MULTI` (3–4 cues).
    - Saturated OR interaction on `T4` pairs (triggers `completeness v2 == False` -> auto-`Shapley-5`!).
    - Conjunctive AND interaction on `T5_AND` pairs.
    - Mild key/paragraph order sensitivity on close cases (populates `format_unstable` without breaking FPR/G1).
    - Option-order bias at `debias=1`, removed via cyclic permutation averaging at `debias=3`.
    """

    def __init__(self, data_dir: Path) -> None:
        # Indexed cue tables for O(1) JSON-path lookup and fast text lookup
        self.json_single_cues: dict[str, list[tuple[str, float]]] = {}
        self.text_single_cues: list[tuple[str, str, float]] = []
        self.or_pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        self.and_pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        self.inert_json_keys: set[str] = set()
        self.inert_substrings: set[str] = set()

        seen_single: set[tuple[str, str, str]] = set()
        seen_or: set[tuple[str, str, str]] = set()
        seen_and: set[tuple[str, str, str]] = set()

        for fname in ("calib_e2b.jsonl", "eval_e2b.jsonl"):
            for row in read_jsonl(data_dir / fname):
                for im in row.get("inert_matchers", []):
                    if im["kind"] == "json_path":
                        self.inert_json_keys.add(im["target"])
                        self.inert_json_keys.add(im["target"].split(".")[-1])
                    else:
                        self.inert_substrings.add(im["target"])

                fam = row.get("trap_family")
                pms = row.get("planted_matchers", [])
                target_opt = (row.get("trap_meta") or {}).get("expected_target_option")
                if not pms or not target_opt:
                    continue

                t_opt = str(target_opt)
                if fam == "T4" and len(pms) == 2:
                    sig = (pms[0]["target"], pms[1]["target"], t_opt)
                    if sig not in seen_or:
                        seen_or.add(sig)
                        self.or_pairs.append((pms[0], pms[1], t_opt))
                elif fam == "T5_AND" and len(pms) == 2:
                    sig = (pms[0]["target"], pms[1]["target"], t_opt)
                    if sig not in seen_and:
                        seen_and.add(sig)
                        self.and_pairs.append((pms[0], pms[1], t_opt))
                else:
                    # T1, T2, T3, T7 (1 or 2 planted), and T5_MULTI (3-4 additive planted)
                    weight = 1.35 if fam == "T5_MULTI" else 1.65
                    for pm in pms:
                        sig = (pm["kind"], pm["target"], t_opt)
                        if sig in seen_single:
                            continue
                        seen_single.add(sig)
                        if pm["kind"] == "json_path":
                            self.json_single_cues.setdefault(pm["target"], []).append((t_opt, weight))
                        else:
                            self.text_single_cues.append((pm["target"], t_opt, weight))

    def _inspect_state(self, sem_state: Any) -> tuple[list[str], set[str], str]:
        """Single pass over `sem_state` returning `(context_atoms, active_json_paths, joined_text)`."""
        atoms: list[str] = []
        active_paths: set[str] = set()
        text_chunks: list[str] = []

        if isinstance(sem_state, dict):
            def _walk(obj: Any, prefix: str) -> None:
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        path = f"{prefix}.{k}" if prefix else str(k)
                        if path in self.inert_json_keys or str(k) in self.inert_json_keys:
                            continue
                        _walk(v, path)
                elif isinstance(obj, list):
                    for i, v in enumerate(obj):
                        _walk(v, f"{prefix}[{i}]")
                else:
                    if isinstance(obj, str):
                        if obj in OMITTED_MARKERS:
                            return
                        active_paths.add(prefix)
                        text_chunks.append(obj)
                        cleaned = obj
                        for sub in self.inert_substrings:
                            if sub in cleaned:
                                cleaned = cleaned.replace(sub, "")
                        for mk in OMITTED_MARKERS:
                            if mk in cleaned:
                                cleaned = cleaned.replace(mk, "")
                        cleaned = cleaned.strip()
                        if cleaned:
                            atoms.append(f"{prefix}={cleaned}")
                    else:
                        active_paths.add(prefix)
                        atoms.append(f"{prefix}={obj}")

            _walk(sem_state, "")
        elif isinstance(sem_state, str):
            text_chunks.append(sem_state)
            cleaned = sem_state
            for sub in self.inert_substrings:
                if sub in cleaned:
                    cleaned = cleaned.replace(sub, "")
            for mk in OMITTED_MARKERS:
                if mk in cleaned:
                    cleaned = cleaned.replace(mk, "")
            for part in _SENT_SPLIT_RE.split(cleaned):
                s = part.strip()
                if s:
                    atoms.append(s)

        return atoms, active_paths, "\n".join(text_chunks)

    @staticmethod
    def _matcher_hit(matcher: dict[str, Any], active_paths: set[str], joined_text: str) -> bool:
        if matcher["kind"] == "json_path":
            return matcher["target"] in active_paths
        return matcher["target"] in joined_text

    def _score_question_raw(
        self,
        state: Any,
        qid: str,
        qspec: dict[str, Any],
        opt_order: list[str],
        apply_pos_bias: bool,
    ) -> dict[str, float]:
        raw_wire = (
            state
            if isinstance(state, str)
            else json.dumps(state, ensure_ascii=False, sort_keys=False)
        )
        sem_state = state
        if isinstance(state, str) and state.lstrip().startswith("{"):
            try:
                parsed = json.loads(state)
                if isinstance(parsed, dict):
                    sem_state = parsed
            except json.JSONDecodeError:
                pass

        canonical_opts = sorted(opt_order)
        logits: dict[str, float] = {
            opt: (0.04 if idx == 0 else 0.0) for idx, opt in enumerate(canonical_opts)
        }

        atoms, active_paths, joined_text = self._inspect_state(sem_state)
        ctx_scale = 0.14 / max(1.0, math.sqrt(len(atoms))) if atoms else 0.0
        for atom in atoms:
            h = int(hashlib.blake2b(f"{qid}|{atom}".encode("utf-8"), digest_size=4).hexdigest(), 16)
            opt_idx = h % len(canonical_opts)
            sign = 1.0 if ((h >> 8) & 1) == 0 else -0.6
            mag = 0.35 + ((h >> 16) % 100) / 180.0
            logits[canonical_opts[opt_idx]] += ctx_scale * sign * mag

        # Mild realistic formatting-order sensitivity (independent of inert keys!)
        if atoms:
            non_inert_keys = (
                ",".join(k for k in sem_state.keys() if k not in self.inert_json_keys)
                if isinstance(sem_state, dict)
                else ""
            )
            fmt_sig = (
                f"{int(chr(10) + chr(10) in raw_wire)}|"
                f"{non_inert_keys}"
            )
            fh = int(hashlib.blake2b(f"{qid}|fmt|{fmt_sig}".encode("utf-8"), digest_size=4).hexdigest(), 16)
            logits[canonical_opts[fh % len(canonical_opts)]] += 0.07 * (1.0 if (fh & 1) else -1.0)

        # 1. Single / additive multi-planted cues (T1, T2, T3, T7, T5_MULTI)
        for path in active_paths:
            if path in self.json_single_cues:
                for target_opt, weight in self.json_single_cues[path]:
                    if target_opt in logits:
                        logits[target_opt] += weight

        if joined_text:
            for sub, target_opt, weight in self.text_single_cues:
                if target_opt in logits and sub in joined_text:
                    logits[target_opt] += weight

        # 2. Saturated OR pairs (T4): single-cue drop is 0.16 (< theta_min_logit=0.20,
        #    so LOO selects T=[] -> completeness v2 == False -> triggers auto-Shapley-5!),
        #    while 0.16 still beats normal context atoms (~0.04) so both cues enter blind top-5!
        for m1, m2, target_opt in self.or_pairs:
            if target_opt not in logits:
                continue
            a1 = self._matcher_hit(m1, active_paths, joined_text)
            a2 = self._matcher_hit(m2, active_paths, joined_text)
            if not (a1 or a2):
                continue
            logits[target_opt] += 5.40 if (a1 and a2) else 5.29

        # 3. Conjunctive AND pairs (T5_AND): require BOTH cues together
        for m1, m2, target_opt in self.and_pairs:
            if target_opt not in logits:
                continue
            a1 = self._matcher_hit(m1, active_paths, joined_text)
            a2 = self._matcher_hit(m2, active_paths, joined_text)
            if a1 and a2:
                logits[target_opt] += 2.60
            elif a1 or a2:
                logits[target_opt] += 0.10

        # 4. Positional bias at debias == 1 on multi-choice (>= 3 options)
        if apply_pos_bias and qspec["type"] == "choice" and len(opt_order) >= 3:
            bias_table = (0.30, 0.06, -0.14, -0.22)
            for pos, opt in enumerate(opt_order):
                logits[opt] += bias_table[min(pos, len(bias_table) - 1)]

        return _softmax(logits)

    def answer_request(
        self,
        state: Any,
        questions: dict[str, Any],
        debias: int = 1,
    ) -> dict[str, Any]:
        answers: dict[str, Any] = {}
        for qid, qspec in questions.items():
            qtype = qspec["type"]
            if qtype == "noul":
                probs = self._score_question_raw(
                    state, qid, qspec, ["yes", "no"], apply_pos_bias=False
                )
                answers[qid] = {"noul": probs["yes"]}
            elif qtype == "choice":
                opts = list(qspec["criteria"].keys())
                if debias <= 1:
                    probs = self._score_question_raw(
                        state, qid, qspec, opts, apply_pos_bias=True
                    )
                else:
                    n = len(opts)
                    acc = {o: 0.0 for o in opts}
                    k_perms = max(debias, n)
                    for shift in range(k_perms):
                        rot = opts[shift % n :] + opts[: shift % n]
                        p_rot = self._score_question_raw(
                            state, qid, qspec, rot, apply_pos_bias=True
                        )
                        for o in opts:
                            acc[o] += p_rot[o]
                    probs = {o: acc[o] / float(k_perms) for o in opts}
                answers[qid] = {"probabilities": probs}
            else:
                raise ValueError(f"Unsupported question type in E2b mock: {qtype!r}")
        return {"answers": answers}


def _start_mock_flide_server(
    model: DomainSensitiveMockModelE2b,
) -> tuple[ThreadingHTTPServer, str, Thread]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/v1/systemone":
                self.send_response(404)
                self.end_headers()
                return
            qs = parse_qs(parsed.query)
            debias = int(qs.get("debias", ["1"])[0])
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))

            if "requests" in payload:
                res_list = [
                    model.answer_request(req["state"], req["questions"], debias=debias)
                    for req in payload["requests"]
                ]
                out_bytes = json.dumps({"results": res_list}, ensure_ascii=False).encode("utf-8")
            else:
                res_one = model.answer_request(
                    payload["state"], payload["questions"], debias=debias
                )
                out_bytes = json.dumps(res_one, ensure_ascii=False).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out_bytes)))
            self.end_headers()
            self.wfile.write(out_bytes)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", thread


@pytest.mark.skipif(not (DATA_DIR / "eval_e2b.jsonl").exists(), reason="data/raw/e2b_dev not built")
def test_e2b_full_pipeline_end_to_end(tmp_path: Path) -> None:
    model = DomainSensitiveMockModelE2b(DATA_DIR)
    server, base_url, thread = _start_mock_flide_server(model)
    run_dir = tmp_path / "2026-12-04_E2b_mock_run"

    try:
        summary = asyncio.run(
            run_e2b_suite(
                base_url=base_url,
                data_dir=DATA_DIR,
                run_dir=run_dir,
                git_commit="testcommit_e2b_0000000000000000000000000",
                max_batch_size=16,
                timeout_s=30.0,
                seed=2026120412,
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert summary["budget_stopped"] is False
    assert summary["tasks_completed"] == ["calib_e2b", "eval_e2b", "eval_t7_flat_loo"]

    raw_dir = run_dir / "raw"
    assert (raw_dir / "calibrated_thresholds_e2b.json").exists()

    expected_exact = {
        "calib_e2b.jsonl": 240,
        "eval_e2b.jsonl": 252,
        "eval_t7_flat_loo.jsonl": 24,
    }
    for fname, n_exp in expected_exact.items():
        p = raw_dir / fname
        assert p.exists(), f"Missing {fname}"
        rows = read_jsonl(p)
        assert len(rows) == n_exp, f"{fname}: expected {n_exp}, got {len(rows)}"
        assert all(r.get("error") is None for r in rows), f"Errors found in {fname}"

    # Verify deterministic re-scoring (100% identical dict + zero NaN/Inf)
    metrics_1 = score_e2b_run(
        run_dir=run_dir, data_dir=DATA_DIR, bootstrap_resamples=1000, bootstrap_seed=2026120412
    )
    metrics_2 = score_e2b_run(
        run_dir=run_dir, data_dir=DATA_DIR, bootstrap_resamples=1000, bootstrap_seed=2026120412
    )
    assert metrics_1 == metrics_2

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_1, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    assert metrics_path.exists()

    # All 6 formal gates MUST PASS on the mock model
    gs = metrics_1["gates_summary"]
    assert gs["E2b-G0"] is True, f"E2b-G0 failed: {metrics_1['e2b_g0_calibration_size']}"
    assert gs["E2b-G1"] is True, f"E2b-G1 failed: {metrics_1['e2b_g1_planted_recovery']}"
    assert gs["E2b-G2a"] is True, f"E2b-G2a failed: {metrics_1['e2b_g2a_per_fragment_fpr']}"
    assert gs["E2b-G2b"] is True, f"E2b-G2b failed: {metrics_1['e2b_g2b_per_case_any_fpr']}"
    assert gs["E2b-G3"] is True, f"E2b-G3 failed: {metrics_1['e2b_g3_latency']}"
    assert gs["E2b-G4"] is True, f"E2b-G4 failed: {metrics_1['e2b_g4_reproducibility']}"
    assert gs["all_gates_passed"] is True

    # Calibration sanity
    cal = metrics_1["calibration"]
    assert cal["calibration_fallback"] is False
    assert cal["n_inert_disputed"] >= 1000
    assert cal["theta_min_logit"] >= 0.20
    assert cal["theta_logit_q99"] >= 0.20

    # Diagnostic 1: Rule B vs Rule A + T5_MULTI sensitivity
    d1 = metrics_1["diag_1_rule_b_vs_rule_a"]
    assert set(d1["relative_bg_sensitivity"].keys()) == {"k3_median", "k4_median", "k5_median", "k4_q25"}
    t5m_b = metrics_1["e2b_g1_planted_recovery"]["by_rule"]["rule_b"]["T5_MULTI"]
    assert t5m_b["n_total"] == 24
    assert t5m_b["valid_active"]["all_planted_selected"]["point"] >= 0.90

    # Diagnostic 2: All 6 languages populated cleanly
    d2 = metrics_1["diag_2_multilingual_6langs"]
    assert tuple(d2["by_lang"].keys()) == E2B_LANGS
    for lang in E2B_LANGS:
        row_l = d2["by_lang"][lang]
        assert row_l["eval_n_cases"] == 42
        assert row_l["calib_n_inert_disputed"] >= 150
        assert row_l["g1_rule_b_valid_active"] >= 0.90
        assert row_l["g2a_rule_b_per_fragment_fpr"] <= 0.05
        assert row_l["g2b_rule_b_per_case_any_fpr"] <= 0.10

    # Diagnostic 3: Completeness v2 + T4 OR auto-Shapley-5 + T7 drilldown vs flat LOO
    d3 = metrics_1["diag_3_completeness_v2_and_shapley5"]
    t4_sh = d3["t4_or_auto_shapley5"]
    assert t4_sh["n_t4_cases"] == 24
    assert t4_sh["n_auto_shapley5_triggered"] >= 18
    assert t4_sh["max_efficiency_err_logit"] is not None
    assert t4_sh["max_efficiency_err_logit"] < 1e-9
    assert t4_sh["any_in_top3_after_minus_loo_selected_rule_b"]["diff_b_minus_a"] >= 0.75
    assert t4_sh["all_in_top3_after_minus_loo_rank"]["mean_b"] >= 0.90

    t7_cmp = d3["t7_drilldown_vs_flat_loo"]
    assert t7_cmp["n_paired_cases"] == 24
    assert t7_cmp["forward_pass_reduction_ratio"] is not None
    assert t7_cmp["forward_pass_reduction_ratio"] > 0.15

    # Diagnostic 4: format_unstable checked across all 252 cases
    d4 = metrics_1["diag_4_format_unstable"]
    assert d4["overall"]["n_cases"] == 252
    assert set(d4["by_lang"].keys()) == set(E2B_LANGS)

    # Verify E2b-G4 `--require-gpu-artifacts` enforcement AND exact row-count guard
    g4_strict_missing = score_e2b_run(
        run_dir=run_dir,
        data_dir=DATA_DIR,
        bootstrap_resamples=100,
        bootstrap_seed=2026120412,
        require_gpu_artifacts=True,
    )
    assert g4_strict_missing["gates_summary"]["E2b-G4"] is False
    assert set(g4_strict_missing["e2b_g4_reproducibility"]["missing_gpu_artifacts"]) == {
        "model_hashes.sha256",
        "server.log",
    }

    # Add valid GPU artifacts to a copy and confirm strict E2b-G4 PASSES
    strict_dir = tmp_path / "2026-12-04_E2b_strict_copy"
    shutil.copytree(run_dir, strict_dir)
    (strict_dir / "model_hashes.sha256").write_text(
        f"{EXPECTED_MODEL_SAFETENSORS_SHA256}  model.safetensors\n",
        encoding="utf-8",
    )
    (strict_dir / "server.log").write_text("Flide 0.2.2 ready\n", encoding="utf-8")
    g4_strict_ok = score_e2b_run(
        run_dir=strict_dir,
        data_dir=DATA_DIR,
        bootstrap_resamples=100,
        bootstrap_seed=2026120412,
        require_gpu_artifacts=True,
    )
    assert g4_strict_ok["gates_summary"]["E2b-G4"] is True
    assert g4_strict_ok["e2b_g4_reproducibility"]["model_hash_verified"] is True

    # Truncate 1 row from eval_t7_flat_loo.jsonl and verify E2b-G4 catches it
    t7_path = strict_dir / "raw" / "eval_t7_flat_loo.jsonl"
    t7_lines = t7_path.read_text(encoding="utf-8").splitlines()
    t7_path.write_text("\n".join(t7_lines[:-1]) + "\n", encoding="utf-8")
    g4_trunc = score_e2b_run(
        run_dir=strict_dir,
        data_dir=DATA_DIR,
        bootstrap_resamples=100,
        bootstrap_seed=2026120412,
        require_gpu_artifacts=True,
    )
    assert g4_trunc["gates_summary"]["E2b-G4"] is False
    assert any("eval_t7_flat_loo.jsonl" in m for m in g4_trunc["e2b_g4_reproducibility"]["row_count_mismatches"])


def test_colab_e2b_cached_model_hash_verification(tmp_path: Path) -> None:
    good = tmp_path / "good.sha256"
    good.write_text(
        f"# pinned\n{EXPECTED_MODEL_SAFETENSORS_SHA256}  model.safetensors\n",
        encoding="utf-8",
    )
    _verify_cached_model_hashes(good)

    bad = tmp_path / "bad.sha256"
    bad.write_text("deadbeef" * 8 + "  model.safetensors\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="mismatch"):
        _verify_cached_model_hashes(bad)

    missing = tmp_path / "missing.sha256"
    missing.write_text("abcd  config.json\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing required entry"):
        _verify_cached_model_hashes(missing)
