"""End-to-end Stage E2 HTTP pipeline integration test.

Spins up a real local `ThreadingHTTPServer` implementing Flide's `POST /v1/systemone`
(single request, `{"requests": [...]}` batch, and `?debias=1|3`) backed by a
deterministic domain-sensitive mock decision model, runs `mneme_d1.experiments.attribution.runner`
across the REAL `data/raw/e2_dev/` suite into `tmp_path`, runs `mneme_d1.experiments.attribution.score_e2`,
and verifies:
- All 7 `raw/*.jsonl` files + `calibrated_thresholds.json` + `metrics.json` exist with exact row counts.
- Zero NaN/Inf values in `metrics.json` and 100% deterministic re-scoring.
- All 5 gates `E2-G1..E2-G5` evaluate cleanly and PASS on the mock model.
- All 6 diagnostics (`prob` vs `log_odds`, `Shapley-5` uplift on T4 OR, `T6` empty-state F1,
  `S-B4` `debias=3` vs `debias=1`, `S-B7` exact parity & speedup, `T7` drill-down vs flat LOO)
  produce realistic, verified measurements.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from mneme_d1.experiments.serving.schema import read_jsonl
from mneme_d1.experiments.attribution.runner import run_e2_suite
from mneme_d1.experiments.attribution.score_e2 import score_e2_run

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "e2_dev"
OMITTED_MARKERS = ("[OMITTED]", "[ПРОПУЩЕНО]")


def _softmax(logits: dict[str, float]) -> dict[str, float]:
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    s = sum(exps.values())
    return {k: v / s for k, v in exps.items()}


def _extract_json_leaf(state: dict[str, Any], dot_path: str) -> tuple[bool, Any]:
    """Check whether `dot_path` exists in `state` with a non-omitted value."""
    cur: Any = state
    for part in dot_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    if isinstance(cur, str) and cur in OMITTED_MARKERS:
        return False, None
    return True, cur


def _cue_active(state: Any, matcher: dict[str, Any]) -> bool:
    """Return True iff the lexical/key cue is actively present (and not placeholder-omitted) in `state`."""
    kind = matcher["kind"]
    target = matcher["target"]
    if kind == "json_path":
        if not isinstance(state, dict):
            return False
        present, _ = _extract_json_leaf(state, target)
        return present
    if kind == "text_substring":
        if isinstance(state, str):
            return target in state
        if isinstance(state, dict):
            for v in _iter_strings(state):
                if target in v:
                    return True
        return False
    return False


def _iter_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_iter_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_iter_strings(v))
    return out


class DomainSensitiveMockModel:
    """Content-only deterministic mock decision model (never sees `case_id` on the wire).

    Pre-loads domain signal patterns (single cues, OR cue pairs, AND cue pairs, and
    inert metadata patterns) so it models:
    - Strong domain cues for T1, T2, T3, T6-info, T7.
    - Exact 0.0 weight on all inert metadata keys/sentences.
    - Saturated OR interaction on short T4 pairs (triggers `complete=False` & `Shapley-5` uplift).
    - Conjunctive AND interaction on T5 pairs.
    - Calm neutral prior on empty / noise-only states (T6).
    - Mild positional bias when `debias=1`, removed via cyclic permutation averaging when `debias>1`.
    """

    def __init__(self, data_dir: Path) -> None:
        self.single_cues: list[tuple[dict[str, Any], str]] = []
        self.or_pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        self.and_pairs: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        self.inert_json_keys: set[str] = set()
        self.inert_substrings: set[str] = set()

        seen_single: set[tuple[str, str, str]] = set()
        seen_or: set[tuple[str, str, str]] = set()
        seen_and: set[tuple[str, str, str]] = set()

        for fname in ("calib.jsonl", "eval_main.jsonl", "eval_b4_order.jsonl", "eval_b7_multiq.jsonl"):
            for row in read_jsonl(data_dir / fname):
                for im in row.get("inert_matchers", []):
                    if im["kind"] == "json_path":
                        self.inert_json_keys.add(im["target"])
                        # Also record leaf name for nested metadata groups in T7
                        self.inert_json_keys.add(im["target"].split(".")[-1])
                    else:
                        self.inert_substrings.add(im["target"])

                fam = row.get("trap_family")
                pms = row.get("planted_matchers", [])
                target_opt = (row.get("trap_meta") or {}).get("expected_target_option")
                if not pms or not target_opt:
                    continue

                if fam == "T4" and len(pms) == 2:
                    sig = (pms[0]["target"], pms[1]["target"], str(target_opt))
                    if sig not in seen_or:
                        seen_or.add(sig)
                        self.or_pairs.append((pms[0], pms[1], str(target_opt)))
                elif fam == "T5" and len(pms) == 2:
                    sig = (pms[0]["target"], pms[1]["target"], str(target_opt))
                    if sig not in seen_and:
                        seen_and.add(sig)
                        self.and_pairs.append((pms[0], pms[1], str(target_opt)))
                elif len(pms) == 1:
                    sig = (pms[0]["kind"], pms[0]["target"], str(target_opt))
                    if sig not in seen_single:
                        seen_single.add(sig)
                        self.single_cues.append((pms[0], str(target_opt)))
                elif fam == "T7" and len(pms) == 2:
                    # T7 2-planted cues act as additive strong cues so group drill-down & LOO both see them
                    for pm in pms:
                        sig = (pm["kind"], pm["target"], str(target_opt))
                        if sig not in seen_single:
                            seen_single.add(sig)
                            self.single_cues.append((pm, str(target_opt)))

    def _strip_inert_and_extract_context_tokens(self, state: Any) -> list[str]:
        """Extract deterministic non-inert substantive atoms from `state`."""
        atoms: list[str] = []
        if isinstance(state, dict):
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
                        cleaned = obj
                        for sub in self.inert_substrings:
                            if sub in cleaned:
                                cleaned = cleaned.replace(sub, "")
                        cleaned = cleaned.replace("[OMITTED]", "").replace("[ПРОПУЩЕНО]", "").strip()
                        if cleaned:
                            atoms.append(f"{prefix}={cleaned}")
                    else:
                        atoms.append(f"{prefix}={obj}")

            _walk(state, "")
        elif isinstance(state, str):
            cleaned = state
            for sub in self.inert_substrings:
                if sub in cleaned:
                    cleaned = cleaned.replace(sub, "")
            cleaned = cleaned.replace("[OMITTED]", "").replace("[ПРОПУЩЕНО]", "")
            for part in cleaned.split("."):
                s = part.strip()
                if s:
                    atoms.append(s)
        return atoms

    def _score_question_raw(
        self,
        state: Any,
        qid: str,
        qspec: dict[str, Any],
        opt_order: list[str],
        apply_pos_bias: bool,
    ) -> dict[str, float]:
        # Preserve raw wire formatting before parsing indented JSON strings (used by cosmetic_ws)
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

        # Semantic baseline prior keyed on canonical sorted option names (order-independent!)
        canonical_opts = sorted(opt_order)
        logits: dict[str, float] = {
            opt: (0.05 if idx == 0 else 0.0) for idx, opt in enumerate(canonical_opts)
        }

        # Deterministic gentle weights for non-inert context atoms (order-independent!)
        atoms = self._strip_inert_and_extract_context_tokens(sem_state)
        # Keep total context energy bounded so planted cues always dominate cleanly
        ctx_scale = 0.22 / max(1.0, math.sqrt(len(atoms))) if atoms else 0.0
        for atom in atoms:
            h = int(hashlib.blake2b(f"{qid}|{atom}".encode("utf-8"), digest_size=4).hexdigest(), 16)
            opt_idx = h % len(canonical_opts)
            sign = 1.0 if ((h >> 8) & 1) == 0 else -0.6
            mag = 0.4 + ((h >> 16) % 100) / 160.0
            logits[canonical_opts[opt_idx]] += ctx_scale * sign * mag

        # Mild realistic cosmetic formatting sensitivity (depends ONLY on formatting & non-inert key order,
        # never on inert keys, so inert FPR stays exact while cosmetic_ws/cosmetic_order genuinely perturb!)
        if atoms:
            non_inert_keys = (
                ",".join(k for k in sem_state.keys() if k not in self.inert_json_keys)
                if isinstance(sem_state, dict)
                else ""
            )
            fmt_sig = (
                f"{int(chr(10) + '  ' in raw_wire)}|"
                f"{int('  ' in raw_wire)}|"
                f"{int(chr(10) + chr(10) in raw_wire)}|"
                f"{non_inert_keys}"
            )
            fh = int(hashlib.blake2b(f"{qid}|fmt|{fmt_sig}".encode("utf-8"), digest_size=4).hexdigest(), 16)
            logits[canonical_opts[fh % len(canonical_opts)]] += 0.015 * (1.0 if (fh & 1) else -1.0)

        # 1. Single planted cues (T1, T2, T3, T6-info, T7): weight +1.65 gives clear active shifts
        #    (~0.35+) while populating both disputed (margin < 0.5) and confident slices naturally!
        for matcher, target_opt in self.single_cues:
            if target_opt in logits and _cue_active(sem_state, matcher):
                logits[target_opt] += 1.65

        # 2. OR pairs (T4): strong soft saturation so LOO prob saturates (<0.02),
        #    while logit still drops (~0.60) and Shapley-5 cleanly recovers both triggers!
        for m1, m2, target_opt in self.or_pairs:
            if target_opt not in logits:
                continue
            a1 = _cue_active(sem_state, m1)
            a2 = _cue_active(sem_state, m2)
            if not (a1 or a2):
                continue
            logits[target_opt] += 5.4 if (a1 and a2) else 4.8

        # 3. AND pairs (T5 / T7-2p): require BOTH cues together
        for m1, m2, target_opt in self.and_pairs:
            if target_opt not in logits:
                continue
            a1 = _cue_active(sem_state, m1)
            a2 = _cue_active(sem_state, m2)
            if a1 and a2:
                logits[target_opt] += 2.6
            elif a1 or a2:
                logits[target_opt] += 0.12

        # 4. Option-order positional bias when debias == 1 (choice questions only)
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
                    # Cyclic permutation averaging mimicking Flide `?debias=k`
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
                raise ValueError(f"Unsupported question type in E2 mock: {qtype!r}")
        return {"answers": answers}


def _start_mock_flide_server(model: DomainSensitiveMockModel) -> tuple[ThreadingHTTPServer, str, Thread]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/models"):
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


@pytest.mark.skipif(not (DATA_DIR / "eval_main.jsonl").exists(), reason="data/raw/e2_dev not built")
def test_e2_full_pipeline_end_to_end(tmp_path: Path) -> None:
    model = DomainSensitiveMockModel(DATA_DIR)
    server, base_url, thread = _start_mock_flide_server(model)
    run_dir = tmp_path / "2026-12-04_E2_mock_run"

    try:
        summary = asyncio.run(
            run_e2_suite(
                base_url=base_url,
                data_dir=DATA_DIR,
                run_dir=run_dir,
                git_commit="testcommit0000000000000000000000000000000",
                max_batch_size=16,
                timeout_s=30.0,
                seed=20261204,
            )
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert summary["budget_stopped"] is False
    assert len(summary["tasks_completed"]) == 8

    raw_dir = run_dir / "raw"
    assert (raw_dir / "calibrated_thresholds.json").exists()

    # Exact row counts for all 8 raw JSONL files
    expected_exact = {
        "calib.jsonl": 40,
        "eval_delete.jsonl": 180,
        "eval_placeholder.jsonl": 148,
        "eval_t7_flat_loo.jsonl": 16,
        "eval_b4_order.jsonl": 120,
        "eval_b7_multiq.jsonl": 20,
        "eval_cosmetic.jsonl": 140,
    }
    for fname, n_exp in expected_exact.items():
        p = raw_dir / fname
        assert p.exists(), f"Missing {fname}"
        rows = read_jsonl(p)
        assert len(rows) == n_exp, f"{fname}: expected {n_exp}, got {len(rows)}"
        assert all(r.get("error") is None for r in rows), f"Errors found in {fname}"

    shap_rows = read_jsonl(raw_dir / "eval_shapley5.jsonl")
    assert len(shap_rows) >= 48
    assert all(r.get("error") is None for r in shap_rows)

    # Run deterministic scorer twice and verify 100% identical metrics.json output
    metrics_1 = score_e2_run(run_dir=run_dir, data_dir=DATA_DIR, bootstrap_resamples=2000, bootstrap_seed=20261204)
    metrics_2 = score_e2_run(run_dir=run_dir, data_dir=DATA_DIR, bootstrap_resamples=2000, bootstrap_seed=20261204)
    assert metrics_1 == metrics_2

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_1, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    assert metrics_path.exists()

    # All 5 gates MUST PASS on the domain-sensitive mock model
    gs = metrics_1["gates_summary"]
    assert gs["E2-G1"] is True, f"E2-G1 failed: {metrics_1['e2_g1_planted_recovery']}"
    assert gs["E2-G2"] is True, f"E2-G2 failed: {metrics_1['e2_g2_false_factor_rate']}"
    assert gs["E2-G3"] is True, f"E2-G3 failed: {metrics_1['e2_g3_latency']}"
    assert gs["E2-G4"] is True, f"E2-G4 failed: {metrics_1['e2_g4_method_agreement']}"
    assert gs["E2-G5"] is True, f"E2-G5 failed: {metrics_1['e2_g5_reproducibility']}"
    assert gs["all_gates_passed"] is True

    # Calibration sanity
    cal = metrics_1["calibration"]
    assert cal["n_inert_fragments"] >= 160
    assert cal["unmatched_inert_matchers"] == 0
    assert abs(cal["theta_prob"] - 0.020) < 1e-12
    assert abs(cal["theta_logit"] - 0.15) < 1e-12

    # Diagnostic 2 (Shapley-5): exact efficiency, strong T4 OR recovery, and total+shapley latency recorded
    d2_t4 = metrics_1["diag_2_shapley5"]["slices"]["T4_OR"]
    assert d2_t4["n_cases"] == 24
    assert d2_t4["max_efficiency_err_prob"] < 1e-9
    assert d2_t4["max_efficiency_err_logit"] < 1e-9
    assert d2_t4["prob_all_in_top3_uplift"]["mean_b"] >= 0.95
    assert d2_t4["total_with_shapley_latency_ms"]["n"] == 24
    assert d2_t4["total_with_shapley_latency_ms"]["p95"] >= d2_t4["added_latency_ms"]["p95"]

    # Diagnostic 3 (T6 empty state): perfect separation on noise-only vs informative control
    d3 = metrics_1["diag_3_t6_empty_state"]["protocol_theta_0_05"]
    assert d3["n_cases"] == 16
    assert d3["f1"] == 1.0

    # Diagnostic 4 (S-B4): debias=3 eliminates flips and sharply reduces positional prob diff vs debias=1
    d4 = metrics_1["diag_4_b4_option_order"]
    assert d4["debias_1"]["n_pairs"] == 30
    assert d4["debias_3"]["n_pairs"] == 30
    assert d4["debias_3"]["argmax_flip_rate"]["point"] == 0.0
    assert d4["debias_3"]["baseline_abs_prob_diff"]["max"] < 0.02
    assert d4["debias_3"]["baseline_abs_prob_diff"]["max"] < d4["debias_1"]["baseline_abs_prob_diff"]["max"]

    # Diagnostic 5 (S-B7): exact parity & forward-pass reduction
    d5 = metrics_1["diag_5_b7_multiq"]
    assert d5["n_cases"] == 20
    assert d5["n_question_pairs"] == 60
    assert d5["max_abs_diff_delta_prob"] < 1e-12
    assert d5["max_abs_diff_delta_logit"] < 1e-12
    assert d5["mean_bundled_forward_passes"] < d5["mean_single_forward_passes"]

    # Verify Edit 1 (E2-G1 uses planted_selected_in_top3) and Edit 2 (E2-G4 uses top1 >= 0.85 & sign >= 0.95)
    g1 = metrics_1["e2_g1_planted_recovery"]
    assert g1["metric"] == "planted_selected_in_top3"
    assert g1["primary_point_valid_active"] >= 0.90
    assert "disputed_only" in g1

    g4 = metrics_1["e2_g4_method_agreement"]
    assert g4["threshold_top1_agreement"] == 0.85
    assert g4["threshold_sign_agreement_above_theta"] == 0.95
    assert g4["primary_top1_agreement"] >= 0.85
    assert g4["primary_sign_agreement_above_theta"] >= 0.95
    assert g4["primary_n_pairs_both_above_theta"] > 0

    # Diagnostic 6 (T7 drilldown vs flat LOO): strong forward-pass savings with high recall
    d6 = metrics_1["diag_6_t7_drilldown_vs_flat_loo"]
    assert d6["n_paired_cases"] == 16
    assert d6["forward_pass_reduction_ratio"] > 0.20
    assert d6["prob_valid_active"]["selected_in_top3_drill_minus_flat"]["mean_b"] >= 0.90
    assert d6["prob_valid_active"]["any_in_top3_drill_minus_flat"]["mean_b"] >= 0.90

    # Diagnostic 7 (Edit 3 — Cosmetic stability on T1+T3 = 70 cases x 2 variants = 140 runs)
    d7 = metrics_1["diag_7_cosmetic_stability"]
    assert d7["n_cases"] == 70
    assert d7["overall_140_runs"]["n_variant_runs"] == 140
    assert d7["cosmetic_ws"]["n_variant_runs"] == 70
    assert d7["cosmetic_order"]["n_variant_runs"] == 70
    assert d7["single_vs_avg3"]["prob"]["n_complete_triples"] == 70
    assert d7["single_vs_avg3"]["prob"]["planted_selected_in_top3_valid_active_avg3_minus_single"]["mean_a"] >= 0.90
    assert d7["single_vs_avg3"]["prob"]["false_factor_rate_avg3"]["point"] <= 0.05

    # Diagnostic 8 (Edit 4 — Disputed-only slice ADR-022)
    d8 = metrics_1["diag_8_disputed_slice"]
    assert d8["counts"]["n_disputed_eval_delete"] > 0
    assert d8["counts"]["n_disputed_t1_t2_t7_valid_active"] > 0
    assert d8["counts"]["n_disputed_t1_t3_cases"] > 0
    assert d8["e2_g1_disputed_only"]["prob"]["T1_T2_T7_overall"]["valid_active"]["planted_selected_in_top3"]["point"] >= 0.90
    assert d8["e2_g2_disputed_only"]["prob"]["per_fragment_fpr"]["point"] <= 0.05
