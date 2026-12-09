"""Offline unit & localhost HTTP end-to-end tests for Stage E3 (`protocols/E3-benchmark-2026-12-05.md`).

Covers (100% CPU, zero GPU weight downloads, NEVER touches `data/frozen/`):
1. End-to-end localhost HTTP pipeline (`runner_e3` -> `verify_test_health_blind` -> `score_e3`)
   over a stratified 6-language, 9-family E3 suite built into `tmp_path` (all 6 langs, all
   9 families, `S7_LONG` drilldown vs flat LOO, value-substitution GT, `Rule B-cap` vs `Rule B`
   extra `p_{-T}` probe, all 4 baselines with real MIT LightGBM 4.7 + exact TreeSHAP,
   blind test health check with zero text leakage, `score_e3` all 7 gates `E3-G0..E3-G6`,
   deterministic re-scoring `m1 == m2`, and `frozen_eval_contract.json`).
2. Edit #1 explicit tests: `M_OR` marginal substitution activity (`gt_active_solo=[False, False]`
   -> `gt_active_marginal=[True, True]`) AND purely-joint closure (`gt_joint_active=True`,
   `len(gt_active)==0`) in both `E3-G1` and `E3-G3`.
3. Edit #2 explicit tests: pre-registered deterministic rule selection (`SELECTED_RULE_B_CAP`,
   `SELECTED_RULE_B`, and `STOP`) + `build_frozen_eval_contract`.
4. Edit #3 & quarantine tests: `(domain, trap_family, template_id)` diagnostic cluster CIs,
   `E3-G6` rejection of unauthorized `*test*` files, test rows in `dev_e3.jsonl`, missing GPU
   artifacts, and `verify_test_health_blind` strict isolation (no `AttributionEngine` import,
   no test text on stdout).
5. `colab_e3._verify_cached_model_hashes` positive & negative checks.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import re
import shutil
import sys
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file, write_jsonl
from mneme_d1.experiments.benchmark import verify_test_health_blind
from mneme_d1.experiments.benchmark.build_e3_suite import (
    E3_LANGS,
    build_all_e3_splits,
)
from mneme_d1.experiments.benchmark.colab_e3 import (
    EXPECTED_MODEL_SAFETENSORS_SHA256,
    _verify_cached_model_hashes,
)
from mneme_d1.experiments.benchmark.runner_e3 import run_e3_suite
from mneme_d1.experiments.benchmark.score_e3 import (
    ALL_DEV_FAMILIES_E3,
    _score_g1_for_rule,
    _score_g3_for_rule,
    build_frozen_eval_contract,
    score_e3_run,
    select_e3_rule,
)
from mneme_d1.experiments.benchmark.verify_test_health_blind import (
    evaluate_value_substitution_gt,
    run_blind_test_health_check,
)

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


class ContentMockModelE3:
    """Content-only deterministic 6-language mock decision model for Stage E3.

    - Recognizes planted substrings (active ONLY when `planted_substring` is present,
      and inactive when deleted OR substituted with `neutral_substring`!).
    - Exact 0.0 weight on all inert keys/substrings (so inert FPR stays <= 5%/10%).
    - Balanced disputed prior (`disputed_rate >= 65%` across calib, dev, and blind test).
    - Models additive multi-factors (`M2_ADD`, `M3_ADD`, `S7_LONG`), OR pairs (`M_OR`),
      AND pairs (`M_AND`), single cues (`S1_SINGLE`, `S2_CONFLICT`, `S3_JUNK`), and
      neutral `S6_EMPTY` noise-only vs informative pairs.
    """

    def __init__(self, all_cases: list[dict[str, Any]]) -> None:
        self.inert_json_keys: set[str] = set()
        self.inert_substrings: set[str] = set()
        self.single_substrings: dict[str, tuple[float, int]] = {}  # sub -> (weight, opt_offset)
        self.or_pairs: list[tuple[str, str, int]] = []
        self.and_pairs: list[tuple[str, str, int]] = []
        seen_or: set[tuple[str, str]] = set()
        seen_and: set[tuple[str, str]] = set()

        for row in all_cases:
            for im in row.get("inert_matchers", []):
                if im["kind"] == "json_path":
                    self.inert_json_keys.add(im["target"])
                    self.inert_json_keys.add(im["target"].split(".")[-1])
                else:
                    self.inert_substrings.add(im["target"])

            fam = str(row.get("trap_family", ""))
            specs = row.get("planted_specs") or []
            if not specs:
                continue

            if fam == "M_OR" and len(specs) == 2:
                s1 = str(specs[0]["planted_substring"])
                s2 = str(specs[1]["planted_substring"])
                if (s1, s2) not in seen_or:
                    seen_or.add((s1, s2))
                    self.or_pairs.append((s1, s2, 0))
            elif fam == "M_AND" and len(specs) == 2:
                s1 = str(specs[0]["planted_substring"])
                s2 = str(specs[1]["planted_substring"])
                if (s1, s2) not in seen_and:
                    seen_and.add((s1, s2))
                    self.and_pairs.append((s1, s2, 0))
            else:
                # Choose moderate additive weights so disputed_rate stays high (~70%) while
                # every planted factor produces |Δlogit| >= 0.75 (easily active & recoverable!)
                if fam == "M3_ADD":
                    w = 0.72
                elif fam in ("M2_ADD", "S7_LONG"):
                    w = 0.85
                elif fam == "S2_CONFLICT":
                    w = -1.10  # opposes option 0 -> conflict direction!
                else:
                    w = 1.15
                for sp in specs:
                    sub = str(sp["planted_substring"])
                    if sub not in self.single_substrings:
                        self.single_substrings[sub] = (w, 0)

    def _inspect(self, sem_state: Any) -> tuple[list[str], str]:
        atoms: list[str] = []
        raw_text_parts: list[str] = []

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
                        raw_text_parts.append(obj)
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
                        raw_text_parts.append(str(obj))
                        atoms.append(f"{prefix}={obj}")

            _walk(sem_state, "")
        elif isinstance(sem_state, str):
            raw_text_parts.append(sem_state)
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

        return atoms, "\n".join(raw_text_parts)

    def _score_raw(
        self,
        state: Any,
        qid: str,
        opt_order: list[str],
        apply_pos_bias: bool,
    ) -> dict[str, float]:
        canonical = sorted(opt_order)
        logits: dict[str, float] = {o: (0.06 if idx == 0 else 0.0) for idx, o in enumerate(canonical)}
        if not state:
            return _softmax(logits)

        atoms, joined = self._inspect(state)
        # Keep empty/noise-only states close to empty prior (so S6_EMPTY triggers cleanly!)
        if not atoms:
            return _softmax(logits)

        # Gentle balanced context energy (small enough to preserve disputed margin < 0.50!)
        ctx_scale = 0.09 / max(1.0, math.sqrt(len(atoms)))
        for atom in atoms:
            h = int(hashlib.blake2b(f"{qid}|{atom}".encode("utf-8"), digest_size=4).hexdigest(), 16)
            opt_idx = h % len(canonical)
            sign = 1.0 if ((h >> 8) & 1) == 0 else -0.5
            logits[canonical[opt_idx]] += ctx_scale * sign * 0.5

        # Single / additive planted cues
        # Note: balance opposing weight onto option 1 when multiple positive cues fire so
        # margin stays mostly < 0.50 (disputed >= 60%), while removing any 1 cue shifts logit by >= 0.70!
        n_pos_hits = 0
        for sub, (w, target_idx) in self.single_substrings.items():
            if sub in joined:
                tgt = canonical[target_idx % len(canonical)]
                if w < 0:
                    # Conflict factor opposes runner-up/chosen -> keep option 0 leading moderately
                    logits[tgt] += 0.90  # baseline stays on opt 0
                    logits[canonical[1 % len(canonical)]] += abs(w)
                else:
                    logits[tgt] += w
                    n_pos_hits += 1
        if n_pos_hits >= 2:
            # Counter-balance second option slightly so overall margin remains near disputed zone
            # WITHOUT altering individual factor deltas (each cue still shifts by w >= 0.72)!
            logits[canonical[1 % len(canonical)]] += 0.55 * (n_pos_hits - 1)

        # M_OR pairs: moderate soft OR (each alone gives +1.20, both together give +2.10 ->
        # each single drop is 0.90 so both are clearly detectable AND marginally active!)
        for s1, s2, tidx in self.or_pairs:
            a1 = s1 in joined
            a2 = s2 in joined
            if a1 or a2:
                tgt = canonical[tidx % len(canonical)]
                logits[tgt] += 2.05 if (a1 and a2) else 1.25
                logits[canonical[1 % len(canonical)]] += 0.75

        # M_AND pairs: super-additive AND (both together +2.10, single +0.55)
        for s1, s2, tidx in self.and_pairs:
            a1 = s1 in joined
            a2 = s2 in joined
            tgt = canonical[tidx % len(canonical)]
            if a1 and a2:
                logits[tgt] += 2.10
                logits[canonical[1 % len(canonical)]] += 0.75
            elif a1 or a2:
                logits[tgt] += 0.55

        if apply_pos_bias and len(opt_order) >= 3:
            bias = (0.18, 0.04, -0.08, -0.14)
            for pos, opt in enumerate(opt_order):
                logits[opt] += bias[min(pos, len(bias) - 1)]

        return _softmax(logits)

    def answer_request(self, state: Any, questions: dict[str, Any], debias: int = 1) -> dict[str, Any]:
        answers: dict[str, Any] = {}
        for qid, qspec in questions.items():
            opts = list(qspec["criteria"].keys())
            if debias <= 1:
                probs = self._score_raw(state, qid, opts, apply_pos_bias=True)
            else:
                n = len(opts)
                acc = {o: 0.0 for o in opts}
                k_perms = max(debias, n)
                for shift in range(k_perms):
                    rot = opts[shift % n :] + opts[: shift % n]
                    p_rot = self._score_raw(state, qid, rot, apply_pos_bias=True)
                    for o in opts:
                        acc[o] += p_rot[o]
                probs = {o: acc[o] / float(k_perms) for o in opts}
            answers[qid] = {"probabilities": probs}
        return {"answers": answers}


def _start_e3_mock_server(model: ContentMockModelE3) -> tuple[ThreadingHTTPServer, str, Thread]:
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
                res = {
                    "results": [
                        model.answer_request(r["state"], r["questions"], debias=debias)
                        for r in payload["requests"]
                    ]
                }
            else:
                res = model.answer_request(payload["state"], payload["questions"], debias=debias)
            body = json.dumps(res, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", thread


def _write_stratified_mini_e3_suite(out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build a fast stratified mini-E3 suite from real `build_e3_suite.py` covering all 6 langs & all 9 families."""
    splits = build_all_e3_splits()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Calib: 6 per lang = 36 cases (36 * 8 = 288 inert fragments, 48 per lang)
    calib_mini: list[dict[str, Any]] = []
    for lg in E3_LANGS:
        calib_mini.extend([r for r in splits["calib.jsonl"] if r["lang"] == lg][:6])

    # Dev: all 6 langs x all 9 families (2 S6_EMPTY per lang: 1 True + 1 False; 1 each of other 8 families) = 60 cases
    dev_mini: list[dict[str, Any]] = []
    for lg in E3_LANGS:
        for fam in ALL_DEV_FAMILIES_E3:
            pool = [r for r in splits["dev.jsonl"] if r["lang"] == lg and r["trap_family"] == fam]
            if fam == "S6_EMPTY":
                trues = [r for r in pool if r["expected_empty_flag"] is True]
                falses = [r for r in pool if r["expected_empty_flag"] is False]
                dev_mini.extend(trues[:1] + falses[:1])
            else:
                dev_mini.extend(pool[:1])

    # Test: 6 per lang = 36 cases (including multifactor + single)
    test_mini: list[dict[str, Any]] = []
    for lg in E3_LANGS:
        pool = [r for r in splits["test.jsonl"] if r["lang"] == lg and r["trap_family"] != "S6_EMPTY"]
        test_mini.extend(pool[:6])

    tab_dev = splits["tabular_dev.jsonl"]

    files = {
        "calib.jsonl": calib_mini,
        "dev.jsonl": dev_mini,
        "test.jsonl": test_mini,
        "tabular_dev.jsonl": tab_dev,
    }
    manifest_lines = []
    for fname, rows in files.items():
        p = out_dir / fname
        write_jsonl(p, rows)
        manifest_lines.append(f"{sha256_file(p)}  {fname}")
    (out_dir / "manifest.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    exp_counts = {
        "calib_e3.jsonl": len(calib_mini),
        "dev_e3.jsonl": len(dev_mini),
        "dev_s7_flat_loo.jsonl": sum(1 for r in dev_mini if r["trap_family"] == "S7_LONG"),
        "test_gt_elephant1.jsonl": len(test_mini),
    }
    return calib_mini + dev_mini + test_mini, exp_counts


# ---------------------------------------------------------------------------
# 1. Full localhost HTTP end-to-end pipeline test
# ---------------------------------------------------------------------------

def test_e3_full_pipeline_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "e3_mini_data"
    run_dir = tmp_path / "2026-12-05_E3_mock_run"
    all_cases, exp_counts = _write_stratified_mini_e3_suite(data_dir)

    model = ContentMockModelE3(all_cases)
    server, base_url, thread = _start_e3_mock_server(model)
    try:
        runner_summary = asyncio.run(
            run_e3_suite(
                base_url=base_url,
                data_dir=data_dir,
                run_dir=run_dir,
                git_commit="ca4ea01000000000000000000000000000000000",
                max_batch_size=16,
                timeout_s=30.0,
            )
        )
        # Capture blind test health check stdout to prove NO test case text is ever printed!
        buf = io.StringIO()
        with redirect_stdout(buf):
            blind_summary = asyncio.run(
                run_blind_test_health_check(
                    base_url=base_url,
                    data_dir=data_dir,
                    run_dir=run_dir,
                    max_batch_size=16,
                    timeout_s=30.0,
                )
            )
        blind_stdout = buf.getvalue()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert runner_summary["budget_stopped"] is False
    assert runner_summary["tasks_completed"] == ["calib_e3", "dev_e3", "dev_s7_flat_loo", "dev_baselines"]
    assert blind_summary["health_passed"] is True
    assert blind_summary["n_errors"] == 0
    assert blind_summary["zero_overlap"]["zero_overlap_verified"] is True

    # Strict quarantine: blind stdout must be pure aggregate JSON with zero case_ids or domain text!
    parsed_blind_out = json.loads(blind_stdout)
    assert set(parsed_blind_out.keys()) == {
        "disputed_rate",
        "gt_joint_active_rate",
        "mean_gt_active_per_multifactor",
        "n_errors",
        "zero_overlap_verified",
        "health_passed",
    }
    assert "e3_test_" not in blind_stdout

    # Strict quarantine: verify_test_health_blind must NEVER import AttributionEngine!
    assert "AttributionEngine" not in vars(verify_test_health_blind)
    assert "mneme_d1.measure.engine" not in Path(verify_test_health_blind.__file__).read_text(encoding="utf-8")

    # Add valid GPU artifacts to verify `--require-gpu-artifacts` end-to-end
    (run_dir / "model_hashes.sha256").write_text(
        f"{EXPECTED_MODEL_SAFETENSORS_SHA256}  model.safetensors\n", encoding="utf-8"
    )
    (run_dir / "server.log").write_text("Flide 0.2.2 ready\n", encoding="utf-8")

    # Deterministic scoring (run twice, verify m1 == m2 and zero NaN/Inf)
    contract_path = tmp_path / "frozen_eval_contract.json"
    m1 = score_e3_run(
        run_dir,
        data_dir,
        bootstrap_resamples=500,
        bootstrap_seed=20261205,
        require_gpu_artifacts=True,
        min_calib_inert_disputed=150,
        min_calib_inert_per_lang=24,
        expected_counts=exp_counts,
        write_contract_to=contract_path,
    )
    m2 = score_e3_run(
        run_dir,
        data_dir,
        bootstrap_resamples=500,
        bootstrap_seed=20261205,
        require_gpu_artifacts=True,
        min_calib_inert_disputed=150,
        min_calib_inert_per_lang=24,
        expected_counts=exp_counts,
    )
    assert m1 == m2
    assert json.dumps(m1, ensure_ascii=False, allow_nan=False)

    gs = m1["gates_summary"]
    assert gs["E3-G0"] is True, f"E3-G0 failed: {m1['e3_g0_calib_and_disputed']}"
    assert gs["E3-G1"] is True, f"E3-G1 failed: {m1['e3_g1_multifactor_recall']}"
    assert gs["E3-G2"] is True, f"E3-G2 failed: {m1['e3_g2_false_factor_rate']}"
    assert gs["E3-G3"] is True, f"E3-G3 failed: {m1['e3_g3_silent_incompleteness']}"
    assert gs["E3-G4"] is True, f"E3-G4 failed: {m1['e3_g4_empty_and_latency']}"
    assert gs["E3-G5"] is True, f"E3-G5 failed: {m1['e3_g5_baselines']}"
    assert gs["E3-G6"] is True, f"E3-G6 failed: {m1['e3_g6_quarantine_and_integrity']}"
    assert gs["all_gates_passed"] is True
    assert gs["selected_rule"] in ("rule_bcap", "rule_b")

    # Verify Edit #3 diagnostic template-clustered CIs present in G1, G2, G3
    sel_r = gs["selected_rule"]
    assert "diagnostic_template_cluster_ci95" in m1["e3_g1_multifactor_recall"]["by_rule"][sel_r]["multifactor_overall"]["active_factor_recall"]
    assert "diagnostic_template_cluster_ci95" in m1["e3_g2_false_factor_rate"]["by_rule"][sel_r]["overall"]["per_fragment_fpr"]
    assert "diagnostic_template_cluster_ci95" in m1["e3_g3_silent_incompleteness"]["by_rule"][sel_r]["multifactor_silent_incompleteness"]

    # Verify Nebelgrau inert template audit populated with 0 collisions
    audit = m1["calibration"]["inert_template_audit"]
    assert audit["n_templates_audited"] > 0
    assert audit["n_lexical_collisions"] == 0

    # Verify Baseline 4 real LightGBM + exact TreeSHAP efficiency < 1e-10
    b4 = m1["e3_g5_baselines"]["summary"]["baseline_4_gbdt_treeshap"]
    assert b4["n_rows"] == 60
    assert b4["max_treeshap_efficiency_err"] < 1e-10
    assert m1["e3_g5_baselines"]["summary"]["baseline_2_template_6langs"]["forbidden_phrase_hits"] == 0

    # Verify frozen_eval_contract.json written and complete
    assert contract_path.exists()
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    assert contract["selected_rule"] == sel_r
    assert contract["calibrated_constants"]["k_sel"] == 4.0
    assert contract["e6_test_acceptance_thresholds"]["mf_active_factor_recall_min"] == 0.75
    assert "test.jsonl" in contract["dataset_manifest_sha256"]

    # Verify default (non-overridden) exact row counts reject a mini suite cleanly
    m_default_counts = score_e3_run(
        run_dir, data_dir, bootstrap_resamples=50, bootstrap_seed=20261205, require_gpu_artifacts=True
    )
    assert m_default_counts["gates_summary"]["E3-G6"] is False
    assert len(m_default_counts["e3_g6_quarantine_and_integrity"]["row_count_mismatches"]) == 4


# ---------------------------------------------------------------------------
# 2. Edit #1 explicit tests: OR marginal activity & purely-joint closure
# ---------------------------------------------------------------------------

def test_e3_edit1_or_marginal_and_purely_joint_closure() -> None:
    # (A) Saturated M_OR: solo sub shifts are tiny (<0.08 prob, <0.40 logit, no flip),
    #     but marginal shifts p_sub_2 -> p_sub_all and p_sub_1 -> p_sub_all flip the decision!
    or_case = {
        "case_id": "unit_or_001",
        "domain": "content_moderation",
        "trap_family": "M_OR",
        "lang": "en",
        "template_id": "tpl_or_1",
        "planted_specs": [
            {"slot_id": "P1", "matcher": {"kind": "json_path", "target": "f1"}},
            {"slot_id": "P2", "matcher": {"kind": "json_path", "target": "f2"}},
        ],
    }
    base_ans = {"probs": {"a": 0.96, "b": 0.04}, "argmax": "a"}
    sub_1 = {"probs": {"a": 0.955, "b": 0.045}, "argmax": "a"}  # solo shift tiny!
    sub_2 = {"probs": {"a": 0.955, "b": 0.045}, "argmax": "a"}  # solo shift tiny!
    sub_all = {"probs": {"a": 0.15, "b": 0.85}, "argmax": "b"}  # neutralizing both flips!

    gt_or = evaluate_value_substitution_gt(or_case, base_ans, [sub_1, sub_2], sub_all)
    assert gt_or["gt_active_solo"] == [False, False]
    assert gt_or["gt_active_marginal"] == [True, True]
    assert gt_or["gt_active"] == [True, True]
    assert gt_or["gt_joint_active"] is True
    assert gt_or["purely_joint_case"] is False

    # Build a dev row where only f1 was selected, f2 was missed, and card claimed sufficient_no_omitted
    def _make_dev_row(case_obj: dict[str, Any], gt_obj: dict[str, Any], measured: list[dict[str, Any]], cov_status: str) -> dict[str, Any]:
        return {
            "case_id": case_obj["case_id"],
            "trap_family": case_obj["trap_family"],
            "lang": case_obj["lang"],
            "domain": case_obj["domain"],
            "error": None,
            "gt_sub": gt_obj,
            "card": {
                "disputed": True,
                "chosen": "a",
                "options": {"a": 0.96, "b": 0.04},
                "for_factors": [m for m in measured if abs(m["delta_logit"]) >= 0.5],
                "against_factors": [],
                "all_measured_fragments": measured,
                "sufficiency": {
                    "completeness_version": "v3",
                    "sufficient": cov_status != "insufficient",
                    "coverage_status": cov_status,
                },
            },
        }

    measured_partial = [
        {"id": "F1", "key": "f1", "span": "x", "delta_logit": 1.2, "delta_prob": 0.2},
        {"id": "F2", "key": "f2", "span": "y", "delta_logit": 0.05, "delta_prob": 0.01},
        {"id": "F3", "key": "c1", "span": "z", "delta_logit": 0.02, "delta_prob": 0.005},
    ]
    row_or_silent = _make_dev_row(or_case, gt_or, measured_partial, "sufficient_no_omitted")
    g1_or = _score_g1_for_rule(
        [row_or_silent], {or_case["case_id"]: or_case}, rule="rule_bcap", theta_min_logit=0.20, theta_logit_q99=0.80, n_resamples=100, seed=1
    )
    assert g1_or["multifactor_overall"]["active_factor_recall"]["point"] == pytest.approx(0.5)

    g3_or_silent = _score_g3_for_rule(
        [row_or_silent], {or_case["case_id"]: or_case}, rule="rule_bcap", theta_min_logit=0.20, theta_logit_q99=0.80, n_resamples=100, seed=1
    )
    assert g3_or_silent["silent_incompleteness_rate_point"] == pytest.approx(1.0)

    # Same missed factor, but card honestly warns `insufficient` -> 0.0 silent incompleteness!
    row_or_honest = _make_dev_row(or_case, gt_or, measured_partial, "insufficient")
    g3_or_honest = _score_g3_for_rule(
        [row_or_honest], {or_case["case_id"]: or_case}, rule="rule_bcap", theta_min_logit=0.20, theta_logit_q99=0.80, n_resamples=100, seed=1
    )
    assert g3_or_honest["silent_incompleteness_rate_point"] == pytest.approx(0.0)

    # (B) Purely joint 3-factor M3_ADD case: gt_active == [False, False, False], gt_joint_active == True
    pj_case = {
        "case_id": "unit_pj_001",
        "domain": "loan_underwriting",
        "trap_family": "M3_ADD",
        "lang": "en",
        "template_id": "tpl_m3_1",
        "planted_specs": [
            {"slot_id": "P1", "matcher": {"kind": "json_path", "target": "f1"}},
            {"slot_id": "P2", "matcher": {"kind": "json_path", "target": "f2"}},
            {"slot_id": "P3", "matcher": {"kind": "json_path", "target": "f3"}},
        ],
    }
    s_small = {"probs": {"a": 0.955, "b": 0.045}, "argmax": "a"}
    gt_pj = evaluate_value_substitution_gt(pj_case, base_ans, [s_small, s_small, s_small], sub_all)
    assert gt_pj["gt_active"] == [False, False, False]
    assert gt_pj["gt_joint_active"] is True
    assert gt_pj["purely_joint_case"] is True

    measured_none_selected = [
        {"id": "F1", "key": "f1", "span": "x", "delta_logit": 0.05, "delta_prob": 0.01},
        {"id": "F2", "key": "f2", "span": "y", "delta_logit": 0.05, "delta_prob": 0.01},
        {"id": "F3", "key": "f3", "span": "z", "delta_logit": 0.05, "delta_prob": 0.01},
    ]
    row_pj = _make_dev_row(pj_case, gt_pj, measured_none_selected, "sufficient_no_omitted")
    g1_pj = _score_g1_for_rule(
        [row_pj], {pj_case["case_id"]: pj_case}, rule="rule_bcap", theta_min_logit=0.20, theta_logit_q99=0.80, n_resamples=100, seed=1
    )
    assert g1_pj["multifactor_overall"]["n_purely_joint_cases"] == 1
    assert g1_pj["multifactor_overall"]["active_factor_recall"]["point"] == pytest.approx(0.0)

    g3_pj = _score_g3_for_rule(
        [row_pj], {pj_case["case_id"]: pj_case}, rule="rule_bcap", theta_min_logit=0.20, theta_logit_q99=0.80, n_resamples=100, seed=1
    )
    assert g3_pj["silent_incompleteness_rate_point"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Edit #2 explicit tests: deterministic rule selection & frozen contract
# ---------------------------------------------------------------------------

def test_e3_edit2_rule_selection_and_contract(tmp_path: Path) -> None:
    def _g(p_bcap: bool, p_b: bool, rec_bcap: float = 0.85, rec_b: float = 0.80) -> tuple[dict, dict, dict]:
        g1 = {
            "rule_bcap": {"passed": p_bcap, "mf_active_factor_recall_point": rec_bcap},
            "rule_b": {"passed": p_b, "mf_active_factor_recall_point": rec_b},
        }
        g2 = {"rule_bcap": {"passed": p_bcap}, "rule_b": {"passed": p_b}}
        g3 = {"rule_bcap": {"passed": p_bcap}, "rule_b": {"passed": p_b}}
        return g1, g2, g3

    # Case 1: Both pass and B-cap >= B -> SELECTED_RULE_B_CAP
    r1 = select_e3_rule(*_g(True, True, 0.86, 0.82))
    assert r1["selection_status"] == "SELECTED_RULE_B_CAP"
    assert r1["selected_rule"] == "rule_bcap"
    assert r1["engine_selection_rule"] == "relative_bg_cap"

    # Case 2: Both pass, but B-cap < B -> SELECTED_RULE_B
    r2 = select_e3_rule(*_g(True, True, 0.78, 0.84))
    assert r2["selection_status"] == "SELECTED_RULE_B"
    assert r2["selected_rule"] == "rule_b"
    assert r2["engine_selection_rule"] == "relative_bg"

    # Case 3: B-cap fails G2, B passes G1+G2+G3 -> SELECTED_RULE_B
    g1, g2, g3 = _g(True, True, 0.90, 0.80)
    g2["rule_bcap"]["passed"] = False
    r3 = select_e3_rule(g1, g2, g3)
    assert r3["selection_status"] == "SELECTED_RULE_B"
    assert r3["selected_rule"] == "rule_b"

    # Case 4: Neither passes all 3 -> STOP
    r4 = select_e3_rule(*_g(False, False, 0.70, 0.65))
    assert r4["selection_status"] == "STOP"
    assert r4["selected_rule"] is None

    # Contract builder check
    (tmp_path / "manifest.sha256").write_text("abc123  test.jsonl\n", encoding="utf-8")
    fake_metrics = {
        "rule_selection": r1,
        "calibration": {"theta_min_logit": 0.24, "theta_logit_q99": 0.61},
    }
    contract = build_frozen_eval_contract(fake_metrics, git_commit="deadbeef", data_dir=tmp_path)
    assert contract["git_commit"] == "deadbeef"
    assert contract["selected_rule"] == "rule_bcap"
    assert contract["calibrated_constants"]["theta_cap_logit"] == pytest.approx(0.61)
    assert contract["dataset_manifest_sha256"]["test.jsonl"] == "abc123"


# ---------------------------------------------------------------------------
# 4. Quarantine violation & Colab cached model hash checks
# ---------------------------------------------------------------------------

def test_e3_quarantine_violations_and_colab_hashes(tmp_path: Path) -> None:
    data_dir = tmp_path / "e3_mini_data"
    run_dir = tmp_path / "e3_run"
    all_cases, exp_counts = _write_stratified_mini_e3_suite(data_dir)
    model = ContentMockModelE3(all_cases)
    server, base_url, thread = _start_e3_mock_server(model)
    try:
        asyncio.run(run_e3_suite(base_url=base_url, data_dir=data_dir, run_dir=run_dir, git_commit="ca4ea01"))
        asyncio.run(run_blind_test_health_check(base_url=base_url, data_dir=data_dir, run_dir=run_dir))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    (run_dir / "model_hashes.sha256").write_text(
        f"{EXPECTED_MODEL_SAFETENSORS_SHA256}  model.safetensors\n", encoding="utf-8"
    )
    (run_dir / "server.log").write_text("Flide ready\n", encoding="utf-8")

    # Violation 1: Unauthorized `*test*` attribution file inside raw/ -> E3-G6 MUST FAIL!
    d_v1 = tmp_path / "run_v1"
    shutil.copytree(run_dir, d_v1)
    (d_v1 / "raw" / "test_attribution_leak.jsonl").write_text("{}\n", encoding="utf-8")
    m_v1 = score_e3_run(
        d_v1, data_dir, bootstrap_resamples=50, require_gpu_artifacts=True,
        min_calib_inert_disputed=150, min_calib_inert_per_lang=24, expected_counts=exp_counts,
    )
    assert m_v1["gates_summary"]["E3-G6"] is False
    assert m_v1["e3_g6_quarantine_and_integrity"]["quarantine_clean"] is False
    assert any("test_attribution_leak" in v for v in m_v1["e3_g6_quarantine_and_integrity"]["quarantine_violations"])

    # Violation 2: Test domain row injected into dev_e3.jsonl -> E3-G6 MUST FAIL!
    d_v2 = tmp_path / "run_v2"
    shutil.copytree(run_dir, d_v2)
    dev_rows = read_jsonl(d_v2 / "raw" / "dev_e3.jsonl")
    dev_rows[0]["domain"] = "insurance_claim"
    write_jsonl(d_v2 / "raw" / "dev_e3.jsonl", dev_rows)
    m_v2 = score_e3_run(
        d_v2, data_dir, bootstrap_resamples=50, require_gpu_artifacts=True,
        min_calib_inert_disputed=150, min_calib_inert_per_lang=24, expected_counts=exp_counts,
    )
    assert m_v2["gates_summary"]["E3-G6"] is False
    assert m_v2["e3_g6_quarantine_and_integrity"]["quarantine_clean"] is False

    # Colab cached model hash verification
    good = tmp_path / "good.sha256"
    good.write_text(f"{EXPECTED_MODEL_SAFETENSORS_SHA256}  model.safetensors\n", encoding="utf-8")
    _verify_cached_model_hashes(good)

    bad = tmp_path / "bad.sha256"
    bad.write_text("f" * 64 + "  model.safetensors\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="mismatch"):
        _verify_cached_model_hashes(bad)
