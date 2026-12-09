"""Local unit tests for Stage E1 (schema, probe suite, HTTP client, deterministic scorer).

Runs completely on CPU without loading elephant-1 weights or spending Colab credits.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from mneme_d1.experiments.serving.build_suite import build_probe_suite, count_tokens
from mneme_d1.experiments.serving.runner_client import run_suite_against_endpoint
from mneme_d1.experiments.serving.schema import kl_divergence, logit_clipped, normalize_answer, write_jsonl
from mneme_d1.experiments.serving.score_e1 import (
    compare_distributions,
    score_run,
    select_winner,
)


def _dummy_tokenizer() -> Tokenizer:
    """Fast deterministic word-level tokenizer for offline unit tests."""
    tok = Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    return tok


def test_normalize_answer_all_types() -> None:
    noul_q = {"type": "noul", "instructions": "Yes or no?"}
    a1 = normalize_answer(noul_q, {"noul": 0.72, "confidence": 0.44}, diagnostics={"label_mass": 0.99})
    assert a1["type"] == "noul"
    assert abs(a1["probs"]["yes"] - 0.72) < 1e-9
    assert abs(a1["probs"]["no"] - 0.28) < 1e-9
    assert a1["argmax"] == "yes"
    assert abs(a1["margin"] - 0.44) < 1e-9
    assert a1["label_mass"] == 0.99

    choice_q = {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B", "c": "C"}}
    a2 = normalize_answer(choice_q, {"probabilities": {"a": 0.2, "b": 0.5, "c": 0.3}})
    assert a2["argmax"] == "b"
    assert abs(a2["margin"] - 0.2) < 1e-9

    score_q = {"type": "score", "instructions": "Rate", "criteria": ["low", "med", "high"]}
    a3_list = normalize_answer(score_q, {"probabilities": [0.1, 0.3, 0.6]})
    a3_name = normalize_answer(score_q, {"probabilities": {"low": 0.1, "med": 0.3, "high": 0.6}})
    assert a3_list["probs"] == a3_name["probs"]
    assert a3_list["argmax"] == "2"
    assert abs(a3_list["expected_score"] - 1.5) < 1e-9


def test_build_probe_suite_invariants() -> None:
    tok = _dummy_tokenizer()
    rows1 = build_probe_suite(tok, seed=20261204)
    rows2 = build_probe_suite(tok, seed=20261204)
    assert rows1 == rows2  # 100% deterministic

    n_base = sum(1 for r in rows1 if not r.get("is_derived", False) and r["section"] != "S2")
    n_derived = len(rows1) - n_base
    assert n_base == 100
    assert n_derived == 142
    assert len(rows1) == 242

    # S1: 60 cases, 30 with 5 questions, 30 with 3 questions
    s1 = [r for r in rows1 if r["section"] == "S1"]
    assert len(s1) == 60
    assert sum(1 for r in s1 if len(r["questions"]) == 5) == 30
    assert sum(1 for r in s1 if len(r["questions"]) == 3) == 30

    # S2: 90 variations (60 EN + 30 RU)
    s2 = [r for r in rows1 if r["section"] == "S2"]
    assert len(s2) == 90
    assert sum(1 for r in s2 if r["lang"] == "en") == 60
    assert sum(1 for r in s2 if r["lang"] == "ru") == 30

    # S5 lengths within ±16 tokens and 16 unique ablations for 512 and 2000
    for r in rows1:
        if r["section"] in ("S5", "S6") and not r.get("is_derived"):
            actual = count_tokens(tok, r["state"])
            assert abs(actual - r["target_state_tokens"]) <= 16
        assert "instructions" not in r

    for tgt in (512, 2000):
        abls = [r for r in rows1 if r["section"] == "S5" and r.get("is_derived") and r["target_state_tokens"] == tgt]
        assert len(abls) == 16
        assert len({a["state"] for a in abls}) == 16


def test_g1_two_tier_and_fallback_logic() -> None:
    ref = [
        {"case_id": "c1", "answers": {"q1": {"type": "choice", "probs": {"a": 0.70, "b": 0.30}, "argmax": "a", "margin": 0.40}}},
        {"case_id": "c2", "answers": {"q1": {"type": "noul", "probs": {"yes": 0.501, "no": 0.499}, "argmax": "yes", "margin": 0.002}}},
    ]
    cand_exact = [
        {"case_id": "c1", "answers": {"q1": {"type": "choice", "probs": {"a": 0.7008, "b": 0.2992}, "argmax": "a", "margin": 0.4016}}},
        {"case_id": "c2", "answers": {"q1": {"type": "noul", "probs": {"yes": 0.5015, "no": 0.4985}, "argmax": "yes", "margin": 0.003}}},
    ]
    cand_note = [
        {"case_id": "c1", "answers": {"q1": {"type": "choice", "probs": {"a": 0.704, "b": 0.296}, "argmax": "a", "margin": 0.408}}},
        {"case_id": "c2", "answers": {"q1": {"type": "noul", "probs": {"yes": 0.498, "no": 0.502}, "argmax": "no", "margin": 0.004}}},
    ]
    cand_fail = [
        {"case_id": "c1", "answers": {"q1": {"type": "choice", "probs": {"a": 0.710, "b": 0.290}, "argmax": "a", "margin": 0.420}}},
        {"case_id": "c2", "answers": {"q1": {"type": "noul", "probs": {"yes": 0.501, "no": 0.499}, "argmax": "yes", "margin": 0.002}}},
    ]

    r_exact = compare_distributions(ref, cand_exact, margin_threshold=0.005)
    assert r_exact["status"] == "EXACT_MATCH" and r_exact["passed"] is True

    # c2 has margin 0.002 <= 0.005 (tie), so flip on c2 with max_diff=0.004 is ACCEPTED_WITH_NOTE.
    r_note = compare_distributions(ref, cand_note, margin_threshold=0.005)
    assert r_note["status"] == "ACCEPTED_WITH_NOTE" and r_note["passed"] is True
    assert r_note["n_tie_questions"] == 1

    r_fail = compare_distributions(ref, cand_fail, margin_threshold=0.005)
    assert r_fail["status"] == "FAIL" and r_fail["passed"] is False


def test_winner_selection_tiebreaker() -> None:
    # Both pass G1/G2/G3; eng_b is within <10% of eng_a on batch16 and passes S1 while eng_a doesn't.
    cands = {
        "eng_a": {
            "g1_oracle_parity": {"passed": True},
            "g2_noise_floor": {"passed": True},
            "g3_latency": {"g3_passed": True, "ablation_batches": {"len2000_batch16": {"total_ms": {"p50": 1000.0}}}},
            "s1_multiq": {"s1_multiq_allowed": False},
        },
        "eng_b": {
            "g1_oracle_parity": {"passed": True},
            "g2_noise_floor": {"passed": True},
            "g3_latency": {"g3_passed": True, "ablation_batches": {"len2000_batch16": {"total_ms": {"p50": 1050.0}}}},
            "s1_multiq": {"s1_multiq_allowed": True},
        },
    }
    w = select_winner(cands)
    assert w["winner"] == "eng_b"


def _deterministic_mock_answers(state: Any, questions: dict[str, Any]) -> dict[str, Any]:
    st_str = json.dumps(state, sort_keys=False, ensure_ascii=False)
    out: dict[str, Any] = {}
    for qid, qspec in questions.items():
        h = int(hashlib.sha256((st_str + "|" + qid).encode("utf-8")).hexdigest()[:8], 16)
        qtype = qspec["type"]
        if qtype == "noul":
            p = 0.2 + 0.6 * ((h % 1000) / 1000.0)
            out[qid] = {"type": "noul", "noul": round(p, 6)}
        elif qtype == "choice":
            keys = list(qspec["criteria"].keys())
            ws = [1.0 + ((h >> (i * 4)) & 0xF) for i in range(len(keys))]
            s = sum(ws)
            probs = {k: w / s for k, w in zip(keys, ws)}
            best = max(probs, key=lambda k: probs[k])
            out[qid] = {"type": "choice", "choice": best, "probabilities": probs}
        elif qtype == "score":
            n = len(qspec["criteria"])
            ws = [1.0 + ((h >> (i * 4)) & 0xF) for i in range(n)]
            s = sum(ws)
            probs = {str(i): w / s for i, w in enumerate(ws)}
            exp = sum(i * (w / s) for i, w in enumerate(ws))
            out[qid] = {"type": "score", "score": exp, "probabilities": probs}
    return out


class _MockSystemOneHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        def _handle_one(item: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            st = item["state"]
            if isinstance(st, str) and count_tokens(_dummy_tokenizer(), st) > 16384:
                return 400, {"error": "context length exceeded"}
            if st == "":
                return 400, {"error": "empty string state refused by mock"}
            return 200, {"answers": _deterministic_mock_answers(st, item["questions"]), "latency_ms": 12.5}

        if isinstance(body, dict) and isinstance(body.get("requests"), list):
            items = body["requests"]
            wrap = True
        elif isinstance(body, list):
            items = body
            wrap = False
        else:
            items = None
            wrap = False

        if items is not None:
            results = []
            for item in items:
                code, res = _handle_one(item)
                if code != 200:
                    self.send_response(code)
                    self.end_headers()
                    self.wfile.write(json.dumps(res).encode("utf-8"))
                    return
                results.append(res)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            out_obj = {"results": results} if wrap else results
            self.wfile.write(json.dumps(out_obj).encode("utf-8"))
            return

        code, res = _handle_one(body)
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(res).encode("utf-8"))


def test_end_to_end_client_and_scorer_against_mock_server(tmp_path: Path) -> None:
    tok = _dummy_tokenizer()
    suite_rows = build_probe_suite(tok, seed=20261204)
    suite_path = tmp_path / "e1_probe_suite.jsonl"
    write_jsonl(suite_path, suite_rows)

    # Create 20 tiny mock smoke rows
    smoke_rows = [
        {
            "case_id": f"smoke20_{i:02d}", "section": "SMOKE20", "lang": "en", "format": "text",
            "state": f"Support ticket #{i}: double charge on card.",
            "questions": {"refund": {"type": "noul", "instructions": "Refund requested?"}},
        }
        for i in range(1, 21)
    ]
    smoke_path = tmp_path / "e1_typed_decisions_smoke20.jsonl"
    write_jsonl(smoke_path, smoke_rows)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockSystemOneHandler)
    port = server.server_address[1]
    t = Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        run_dir = tmp_path / "run_mock"
        raw_dir = run_dir / "raw"
        for meta_name in ("config.yaml", "cmd.txt", "env.txt", "seed.txt", "git_commit.txt", "model_hashes.sha256", "colab_usage.json", "stdout.log"):
            (run_dir / meta_name).parent.mkdir(parents=True, exist_ok=True)
            (run_dir / meta_name).write_text("ok\n", encoding="utf-8")

        asyncio.run(
            run_suite_against_endpoint(
                base_url=f"http://127.0.0.1:{port}",
                suite_path=suite_path,
                smoke_path=smoke_path,
                raw_dir=raw_dir,
                engine_kind="mock",
                multi_request_body=True,
                run_debias3=True,
                n_lat_short=5,
                n_lat_long=3,
                n_lat_batch=2,
                n_warmup=1,
            )
        )

        metrics = score_run(
            run_dir=run_dir,
            oracle_jsonl=raw_dir / "eval_83.jsonl",
            oracle_empty_jsonl=raw_dir / "empty_state.jsonl",
            bootstrap_resamples=500,
        )
        assert metrics["g4_reproducibility"]["passed"] is True
        assert metrics["g1_oracle_parity"]["status"] == "EXACT_MATCH"
        assert metrics["g2_noise_floor"]["passed"] is True
        assert metrics["g2_noise_floor"]["repeat"]["max_repeat_abs_diff"] == 0.0
        assert metrics["g2_noise_floor"]["batch"]["max_batch_abs_diff"] == 0.0
        assert set(metrics["e1_3_cosmetic_noise"].keys()) == {
            "en_json_key_reorder", "en_whitespace", "ru_json_key_reorder", "ru_whitespace"
        }
        assert metrics["g3_latency"]["g3_passed"] is True
        assert metrics["s1_multiq"]["s1_multiq_allowed"] is True
        assert metrics["s2_overflow"]["s2_native_refusal_verified"] is True
        assert metrics["s3_empty_state"]["s3_native_empty_supported"] is False  # mock refused ""
        assert "s7_empty_json" in metrics["s3_empty_state"]["valid_empty_markers"]
        assert metrics["e1_6_en_ru"]["n_pairs"] == 30
        assert "debias_1" in metrics["e1_6_option_order"] and "debias_3" in metrics["e1_6_option_order"]
        assert "s3_unanswerable_en" in metrics["e1_6_abstention"]
        assert "control_answerable_ru" in metrics["e1_6_abstention"]
    finally:
        server.shutdown()


def test_math_helpers() -> None:
    assert abs(logit_clipped(0.5)) < 1e-12
    assert kl_divergence({"a": 0.7, "b": 0.3}, {"a": 0.7, "b": 0.3}) == 0.0
    assert kl_divergence({"a": 0.9, "b": 0.1}, {"a": 0.1, "b": 0.9}) > 1.0
