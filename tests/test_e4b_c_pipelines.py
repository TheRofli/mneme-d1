"""CPU-only unit tests for Stage E4-A audit fixes and Stage E4-B1 / E4-B2 / E4-C pipelines.

Runs 100% locally on CPU without downloading weights, launching GPU jobs, or touching E3-Test.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from mneme_d1.experiments.serving.schema import read_jsonl, write_jsonl
from mneme_d1.experiments.writer import colab_e4a, colab_e4b1_measure, colab_e4b2_synth, colab_e4c_train
from mneme_d1.experiments.writer.colab_e4a import _run_with_stderr_log
from mneme_d1.experiments.writer.colab_e4b1_measure import (
    E4B1_THETA_CAP_LOGIT,
    E4B1_THETA_MIN_LOGIT,
    build_e4b1_attribution_config,
    measure_e4b1_splits,
)
from mneme_d1.experiments.writer.colab_e4b2_synth import (
    E4_TRAIN_MIN_REAL_PER_LANG,
    E4_TRAIN_PER_LANG,
    E4_VAL_MIN_REAL_PER_LANG,
    E4_VAL_PER_LANG,
    FILTER_PRIMARY_REPO,
    GLOSSARY_AVAILABLE,
    TEACHER_PRIMARY_REPO,
    _assert_not_eval_judge_model,
    build_canonical_training_record,
    build_eurollm_filter_messages,
    build_teacher_messages,
    check_quota_shortfall,
    compute_rejection_stats,
    parse_eurollm_verdict,
    resolve_e4b2_candidate_files,
    select_stratified_quotas,
    validate_stage1_candidate,
)
from mneme_d1.experiments.writer.colab_e4c_train import (
    choose_best_epoch,
    collate_completion_batch,
    tokenize_completion_only,
)
from mneme_d1.writer.format_v2 import SUPPORTED_LANGS, build_writer_messages_v2
from mneme_d1.writer.validator_v2 import extract_numbers, validate_writer_output_v2


# ---------------------------------------------------------------------------
# 1. Validator v2 audit fixes (German inverted compounds + unit conversions)
# ---------------------------------------------------------------------------

def test_validator_v2_german_inverted_compounds() -> None:
    nums = extract_numbers("Die Lieferzeit beträgt achtundfünfzig Tage und zweiundvierzig Stunden.")
    assert "58" in nums
    assert "42" in nums
    assert "99" not in nums

    nums2 = extract_numbers("Einundzwanzig Kunden warteten dreiunddreißig Tage, neunundneunzig Fälle.")
    assert {"21", "33", "99"}.issubset(nums2)

    wcard = {
        "question": "Soll der Antrag genehmigt werden?",
        "decision": "approve",
        "runner_up": "reject",
        "for": [{"id": "F1", "fact": "Die Verzögerung dauerte achtundfünfzig Tage."}],
        "against": [{"id": "F2", "fact": "Es liegen zweiundvierzig Rückfragen vor."}],
        "main_difference": {
            "id": "F1",
            "fact": "Die Verzögerung dauerte achtundfünfzig Tage.",
            "measured_direction": "shifted_toward_chosen",
        },
    }
    good_de = (
        "DECISION: approve\n"
        "FOR:\n"
        "- [F1] Die Verzögerung dauerte 58 Tage.\n"
        "AGAINST:\n"
        "- [F2] Es liegen 42 Rückfragen vor.\n"
        "WHY approve NOT reject:\n"
        "- [F1] Die Verzögerung dauerte 58 Tage, was die Wahl hin zu approve statt reject verschob."
    )
    res = validate_writer_output_v2(wcard, good_de, "de")
    assert res["all_passed"], res
    assert not res["extra_numbers"]


def test_validator_v2_unit_conversions_and_no_false_allow() -> None:
    # Seconds -> ms
    assert "4000" in extract_numbers("Response timeout was 4.0 s.")
    assert "4000" in extract_numbers("Задержка ответа составила 4 сек.")
    assert "1500" in extract_numbers("api.timeout_s: 1.5")
    # Milliseconds -> seconds
    assert "4" in extract_numbers("Observed latency was 4000 ms.")
    assert "1.5" in extract_numbers("latency_ms: 1500")
    assert "4" in extract_numbers("Задержка составила 4000 мс.")
    # Thousands -> *1000 and reverse
    assert "62000" in extract_numbers("budget: 62-thousand")
    assert "62000" in extract_numbers("Бюджет составляет 62 тысяч рублей.")
    assert "62000" in extract_numbers("Betrag liegt bei 62 tausend Euro.")
    assert "62000" in extract_numbers("El monto es de 62 mil dólares.")
    assert "62000" in extract_numbers("Le montant est de 62 mille euros.")
    assert "62000" in extract_numbers("预算为 62 千元。")
    assert "62" in extract_numbers("budget_usd: 62000")

    # End-to-end validator check with unit conversions
    wcard = {
        "question": "Should we escalate this incident?",
        "decision": "escalate",
        "runner_up": "monitor",
        "for": [
            {"id": "F1", "fact": "api.timeout: 4.0 s"},
            {"id": "F2", "fact": "estimated_loss: 62-thousand"},
        ],
        "against": [
            {"id": "F3", "fact": "retry_delay: 4000 ms"},
        ],
        "main_difference": {
            "id": "F1",
            "fact": "api.timeout: 4.0 s",
            "measured_direction": "shifted_toward_chosen",
        },
    }
    good_en = (
        "DECISION: escalate\n"
        "FOR:\n"
        "- [F1] The API timeout reached 4000 ms.\n"
        "- [F2] The estimated loss is 62000.\n"
        "AGAINST:\n"
        "- [F3] The retry delay is 4 seconds.\n"
        "WHY escalate NOT monitor:\n"
        "- [F1] The API timeout reached 4000 ms, shifting the choice toward escalate over monitor."
    )
    ok_res = validate_writer_output_v2(wcard, good_en, "en")
    assert ok_res["all_passed"], ok_res
    assert not ok_res["extra_numbers"]

    # Genuine extra number (99) MUST still be strictly caught!
    bad_en = good_en.replace("4000 ms.", "4000 ms and 99 retries.")
    bad_res = validate_writer_output_v2(wcard, bad_en, "en")
    assert not bad_res["all_passed"]
    assert bad_res["extra_numbers"] is True
    assert "99" not in extract_numbers("api.timeout: 4.0 s")
    assert "99" not in extract_numbers("estimated_loss: 62-thousand")
    assert "99" not in extract_numbers("retry_delay: 4000 ms")


# ---------------------------------------------------------------------------
# 2. `colab_e4a.py` stderr logging fix (DEVIATIONS.md row 15)
# ---------------------------------------------------------------------------

def test_colab_e4a_run_with_stderr_log_captures_warnings_on_rc_zero(tmp_path: Path) -> None:
    err_log = tmp_path / "phase2_stderr.log"
    script = (
        "import sys; "
        "print('child_stdout_line'); "
        "sys.stderr.write('TransformersWarning: fast path active\\n'); "
        "sys.stderr.flush()"
    )
    res = _run_with_stderr_log(
        [sys.executable, "-c", script],
        stderr_log_path=err_log,
        timeout=15,
    )
    assert res.returncode == 0
    assert "child_stdout_line" in res.stdout
    assert "TransformersWarning: fast path active" in res.stderr
    assert err_log.is_file()
    persisted = err_log.read_text(encoding="utf-8")
    assert "TransformersWarning: fast path active" in persisted
    assert "child_stdout_line" not in persisted


# ---------------------------------------------------------------------------
# 3. Stage E4-B1 concurrent measurement & `--resume` on mock HTTP server
# ---------------------------------------------------------------------------

def _mock_flide_handler(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content.decode("utf-8"))
    reqs = payload.get("requests") if isinstance(payload, dict) and "requests" in payload else [payload]
    results = []
    for item in reqs:
        state_str = json.dumps(item["state"], ensure_ascii=False)
        q_out = {}
        for qid, qspec in item["questions"].items():
            # Deterministic signal from two planted keywords
            score = 0.0
            if "critical_failure" in state_str:
                score += 1.6
            if "verified_backup" in state_str:
                score -= 0.7
            if qspec["type"] == "choice":
                opts = list(qspec["criteria"].keys())
                # Softmax-like positive weights
                p0 = 1.0 / (1.0 + pow(2.718281828, -score))
                rem = 1.0 - p0
                probs = {opts[0]: p0}
                for opt in opts[1:]:
                    probs[opt] = rem / max(1, len(opts) - 1)
                best = max(probs.items(), key=lambda kv: kv[1])[0]
                q_out[qid] = {"choice": best, "probabilities": probs, "confidence": probs[best]}
            else:
                p_yes = 1.0 / (1.0 + pow(2.718281828, -score))
                q_out[qid] = {"noul": p_yes, "confidence": abs(2 * p_yes - 1)}
        results.append({"answers": q_out})
    if isinstance(payload, dict) and "requests" in payload:
        return httpx.Response(200, json={"results": results})
    return httpx.Response(200, json=results[0])


def test_e4b1_measure_concurrent_schema_and_resume(tmp_path: Path) -> None:
    cfg = build_e4b1_attribution_config("ru")
    assert cfg.selection_rule == "relative_bg_cap"
    assert cfg.theta_min_logit == E4B1_THETA_MIN_LOGIT
    assert cfg.theta_cap_logit == E4B1_THETA_CAP_LOGIT
    assert cfg.completeness_version == "v3"
    assert cfg.check_format_stability is True
    assert cfg.auto_debias_multichoice is True
    assert cfg.method == "delete"

    inputs_dir = tmp_path / "inputs"
    run_dir = tmp_path / "run_e4b1"
    cases = []
    for i in range(4):
        cases.append(
            {
                "case_id": f"real_eval_{i:03d}",
                "split": "eval",
                "source_kind": "real_elephant1",
                "lang": "en" if i % 2 == 0 else "ru",
                "domain": "fleet_maintenance" if i < 2 else "loan_underwriting",
                "format": "json",
                "template_id": f"tpl_{i}",
                "primary_qid": "q_dec",
                "state": {
                    "alert.status": "critical_failure",
                    "backup.state": "verified_backup",
                    "region.code": f"R{i}",
                },
                "questions": {
                    "q_dec": {
                        "type": "choice",
                        "instructions": "Select maintenance action.",
                        "criteria": {"dispatch": "Dispatch", "monitor": "Monitor", "defer": "Defer"},
                    }
                },
            }
        )
    write_jsonl(inputs_dir / "real_inputs_eval.jsonl", cases)

    transport = httpx.MockTransport(_mock_flide_handler)
    summary1 = asyncio.run(
        measure_e4b1_splits(
            base_url="http://mock-flide",
            inputs_dir=inputs_dir,
            run_dir=run_dir,
            splits=("eval",),
            concurrency=4,
            resume=False,
            transport=transport,
        )
    )
    assert summary1["total_newly_measured_ok"] == 4
    assert summary1["total_newly_failed"] == 0

    rows = read_jsonl(run_dir / "raw" / "real_eval.jsonl")
    assert len(rows) == 4
    by_id = {r["card_id"]: r for r in rows}
    assert by_id["real_eval_000"]["source_kind"] == "real_elephant1"
    assert by_id["real_eval_000"]["is_new_eval_domain"] is True
    assert by_id["real_eval_002"]["is_new_eval_domain"] is False
    assert by_id["real_eval_000"]["has_reversed_sign"] is False
    assert by_id["real_eval_000"]["effective_debias"] == 3
    # Verify writer_card stripped attribution deltas & NOTE flags
    wc_str = json.dumps(by_id["real_eval_000"]["writer_card"])
    assert "delta_logit" not in wc_str
    assert "coverage_status" not in wc_str
    assert by_id["real_eval_000"]["measured_card"]["format_stability"] is not None

    # Now append 2 more cases and run with `--resume` -> should skip 4 and measure only 2!
    for i in range(4, 6):
        c_new = dict(cases[0])
        c_new["case_id"] = f"real_eval_{i:03d}"
        cases.append(c_new)
    write_jsonl(inputs_dir / "real_inputs_eval.jsonl", cases)

    summary2 = asyncio.run(
        measure_e4b1_splits(
            base_url="http://mock-flide",
            inputs_dir=inputs_dir,
            run_dir=run_dir,
            splits=("eval",),
            concurrency=2,
            resume=True,
            transport=transport,
        )
    )
    assert summary2["total_resumed_skipped"] == 4
    assert summary2["total_newly_measured_ok"] == 2
    rows2 = read_jsonl(run_dir / "raw" / "real_eval.jsonl")
    assert len(rows2) == 6
    assert len({r["card_id"] for r in rows2}) == 6


def test_e4b1_rejects_quarantined_e3_test_domain(tmp_path: Path) -> None:
    inputs_dir = tmp_path / "inputs"
    write_jsonl(
        inputs_dir / "real_inputs_train.jsonl",
        [
            {
                "case_id": "bad_01",
                "split": "train",
                "lang": "en",
                "domain": "insurance_claim",
                "primary_qid": "q1",
                "state": {"a": 1},
                "questions": {"q1": {"type": "noul", "instructions": "Approve?"}},
            }
        ],
    )
    with pytest.raises(RuntimeError, match="QUARANTINE VIOLATION"):
        asyncio.run(
            measure_e4b1_splits(
                base_url="http://mock-flide",
                inputs_dir=inputs_dir,
                run_dir=tmp_path / "run",
                splits=("train",),
                transport=httpx.MockTransport(_mock_flide_handler),
            )
        )


# ---------------------------------------------------------------------------
# 4. Stage E4-B2 EuroLLM JSON parser, anti-circularity, quotas (7200/600), stats
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw_text", "exp_verdict", "exp_issue", "exp_parse_ok"),
    [
        (
            '{"verdict": "PASS", "issue_type": "none", "reason": "All bullets faithful."}',
            "PASS",
            "none",
            True,
        ),
        (
            '```json\n{"verdict": "REJECT", "issue_type": "causal_speculation_why", "reason": "Invented policy rule in WHY"}\n```',
            "REJECT",
            "causal_speculation_why",
            True,
        ),
        (
            'Here is my audit:\n{"verdict": "PASS", "issue_type": "none", "reason": "Clean"}\nDone.',
            "PASS",
            "none",
            True,
        ),
        (
            '<think>checking bullets</think>\n{"verdict": "REJECT", "issue_type": "terminology", "reason": "Wrong RU term"}',
            "REJECT",
            "terminology",
            True,
        ),
        # Contradictory PASS with defect issue_type -> conservative REJECT
        (
            '{"verdict": "PASS", "issue_type": "added", "reason": "minor added reason"}',
            "REJECT",
            "added",
            True,
        ),
        # Garbage / malformed / truncated / empty / unknown verdict -> conservative REJECT!
        ("Looks good to me! PASS.", "REJECT", "invalid_json", False),
        ('{"verdict": "PASS", "reason": ', "REJECT", "invalid_json", False),
        ("", "REJECT", "invalid_json", False),
        ('{"verdict": "MAYBE", "issue_type": "none"}', "REJECT", "invalid_json", False),
    ],
)
def test_eurollm_verdict_parser_handles_fences_prose_and_conservative_reject(
    raw_text: str,
    exp_verdict: str,
    exp_issue: str,
    exp_parse_ok: bool,
) -> None:
    parsed = parse_eurollm_verdict(raw_text)
    assert parsed["verdict"] == exp_verdict
    assert parsed["issue_type"] == exp_issue
    assert parsed["parse_ok"] is exp_parse_ok


def test_e4b2_circularity_ban_and_canonical_prompt_hygiene() -> None:
    # Allowed teacher & 3rd filter
    _assert_not_eval_judge_model(TEACHER_PRIMARY_REPO, "teacher")
    _assert_not_eval_judge_model(FILTER_PRIMARY_REPO, "filter")

    # Forbidden Eval judges MUST fail fast
    with pytest.raises(RuntimeError, match="CIRCULARITY VIOLATION"):
        _assert_not_eval_judge_model("openai/gpt-oss-120b", "filter")
    with pytest.raises(RuntimeError, match="CIRCULARITY VIOLATION"):
        _assert_not_eval_judge_model("mistralai/Mistral-Small-3.2-24B-Instruct-2506", "filter")

    wcard = {
        "question": "Approve request?",
        "decision": "approve",
        "runner_up": "reject",
        "for": [{"id": "F1", "fact": "debt_ratio: 0.3"}],
        "against": [],
        "main_difference": {
            "id": "F1",
            "fact": "debt_ratio: 0.3",
            "measured_direction": "shifted_toward_chosen",
        },
    }
    t_msgs = build_teacher_messages(
        wcard,
        "ru",
        glossary_hints=["debt_ratio -> коэффициент долговой нагрузки"],
        retry_feedback="raw_field_key_copied(1)",
    )
    assert "коэффициент долговой нагрузки" in t_msgs[1]["content"]
    assert "Correction notice" in t_msgs[1]["content"]

    f_msgs = build_eurollm_filter_messages(wcard, "DECISION: approve", "ru")
    assert "causal_speculation_why" in f_msgs[1]["content"]

    # Canonical training record MUST NOT contain teacher glossary hints or retry feedback!
    canon = build_canonical_training_record(
        {"card_id": "c1", "split": "train", "source_kind": "real_elephant1", "lang": "ru", "writer_card": wcard},
        "DECISION: approve\nFOR:\n- [F1] Долговая нагрузка 0,3.\nAGAINST:\n- NONE\nWHY approve NOT reject:\n- [F1] Долговая нагрузка 0,3 — сдвиг к approve.",
        teacher_model=TEACHER_PRIMARY_REPO,
        teacher_rev="rev1",
        filter_model=FILTER_PRIMARY_REPO,
        filter_rev="rev2",
        filter_verdict={"verdict": "PASS", "issue_type": "none", "reason": "ok", "parse_ok": True},
        teacher_attempt=2,
    )
    assert canon["messages"] == build_writer_messages_v2(wcard, "ru")
    assert "Correction notice" not in canon["messages"][1]["content"]
    assert "Domain terminology guide" not in canon["messages"][1]["content"]


def test_e4b2_stage1_glossary_integration_and_candidate_file_resolution(tmp_path: Path) -> None:
    if GLOSSARY_AVAILABLE:
        wcard = {
            "question": "Approve refund?",
            "decision": "reject",
            "runner_up": "approve",
            "for": [{"id": "F1", "fact": "order.final_sale: true"}],
            "against": [],
            "main_difference": {
                "id": "F1",
                "fact": "order.final_sale: true",
                "measured_direction": "shifted_toward_chosen",
            },
        }
        bad_calque = (
            "DECISION: reject\n"
            "FOR:\n"
            "- [F1] Товар относится к финальной распродаже.\n"
            "AGAINST:\n"
            "- NONE\n"
            "WHY reject NOT approve:\n"
            "- [F1] Товар относится к финальной распродаже, что сдвинуло выбор к reject."
        )
        good_ru = (
            "DECISION: reject\n"
            "FOR:\n"
            "- [F1] Товар продан без права возврата.\n"
            "AGAINST:\n"
            "- NONE\n"
            "WHY reject NOT approve:\n"
            "- [F1] Товар продан без права возврата — этот факт сдвинул выбор в пользу reject, а не approve."
        )
        res_bad = validate_stage1_candidate(wcard, bad_calque, "ru")
        assert res_bad["passed"] is False
        assert "glossary_violation" in res_bad["reason"]
        res_good = validate_stage1_candidate(wcard, good_ru, "ru")
        assert res_good["passed"] is True, res_good

    # Verify build_e4_data staging layout + E4-B1 real_dir auto-resolution
    staging = tmp_path / "e4_staging"
    real_dir = tmp_path / "e4b1_raw"
    staging.mkdir()
    real_dir.mkdir()
    for name in ("reused_real_train.jsonl", "proc_train_candidates.jsonl", "proc_val_candidates.jsonl"):
        (staging / name).write_text("{}\n", encoding="utf-8")
    for name in ("real_train.jsonl", "real_val.jsonl"):
        (real_dir / name).write_text("{}\n", encoding="utf-8")
    tr_files, va_files = resolve_e4b2_candidate_files(staging, real_dir)
    assert [p.name for p in tr_files] == [
        "real_train.jsonl",
        "reused_real_train.jsonl",
        "proc_train_candidates.jsonl",
    ]
    assert [p.name for p in va_files] == ["real_val.jsonl", "proc_val_candidates.jsonl"]


def test_e4b2_stratified_quotas_7200_600_and_rejection_stats() -> None:
    dummy_wcard = {
        "question": "Approve?",
        "decision": "approve",
        "runner_up": "reject",
        "for": [{"id": "F1", "fact": "days_late: 5"}],
        "against": [],
        "main_difference": {"id": "F1", "fact": "days_late: 5", "measured_direction": "shifted_toward_chosen"},
    }
    accepted: list[dict[str, Any]] = []
    stage1_rej: list[dict[str, Any]] = []
    stage2_rej: list[dict[str, Any]] = []

    # Build surplus candidates for all 6 languages:
    # Train: 430 real + 840 procedural per lang (need exact 1200/lang with >=400 real -> 7200 total)
    # Val:   45 real + 70 procedural per lang (need exact 100/lang with >=40 real -> 600 total)
    for lang in SUPPORTED_LANGS:
        for i in range(430):
            accepted.append(
                {
                    "card_id": f"tr_real_{lang}_{i:04d}",
                    "split": "train",
                    "source_kind": "real_elephant1",
                    "lang": lang,
                    "writer_card": dummy_wcard,
                    "completion": "DECISION: approve",
                }
            )
        for i in range(840):
            accepted.append(
                {
                    "card_id": f"tr_proc_{lang}_{i:04d}",
                    "split": "train",
                    "source_kind": "procedural",
                    "lang": lang,
                    "writer_card": dummy_wcard,
                    "completion": "DECISION: approve",
                }
            )
        for i in range(45):
            accepted.append(
                {
                    "card_id": f"va_real_{lang}_{i:04d}",
                    "split": "val",
                    "source_kind": "real_elephant1",
                    "lang": lang,
                    "writer_card": dummy_wcard,
                    "completion": "DECISION: approve",
                }
            )
        for i in range(70):
            accepted.append(
                {
                    "card_id": f"va_proc_{lang}_{i:04d}",
                    "split": "val",
                    "source_kind": "procedural",
                    "lang": lang,
                    "writer_card": dummy_wcard,
                    "completion": "DECISION: approve",
                }
            )
        # Add known Stage 1 & Stage 2 rejections per language
        for i in range(10):
            stage1_rej.append(
                {
                    "card_id": f"rej1_{lang}_{i:02d}",
                    "split": "train",
                    "source_kind": "real_elephant1" if i < 4 else "procedural",
                    "lang": lang,
                    "reject_stage": "stage1_code",
                }
            )
        for i in range(15):
            stage2_rej.append(
                {
                    "card_id": f"rej2_{lang}_{i:02d}",
                    "split": "train",
                    "source_kind": "real_elephant1" if i < 5 else "procedural",
                    "lang": lang,
                    "reject_stage": "stage2_eurollm",
                    "filter_verdict": {
                        "verdict": "REJECT",
                        "issue_type": "causal_speculation_why" if i < 10 else "terminology",
                    },
                }
            )

    chk = check_quota_shortfall(accepted)
    assert chk["satisfied"] is True

    train_sel, val_sel = select_stratified_quotas(accepted, seed=20261205)
    assert len(train_sel) == 6 * E4_TRAIN_PER_LANG == 7200
    assert len(val_sel) == 6 * E4_VAL_PER_LANG == 600
    assert len({r["card_id"] for r in train_sel}) == 7200
    assert len({r["card_id"] for r in val_sel}) == 600

    for lang in SUPPORTED_LANGS:
        tr_l = [r for r in train_sel if r["lang"] == lang]
        va_l = [r for r in val_sel if r["lang"] == lang]
        assert len(tr_l) == E4_TRAIN_PER_LANG
        assert sum(1 for r in tr_l if r["source_kind"] == "real_elephant1") >= E4_TRAIN_MIN_REAL_PER_LANG
        assert len(va_l) == E4_VAL_PER_LANG
        assert sum(1 for r in va_l if r["source_kind"] == "real_elephant1") >= E4_VAL_MIN_REAL_PER_LANG

    stats = compute_rejection_stats(
        stage1_rejected=stage1_rej,
        stage2_passed=accepted,
        stage2_rejected=stage2_rej,
        train_final=train_sel,
        val_final=val_sel,
    )
    assert stats["by_stage"] == {"stage1_code": 60, "stage2_eurollm": 90}
    assert stats["stage2_issue_types"] == {"causal_speculation_why": 60, "terminology": 30}
    assert stats["overall"]["stage1_rejected"] == 60
    assert stats["overall"]["stage2_rejected"] == 90
    assert stats["overall"]["overall_accepted"] == len(accepted)
    assert stats["final_selected"]["train"]["total"] == 7200
    assert stats["final_selected"]["train"]["real_count"] == 2400
    assert stats["final_selected"]["val"]["total"] == 600
    assert stats["final_selected"]["val"]["real_count"] == 240
    assert set(stats["by_lang"].keys()) == set(SUPPORTED_LANGS)
    assert set(stats["by_source_kind"].keys()) == {"real", "procedural"}

    # Shortfall MUST raise ValueError (drop EN real train cards below 400)
    short_accepted = [
        r for r in accepted if not (r["split"] == "train" and r["lang"] == "en" and r["source_kind"] == "real_elephant1")
    ]
    assert check_quota_shortfall(short_accepted)["satisfied"] is False
    with pytest.raises(ValueError, match="Insufficient Stage-2 accepted candidates"):
        select_stratified_quotas(short_accepted)


# ---------------------------------------------------------------------------
# 5. Stage E4-C `tokenize_completion_only()` + `choose_best_epoch()`
# ---------------------------------------------------------------------------

class _MockQwen35Tokenizer:
    """Minimal deterministic whitespace tokenizer mimicking Qwen3.5 chat template + `<|im_end|>`."""

    eos_token = "<|im_end|>"
    eos_token_id = 151645
    pad_token_id = 151643

    def __init__(self) -> None:
        self.seen_template_kwargs: list[dict[str, Any]] = []
        self._vocab: dict[str, int] = {
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "<think>": 151667,
            "</think>": 151668,
        }
        self._next_id = 10

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        self.seen_template_kwargs.append(
            {"add_generation_prompt": add_generation_prompt, "enable_thinking": enable_thinking}
        )
        parts = []
        for m in messages:
            parts.append(f"<|im_start|> {m['role']} {m['content']} <|im_end|>")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|> assistant <think>")
            else:
                parts.append("<|im_start|> assistant <think> </think>")
        return " ".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        ids: list[int] = []
        for tok in text.split():
            if tok not in self._vocab:
                self._vocab[tok] = self._next_id
                self._next_id += 1
            ids.append(self._vocab[tok])
        return ids


def test_e4c_tokenize_completion_only_exact_prefix_mask_and_eos() -> None:
    tok = _MockQwen35Tokenizer()
    msgs = [
        {"role": "system", "content": "Write faithful explanations."},
        {"role": "user", "content": "Card: approve because F1."},
    ]
    completion = "DECISION: approve\nFOR:\n- [F1] Confirmed."

    ex = tokenize_completion_only(tok, msgs, completion, max_length=512)

    # Verify enable_thinking=False and add_generation_prompt=True were passed
    assert tok.seen_template_kwargs[-1] == {"add_generation_prompt": True, "enable_thinking": False}

    prompt_len = ex["prompt_len"]
    input_ids = ex["input_ids"]
    labels = ex["labels"]
    mask = ex["attention_mask"]

    assert prompt_len > 0
    assert len(input_ids) == len(labels) == len(mask)
    assert all(x == 1 for x in mask)
    # Prompt prefix MUST be strictly masked with -100
    assert labels[:prompt_len] == [-100] * prompt_len
    # Completion tokens + EOS MUST be unmasked and match input_ids 1-to-1
    assert labels[prompt_len:] == input_ids[prompt_len:]
    assert all(x != -100 for x in labels[prompt_len:])
    # Final token MUST be <|im_end|> EOS token
    assert input_ids[-1] == tok.eos_token_id
    assert labels[-1] == tok.eos_token_id
    assert ex["completion_len"] == len(input_ids) - prompt_len
    assert ex["truncated"] is False

    # Verify batch collation pads labels with -100 and mask with 0
    ex_short = tokenize_completion_only(tok, msgs, "DECISION: approve", max_length=512)
    batch = collate_completion_batch([ex, ex_short], pad_token_id=tok.pad_token_id)
    assert len(batch["input_ids"][0]) == len(batch["input_ids"][1])
    pad_n = len(ex["input_ids"]) - len(ex_short["input_ids"])
    assert pad_n > 0
    assert batch["input_ids"][1][-pad_n:] == [tok.pad_token_id] * pad_n
    assert batch["attention_mask"][1][-pad_n:] == [0] * pad_n
    assert batch["labels"][1][-pad_n:] == [-100] * pad_n


def test_e4c_choose_best_epoch_protocol_rule() -> None:
    # Rule 1: among epochs with val_validator_v2 >= 0.98, choose min val_loss
    hist1 = [
        {"epoch": 1, "val_loss": 0.42, "val_validator_v2_pass_rate": 0.965},
        {"epoch": 2, "val_loss": 0.28, "val_validator_v2_pass_rate": 0.985},
        {"epoch": 3, "val_loss": 0.31, "val_validator_v2_pass_rate": 0.992},
    ]
    assert choose_best_epoch(hist1)["epoch"] == 2

    # Rule 2: if none reaches 0.98, choose best by (val_validator_v2_pass_rate, -val_loss)
    hist2 = [
        {"epoch": 1, "val_loss": 0.35, "val_validator_v2_pass_rate": 0.940},
        {"epoch": 2, "val_loss": 0.29, "val_validator_v2_pass_rate": 0.972},
        {"epoch": 3, "val_loss": 0.25, "val_validator_v2_pass_rate": 0.972},
    ]
    assert choose_best_epoch(hist2)["epoch"] == 3


# ---------------------------------------------------------------------------
# 6. `E3-Test` quarantine check across ALL Stage E4 Colab modules
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mod",
    [colab_e4a, colab_e4b1_measure, colab_e4b2_synth, colab_e4c_train],
)
@pytest.mark.parametrize(
    "bad_name",
    ["test.jsonl", "tabular_test.jsonl", "test_gt_elephant1.jsonl"],
)
def test_quarantine_guard_present_across_all_e4_colab_modules(
    tmp_path: Path,
    mod: Any,
    bad_name: str,
) -> None:
    guard = mod._assert_no_quarantined_test_files
    safe_dir = tmp_path / "safe"
    safe_dir.mkdir(exist_ok=True)
    (safe_dir / "train.jsonl").write_text("{}\n", encoding="utf-8")
    guard(safe_dir)

    bad_dir = tmp_path / f"bad_{mod.__name__.split('.')[-1]}_{bad_name}"
    (bad_dir / "nested").mkdir(parents=True)
    (bad_dir / "nested" / bad_name).write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="QUARANTINE VIOLATION"):
        guard(bad_dir)
