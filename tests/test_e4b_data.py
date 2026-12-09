"""Unit & anti-leakage tests for Stage Э4-B glossary, data generator, and split verifier.

All temporary outputs are written strictly into pytest `tmp_path` — NEVER `data/frozen/`.
Quarantined `E3-Test` files are NEVER opened or read.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from mneme_d1.experiments.writer.build_e4_data import (
    DOMAIN_SPECS,
    E4_REAL_VAL_SEED,
    build_e4_staging_suite,
    build_real_inputs_split,
)
from mneme_d1.experiments.writer.verify_e4_splits import (
    E3_TEST_QUARANTINE_DOMAINS,
    E4_EVAL_DEV_DOMAINS,
    E4_EVAL_DOMAINS,
    E4_EVAL_NEW_DOMAINS,
    E4_TRAIN_DOMAINS,
    freeze_e4_eval,
    read_jsonl,
    sha256_file,
    verify_e4_splits,
    verify_staging_dir,
    write_jsonl,
)
from mneme_d1.measure.fragments import fragment_state
from mneme_d1.writer.format_v2 import SUPPORTED_LANGS, build_writer_card_v2
from mneme_d1.writer.glossary import (
    FORBIDDEN_HELD_OUT_GLOSSARY_TERMS,
    GLOSSARY_ENTRIES,
    check_glossary_compliance,
    get_glossary_hints_for_card,
)
from mneme_d1.writer.renderer import render_note_lines


@pytest.fixture(scope="module")
def e4_staging(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    out_dir = tmp_path_factory.mktemp("e4_staging")
    res = build_e4_staging_suite(out_dir)
    return out_dir, res


# ---------------------------------------------------------------------------
# 1. Glossary tests (anti-overfitting + P4b/P6 mistranslation detection)
# ---------------------------------------------------------------------------

def test_glossary_zero_held_out_and_quarantine_terms() -> None:
    """Glossary must NEVER contain terms specific to patent_screening, fleet_maintenance, or E3-Test."""
    all_keys_and_aliases: set[str] = set()
    for term, entry in GLOSSARY_ENTRIES.items():
        all_keys_and_aliases.add(term.lower())
        for al in entry.aliases:
            all_keys_and_aliases.add(al.lower())

    overlap = all_keys_and_aliases & FORBIDDEN_HELD_OUT_GLOSSARY_TERMS
    assert not overlap, f"Forbidden held-out/quarantine glossary terms found: {overlap}"

    # Verify zero glossary hints fire on synthetic patent_screening / fleet_maintenance JSON fields
    held_out_card = {
        "decision": "deep_prior_art_search",
        "runner_up": "fast_grant_track",
        "for": [
            {"id": "F1", "fact": "patent.cpc_overlap_ratio: 0.87"},
            {"id": "F2", "fact": "patent.prior_art_hits: 0"},
            {"id": "F3", "fact": "vehicle.brake_pad_mm: 1.8"},
            {"id": "F4", "fact": "vehicle.tire_tread_below_limit: true"},
        ],
        "against": [
            {"id": "F5", "fact": "vehicle.active_fault_codes: 0"},
        ],
        "main_difference": {
            "id": "F1",
            "fact": "patent.cpc_overlap_ratio: 0.87",
            "measured_direction": "shifted_toward_chosen",
        },
    }
    for lang in SUPPORTED_LANGS:
        assert get_glossary_hints_for_card(held_out_card, lang) == []


def test_glossary_hints_for_card_all_6_languages() -> None:
    card = {
        "decision": "refuse_refund",
        "runner_up": "credit_voucher",
        "for": [
            {"id": "F1", "fact": "order.final_sale: true"},
            {"id": "F2", "fact": "order.chargeback_count: 2"},
        ],
        "against": [
            {"id": "F3", "fact": "income.verified_by_payslip: true"},
        ],
        "main_difference": {
            "id": "F1",
            "fact": "order.final_sale: true",
            "measured_direction": "shifted_toward_chosen",
        },
    }
    for lang in SUPPORTED_LANGS:
        hints = get_glossary_hints_for_card(card, lang)
        joined = "\n".join(hints)
        assert "final_sale ->" in joined
        assert "chargeback ->" in joined
        assert "payslip ->" in joined
        assert len(hints) == 3

    ru_hints = "\n".join(get_glossary_hints_for_card(card, "ru"))
    assert "невозвратный товар" in ru_hints
    assert "расчётный лист" in ru_hints


def test_glossary_compliance_catches_documented_p4b_p6_errors() -> None:
    # 1. `final_sale` -> "финальная распродажа" (P4b/P6 bug)
    card_fs = {
        "decision": "refuse_refund",
        "runner_up": "credit_voucher",
        "for": [{"id": "F1", "fact": "order.final_sale: true"}],
        "against": [],
        "main_difference": {"id": "F1", "fact": "order.final_sale: true"},
    }
    bad_fs = (
        "DECISION: refuse_refund\nFOR:\n- [F1] Товар был финальной распродажей.\n"
        "AGAINST:\n- NONE\nWHY refuse_refund NOT credit_voucher:\n"
        "- [F1] Финальная распродажа сдвинула выбор в пользу refuse_refund."
    )
    res_bad_fs = check_glossary_compliance(card_fs, bad_fs, "ru")
    assert not res_bad_fs["compliant"]
    assert any(v["term"] == "final_sale" for v in res_bad_fs["violations"])

    good_fs = (
        "DECISION: refuse_refund\nFOR:\n- [F1] Позиция продавалась как товар без права возврата.\n"
        "AGAINST:\n- NONE\nWHY refuse_refund NOT credit_voucher:\n"
        "- [F1] Товар без права возврата сдвинул выбор в пользу refuse_refund."
    )
    res_good_fs = check_glossary_compliance(card_fs, good_fs, "ru")
    assert res_good_fs["compliant"] and res_good_fs["n_violations"] == 0

    # 2. `payslip` -> "платёжный slip" (P6 §4.2 bug)
    card_ps = {
        "decision": "pay_full",
        "runner_up": "finance_review",
        "for": [{"id": "F1", "fact": "expense.verified_by_payslip: true"}],
        "against": [],
        "main_difference": {"id": "F1", "fact": "expense.verified_by_payslip: true"},
    }
    bad_ps = (
        "DECISION: pay_full\nFOR:\n- [F1] Доход подтверждён через платёжный slip.\n"
        "AGAINST:\n- NONE\nWHY pay_full NOT finance_review:\n- [F1] Платёжный slip сдвинул выбор."
    )
    res_bad_ps = check_glossary_compliance(card_ps, bad_ps, "ru")
    assert not res_bad_ps["compliant"]
    assert any(v["term"] == "payslip" for v in res_bad_ps["violations"])

    # 3. `strikes` -> "0 строк" + `chargeback` untranslated + trailing `: false`
    card_mix = {
        "decision": "grant_direct",
        "runner_up": "deny_access",
        "for": [
            {"id": "F1", "fact": "access.prior_strikes: 0"},
            {"id": "F2", "fact": "order.chargeback_count: 2"},
        ],
        "against": [],
        "main_difference": {"id": "F1", "fact": "access.prior_strikes: 0"},
    }
    bad_mix = (
        "DECISION: grant_direct\nFOR:\n"
        "- [F1] У автора 0 строк.\n"
        "- [F2] У клиента 2 chargeback: false\n"
        "AGAINST:\n- NONE\nWHY grant_direct NOT deny_access:\n- [F1] У автора 0 строк."
    )
    res_bad_mix = check_glossary_compliance(card_mix, bad_mix, "ru")
    viol_terms = {v["term"] for v in res_bad_mix["violations"]}
    assert {"strikes", "chargeback", "trailing_boolean_artifact"} <= viol_terms

    # 4. `payment_to_income` inverted phrasing (P6 §4.2 bug)
    card_pti = {
        "decision": "finance_review",
        "runner_up": "pay_full",
        "for": [{"id": "F1", "fact": "expense.payment_to_income: 0.72"}],
        "against": [],
        "main_difference": None,
    }
    bad_pti = (
        "DECISION: finance_review\nFOR:\n- [F1] Доход на погашение долга составляет 0,72.\n"
        "AGAINST:\n- NONE\nWHY finance_review NOT pay_full:\n- NONE"
    )
    assert not check_glossary_compliance(card_pti, bad_pti, "ru")["compliant"]


def test_glossary_iter3_minimal_literal_no_over_elaboration() -> None:
    """ADR-037: verify none of the 6 Iter-2 over-elaborate phrases remain in canonical glossary values."""
    forbidden_elaborations = (
        "sensitivity warning",
        "accredited",
        "and ready",
        "выручки",
        "скоординированных жалоб",
        "натуралистичный",
        "血腥",
        "drastische",
        "média reconnu",
        "medio acreditado",
        "Umsatzkonzentration",
        "sano y listo",
        "signalements coordonnés",
        "reportes coordinados",
    )
    for term, entry in GLOSSARY_ENTRIES.items():
        for lang, canon in entry.canonical.items():
            low = canon.lower()
            for bad in forbidden_elaborations:
                assert bad.lower() not in low, f"Over-elaborate phrase {bad!r} found in {term}.{lang}={canon!r}"

    # Verify literal RU/EN phrasings pass while old over-elaborations & double negatives fail
    card_ugm = {
        "decision": "remove_account",
        "runner_up": "keep_published",
        "for": [{"id": "F1", "fact": "post.untagged_graphic_media: true"}],
        "against": [],
        "main_difference": {"id": "F1", "fact": "post.untagged_graphic_media: true"},
    }
    good_en = "DECISION: remove_account\nFOR:\n- [F1] The post contains untagged graphic media.\nAGAINST:\n- NONE\nWHY remove_account NOT keep_published:\n- [F1] The post contains untagged graphic media."
    bad_en = "DECISION: remove_account\nFOR:\n- [F1] The post contains untagged graphic media without a sensitivity warning.\nAGAINST:\n- NONE\nWHY remove_account NOT keep_published:\n- [F1] The post contains untagged graphic media."
    assert check_glossary_compliance(card_ugm, good_en, "en")["compliant"]
    assert not check_glossary_compliance(card_ugm, bad_en, "en")["compliant"]

    card_br = {
        "decision": "trust_safety_queue",
        "runner_up": "keep_published",
        "for": [{"id": "F1", "fact": "post.brigade_ratio: 0.58"}],
        "against": [],
        "main_difference": {"id": "F1", "fact": "post.brigade_ratio: 0.58"},
    }
    good_ru_br = "DECISION: trust_safety_queue\nFOR:\n- [F1] Коэффициент бригадинга составляет 0,58.\nAGAINST:\n- NONE\nWHY trust_safety_queue NOT keep_published:\n- [F1] Коэффициент бригадинга составляет 0,58."
    bad_ru_br = "DECISION: trust_safety_queue\nFOR:\n- [F1] Коэффициент бригады составляет 0,58.\nAGAINST:\n- NONE\nWHY trust_safety_queue NOT keep_published:\n- [F1] Коэффициент бригады составляет 0,58."
    assert check_glossary_compliance(card_br, good_ru_br, "ru")["compliant"]
    assert not check_glossary_compliance(card_br, bad_ru_br, "ru")["compliant"]



# ---------------------------------------------------------------------------
# 2. Full Stage E4-B generator counts, domains, stratification & zero-leak checks
# ---------------------------------------------------------------------------

def test_build_e4_staging_exact_counts_domains_and_zero_leaks(
    e4_staging: tuple[Path, dict[str, Any]],
) -> None:
    out_dir, res = e4_staging

    # Exact file counts matching protocol §3.1 + prompt specification
    assert res["counts"] == {
        "proc_eval.jsonl": 4200,
        "proc_train_candidates.jsonl": 5520,
        "proc_val_candidates.jsonl": 420,
        "real_inputs_eval.jsonl": 1440,
        "real_inputs_train.jsonl": 2280,
        "real_inputs_val.jsonl": 264,
        "reused_real_eval.jsonl": 360,
        "reused_real_train.jsonl": 240,
    }

    # Verify manifest.sha256 matches every written file
    manifest_lines = (out_dir / "manifest.sha256").read_text(encoding="utf-8").strip().splitlines()
    assert len(manifest_lines) == 9  # 8 JSONL + staging_summary.json
    for line in manifest_lines:
        digest, fname = line.split("  ")
        assert sha256_file(out_dir / fname) == digest

    # Full E4-G0 anti-leakage verification
    ver = verify_staging_dir(out_dir)
    assert ver["passed"], f"Anti-leakage check failed: {ver['errors']}"
    assert all(ver["checks"].values())
    assert ver["span_overlaps"] == {"train_vs_val": 0, "train_vs_eval": 0, "val_vs_eval": 0}

    # Exact Eval balance: 6 x 1,000 = 6,000, 30.0% real, 1,200/domain (3 Dev + 2 New)
    ev_st = ver["stats"]["eval"]
    assert ev_st["total"] == 6000
    assert ev_st["real_count"] == 1800
    assert ev_st["real_share"] == pytest.approx(0.30, abs=1e-4)
    assert ev_st["by_lang"] == {lg: 1000 for lg in SUPPORTED_LANGS}
    assert ev_st["eval_dev_domains_count"] == 3600
    assert ev_st["eval_new_domains_count"] == 2400
    assert ev_st["by_domain"] == {d: 1200 for d in E4_EVAL_DOMAINS}

    # Train real share >= 30% & all 10 Train domains present
    tr_st = ver["stats"]["train"]
    assert tr_st["real_count"] == 2520
    assert tr_st["real_share"] >= 0.30
    assert set(tr_st["by_domain"].keys()) == set(E4_TRAIN_DOMAINS)

    # Check real_inputs_eval exact per-domain counts: 360 patent + 360 fleet + 240 x 3 dev = 1,440
    re_rows = read_jsonl(out_dir / "real_inputs_eval.jsonl")
    assert Counter(r["domain"] for r in re_rows) == {
        "patent_screening": 360,
        "fleet_maintenance": 360,
        "loan_underwriting": 240,
        "content_moderation": 240,
        "incident_response": 240,
    }


def test_real_inputs_fragment_bounds_and_system_one_wire_format(
    e4_staging: tuple[Path, dict[str, Any]],
) -> None:
    out_dir, _ = e4_staging
    all_opts_train: set[str] = set()
    all_opts_eval: set[str] = set()

    for fname in ("real_inputs_train.jsonl", "real_inputs_val.jsonl", "real_inputs_eval.jsonl"):
        rows = read_jsonl(out_dir / fname)
        for r in rows:
            assert "instructions" not in r
            assert r["lang"] in SUPPORTED_LANGS
            assert r["format"] in ("json", "text", "mixed")
            qid = r["primary_qid"]
            q = r["questions"][qid]
            assert q["type"] == "choice" and len(q["criteria"]) == 4
            frags = fragment_state(r["state"], lang=r["lang"])
            assert 6 <= len(frags) <= 9, f"{r['case_id']}: expected 6..9 frags, got {len(frags)}"
            if r["split"] == "eval":
                all_opts_eval.update(q["criteria"].keys())
            else:
                all_opts_train.update(q["criteria"].keys())

    assert len(all_opts_train) == 40
    assert len(all_opts_eval) == 20
    assert all_opts_train.isdisjoint(all_opts_eval)


def test_procedural_stratification_writer_card_and_renderer(
    e4_staging: tuple[Path, dict[str, Any]],
) -> None:
    out_dir, _ = e4_staging
    for fname in ("proc_train_candidates.jsonl", "proc_val_candidates.jsonl", "proc_eval.jsonl"):
        rows = read_jsonl(out_dir / fname)
        n = len(rows)
        rev = sum(1 for r in rows if r["has_reversed_sign"]) / n
        emp_sec = sum(
            1 for r in rows if not r["writer_card"]["for"] or not r["writer_card"]["against"]
        ) / n
        emp_st = sum(1 for r in rows if r["measured_card"]["empty_state_flag"]) / n
        no_md = sum(1 for r in rows if r["writer_card"]["main_difference"] is None) / n
        unst = sum(
            1 for r in rows if r["measured_card"]["format_stability"]["format_unstable"]
        ) / n
        cov = Counter(r["measured_card"]["sufficiency"]["coverage_status"] for r in rows)
        fmts = Counter(r["format"] for r in rows)

        assert rev >= 0.20, f"{fname}: reversed_sign={rev:.3f} < 0.20"
        assert emp_sec >= 0.18, f"{fname}: empty_section={emp_sec:.3f} < 0.18"
        assert 0.03 <= emp_st <= 0.08, f"{fname}: empty_state={emp_st:.3f}"
        assert no_md >= 0.07, f"{fname}: no_main_diff={no_md:.3f}"
        assert 0.12 <= unst <= 0.18, f"{fname}: format_unstable={unst:.3f}"
        assert set(cov.keys()) == {"sufficient_no_omitted", "sufficient_with_additional", "insufficient"}
        assert set(fmts.keys()) == {"json", "text", "mixed"}

        # ADR-038 invariant: procedural `main_difference` must ALWAYS come from `for_factors`
        # with strictly positive delta_contrast, delta_logit, delta_prob (never AGAINST).
        for r in rows:
            mc = r["measured_card"]
            md = mc["main_difference"]
            if md is not None:
                for_ids = {f["id"] for f in mc["for_factors"]}
                ag_ids = {f["id"] for f in mc["against_factors"]}
                assert md["id"] in for_ids, f"{r['card_id']}: main_difference not in for_factors"
                assert md["id"] not in ag_ids, f"{r['card_id']}: main_difference in against_factors"
                assert md["delta_contrast"] > 0.0
                assert md["delta_logit"] > 0.0
                assert md["delta_prob"] > 0.0
                assert r["writer_card"]["main_difference"] is not None
            else:
                assert r["writer_card"]["main_difference"] is None

        # Spot-check writer_card parity with build_writer_card_v2 & deterministic renderer
        for r in rows[:: max(1, n // 60)]:
            assert r["writer_card"] == build_writer_card_v2(r["measured_card"])
            notes = render_note_lines(r["measured_card"], r["lang"])
            assert len(notes) >= 1

    # Confirm 0 glossary hits on ALL new held-out eval JSON cards (patent_screening + fleet_maintenance)
    pe_new_json = [
        r
        for r in read_jsonl(out_dir / "proc_eval.jsonl")
        if r["is_new_eval_domain"] and r["format"] == "json"
    ]
    assert len(pe_new_json) > 0
    for r in pe_new_json:
        assert get_glossary_hints_for_card(r["writer_card"], r["lang"]) == []


def test_real_inputs_determinism() -> None:
    sched = list(E4_TRAIN_DOMAINS) * 2
    r1 = build_real_inputs_split(
        split_name="val",
        domains_schedule_per_lang=sched,
        seed=E4_REAL_VAL_SEED,
        id_prefix="e4_rv",
        code_prefix="VAL",
    )
    r2 = build_real_inputs_split(
        split_name="val",
        domains_schedule_per_lang=sched,
        seed=E4_REAL_VAL_SEED,
        id_prefix="e4_rv",
        code_prefix="VAL",
    )
    assert r1 == r2


# ---------------------------------------------------------------------------
# 3. Artificial leak detection & E4-Eval freeze immutability tests
# ---------------------------------------------------------------------------

def _minimal_card(card_id: str, split: str, domain: str, lang: str, span: str, source_kind: str) -> dict[str, Any]:
    opts = DOMAIN_SPECS.get(domain, DOMAIN_SPECS["vendor_onboarding"])["options"]
    mc = {
        "decision_id": card_id,
        "question_id": "q1",
        "question": {"type": "choice", "instructions": "Choose action", "criteria": {o: o for o in opts}},
        "options": {opts[0]: 0.55, opts[1]: 0.30, opts[2]: 0.10, opts[3]: 0.05},
        "chosen": opts[0],
        "runner_up": opts[1],
        "empty_state_flag": False,
        "for_factors": [{"id": "F1", "span": span}],
        "against_factors": [],
        "main_difference": {"id": "F1", "span": span, "role": "boosted_chosen"},
        "sufficiency": {"coverage_status": "sufficient_no_omitted"},
        "format_stability": {"format_unstable": False},
    }
    return {
        "card_id": card_id,
        "case_id": card_id,
        "split": split,
        "source_kind": source_kind,
        "lang": lang,
        "domain": domain,
        "format": "text",
        "template_id": f"{domain}_t1",
        "is_new_eval_domain": domain in E4_EVAL_NEW_DOMAINS,
        "has_reversed_sign": False,
        "measured_card": mc,
        "writer_card": build_writer_card_v2(mc),
    }


def test_verify_catches_artificial_span_domain_id_and_quarantine_leaks() -> None:
    tr = [_minimal_card("t1", "train", "vendor_onboarding", "en", "Unique train fact alpha.", "real_fresh")]
    va = [_minimal_card("v1", "val", "service_refund", "en", "Unique val fact beta.", "real_fresh")]
    ev = [_minimal_card("e1", "eval", "patent_screening", "en", "Unique eval fact gamma.", "real_fresh")]

    # Baseline clean passes (with eval count check off for tiny synthetic fixture)
    clean = verify_e4_splits(tr, va, ev, check_eval_counts=False)
    assert clean["passed"]

    # A. Artificial exact span leak Train -> Val (even with different case/whitespace!)
    va_span_leak = [_minimal_card("v1", "val", "service_refund", "en", "  unique   train FACT alpha. ", "real_fresh")]
    res_a = verify_e4_splits(tr, va_span_leak, ev, check_eval_counts=False)
    assert not res_a["passed"]
    assert not res_a["checks"]["span_disjoint_zero"]
    assert res_a["span_overlaps"]["train_vs_val"] == 1

    # B. Artificial span leak Train -> Eval
    ev_span_leak = [_minimal_card("e1", "eval", "patent_screening", "en", "Unique train fact alpha.", "real_fresh")]
    res_b = verify_e4_splits(tr, va, ev_span_leak, check_eval_counts=False)
    assert not res_b["passed"]
    assert res_b["span_overlaps"]["train_vs_eval"] == 1

    # C. Artificial held-out Eval domain leaked into Train
    tr_dom_leak = tr + [_minimal_card("t2", "train", "fleet_maintenance", "en", "Another distinct fact.", "real_fresh")]
    res_c = verify_e4_splits(tr_dom_leak, va, ev, check_eval_counts=False)
    assert not res_c["passed"]
    assert not res_c["checks"]["domain_isolation_zero"]

    # D. Artificial E3-Test quarantine domain leaked into ANY split
    for qdom in sorted(E3_TEST_QUARANTINE_DOMAINS):
        ev_q = ev + [_minimal_card(f"eq_{qdom}", "eval", qdom, "en", f"Fact for {qdom}.", "real_fresh")]
        res_q = verify_e4_splits(tr, va, ev_q, check_eval_counts=False)
        assert not res_q["passed"]
        assert not res_q["checks"]["quarantine_zero"]

    # E. Artificial ID collision across Train and Eval
    ev_id_leak = [_minimal_card("t1", "eval", "patent_screening", "en", "Distinct eval span.", "real_fresh")]
    res_e = verify_e4_splits(tr, va, ev_id_leak, check_eval_counts=False)
    assert not res_e["passed"]
    assert not res_e["checks"]["id_disjoint_zero"]

    # F. Low real-card share (< 30%) rejected
    tr_low_real = [_minimal_card(f"tp_{i}", "train", "vendor_onboarding", "en", f"Proc span {i}.", "procedural") for i in range(10)]
    res_f = verify_e4_splits(tr_low_real, va, ev, check_eval_counts=False)
    assert not res_f["passed"]
    assert not res_f["checks"]["train_real_share_ok"]


def test_freeze_e4_eval_creates_manifest_and_refuses_overwrite(
    e4_staging: tuple[Path, dict[str, Any]],
    tmp_path: Path,
) -> None:
    staging_dir, _ = e4_staging

    # Simulate post-E4-B1 measured `real_eval.jsonl` (1,440 cards from `real_inputs_eval.jsonl`)
    real_in_eval = read_jsonl(staging_dir / "real_inputs_eval.jsonl")
    simulated_real_eval: list[dict[str, Any]] = []
    for r in real_in_eval:
        frags = fragment_state(r["state"], lang=r["lang"])
        opts = DOMAIN_SPECS[r["domain"]]["options"]
        mc = {
            "decision_id": r["case_id"],
            "question_id": r["primary_qid"],
            "question": r["questions"][r["primary_qid"]],
            "options": {opts[0]: 0.52, opts[1]: 0.31, opts[2]: 0.11, opts[3]: 0.06},
            "chosen": opts[0],
            "runner_up": opts[1],
            "empty_state_flag": False,
            "for_factors": [{"id": "F1", "span": frags[0].raw_text}],
            "against_factors": [{"id": "F2", "span": frags[1].raw_text}],
            "main_difference": {"id": "F1", "span": frags[0].raw_text, "role": "boosted_chosen"},
            "sufficiency": {"coverage_status": "sufficient_no_omitted"},
            "format_stability": {"format_unstable": False},
        }
        simulated_real_eval.append(
            {
                "card_id": r["case_id"],
                "case_id": r["case_id"],
                "split": "eval",
                "source_kind": "real_fresh",
                "lang": r["lang"],
                "domain": r["domain"],
                "format": r["format"],
                "template_id": r["template_id"],
                "is_new_eval_domain": r["is_new_eval_domain"],
                "has_reversed_sign": False,
                "measured_card": mc,
                "writer_card": build_writer_card_v2(mc),
            }
        )
    sim_real_eval_path = tmp_path / "real_eval_measured.jsonl"
    write_jsonl(sim_real_eval_path, simulated_real_eval)

    freeze_dir = tmp_path / "frozen_e4_eval_v0"
    res = freeze_e4_eval(
        freeze_dir=freeze_dir,
        reused_eval_path=staging_dir / "reused_real_eval.jsonl",
        real_eval_path=sim_real_eval_path,
        proc_eval_path=staging_dir / "proc_eval.jsonl",
        train_paths=[
            staging_dir / "reused_real_train.jsonl",
            staging_dir / "real_inputs_train.jsonl",
            staging_dir / "proc_train_candidates.jsonl",
        ],
        val_paths=[
            staging_dir / "real_inputs_val.jsonl",
            staging_dir / "proc_val_candidates.jsonl",
        ],
    )
    assert res["total_eval_cards"] == 6000
    assert res["verification"]["passed"]
    assert (freeze_dir / "e4_eval.jsonl").exists()
    assert (freeze_dir / "e4_eval_summary.json").exists()
    assert (freeze_dir / "README.md").exists()
    assert (freeze_dir / "manifest.sha256").exists()

    # Verify manifest hashes match frozen files
    for line in (freeze_dir / "manifest.sha256").read_text(encoding="utf-8").strip().splitlines():
        digest, fname = line.split("  ")
        assert sha256_file(freeze_dir / fname) == digest

    # Immutability guard: freezing into the same directory a second time MUST fail!
    with pytest.raises(FileExistsError):
        freeze_e4_eval(
            freeze_dir=freeze_dir,
            reused_eval_path=staging_dir / "reused_real_eval.jsonl",
            real_eval_path=sim_real_eval_path,
            proc_eval_path=staging_dir / "proc_eval.jsonl",
        )
