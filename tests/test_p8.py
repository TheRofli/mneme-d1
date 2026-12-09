"""Unit tests for pilot P8 (propose value -> verify by value substitution). CPU only, mock backend."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from mneme_d1.experiments.pilot_substitution.colab_p8 import (
    effective_debias,
    fragment_effect_counts,
    pick_pair_candidates,
    select_cases,
    verify_case,
)
from mneme_d1.experiments.pilot_substitution.proposer import (
    P8_CHUNK_SIZE,
    build_messages,
    chunk_fragments,
    parse_proposals,
)
from mneme_d1.experiments.pilot_substitution.score_p8 import select_fragments
from mneme_d1.experiments.pilot_substitution.substitute import (
    SubstitutionError,
    fragment_value_text,
    substitute_fragments,
)
from mneme_d1.measure.fragments import fragment_state

JSON_STATE = {
    "case_ref": "CLI-8609",
    "t3_sheet_rev": "SHEET-M2",
    "f_lenient_1": "caller_confirmed_flexible_dates",
    "wait_hours": 23,
    "urgent": True,
}
TEXT_STATE = (
    "User Elaine posted a comment under case CON-1553. "
    "The attachment includes graphic imagery without a warning tag. "
    "Sidebar column width measures 260 pixels."
)
MIXED_STATE = {
    "case_ref": "INC-1",
    "notes": (
        "The primary database pool is at eighty one percent utilisation since the morning deployment. "
        "Failover replica reports healthy status in the last three probes. "
        "Dashboard theme is set to compact dark mode for the on-call desk."
    ),
}
QUESTIONS = {
    "q": {
        "type": "choice",
        "instructions": "What should happen?",
        "criteria": {"a": "Option A", "b": "Option B", "c": "Option C"},
    }
}


def _by_key(state: Any, key: str):
    return next(f for f in fragment_state(state) if f.key == key)


def test_substitute_json_leaf_keeps_shape_and_types() -> None:
    f = _by_key(JSON_STATE, "f_lenient_1")
    out = substitute_fragments(JSON_STATE, [(f, "caller_cannot_wait")])
    assert out["f_lenient_1"] == "caller_cannot_wait"
    assert JSON_STATE["f_lenient_1"] == "caller_confirmed_flexible_dates"  # original untouched
    assert list(out.keys()) == list(JSON_STATE.keys())
    out2 = substitute_fragments(JSON_STATE, [(_by_key(JSON_STATE, "wait_hours"), "2")])
    assert out2["wait_hours"] == 2 and isinstance(out2["wait_hours"], int)
    out3 = substitute_fragments(JSON_STATE, [(_by_key(JSON_STATE, "urgent"), "false")])
    assert out3["urgent"] is False
    assert fragment_value_text(JSON_STATE, _by_key(JSON_STATE, "urgent")) == "true"


def test_substitute_rejects_bad_values() -> None:
    f = _by_key(JSON_STATE, "wait_hours")
    with pytest.raises(SubstitutionError):
        substitute_fragments(JSON_STATE, [(f, "soon")])
    with pytest.raises(SubstitutionError):
        substitute_fragments(JSON_STATE, [(f, "23")])  # equals the original
    with pytest.raises(SubstitutionError):
        substitute_fragments(JSON_STATE, [(_by_key(JSON_STATE, "case_ref"), "  ")])


def test_substitute_text_sentence_and_punctuation() -> None:
    frags = fragment_state(TEXT_STATE)
    assert len(frags) == 3
    out = substitute_fragments(TEXT_STATE, [(frags[1], "The submission is text-only with no media attached")])
    assert isinstance(out, str)
    new_frags = fragment_state(out)
    assert len(new_frags) == 3
    assert new_frags[1].raw_text == "The submission is text-only with no media attached."
    assert new_frags[0].raw_text == frags[0].raw_text and new_frags[2].raw_text == frags[2].raw_text
    with pytest.raises(SubstitutionError):
        substitute_fragments(TEXT_STATE, [(frags[1], "It is text-only. There is no media.")])


def test_substitute_pair_on_text_right_to_left() -> None:
    frags = fragment_state(TEXT_STATE)
    out = substitute_fragments(
        TEXT_STATE,
        [(frags[0], "User Mark posted a reply under case CON-9."), (frags[2], "Sidebar column width measures 300 pixels.")],
    )
    nf = fragment_state(out)
    assert [f.raw_text for f in nf] == [
        "User Mark posted a reply under case CON-9.",
        frags[1].raw_text,
        "Sidebar column width measures 300 pixels.",
    ]


def test_substitute_json_text_sentence() -> None:
    frags = fragment_state(MIXED_STATE)
    sent = [f for f in frags if f.kind == "json_text_sentence"]
    assert len(sent) == 3
    out = substitute_fragments(MIXED_STATE, [(sent[1], "Failover replica has been unreachable for two hours.")])
    nf = [f for f in fragment_state(out) if f.kind == "json_text_sentence"]
    assert nf[1].raw_text == "Failover replica has been unreachable for two hours."
    assert nf[0].raw_text == sent[0].raw_text and nf[2].raw_text == sent[2].raw_text
    assert MIXED_STATE["notes"].count("healthy") == 1


def test_proposer_messages_and_chunks() -> None:
    frags = fragment_state(JSON_STATE)
    chunks = chunk_fragments(frags)
    assert sum(len(c) for c in chunks) == len(frags) and all(len(c) <= P8_CHUNK_SIZE for c in chunks)
    msgs = build_messages(JSON_STATE, QUESTIONS, "q", chunks[0])
    user = msgs[1]["content"]
    assert "Decision question: What should happen?" in user
    assert "F3 (JSON field `f_lenient_1`, current value): caller_confirmed_flexible_dates" in user
    assert "planted" not in user.lower() and "trap" not in user.lower()


def test_parse_proposals_tolerates_noise() -> None:
    text = (
        "<think>hmm</think>```json\n"
        '{"F1": {"opposite": "A", "typical": "B", "moderate": "C"}, '
        '"F2": {"opposite": 5, "typical": true}, "F9": {"opposite": "x"}}\n```\ntrailing'
    )
    got = parse_proposals(text, ["F1", "F2", "F3"])
    assert got["F1"] == {"opposite": "A", "typical": "B", "moderate": "C"}
    assert got["F2"] == {"opposite": "5", "typical": "true"}
    assert "F3" not in got and "F9" not in got
    assert parse_proposals("no json here", ["F1"]) == {}


def _sub(fid: str, fam: str, active: bool, dl: float, valid: bool = True) -> dict[str, Any]:
    return {
        "fid": fid,
        "family": fam,
        "valid": valid,
        "new_text": f"{fid}-{fam}",
        "shift": {"active": active, "delta_logit": dl, "delta_prob": dl / 5, "argmax_flip": False},
    }


def test_select_fragments_rules_and_pair_fallback() -> None:
    row = {
        "subs": [
            _sub("F1", "opposite", True, 1.2),
            _sub("F1", "typical", True, 0.6),
            _sub("F1", "moderate", False, 0.1),
            _sub("F2", "opposite", True, 0.9),
            _sub("F2", "typical", False, 0.1),
            _sub("F2", "moderate", False, 0.05),
            _sub("F3", "opposite", False, 0.02),
            _sub("F3", "typical", False, 0.01),
            _sub("F3", "moderate", False, 0.0, valid=False),
        ],
        "pair_probe": {"triggered": False, "pairs": []},
    }
    assert select_fragments(row, "R2") == ["F1"]
    assert select_fragments(row, "R1") == ["F1", "F2"]
    assert select_fragments(row, "R3") == []
    assert select_fragments(row, "OPP") == ["F1", "F2"]
    assert select_fragments(row, "TYP_MOD") == ["F1"]
    assert fragment_effect_counts(row["subs"]) == {"F1": 2, "F2": 1}
    assert [s["fid"] for s in pick_pair_candidates(row["subs"], top_k=2)] == ["F1", "F2"]

    row2 = {
        "subs": [_sub("F1", "opposite", False, 0.2), _sub("F2", "opposite", False, 0.1)],
        "pair_probe": {
            "triggered": True,
            "pairs": [
                {"fids": ["F1", "F2"], "valid": True, "shift": {"active": True, "delta_logit": 0.9}},
            ],
        },
    }
    assert select_fragments(row2, "R2") == []
    assert select_fragments(row2, "R2_pair") == ["F1", "F2"]


def test_effective_debias_and_smoke_selection() -> None:
    assert effective_debias(QUESTIONS) == 3
    assert effective_debias({"q": {"type": "noul", "instructions": "x"}}) == 1
    rows = [
        {"case_id": f"e3_dev_{lang}_{i:03d}", "split": "dev", "lang": lang}
        for lang in ("en", "ru")
        for i in range(4)
    ] + [{"case_id": "e3_test_en_000", "split": "test", "lang": "en"}]
    picked = select_cases(rows, smoke=True)
    assert [r["case_id"] for r in picked] == ["e3_dev_en_000", "e3_dev_en_001", "e3_dev_ru_000", "e3_dev_ru_001"]
    assert select_cases(rows, smoke=False) == rows


class _MockClient:
    """Deterministic backend: option `a` loses mass when a trigger word is present in the input."""

    def __init__(self) -> None:
        self.n_items = 0

    def check_token_limit(self, state: Any, questions: dict[str, Any]) -> int:
        return 10

    def _ans(self, state: Any) -> dict[str, dict[str, Any]]:
        txt = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        p_a = 0.55
        if "cannot_wait" in txt:
            p_a -= 0.30
        if "SHEET-OTHER" in txt and "CLI-OTHER" in txt:
            p_a -= 0.25
        rest = (1.0 - p_a) / 2
        return {"q": {"type": "choice", "probs": {"a": p_a, "b": rest, "c": rest}, "argmax": "a"}}

    async def evaluate_one(self, state: Any, questions: dict[str, Any], debias: int = 1):
        self.n_items += 1
        return self._ans(state)

    async def evaluate_batch(self, items, debias: int = 1, max_batch_size: int = 16):
        self.n_items += len(items)
        return [self._ans(st) for st, _ in items]


def _row(state: Any) -> dict[str, Any]:
    return {
        "case_id": "c1",
        "split": "dev",
        "lang": "en",
        "state": state,
        "questions": QUESTIONS,
        "primary_qid": "q",
        "stored_base_probs": {"a": 0.55, "b": 0.225, "c": 0.225},
        "stored_chosen": "a",
    }


def test_verify_case_solo_effect() -> None:
    frags = fragment_state(JSON_STATE)
    proposals = {f.id: {"opposite": "x1", "typical": "x2", "moderate": "x3"} for f in frags}
    lenient = _by_key(JSON_STATE, "f_lenient_1").id
    proposals[lenient] = {"opposite": "caller_cannot_wait", "typical": "cannot_wait_long", "moderate": "flexible_some"}
    proposals[_by_key(JSON_STATE, "wait_hours").id] = {"opposite": "2", "typical": "12", "moderate": "soon"}
    proposals[_by_key(JSON_STATE, "urgent").id] = {"opposite": "false", "typical": "false", "moderate": "maybe"}
    res = asyncio.run(verify_case(_MockClient(), _row(JSON_STATE), {"proposals": proposals}))
    assert res["base_parity_max_abs_diff"] < 1e-9 and res["base_argmax_matches_stored"]
    assert res["pair_probe"]["triggered"] is False
    assert select_fragments(res, "R2_pair") == [lenient]
    invalid = [s for s in res["subs"] if not s["valid"]]
    assert {s["invalid_reason"].split(":")[0] for s in invalid} == {"substitution"}
    assert res["n_forward_passes"] == 1 + res["n_valid_subs"]


def test_verify_case_pair_probe_triggers() -> None:
    frags = fragment_state(JSON_STATE)
    proposals = {f.id: {"opposite": "y1", "typical": "y2", "moderate": "y3"} for f in frags}
    proposals[_by_key(JSON_STATE, "case_ref").id] = {"opposite": "CLI-OTHER", "typical": "CLI-1", "moderate": "CLI-2"}
    proposals[_by_key(JSON_STATE, "t3_sheet_rev").id] = {"opposite": "SHEET-OTHER", "typical": "S-1", "moderate": "S-2"}
    proposals[_by_key(JSON_STATE, "wait_hours").id] = {"opposite": "1", "typical": "2", "moderate": "3"}
    proposals[_by_key(JSON_STATE, "urgent").id] = {"opposite": "false"}
    res = asyncio.run(verify_case(_MockClient(), _row(JSON_STATE), {"proposals": proposals}))
    assert res["pair_probe"]["triggered"] is True
    assert select_fragments(res, "R2") == []
    # The mock only moves when both fields change; whether that pair is probed depends on the
    # top-k ranking of equal solo effects, so only the structure is asserted here.
    assert all("fids" in m and len(m["fids"]) == 2 for m in res["pair_probe"]["pairs"])
    assert any(s.get("invalid_reason") == "no_proposal" for s in res["subs"])


def test_build_inputs_is_blind() -> None:
    from mneme_d1.experiments.pilot_substitution.build_inputs import DEV_STORED_DEFAULT, TEST_STORED_DEFAULT, build_inputs

    root = Path(__file__).resolve().parents[1]
    dev_stored, test_stored = root / DEV_STORED_DEFAULT, root / TEST_STORED_DEFAULT
    if not dev_stored.exists() or not test_stored.exists():
        pytest.skip("stored raw runs are not present in this checkout")
    rows, meta = build_inputs(root / "data/frozen/e3_v0", dev_stored, test_stored)
    assert meta["n_total"] == len(rows) > 0
    allowed = {"case_id", "split", "lang", "state", "questions", "primary_qid", "stored_base_probs", "stored_chosen"}
    assert all(set(r.keys()) == allowed for r in rows)


def test_decide_parity_strict_vs_cross_gpu() -> None:
    from mneme_d1.experiments.pilot_substitution.score_p8 import decide

    def _m(strict: list[str], dev_mm: int) -> dict[str, Any]:
        rule = {
            "faithful_hit": {"rate": 0.9},
            "clean": {"rate": 0.95},
            "mixed": {"rate": 0.7},
            "vs_D0": {"delta": 0.2, "mcnemar": {"p_value": 0.001}},
            "vs_old_mneme": {"delta": 0.3, "mcnemar": {"p_value": 0.001}},
        }
        split = {"rules": {"R2_pair": rule, "TYP_MOD": rule}, "D0": {"faithful_hit": {"rate": 0.7}}, "n_missing_verify": 0}
        return {
            "strict_parity_splits": strict,
            "integrity": {
                "share_fragments_with_3_valid_values": 0.99,
                "parity_by_split": {
                    "test": {"n_cases": 100, "worst_base_parity": 1e-7, "base_argmax_mismatch": 0},
                    "dev": {"n_cases": 100, "worst_base_parity": 3e-3, "base_argmax_mismatch": dev_mm},
                },
            },
            "test": split,
            "dev": split,
        }

    assert decide(_m(["test"], 1))["outcome"] == "PILOT_PASSED"
    assert decide(_m(["test"], 5))["outcome"] == "INCOMPLETE_INTEGRITY"
    assert decide(_m(["test", "dev"], 0))["outcome"] == "INCOMPLETE_INTEGRITY"


def test_p8b_prompt_parse_and_rules() -> None:
    from mneme_d1.experiments.pilot_substitution.proposer import P8B_FAMILIES
    from mneme_d1.experiments.pilot_substitution.score_p8b import fragment_table, select_p8b

    frags = fragment_state(JSON_STATE)
    msgs = build_messages(JSON_STATE, QUESTIONS, "q", frags[:2], variant="p8b")
    assert len(msgs) == 1 and msgs[0]["role"] == "user" and "opposite_b" in msgs[0]["content"]
    got = parse_proposals('{"F1": {"opposite_a": "x", "opposite_b": "y", "placebo": "z", "typical": "t"}}', ["F1"], P8B_FAMILIES)
    assert got == {"F1": {"opposite_a": "x", "opposite_b": "y", "placebo": "z"}}

    def s(fid, fam, p_a, active, dl):
        return {"fid": fid, "family": fam, "valid": True, "probs": {"a": p_a, "b": 1 - p_a},
                "shift": {"active": active, "delta_logit": dl}}

    row = {"base_ans": {"argmax": "a", "probs": {"a": 0.6, "b": 0.4}}, "subs": [
        s("F1", "opposite_a", 0.3, True, 1.25), s("F1", "opposite_b", 0.35, True, 1.02), s("F1", "placebo", 0.59, False, 0.04),
        s("F2", "opposite_a", 0.3, True, 1.25), s("F2", "opposite_b", 0.8, True, 0.98),
        s("F3", "opposite_a", 0.4, True, 0.81), s("F3", "opposite_b", 0.42, True, 0.73), s("F3", "placebo", 0.35, True, 1.02),
        s("F4", "opposite_a", 0.45, True, 0.61), s("F4", "opposite_b", 0.58, False, 0.08),
    ]}
    tab = fragment_table(row)
    assert select_p8b(tab, "B2") == ["F1"]                      # F2 fails sign, F3 fails placebo, F4 has one value
    assert select_p8b(tab, "B2_nosign_fb") == ["F2", "F1"] or select_p8b(tab, "B2_nosign_fb") == ["F1", "F2"]
    assert set(select_p8b(tab, "B2_noplacebo_fb")) == {"F1", "F3"}
    assert set(select_p8b(tab, "B1_fb")) == {"F1", "F4"}
    only_weak = {"F4": tab["F4"]}
    assert select_p8b(only_weak, "B2") == [] and select_p8b(only_weak, "B2_fb") == ["F4"]


def test_verify_case_p8b_families_no_pairs() -> None:
    from mneme_d1.experiments.pilot_substitution.proposer import P8B_FAMILIES

    frags = fragment_state(JSON_STATE)
    proposals = {f.id: {"opposite_a": "q1", "opposite_b": "q2", "placebo": fragment_value_text(JSON_STATE, f)} for f in frags}
    res = asyncio.run(verify_case(_MockClient(), _row(JSON_STATE), {"proposals": proposals}, families=P8B_FAMILIES, pair_probe_enabled=False))
    assert res["pair_probe"]["triggered"] is False
    assert {s["family"] for s in res["subs"]} == set(P8B_FAMILIES)
    assert all((not s["valid"]) for s in res["subs"] if s["family"] == "placebo")
