"""Unit tests for Stage E2b core library upgrades (ADR-029).

Covers:
- 6-language segmentation & placeholders (`en, ru, es, de, fr, zh`), including CJK `[。！？]`
  splitting without spaces, zero stray spaces on deletion, CJK compact JSON narrative splitting,
  and `es/de/fr` abbreviations.
- Localized abstention labels across all 6 languages.
- `select_factors_relative_bg` (normal, fragile noisy case suppression, T5_MULTI 3–4 factors, edge cases).
- `compute_completeness_v2` (all 4 completion clauses + missed OR trap).
- `AttributionEngine` integration: `selection_rule="relative_bg"`, `completeness_version="v2"`,
  auto `Shapley-5` on short incomplete OR traps (and skip on `group_drilldown` / complete cases),
  `auto_debias_multichoice`, and `check_format_stability` (`format_unstable` detection).
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any

from mneme_d1.experiments.serving.schema import normalize_answer
from mneme_d1.facts import FactCard
from mneme_d1.measure import (
    AttributionConfig,
    AttributionEngine,
    ablate_state,
    compute_completeness_v2,
    fragment_state,
    placeholder_for_lang,
    select_factors_relative_bg,
    split_sentences_with_spans,
)
from mneme_d1.selection import select_disputed


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _softmax(logits: dict[str, float]) -> dict[str, float]:
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    s = sum(exps.values())
    return {k: v / s for k, v in exps.items()}


class RecordingMockBackend:
    """In-memory mock backend recording `(state, questions, debias)` for every call."""

    def __init__(self, scorer_fn: Any) -> None:
        self.scorer_fn = scorer_fn
        self.calls: list[dict[str, Any]] = []

    async def evaluate_batch(
        self,
        items: list[tuple[Any, dict[str, Any]]],
        debias: int = 1,
        max_batch_size: int = 16,
    ) -> list[dict[str, dict[str, Any]]]:
        out: list[dict[str, dict[str, Any]]] = []
        for start in range(0, len(items), max_batch_size):
            chunk = items[start : start + max_batch_size]
            self.calls.append({"size": len(chunk), "debias": debias, "items": list(chunk)})
            for st, qs in chunk:
                ans = {qid: normalize_answer(qspec, self.scorer_fn(st, qid, qspec, debias)) for qid, qspec in qs.items()}
                out.append(ans)
        return out


# ---------------------------------------------------------------------------
# 1. 6-language fragmentation, placeholders, CJK & abbreviations
# ---------------------------------------------------------------------------

def test_six_language_placeholders_and_cjk_segmentation() -> None:
    assert placeholder_for_lang("en") == "[OMITTED]"
    assert placeholder_for_lang("ru") == "[ПРОПУЩЕНО]"
    assert placeholder_for_lang("es") == "[OMITIDO]"
    assert placeholder_for_lang("de") == "[AUSGELASSEN]"
    assert placeholder_for_lang("fr") == "[OMIS]"
    assert placeholder_for_lang("zh") == "[已省略]"
    assert placeholder_for_lang("zh-CN") == "[已省略]"
    assert placeholder_for_lang("es-ES") == "[OMITIDO]"

    # Chinese text with NO spaces between sentences (`。！？` + quotes + decimal `3.5`)
    zh_text = "员工提交了版本v2.1的生产环境访问申请。安全团队检测到异常登录风险为3.5分！“请立即升级至人工审查。”是否批准此次请求？"
    frags = fragment_state(zh_text, lang="zh")
    assert len(frags) == 4
    assert [f.raw_text for f in frags] == [
        "员工提交了版本v2.1的生产环境访问申请。",
        "安全团队检测到异常登录风险为3.5分！",
        "“请立即升级至人工审查。”",
        "是否批准此次请求？",
    ]
    for f in frags:
        assert f.char_span is not None
        assert zh_text[f.char_span[0] : f.char_span[1]] == f.raw_text

    # Delete middle Chinese sentence: ZERO stray spaces inserted!
    abl_del = ablate_state(zh_text, frags, {frags[1].id}, method="delete", lang="zh")
    assert abl_del == "员工提交了版本v2.1的生产环境访问申请。“请立即升级至人工审查。”是否批准此次请求？"
    assert " " not in abl_del

    # Placeholder replacement in Chinese
    abl_ph = ablate_state(zh_text, frags, {frags[1].id}, method="placeholder", lang="zh")
    assert abl_ph == "员工提交了版本v2.1的生产环境访问申请。[已省略]“请立即升级至人工审查。”是否批准此次请求？"

    # CJK JSON narrative field splits at >= 45 chars (>= 2 sentences), while shorter stays json_leaf
    zh_long = "本次费用报销包含跨城差旅交通与住宿费用，总额超出部门标准限额。财务系统检测到发票编号与历史报销记录重复，建议转入人工稽核。"
    assert 45 <= len(zh_long) < 120
    zh_short = "申请正常。无需复核。"
    assert len(zh_short) < 45
    st_zh = {"ticket_id": "C2B-01", "summary": zh_long, "short_note": zh_short}
    j_frags = fragment_state(st_zh, lang="zh")
    assert [f.key for f in j_frags] == ["ticket_id", "summary[0]", "summary[1]", "short_note"]
    assert j_frags[1].kind == "json_text_sentence"
    assert j_frags[2].kind == "json_text_sentence"
    assert j_frags[3].kind == "json_leaf"

    abl_zh_json = ablate_state(st_zh, j_frags, {j_frags[1].id}, method="delete", lang="zh")
    assert list(abl_zh_json.keys()) == ["ticket_id", "summary", "short_note"]
    assert abl_zh_json["summary"] == "财务系统检测到发票编号与历史报销记录重复，建议转入人工稽核。"


def test_es_de_fr_abbreviations_no_false_splits() -> None:
    de_text = "Antrag Nr. 42 betrifft z.B. Produktionsdaten bzw. Kundenzugriffe. Die Freigabe fehlt."
    de_sents = split_sentences_with_spans(de_text, lang="de")
    assert len(de_sents) == 2
    assert de_sents[1][0] == "Die Freigabe fehlt."

    fr_text = "M. Laurent et Mme. Moreau ont examiné le dossier, p.ex. les justificatifs, etc. Le plafond est dépassé."
    fr_sents = split_sentences_with_spans(fr_text, lang="fr")
    assert len(fr_sents) == 2
    assert fr_sents[1][0] == "Le plafond est dépassé."

    es_text = "El Sr. García y la Sra. López revisaron los gastos, p.ej. Hotel y transporte. Falta el recibo original."
    es_sents = split_sentences_with_spans(es_text, lang="es")
    assert len(es_sents) == 2
    assert es_sents[1][0] == "Falta el recibo original."


def test_localized_abstention_labels_six_languages() -> None:
    for lbl in ("idk", "unknown", "abstain", "не знаю", "no sé", "weiß nicht", "je ne sais pas", "不知道"):
        q = {"type": "choice", "instructions": "Pick", "criteria": {"ok": "OK", lbl: "Abstain"}}
        ans = normalize_answer(q, {"probabilities": {"ok": 0.05, lbl: 0.95}})
        sel = select_disputed(ans, tau=0.5)
        assert sel.disputed is True
        assert sel.reason == "abstention"


# ---------------------------------------------------------------------------
# 2. Rule B (`select_factors_relative_bg`) & `compute_completeness_v2`
# ---------------------------------------------------------------------------

def test_select_factors_relative_bg_normal_noisy_and_multi() -> None:
    # A. Clean case: 1 strong signal + 7 quiet inert fragments
    clean = [
        {"id": "F1", "delta_logit": 1.80},
        {"id": "F2", "delta_logit": 0.05},
        {"id": "F3", "delta_logit": -0.04},
        {"id": "F4", "delta_logit": 0.06},
        {"id": "F5", "delta_logit": -0.02},
        {"id": "F6", "delta_logit": 0.03},
        {"id": "F7", "delta_logit": 0.04},
        {"id": "F8", "delta_logit": -0.05},
    ]
    sel, bg = select_factors_relative_bg(clean, theta_min_logit=0.20, multiplier=4.0, max_factors=5)
    assert [m["id"] for m in sel] == ["F1"]
    assert abs(bg["F1"]["case_bg_logit"] - 0.04) < 1e-12
    assert abs(bg["F1"]["effective_threshold_logit"] - 0.20) < 1e-12  # max(0.20, 4*0.04=0.16)
    assert bg["F1"]["selected"] is True
    assert bg["F2"]["selected"] is False

    # B. Fragile noisy case: every inert fragment has jitter 0.28..0.42 -> median ~0.35 -> 4*0.35=1.40 -> 0 FPs!
    noisy = [
        {"id": f"F{i + 1}", "delta_logit": 0.28 + 0.02 * i}
        for i in range(8)
    ]
    sel_noisy, bg_noisy = select_factors_relative_bg(noisy, theta_min_logit=0.20, multiplier=4.0)
    assert sel_noisy == []
    assert all(info["effective_threshold_logit"] >= 1.20 for info in bg_noisy.values())

    # C. T5_MULTI (4 strong factors + 6 quiet inert fragments = 10 total):
    #    For any strong factor, the remaining 9 have 3 strong + 6 quiet -> median is still quiet (~0.06)!
    multi = [
        {"id": "F1", "delta_logit": 1.50},
        {"id": "F2", "delta_logit": -1.20},
        {"id": "F3", "delta_logit": 0.95},
        {"id": "F4", "delta_logit": 0.85},
        {"id": "F5", "delta_logit": 0.05},
        {"id": "F6", "delta_logit": -0.04},
        {"id": "F7", "delta_logit": 0.06},
        {"id": "F8", "delta_logit": 0.03},
        {"id": "F9", "delta_logit": -0.05},
        {"id": "F10", "delta_logit": 0.07},
    ]
    sel_multi, _ = select_factors_relative_bg(multi, theta_min_logit=0.20, multiplier=4.0, max_factors=5)
    assert [m["id"] for m in sel_multi] == ["F1", "F2", "F3", "F4"]

    # D. Edge cases: N==1 and N==0 (JSON-safe, no Inf/NaN)
    sel1, bg1 = select_factors_relative_bg([{"id": "F1", "delta_logit": 0.5}], theta_min_logit=0.20)
    assert [m["id"] for m in sel1] == ["F1"]
    assert bg1["F1"]["case_bg_logit"] == 0.0
    assert bg1["F1"]["relative_ratio"] is None
    json.dumps(bg1, allow_nan=False)

    assert select_factors_relative_bg([]) == ([], {})


def test_compute_completeness_v2_all_four_clauses_and_incomplete() -> None:
    q = {"type": "choice", "instructions": "Route", "criteria": {"a": "A", "b": "B", "c": "C"}}

    # Clause 1: empty_state_flag at theta_empty = 0.15 (TV=0.10 < 0.15, same argmax)
    base_e = normalize_answer(q, {"probabilities": {"a": 0.55, "b": 0.30, "c": 0.15}})
    empty_e = normalize_answer(q, {"probabilities": {"a": 0.45, "b": 0.35, "c": 0.20}})
    c1 = compute_completeness_v2(base_e, empty_e, base_e, [], theta_empty=0.15)
    assert c1["completeness_version"] == "v2"
    assert c1["empty_state_flag"] is True
    assert c1["complete"] is True

    # Clause 2: removing T flips the decision (wo_argmax != chosen) -> complete even if residual_chosen > 0.06
    base_f = normalize_answer(q, {"probabilities": {"a": 0.70, "b": 0.20, "c": 0.10}})
    empty_f = normalize_answer(q, {"probabilities": {"a": 0.45, "b": 0.35, "c": 0.20}})
    wo_flip = normalize_answer(q, {"probabilities": {"a": 0.30, "b": 0.55, "c": 0.15}})
    c2 = compute_completeness_v2(base_f, empty_f, wo_flip, [0.40], theta_empty=0.15)
    assert c2["empty_state_flag"] is False
    assert c2["decision_flipped_without_selected"] is True
    assert c2["without_selected_argmax"] == "b"
    assert c2["residual_chosen"] > 0.06
    assert c2["complete"] is True

    # Clause 3: residual_chosen <= 0.06 (even when non-chosen options shifted -> residual_tv > 0.08!)
    base_r = normalize_answer(q, {"probabilities": {"a": 0.80, "b": 0.15, "c": 0.05}})
    empty_r = normalize_answer(q, {"probabilities": {"a": 0.50, "b": 0.10, "c": 0.40}})
    wo_res = normalize_answer(q, {"probabilities": {"a": 0.54, "b": 0.36, "c": 0.10}})
    c3 = compute_completeness_v2(base_r, empty_r, wo_res, [0.26], theta_empty=0.15)
    assert c3["decision_flipped_without_selected"] is False
    assert c3["residual_tv"] > 0.25
    assert c3["residual_chosen"] <= 0.06
    assert c3["complete"] is True

    # Clause 4: abs(delta_chosen_from_empty) in [0.05, 0.15) with explained_share >= 0.65 (non-empty because argmax differed!)
    base_s = normalize_answer(q, {"probabilities": {"a": 0.52, "b": 0.38, "c": 0.10}})
    empty_s = normalize_answer(q, {"probabilities": {"a": 0.40, "b": 0.45, "c": 0.15}})
    # delta_chosen = +0.12; removing T drops p(a) by 0.09 -> explained_share = 0.75 >= 0.65
    # while residual_chosen = |0.43 - 0.40| = 0.03 (make it 0.07 with wider gap to isolate Clause 4!)
    base_s2 = normalize_answer(q, {"probabilities": {"a": 0.80, "b": 0.12, "c": 0.08}})
    empty_s2 = normalize_answer(q, {"probabilities": {"a": 0.40, "b": 0.35, "c": 0.25}})
    wo_s2 = normalize_answer(q, {"probabilities": {"a": 0.52, "b": 0.28, "c": 0.20}})
    # delta_chosen = 0.40, joint_shift = 0.28 -> explained_share = 0.70 >= 0.65; residual_chosen = 0.12 > 0.06; no flip!
    c4 = compute_completeness_v2(base_s2, empty_s2, wo_s2, [0.28], theta_empty=0.15)
    assert c4["decision_flipped_without_selected"] is False
    assert c4["residual_chosen"] > 0.06
    assert c4["explained_share_prob"] is not None and c4["explained_share_prob"] >= 0.65
    assert c4["complete"] is True

    # Incomplete OR trap: T = empty -> wo == base != empty -> complete == False!
    base_or = normalize_answer(q, {"probabilities": {"a": 0.96, "b": 0.02, "c": 0.02}})
    empty_or = normalize_answer(q, {"probabilities": {"a": 0.34, "b": 0.33, "c": 0.33}})
    c_inc = compute_completeness_v2(base_or, empty_or, base_or, [], theta_empty=0.15)
    assert c_inc["empty_state_flag"] is False
    assert c_inc["decision_flipped_without_selected"] is False
    assert c_inc["complete"] is False


# ---------------------------------------------------------------------------
# 3. AttributionEngine E2b integration: Rule B, v2 + auto Shapley-5, auto_debias, format_stability
# ---------------------------------------------------------------------------

def test_engine_e2b_relative_bg_v2_auto_shapley_and_auto_debias() -> None:
    q_choice3 = {
        "route": {
            "type": "choice",
            "instructions": "Route?",
            "criteria": {"block": "Block", "review": "Review", "allow": "Allow"},
        }
    }
    q_noul = {"flag": {"type": "noul", "instructions": "Flag?"}}

    # OR-trap state: removing either trigger leaves p(block) saturated -> incomplete v2 -> auto Shapley-5!
    state_or = {
        "trig_a": "breach",
        "trig_b": "duplicate",
        "inert_1": "id-1",
        "inert_2": "theme",
        "inert_3": "tab",
    }

    def or_scorer(st: dict[str, Any], qid: str, qspec: dict[str, Any], debias: int) -> dict[str, Any]:
        has_a = "trig_a" in st
        has_b = "trig_b" in st
        z = 6.0 if (has_a and has_b) else (5.9 if (has_a or has_b) else 0.0)
        if qspec["type"] == "noul":
            return {"noul": _sigmoid(z)}
        return {"probabilities": _softmax({"block": z, "review": 0.1, "allow": 0.0})}

    async def _run_or() -> None:
        backend = RecordingMockBackend(or_scorer)
        engine = AttributionEngine(backend)
        cfg = AttributionConfig(
            ranking_scale="log_odds",
            selection_rule="relative_bg",
            theta_min_logit=0.20,
            relative_bg_multiplier=4.0,
            completeness_version="v2",
            run_shapley5_on_incomplete=True,
            auto_debias_multichoice=True,
            force_explain=True,
        )
        assert cfg.theta_empty == 0.15

        cards = await engine.explain(state_or, q_choice3, cfg)
        card = cards["route"]
        assert isinstance(card, FactCard)
        # All calls on 3-choice question used debias=3 automatically!
        assert all(c["debias"] == 3 for c in backend.calls)
        assert card.completeness["completeness_version"] == "v2"
        assert card.completeness["complete"] is False
        assert card.selection_meta is not None
        assert card.selection_meta["rule"] == "relative_bg"
        # Auto Shapley-5 triggered on incomplete flat_loo and recovered BOTH OR triggers!
        assert card.shapley_top5 is not None
        assert {v["key"] for v in card.shapley_top5["values"][:2]} == {"trig_a", "trig_b"}
        assert card.shapley_top5["efficiency_logit"]["max_abs_err"] < 1e-9

        # Binary noul question uses debias=1 automatically when auto_debias_multichoice=True!
        backend_noul = RecordingMockBackend(or_scorer)
        await AttributionEngine(backend_noul).explain(state_or, q_noul, cfg)
        assert all(c["debias"] == 1 for c in backend_noul.calls)

    asyncio.run(_run_or())

    # On long group_drilldown (N > 16), auto Shapley-5 must NOT trigger even if incomplete
    state_long = {f"g{g}": {f"k{j}": j for j in range(5)} for g in range(5)}  # 25 frags
    def long_or_scorer(st: dict[str, Any], qid: str, qspec: dict[str, Any], debias: int) -> dict[str, Any]:
        has_1 = "g0" in st and "k0" in st["g0"]
        has_2 = "g3" in st and "k1" in st["g3"]
        z = 6.0 if (has_1 or has_2) else 0.0
        return {"noul": _sigmoid(z)}

    async def _run_long() -> None:
        backend = RecordingMockBackend(long_or_scorer)
        cfg = AttributionConfig(
            selection_rule="relative_bg",
            completeness_version="v2",
            run_shapley5_on_incomplete=True,
            force_explain=True,
        )
        card = (await AttributionEngine(backend).explain(state_long, q_noul, cfg))["flag"]
        assert card.strategy == "group_drilldown"
        assert card.shapley_top5 is None

    asyncio.run(_run_long())


def test_engine_check_format_stability_flag() -> None:
    q = {
        "decision": {
            "type": "choice",
            "instructions": "Action?",
            "criteria": {"approve": "Approve", "deny": "Deny", "review": "Review"},
        }
    }
    state_json = {"first_key": "signal_a", "second_key": "signal_b", "third_key": "meta"}

    # Scorer whose argmax flips when top-level JSON key order is reversed
    def order_sensitive_scorer(st: dict[str, Any], qid: str, qspec: dict[str, Any], debias: int) -> dict[str, Any]:
        keys = list(st.keys()) if isinstance(st, dict) else []
        if keys and keys[0] == "third_key":
            return {"probabilities": {"approve": 0.30, "deny": 0.60, "review": 0.10}}
        return {"probabilities": {"approve": 0.55, "deny": 0.35, "review": 0.10}}

    # Scorer invariant to key order
    def order_stable_scorer(st: dict[str, Any], qid: str, qspec: dict[str, Any], debias: int) -> dict[str, Any]:
        p_app = 0.60 if ("first_key" in st) else 0.34
        return {"probabilities": {"approve": p_app, "deny": (1.0 - p_app) * 0.6, "review": (1.0 - p_app) * 0.4}}

    async def _run() -> None:
        cfg = AttributionConfig(
            selection_rule="relative_bg",
            completeness_version="v2",
            check_format_stability=True,
            force_explain=True,
        )

        # Unstable case -> format_unstable == True
        b_uns = RecordingMockBackend(order_sensitive_scorer)
        c_uns = (await AttributionEngine(b_uns).explain(state_json, q, cfg))["decision"]
        assert c_uns.format_stability is not None
        assert c_uns.format_stability["checked"] is True
        assert c_uns.format_stability["format_unstable"] is True
        assert c_uns.chosen == "approve"
        assert c_uns.format_stability["reordered_chosen"] == "deny"
        assert c_uns.format_stability["format_tv"] > 0.20
        assert "format_stability_ms" in c_uns.timing_ms

        # Stable case -> format_unstable == False, clean JSON serialization
        b_stb = RecordingMockBackend(order_stable_scorer)
        c_stb = (await AttributionEngine(b_stb).explain(state_json, q, cfg))["decision"]
        assert c_stb.format_stability is not None
        assert c_stb.format_stability["checked"] is True
        assert c_stb.format_stability["format_unstable"] is False
        assert c_stb.format_stability["reordered_chosen"] == c_stb.chosen
        assert c_stb.format_stability["format_tv"] < 1e-12
        json.dumps(c_stb.to_dict(), allow_nan=False)

        # Chinese plain text format stability preserves zero stray spaces when grouping into paragraphs
        zh_state = "第一句提交申请。第二句系统审核。第三句发现风险。第四句等待确认。"
        seen_texts: list[str] = []

        def zh_scorer(st: str, qid: str, qspec: dict[str, Any], debias: int) -> dict[str, Any]:
            seen_texts.append(st)
            return {"probabilities": {"approve": 0.40, "deny": 0.50, "review": 0.10}}

        b_zh = RecordingMockBackend(zh_scorer)
        cfg_zh = AttributionConfig(lang="zh", check_format_stability=True, force_explain=True)
        c_zh = (await AttributionEngine(b_zh).explain(zh_state, q, cfg_zh))["decision"]
        assert c_zh.format_stability is not None and c_zh.format_stability["checked"] is True
        reordered_zh = seen_texts[-1]
        assert "\n\n" in reordered_zh
        assert " " not in reordered_zh

    asyncio.run(_run())
