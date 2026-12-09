"""Unit tests for Stage E2 Perturbation Attribution Engine.

Runs 100% offline on CPU using deterministic mock backends and `httpx.MockTransport`.
Covers:
- Format-preserving fragmentation & ablation (JSON key order, long-text JSON fields, EN/RU text).
- Client-side 16,384-token guard (`TokenLimitExceededError`) and `FlideClient` batch wire protocol.
- ADR-022 disputed & abstention selection.
- Dual-scale shift math, completeness (normal, balanced cancellation, missed factor), empty-state flag.
- Flat LOO, hierarchical `group_drilldown` (Rule 1 non-leakage & auto-expansion), exact `Shapley-5`
  on OR and AND traps (with efficiency check), and multi-question `B7` exact parity.
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any

import httpx
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from mneme_d1.decision import (
    MAX_CONTEXT_TOKENS,
    FlideClient,
    SystemOneBackend,
    TokenLimitExceededError,
    check_token_limit,
)
from mneme_d1.experiments.serving.schema import logit_clipped, normalize_answer
from mneme_d1.facts import FactCard
from mneme_d1.measure import (
    AttributionConfig,
    AttributionEngine,
    ablate_state,
    compute_completeness,
    compute_fragment_shifts,
    contrast_role,
    contrast_score,
    empty_state_for,
    fragment_state,
    split_sentences_with_spans,
    total_variation,
)
from mneme_d1.selection import select_disputed


# ---------------------------------------------------------------------------
# Helpers & deterministic mock backends
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax(logits: dict[str, float]) -> dict[str, float]:
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    s = sum(exps.values())
    return {k: v / s for k, v in exps.items()}


def _dummy_tokenizer() -> Tokenizer:
    tok = Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    return tok


class CallableMockBackend:
    """Fast in-memory SystemOneBackend driven by a deterministic `(state, qid, qspec) -> probs` fn."""

    def __init__(self, scorer_fn: Any) -> None:
        self.scorer_fn = scorer_fn
        self.batch_calls: list[dict[str, Any]] = []
        self.total_items: int = 0

    async def evaluate_batch(
        self,
        items: list[tuple[Any, dict[str, Any]]],
        debias: int = 1,
        max_batch_size: int = 16,
    ) -> list[dict[str, dict[str, Any]]]:
        assert max_batch_size >= 1
        out: list[dict[str, dict[str, Any]]] = []
        for start in range(0, len(items), max_batch_size):
            chunk = items[start : start + max_batch_size]
            self.batch_calls.append({"size": len(chunk), "debias": debias})
            self.total_items += len(chunk)
            for state, questions in chunk:
                ans: dict[str, dict[str, Any]] = {}
                for qid, qspec in questions.items():
                    raw = self.scorer_fn(state, qid, qspec)
                    ans[qid] = normalize_answer(qspec, raw)
                out.append(ans)
        return out


# ---------------------------------------------------------------------------
# 1. Format-preserving fragmentation & ablation tests
# ---------------------------------------------------------------------------

def test_json_format_preservation_delete_and_placeholder() -> None:
    # Deliberately unsorted keys to verify byte-exact insertion-order preservation.
    state = {
        "zebra_meta": "req-991",
        "order": {
            "currency": "USD",
            "amount": 500,
            "flags": ["urgent", "vip"],
        },
        "solo_nested": {"only_child": "drop_me"},
        "untouched_empty": {},
        "alpha_tail": 42,
    }
    frags = fragment_state(state, lang="en")
    keys = [f.key for f in frags]
    assert keys == [
        "zebra_meta",
        "order.currency",
        "order.amount",
        "order.flags[0]",
        "order.flags[1]",
        "solo_nested.only_child",
        "untouched_empty",
        "alpha_tail",
    ]
    by_key = {f.key: f for f in frags}
    assert by_key["order.amount"].raw_text == "order.amount: 500"
    assert by_key["order.amount"].group_id == "order"

    # Delete one leaf inside `order` -> exact key order preserved everywhere
    abl_del = ablate_state(state, frags, {by_key["order.amount"].id}, method="delete")
    assert isinstance(abl_del, dict)
    assert list(abl_del.keys()) == [
        "zebra_meta",
        "order",
        "solo_nested",
        "untouched_empty",
        "alpha_tail",
    ]
    assert list(abl_del["order"].keys()) == ["currency", "flags"]
    assert abl_del["untouched_empty"] == {}

    # Delete the sole child of `solo_nested` -> empty ancestor dict cleaned up
    abl_empty_parent = ablate_state(
        state, frags, {by_key["solo_nested.only_child"].id}, method="delete"
    )
    assert "solo_nested" not in abl_empty_parent
    assert list(abl_empty_parent.keys()) == ["zebra_meta", "order", "untouched_empty", "alpha_tail"]

    # Delete both elements of `order.flags` -> empty list cleaned up without index shift bug
    abl_list = ablate_state(
        state,
        frags,
        {by_key["order.flags[0]"].id, by_key["order.flags[1]"].id},
        method="delete",
    )
    assert list(abl_list["order"].keys()) == ["currency", "amount"]

    # Delete ALL fragments -> `{}` matching empty_state_for
    abl_all = ablate_state(state, frags, {f.id for f in frags}, method="delete")
    assert abl_all == empty_state_for(state) == {}

    # Placeholder mode EN & RU -> identical keys & exact order
    abl_ph_en = ablate_state(state, frags, {by_key["order.amount"].id}, method="placeholder", lang="en")
    assert list(abl_ph_en.keys()) == list(state.keys())
    assert list(abl_ph_en["order"].keys()) == list(state["order"].keys())
    assert abl_ph_en["order"]["amount"] == "[OMITTED]"
    assert abl_ph_en["order"]["currency"] == "USD"

    abl_ph_ru = ablate_state(state, frags, {by_key["order.amount"].id}, method="placeholder", lang="ru")
    assert abl_ph_ru["order"]["amount"] == "[ПРОПУЩЕНО]"

    # Original state must never be mutated
    assert state["order"]["amount"] == 500


def test_json_mixed_long_text_field_splitting_and_flat_chunking() -> None:
    long_notes = (
        "Dr. Smith submitted the quarterly expense report for U.S. travel with a total of $1,250.50. "
        "The hotel receipt was missing from the attachment bundle. "
        "Manager approval is pending review."
    )
    assert len(long_notes) >= 120
    state = {
        "ticket_id": "EXP-44",
        "notes": long_notes,
        "approved": False,
    }
    frags = fragment_state(state, lang="en")
    text_frags = [f for f in frags if f.kind == "json_text_sentence"]
    assert len(text_frags) == 3
    assert [f.key for f in text_frags] == ["notes[0]", "notes[1]", "notes[2]"]
    assert all(f.group_id == "notes" for f in text_frags)

    # Delete middle sentence only -> key remains in exact order, sentences 0 and 2 intact
    abl_mid = ablate_state(state, frags, {text_frags[1].id}, method="delete", lang="en")
    assert list(abl_mid.keys()) == ["ticket_id", "notes", "approved"]
    assert "Dr. Smith submitted" in abl_mid["notes"]
    assert "hotel receipt" not in abl_mid["notes"]
    assert abl_mid["notes"].endswith("Manager approval is pending review.")
    assert "  " not in abl_mid["notes"]

    # Placeholder on middle sentence
    abl_ph = ablate_state(state, frags, {text_frags[1].id}, method="placeholder", lang="en")
    assert "[OMITTED]" in abl_ph["notes"]
    assert "Dr. Smith submitted" in abl_ph["notes"]

    # Delete all sentences of `notes` -> key popped
    abl_all_notes = ablate_state(
        state, frags, {f.id for f in text_frags}, method="delete", lang="en"
    )
    assert list(abl_all_notes.keys()) == ["ticket_id", "approved"]

    # Flat JSON with > 12 scalar leaves -> grouped in chunks of flat_group_size=4
    flat_state = {f"field_{i}": i for i in range(15)}
    flat_frags = fragment_state(flat_state, flat_group_size=4)
    assert len(flat_frags) == 15
    assert [f.group_id for f in flat_frags[:4]] == ["group_0"] * 4
    assert [f.group_id for f in flat_frags[4:8]] == ["group_1"] * 4
    assert [f.group_id for f in flat_frags[8:12]] == ["group_2"] * 4
    assert [f.group_id for f in flat_frags[12:]] == ["group_3"] * 3


def test_bilingual_text_splitter_and_exact_whitespace_preservation() -> None:
    en_text = (
        "Mr. Adams and Dr. Lee from Acme Inc. met Prof. Patel at St. Mary's vs. U.S. rules, "
        "e.g. score 0.75 (i.e. passing). "
        "Mrs. Brown and Ms. Chen, Jr. reviewed the claim.\n\n"
        "- First bullet item.\n"
        "- Second bullet item.\n"
        "- Third bullet item."
    )
    frags_en = fragment_state(en_text, lang="en")
    assert len(frags_en) == 5
    # Verify exact spans match raw_text verbatim
    for f in frags_en:
        assert f.char_span is not None
        assert en_text[f.char_span[0] : f.char_span[1]] == f.raw_text
    assert frags_en[0].group_id == "para_0"
    assert frags_en[1].group_id == "para_0"
    assert [f.group_id for f in frags_en[2:]] == ["para_1", "para_1", "para_1"]

    # Delete middle bullet -> untouched paragraph 0 and remaining bullets byte-exact
    abl_bullet = ablate_state(en_text, frags_en, {frags_en[3].id}, method="delete", lang="en")
    expected_bullet = (
        "Mr. Adams and Dr. Lee from Acme Inc. met Prof. Patel at St. Mary's vs. U.S. rules, "
        "e.g. score 0.75 (i.e. passing). "
        "Mrs. Brown and Ms. Chen, Jr. reviewed the claim.\n\n"
        "- First bullet item.\n"
        "- Third bullet item."
    )
    assert abl_bullet == expected_bullet

    # Delete sentence 0 -> double space not introduced, paragraph 1 untouched
    abl_first = ablate_state(en_text, frags_en, {frags_en[0].id}, method="delete", lang="en")
    assert abl_first.startswith("Mrs. Brown and Ms. Chen, Jr. reviewed the claim.\n\n- First bullet item.")

    # Russian abbreviations & decimal comma
    ru_text = (
        "Адрес доставки: г. Москва, ул. Тверская, д. 10, кв. 5, т.е. центр города, "
        "доплата 0,7 тыс. и 500 руб. за срочность, прочее и т.д. и т.п. без задержек. "
        "Заказ подтверждён клиентом."
    )
    ru_sents = split_sentences_with_spans(ru_text, lang="ru")
    assert len(ru_sents) == 2
    assert ru_sents[1][0] == "Заказ подтверждён клиентом."
    for s_txt, (s0, s1) in ru_sents:
        assert ru_text[s0:s1] == s_txt

    # Untouched intentional double-space inside another sentence is NEVER reformatted
    weird_ws = "Keep  this  double  space. Delete me. Keep\tthis\ttab."
    w_frags = fragment_state(weird_ws, lang="en")
    assert len(w_frags) == 3
    w_abl = ablate_state(weird_ws, w_frags, {w_frags[1].id}, method="delete", lang="en")
    assert w_abl == "Keep  this  double  space. Keep\tthis\ttab."

    # Single paragraph with > 12 sentences chunks into flat_group_size
    long_para = " ".join(f"Sentence number {i} states a policy fact." for i in range(14))
    lp_frags = fragment_state(long_para, lang="en", flat_group_size=4)
    assert len(lp_frags) == 14
    assert lp_frags[0].group_id == "para_0_chunk_0"
    assert lp_frags[4].group_id == "para_0_chunk_1"
    assert lp_frags[12].group_id == "para_0_chunk_3"


# ---------------------------------------------------------------------------
# 2. TokenLimitExceededError & FlideClient HTTP wire tests
# ---------------------------------------------------------------------------

def test_token_limit_guard_estimator_and_custom_tokenizers() -> None:
    q = {"q1": {"type": "noul", "instructions": "Approve?"}}

    # Safe small input passes
    n_small = check_token_limit({"amount": 100}, q)
    assert n_small < MAX_CONTEXT_TOKENS

    # Overflow caught by deterministic UTF-8 fallback estimator
    huge_text = "x" * (MAX_CONTEXT_TOKENS * 2 + 500)
    with pytest.raises(TokenLimitExceededError) as exc_info:
        check_token_limit(huge_text, q)
    assert exc_info.value.token_count > MAX_CONTEXT_TOKENS
    assert exc_info.value.limit == MAX_CONTEXT_TOKENS
    assert exc_info.value.estimated is True

    # Overflow caught by exact callable token_counter
    with pytest.raises(TokenLimitExceededError) as exc_exact:
        check_token_limit("a " * 200, q, token_counter=lambda _txt: 16385)
    assert exc_exact.value.token_count == 16385
    assert exc_exact.value.estimated is False

    # Exact boundary 16384 passes
    assert check_token_limit("ok", q, token_counter=lambda _txt: 16384) == 16384

    # Rust HuggingFace tokenizers.Tokenizer supported directly
    tok = _dummy_tokenizer()
    overflow_words = " ".join(["word"] * 16500)
    with pytest.raises(TokenLimitExceededError) as exc_hf:
        check_token_limit(overflow_words, q, token_counter=tok)
    assert exc_hf.value.token_count > MAX_CONTEXT_TOKENS
    assert exc_hf.value.estimated is False


def test_flide_client_http_batch_wire_protocol_and_debias() -> None:
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        raw_body = request.content.decode("utf-8")
        body = json.loads(raw_body)
        captured_requests.append(
            {
                "url": str(request.url),
                "path": request.url.path,
                "params": dict(request.url.params),
                "raw_body": raw_body,
                "body": body,
            }
        )
        if "requests" in body:
            results = []
            for req in body["requests"]:
                ans = {}
                for qid, qspec in req["questions"].items():
                    if qspec["type"] == "noul":
                        ans[qid] = {"noul": 0.65}
                    elif qspec["type"] == "choice":
                        keys = list(qspec["criteria"].keys())
                        ans[qid] = {"probabilities": {keys[0]: 0.7, keys[1]: 0.3}}
                    else:
                        ans[qid] = {"probabilities": [0.1, 0.3, 0.6]}
                results.append({"answers": ans})
            return httpx.Response(200, json={"results": results}, headers={"x-flide-server-time-ms": "14.2"})

        # Single-request body
        ans = {}
        for qid, qspec in body["questions"].items():
            if qspec["type"] == "noul":
                ans[qid] = {"noul": 0.62}
            else:
                ans[qid] = {"probabilities": {"approve": 0.55, "reject": 0.45}}
        return httpx.Response(200, json={"answers": ans, "forward_ms": 8.0})

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        async with FlideClient("http://mock-flide:8000", transport=transport) as client:
            assert isinstance(client, SystemOneBackend)

            q_choice = {
                "q1": {
                    "type": "choice",
                    "instructions": "Decision?",
                    "criteria": {"approve": "Approve", "reject": "Reject"},
                }
            }
            # 1. Single call without debias, preserving JSON key insertion order
            st_ordered = {"z_first": 1, "a_second": 2}
            r1 = await client.evaluate_one(st_ordered, q_choice, debias=1)
            assert r1["q1"]["argmax"] == "approve"
            assert abs(r1["q1"]["probs"]["approve"] - 0.55) < 1e-9
            assert captured_requests[-1]["params"] == {}
            assert captured_requests[-1]["raw_body"].index("z_first") < captured_requests[-1]["raw_body"].index("a_second")

            # 2. Single call with debias=3 -> ?debias=3 passed on URL
            await client.evaluate_one(st_ordered, q_choice, debias=3)
            assert captured_requests[-1]["params"] == {"debias": "3"}

            # 3. Batch call with 35 items & max_batch_size=16 -> 3 POSTs (16, 16, 3) with {"requests": [...]}
            items = [({"idx": i}, q_choice) for i in range(35)]
            batch_res = await client.evaluate_batch(items, debias=3, max_batch_size=16)
            assert len(batch_res) == 35
            batch_reqs = captured_requests[2:]
            assert len(batch_reqs) == 3
            assert [len(r["body"]["requests"]) for r in batch_reqs] == [16, 16, 3]
            assert all(r["params"] == {"debias": "3"} for r in batch_reqs)
            assert all(r["path"] == "/v1/systemone" for r in batch_reqs)

            # Stats tracked accurately
            assert client.total_forward_passes == 1 + 1 + 35
            assert client.total_http_calls == 5
            assert len(client.call_latencies_ms) == 5
            assert client.last_call_wall_ms >= 0.0
            assert client.call_records[-1]["server_forward_ms"] == 14.2

            # 4. Token overflow rejected BEFORE hitting transport
            n_before = len(captured_requests)
            with pytest.raises(TokenLimitExceededError):
                await client.evaluate_batch([("x" * 40000, q_choice)])
            assert len(captured_requests) == n_before

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. ADR-022 disputed selection tests
# ---------------------------------------------------------------------------

def test_select_disputed_adr022() -> None:
    q = {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B", "idk": "IDK"}}

    # Margin 0.20 < 0.50 -> disputed
    ans_low = normalize_answer(q, {"probabilities": {"a": 0.60, "b": 0.40, "idk": 0.0}})
    r_low = select_disputed(ans_low, tau=0.5)
    assert r_low.disputed is True
    assert r_low.reason == "low_margin"
    assert r_low.chosen == "a"
    assert r_low.runner_up == "b"
    assert abs(r_low.margin - 0.20) < 1e-9
    assert r_low.entropy_nats > 0.0

    # Margin 0.80 >= 0.50 -> confident (not disputed)
    ans_conf = normalize_answer(q, {"probabilities": {"a": 0.90, "b": 0.10, "idk": 0.0}})
    r_conf = select_disputed(ans_conf, tau=0.5)
    assert r_conf.disputed is False
    assert r_conf.reason == "confident"

    # High-confidence abstention (`idk` with margin 0.85 >= 0.5) -> STILL disputed!
    ans_idk = normalize_answer(q, {"probabilities": {"a": 0.05, "b": 0.05, "idk": 0.90}})
    r_idk = select_disputed(ans_idk, tau=0.5)
    assert r_idk.disputed is True
    assert r_idk.reason == "abstention"
    assert r_idk.chosen == "idk"

    # Russian abstention + low margin
    q_ru = {"type": "choice", "instructions": "Выбор", "criteria": {"да": "Да", "не знаю": "Не знаю"}}
    ans_ru_idk = normalize_answer(q_ru, {"probabilities": {"да": 0.40, "не знаю": 0.60}})
    r_ru = select_disputed(ans_ru_idk, tau=0.5)
    assert r_ru.disputed is True
    assert r_ru.reason == "abstention_and_low_margin"


# ---------------------------------------------------------------------------
# 4. Metrics & completeness math tests
# ---------------------------------------------------------------------------

def test_metrics_and_completeness_edge_cases() -> None:
    q = {"type": "choice", "instructions": "Route", "criteria": {"a": "A", "b": "B", "c": "C"}}
    base = normalize_answer(q, {"probabilities": {"a": 0.60, "b": 0.30, "c": 0.10}})
    abl = normalize_answer(q, {"probabilities": {"a": 0.40, "b": 0.45, "c": 0.15}})

    shifts = compute_fragment_shifts(base, abl)
    assert abs(shifts["delta_prob"] - 0.20) < 1e-9
    assert abs(shifts["delta_logit"] - (logit_clipped(0.60) - logit_clipped(0.40))) < 1e-9
    expected_dc = contrast_score(base["probs"], "a", "b") - contrast_score(abl["probs"], "a", "b")
    assert abs(shifts["delta_contrast"] - expected_dc) < 1e-9
    assert abs(shifts["delta_margin"] - ((0.60 - 0.30) - (0.40 - 0.45))) < 1e-9
    assert shifts["ablated_argmax"] == "b"

    # Contrast role: suppressing B without changing A's probability
    base_sup = normalize_answer(q, {"probabilities": {"a": 0.50, "b": 0.10, "c": 0.40}})
    abl_sup = normalize_answer(q, {"probabilities": {"a": 0.50, "b": 0.40, "c": 0.10}})
    assert contrast_role(base_sup["probs"], abl_sup["probs"], "a", "b") == "suppressed_runner_up"

    # Completeness 1: normal complete
    empty = normalize_answer(q, {"probabilities": {"a": 0.34, "b": 0.33, "c": 0.33}})
    wo_good = normalize_answer(q, {"probabilities": {"a": 0.35, "b": 0.33, "c": 0.32}})
    c_good = compute_completeness(base, empty, wo_good, [0.25])
    assert c_good["complete"] is True
    assert c_good["empty_state_flag"] is False
    assert c_good["explained_share_prob"] is not None
    assert abs(c_good["explained_share_prob"] - (0.25 / 0.26)) < 1e-6
    assert abs(c_good["additive_interaction_residual"] - 0.0) < 1e-9

    # Completeness 2: balanced for (+0.30) and against (-0.20) net +0.10
    base_bal = normalize_answer(q, {"probabilities": {"a": 0.50, "b": 0.30, "c": 0.20}})
    empty_bal = normalize_answer(q, {"probabilities": {"a": 0.40, "b": 0.35, "c": 0.25}})
    c_bal = compute_completeness(base_bal, empty_bal, empty_bal, [0.30, -0.20])
    assert c_bal["complete"] is True
    assert abs(c_bal["residual_tv"]) < 1e-12
    assert abs(c_bal["additive_interaction_residual"]) < 1e-12
    assert abs(c_bal["explained_share_prob"] - 1.0) < 1e-9

    # Completeness 3: missed factor (without_selected == base while base != empty)
    c_miss = compute_completeness(base, empty, base, [])
    assert c_miss["complete"] is False
    assert c_miss["empty_state_flag"] is False
    assert abs(c_miss["residual_tv"] - total_variation(base["probs"], empty["probs"])) < 1e-9

    # Completeness 4: empty/noise input
    base_noise = normalize_answer(q, {"probabilities": {"a": 0.35, "b": 0.33, "c": 0.32}})
    c_empty = compute_completeness(base_noise, empty, base_noise, [])
    assert c_empty["empty_state_flag"] is True
    assert c_empty["complete"] is True


# ---------------------------------------------------------------------------
# 5. AttributionEngine tests: LOO, drill-down, auto-expand, Shapley-5, B7
# ---------------------------------------------------------------------------

def test_engine_flat_loo_linear_mock_and_skip_non_disputed() -> None:
    q_disp = {
        "decision": {
            "type": "choice",
            "instructions": "Approve request?",
            "criteria": {"approve": "Approve", "escalate": "Escalate", "reject": "Reject"},
        }
    }
    weights = {
        "receipt_attached": +1.4,
        "manager_ok": +0.7,
        "amount_high": -1.1,
        "ticket_id": 0.0,
        "ui_theme": 0.0,
    }

    def linear_scorer(state: dict[str, Any], qid: str, qspec: dict[str, Any]) -> dict[str, Any]:
        z_app = 0.0
        for k, w in weights.items():
            if k in state and state[k] not in ("[OMITTED]", "[ПРОПУЩЕНО]"):
                z_app += w
        probs = _softmax({"approve": z_app, "escalate": 0.2, "reject": -0.2})
        return {"probabilities": probs}

    state = {
        "receipt_attached": True,
        "manager_ok": True,
        "amount_high": True,
        "ticket_id": "T-123",
        "ui_theme": "dark",
    }

    async def _run() -> None:
        backend = CallableMockBackend(linear_scorer)
        engine = AttributionEngine(backend)
        cards = await engine.explain(state, q_disp, AttributionConfig(method="delete"))
        card = cards["decision"]
        assert isinstance(card, FactCard)
        assert card.strategy == "flat_loo"
        assert card.disputed is True
        assert card.chosen == "approve"
        assert card.runner_up == "escalate"
        assert card.empty_state_flag is False

        # Exact for/against recovery (inert keys excluded!)
        assert [f.key for f in card.for_factors] == ["receipt_attached", "manager_ok"]
        assert [f.key for f in card.against_factors] == ["amount_high"]
        assert card.main_difference is not None
        assert card.main_difference["key"] == "receipt_attached"
        assert card.main_difference["delta_contrast"] > 0
        assert card.completeness["complete"] is True
        assert card.completeness["checked"] is True
        # 1 baseline + (1 empty + 5 LOO) + 1 completeness = 8 forward passes
        assert card.n_forward_passes == 8

        # JSON serialization round-trip
        as_json = json.dumps(card.to_dict(), ensure_ascii=False)
        parsed = json.loads(as_json)
        assert parsed["chosen"] == "approve"
        assert len(parsed["all_measured_fragments"]) == 5

        # Non-disputed skipping when tau is tiny and force_explain=False
        backend2 = CallableMockBackend(linear_scorer)
        engine2 = AttributionEngine(backend2)
        cards_skip = await engine2.explain(state, q_disp, AttributionConfig(tau=0.05, force_explain=False))
        assert cards_skip["decision"].disputed is False
        assert cards_skip["decision"].strategy == "skipped"
        assert cards_skip["decision"].n_forward_passes == 1
        assert backend2.total_items == 1

    asyncio.run(_run())


def test_engine_group_drilldown_30_fragments_rule1_and_auto_expand() -> None:
    # 6 groups x 5 fragments = 30 fragments (> direct_loo_max_fragments=16)
    state_30 = {
        f"grp_{g}": {f"k_{j}": f"val_{g}_{j}" for j in range(5)}
        for g in range(6)
    }
    questions = {
        "q1": {
            "type": "noul",
            "instructions": "Escalate?",
        }
    }

    # Case A: Clean planted factor in grp_4.k_2 -> found directly in Pass 2; unexpanded groups never leak
    def clean_30_scorer(state: dict[str, Any], qid: str, qspec: dict[str, Any]) -> dict[str, Any]:
        z = -0.3
        if "grp_4" in state and "k_2" in state["grp_4"]:
            z += 1.2
        if "grp_1" in state and "k_0" in state["grp_1"]:
            z -= 0.5
        return {"noul": _sigmoid(z)}

    async def _run_clean() -> None:
        backend = CallableMockBackend(clean_30_scorer)
        engine = AttributionEngine(backend)
        cfg = AttributionConfig(force_explain=True, direct_loo_max_fragments=16, top_k_groups=3)
        cards = await engine.explain(state_30, questions, cfg)
        card = cards["q1"]
        assert card.strategy == "group_drilldown"
        assert card.completeness["complete"] is True
        assert card.completeness["expanded"] is False
        assert card.for_factors[0].key == "grp_4.k_2"
        assert card.against_factors[0].key == "grp_1.k_0"

        # Rule 1 strict verification: ONLY fragments from expanded groups appear in all_measured_fragments!
        expanded_gids = {g["group_id"] for g in card.group_scores if g["expanded"]}
        unexpanded_gids = {g["group_id"] for g in card.group_scores if not g["expanded"]}
        assert expanded_gids == {"grp_4", "grp_1"}
        assert len(unexpanded_gids) == 4
        measured_gids = {f.group_id for f in card.all_measured_fragments}
        assert measured_gids.issubset(expanded_gids)
        assert measured_gids.isdisjoint(unexpanded_gids)
        assert len(card.all_measured_fragments) == 10
        # 1 baseline + 7 pass1 (empty+6 groups) + 10 pass2 + 1 completeness = 19 << 33 flat LOO
        assert card.n_forward_passes == 19

    asyncio.run(_run_clean())

    # Case B: Auto-expansion triggered when top_k_groups=1 misses a strong factor in a 2nd group
    def missed_factor_scorer(state: dict[str, Any], qid: str, qspec: dict[str, Any]) -> dict[str, Any]:
        z = -1.2
        if "grp_0" in state and "k_0" in state["grp_0"]:
            z += 1.0  # strongest group -> expanded in Pass 2
        if "grp_3" in state and "k_4" in state["grp_3"]:
            z += 0.9  # 2nd strongest group -> missed when top_k_groups=1, caught by auto-expand!
        return {"noul": _sigmoid(z)}

    async def _run_auto_expand() -> None:
        backend = CallableMockBackend(missed_factor_scorer)
        engine = AttributionEngine(backend)
        cfg = AttributionConfig(
            force_explain=True,
            direct_loo_max_fragments=16,
            top_k_groups=1,
            expand_extra_groups=2,
        )
        cards = await engine.explain(state_30, questions, cfg)
        card = cards["q1"]
        assert card.strategy == "group_drilldown"
        assert card.completeness["expanded"] is True
        assert card.completeness["complete"] is True
        found_keys = {f.key for f in card.for_factors}
        assert {"grp_0.k_0", "grp_3.k_4"}.issubset(found_keys)

    asyncio.run(_run_auto_expand())


def test_exact_shapley5_or_and_traps_with_efficiency() -> None:
    state = {
        "trigger_a": "critical_alert",
        "trigger_b": "fraud_match",
        "inert_1": "id-100",
        "inert_2": "theme-light",
        "inert_3": "region-eu",
    }
    questions = {
        "q1": {
            "type": "choice",
            "instructions": "Action?",
            "criteria": {"block": "Block", "allow": "Allow"},
        }
    }

    # --- OR trap: EITHER trigger_a OR trigger_b alone pushes p(block) to ~0.98 ---
    def or_trap_scorer(st: dict[str, Any], qid: str, qspec: dict[str, Any]) -> dict[str, Any]:
        has_a = "trigger_a" in st and st["trigger_a"] != "[OMITTED]"
        has_b = "trigger_b" in st and st["trigger_b"] != "[OMITTED]"
        p_block = 0.98 if (has_a or has_b) else 0.15
        return {"probabilities": {"block": p_block, "allow": 1.0 - p_block}}

    async def _run_or() -> None:
        for method in ("delete", "placeholder"):
            backend = CallableMockBackend(or_trap_scorer)
            engine = AttributionEngine(backend)
            cfg = AttributionConfig(
                method=method,  # type: ignore[arg-type]
                force_explain=True,
                run_shapley5_on_incomplete=True,
                max_batch_size=16,
            )
            cards = await engine.explain(state, questions, cfg)
            card = cards["q1"]

            # LOO sees delta_prob == 0 for both redundant triggers -> incomplete!
            assert card.for_factors == []
            assert card.completeness["complete"] is False
            assert card.shapley_top5 is not None

            shap = card.shapley_top5
            assert shap["n_subsets"] == 32
            # At most 2 batches of 16 for the Shapley evaluation
            assert shap["n_forward_passes"] <= 31

            top2_keys = {v["key"] for v in shap["values"][:2]}
            assert top2_keys == {"trigger_a", "trigger_b"}
            # Symmetric Shapley split: each gets exactly (0.98 - 0.15) / 2 = 0.415
            for v in shap["values"][:2]:
                assert abs(v["phi_prob"] - 0.415) < 1e-9
            for v in shap["values"][2:]:
                assert abs(v["phi_prob"]) < 1e-9

            # Exact efficiency theorem: sum(phi_i) == f(S) - f(S \ C) on all 3 scales
            assert shap["efficiency_prob"]["max_abs_err"] < 1e-10
            assert shap["efficiency_logit"]["max_abs_err"] < 1e-10
            assert shap["efficiency_contrast"]["max_abs_err"] < 1e-10

    asyncio.run(_run_or())

    # --- AND trap: BOTH trigger_a AND trigger_b required ---
    def and_trap_scorer(st: dict[str, Any], qid: str, qspec: dict[str, Any]) -> dict[str, Any]:
        has_a = "trigger_a" in st and st["trigger_a"] != "[OMITTED]"
        has_b = "trigger_b" in st and st["trigger_b"] != "[OMITTED]"
        p_block = 0.90 if (has_a and has_b) else 0.10
        return {"probabilities": {"block": p_block, "allow": 1.0 - p_block}}

    async def _run_and() -> None:
        backend = CallableMockBackend(and_trap_scorer)
        engine = AttributionEngine(backend)
        frags = fragment_state(state)
        base = (await backend.evaluate_batch([(state, questions)]))[0]["q1"]
        empty = (await backend.evaluate_batch([({}, questions)]))[0]["q1"]
        shap = await engine.compute_shapley_top5(
            state,
            questions,
            "q1",
            frags,
            [f.id for f in frags],
            base,
            empty,
            AttributionConfig(max_batch_size=16),
        )
        assert shap["n_subsets"] == 32
        assert {v["key"] for v in shap["values"][:2]} == {"trigger_a", "trigger_b"}
        # Symmetric AND split: each gets (0.90 - 0.10) / 2 = 0.40
        for v in shap["values"][:2]:
            assert abs(v["phi_prob"] - 0.40) < 1e-9
        assert shap["efficiency_prob"]["max_abs_err"] < 1e-10
        assert shap["efficiency_logit"]["max_abs_err"] < 1e-10
        assert shap["efficiency_contrast"]["max_abs_err"] < 1e-10

    asyncio.run(_run_and())

    # --- Partial candidate subset C strictly smaller than S (7 fragments, k=5) ---
    state_7 = {
        "trigger_a": "critical_alert",
        "trigger_b": "fraud_match",
        "bg_boost": "always_present_signal",
        "bg_inert": "background_meta",
        "inert_1": "id-100",
        "inert_2": "theme-light",
        "inert_3": "region-eu",
    }

    def partial_or_scorer(st: dict[str, Any], qid: str, qspec: dict[str, Any]) -> dict[str, Any]:
        has_a = "trigger_a" in st
        has_b = "trigger_b" in st
        has_bg = "bg_boost" in st
        base_p = 0.35 if has_bg else 0.10
        p_block = 0.96 if (has_a or has_b) else base_p
        return {"probabilities": {"block": p_block, "allow": 1.0 - p_block}}

    async def _run_partial() -> None:
        backend = CallableMockBackend(partial_or_scorer)
        engine = AttributionEngine(backend)
        frags7 = fragment_state(state_7)
        by_key = {f.key: f.id for f in frags7}
        cands5 = [by_key["trigger_a"], by_key["trigger_b"], by_key["inert_1"], by_key["inert_2"], by_key["inert_3"]]
        base = (await backend.evaluate_batch([(state_7, questions)]))[0]["q1"]
        empty = (await backend.evaluate_batch([({}, questions)]))[0]["q1"]
        shap = await engine.compute_shapley_top5(
            state_7,
            questions,
            "q1",
            frags7,
            cands5,
            base,
            empty,
            AttributionConfig(ranking_scale="log_odds", max_batch_size=16),
        )
        # S \ C retains bg_boost (p=0.35), NOT empty_state (p=0.10)!
        expected_drop = 0.96 - 0.35
        assert abs(shap["efficiency_prob"]["total_drop"] - expected_drop) < 1e-9
        assert shap["efficiency_prob"]["max_abs_err"] < 1e-10
        assert shap["efficiency_logit"]["max_abs_err"] < 1e-10
        assert shap["efficiency_contrast"]["max_abs_err"] < 1e-10
        assert {v["key"] for v in shap["values"][:2]} == {"trigger_a", "trigger_b"}
        for v in shap["values"][:2]:
            assert abs(v["phi_prob"] - expected_drop / 2.0) < 1e-9

    asyncio.run(_run_partial())


def test_multi_question_b7_exact_parity_flat_and_drilldown() -> None:
    questions_3 = {
        "q_risk": {"type": "noul", "instructions": "High risk?"},
        "q_route": {
            "type": "choice",
            "instructions": "Route?",
            "criteria": {"auto": "Auto", "manual": "Manual"},
        },
        "q_urgent": {"type": "noul", "instructions": "Urgent?"},
    }

    # 20 fragments (5 groups x 4 leaves) so we can test BOTH flat_loo and group_drilldown!
    state = {
        f"sec_{g}": {f"f_{j}": j for j in range(4)}
        for g in range(5)
    }

    def multi_q_scorer(st: dict[str, Any], qid: str, qspec: dict[str, Any]) -> dict[str, Any]:
        if qid == "q_risk":
            z = -0.2 + (1.1 if "sec_0" in st and "f_1" in st["sec_0"] else 0.0)
            return {"noul": _sigmoid(z)}
        if qid == "q_route":
            z = 0.1 + (1.0 if "sec_2" in st and "f_3" in st["sec_2"] else 0.0)
            p_auto = _sigmoid(z)
            return {"probabilities": {"auto": p_auto, "manual": 1.0 - p_auto}}
        z = -0.1 + (0.9 if "sec_4" in st and "f_0" in st["sec_4"] else 0.0)
        return {"noul": _sigmoid(z)}

    async def _verify_mode(force_flat: bool) -> None:
        cfg = AttributionConfig(
            force_explain=True,
            force_flat_loo=force_flat,
            direct_loo_max_fragments=16,
            top_k_groups=2,
        )

        # Bundled 3-question run (B7)
        b_bundled = CallableMockBackend(multi_q_scorer)
        cards_bundled = await AttributionEngine(b_bundled).explain(state, questions_3, cfg, decision_id="d_b7")

        # 3 independent single-question runs
        single_total_items = 0
        for qid, qspec in questions_3.items():
            b_single = CallableMockBackend(multi_q_scorer)
            card_s = (await AttributionEngine(b_single).explain(state, {qid: qspec}, cfg, decision_id="d_b7"))[qid]
            single_total_items += b_single.total_items
            card_b = cards_bundled[qid]

            assert card_b.strategy == card_s.strategy
            assert card_b.chosen == card_s.chosen
            assert card_b.options == card_s.options
            assert card_b.empty_state_flag == card_s.empty_state_flag
            assert card_b.main_difference == card_s.main_difference
            assert card_b.completeness == card_s.completeness
            assert [f.to_dict() for f in card_b.for_factors] == [f.to_dict() for f in card_s.for_factors]
            assert [f.to_dict() for f in card_b.against_factors] == [f.to_dict() for f in card_s.against_factors]
            assert [f.to_dict() for f in card_b.all_measured_fragments] == [
                f.to_dict() for f in card_s.all_measured_fragments
            ]
            assert card_b.group_scores == card_s.group_scores

        # Bundling strictly reduces total forward passes vs 3 separate calls
        assert b_bundled.total_items < single_total_items

    asyncio.run(_verify_mode(force_flat=True))
    asyncio.run(_verify_mode(force_flat=False))


def test_engine_empty_state_input() -> None:
    q = {"q1": {"type": "noul", "instructions": "Yes?"}}
    backend = CallableMockBackend(lambda st, qid, qs: {"noul": 0.55})

    async def _run() -> None:
        engine = AttributionEngine(backend)
        c_dict = (await engine.explain({}, q, AttributionConfig(force_explain=True)))["q1"]
        assert c_dict.strategy == "empty_input"
        assert c_dict.empty_state_flag is True
        assert c_dict.completeness["complete"] is True
        assert c_dict.n_forward_passes == 1

        c_str = (await engine.explain("   ", q, AttributionConfig(force_explain=True)))["q1"]
        assert c_str.strategy == "empty_input"
        assert c_str.empty_state_flag is True

    asyncio.run(_run())


def test_log_odds_scale_main_difference_none_and_list_of_dicts() -> None:
    # 1. List of dicts inside JSON preserves order & cleans empty dict elements cleanly
    nested = {
        "items": [
            {"sku": "A1", "qty": 2},
            {"sku": "B2", "qty": 1},
        ],
        "tail": "keep",
    }
    frags = fragment_state(nested)
    by_key = {f.key: f for f in frags}
    abl_one = ablate_state(nested, frags, {by_key["items[0].sku"].id}, method="delete")
    assert abl_one == {"items": [{"qty": 2}, {"sku": "B2", "qty": 1}], "tail": "keep"}
    abl_both = ablate_state(
        nested, frags, {by_key["items[0].sku"].id, by_key["items[0].qty"].id}, method="delete"
    )
    assert abl_both == {"items": [{"sku": "B2", "qty": 1}], "tail": "keep"}

    # 2. Saturated probability where log-odds scale still catches the signal + main_difference=None when only against factors exist
    q = {
        "q1": {
            "type": "choice",
            "instructions": "Verdict?",
            "criteria": {"pass": "Pass", "fail": "Fail"},
        }
    }

    def saturated_scorer(st: dict[str, Any], qid: str, qspec: dict[str, Any]) -> dict[str, Any]:
        # Base logit is strongly positive (+4.5), one weak 'against' penalty (-1.5)
        z = 4.5 + (-1.5 if "penalty" in st else 0.0)
        p_pass = _sigmoid(z)
        return {"probabilities": {"pass": p_pass, "fail": 1.0 - p_pass}}

    async def _run() -> None:
        backend = CallableMockBackend(saturated_scorer)
        engine = AttributionEngine(backend)
        cards = await engine.explain(
            {"penalty": "minor_delay", "meta": "ok"},
            q,
            AttributionConfig(
                ranking_scale="log_odds",
                theta_logit=0.15,
                force_explain=True,
            ),
        )
        card = cards["q1"]
        assert card.ranking_scale == "log_odds"
        assert [f.key for f in card.against_factors] == ["penalty"]
        assert card.for_factors == []
        # All selected factors have delta_contrast < 0 -> main_difference must be None
        assert card.main_difference is None

    asyncio.run(_run())


def test_adr038_main_difference_never_picks_against_factor_even_with_positive_contrast() -> None:
    """ADR-038: WHY A NOT B (`main_difference`) must strictly pull toward A (`for_factors`).

    In a 4-option choice, an `against` factor (`delta_logit < 0`) can suppress runner-up B
    even more than A (yielding `delta_contrast > 0`). It must NOT be emitted as `main_difference`.
    """
    q = {
        "q1": {
            "type": "choice",
            "instructions": "Route?",
            "criteria": {"A": "Opt A", "B": "Opt B", "C": "Opt C", "D": "Opt D"},
        }
    }

    def four_class_scorer(st: dict[str, Any], qid: str, qspec: dict[str, Any]) -> dict[str, Any]:
        has_ag = "against_f" in st
        has_for = "for_f" in st
        if has_ag and not has_for:
            # Only `against_f`: chosen=A(0.44), runner_up=B(0.28)
            return {"probabilities": {"A": 0.44, "B": 0.28, "C": 0.22, "D": 0.06}}
        if not has_ag and not has_for:
            # Neither: removing `against_f` raises A (0.44->0.55 => AGAINST) and raises B more (0.28->0.39 => delta_contrast > 0)
            return {"probabilities": {"A": 0.55, "B": 0.39, "C": 0.04, "D": 0.02}}
        if has_ag and has_for:
            # Both present: chosen=A(0.50), runner_up=B(0.26); removing `for_f` gives (True, False) -> A drops 0.50->0.44 (FOR!)
            return {"probabilities": {"A": 0.50, "B": 0.26, "C": 0.18, "D": 0.06}}
        # Only `for_f` (removing `against_f` from both): A rises 0.50->0.58 (AGAINST) and B rises 0.26->0.38 (huge delta_contrast > 0!)
        return {"probabilities": {"A": 0.58, "B": 0.38, "C": 0.02, "D": 0.02}}

    async def _run() -> None:
        backend = CallableMockBackend(four_class_scorer)
        engine = AttributionEngine(backend)

        # Case 1: Only `against_f` is present -> even though delta_contrast > 0, main_difference MUST be None
        cards_only_ag = await engine.explain(
            {"against_f": "high_delay", "pad": "x"},
            q,
            AttributionConfig(ranking_scale="log_odds", theta_logit=0.10, force_explain=True),
        )
        c1 = cards_only_ag["q1"]
        assert c1.chosen == "A"
        assert c1.runner_up == "B"
        assert c1.for_factors == []
        assert [f.key for f in c1.against_factors] == ["against_f"]
        assert c1.against_factors[0].delta_contrast > 0.0
        assert c1.main_difference is None

        # Case 2: Both `against_f` and `for_f` are present -> main_difference MUST pick `for_f`
        cards_both = await engine.explain(
            {"against_f": "high_delay", "for_f": "sla_verified"},
            q,
            AttributionConfig(ranking_scale="log_odds", theta_logit=0.10, force_explain=True),
        )
        c2 = cards_both["q1"]
        assert c2.main_difference is not None
        assert c2.main_difference["key"] == "for_f"
        assert c2.main_difference["delta_logit"] > 0.0
        assert c2.main_difference["delta_contrast"] > 0.0

    asyncio.run(_run())


def test_e2_g5_integrity_row_counts_and_gpu_artifacts(tmp_path: Path) -> None:
    from mneme_d1.experiments.serving.schema import sha256_file
    from mneme_d1.experiments.attribution.score_e2 import (
        EXPECTED_EXACT_RAW_COUNTS,
        EXPECTED_MODEL_SAFETENSORS_SHA256,
        REQUIRED_E2_RUN_FILES,
        score_e2_g5,
    )

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    hash_lines = []
    for fn in ("calib.jsonl", "eval_main.jsonl", "eval_b4_order.jsonl", "eval_b7_multiq.jsonl"):
        p = data_dir / fn
        p.write_text("{}\n", encoding="utf-8")
        hash_lines.append(f"{sha256_file(p)}  {fn}")

    run_dir = tmp_path / "run"
    (run_dir / "raw").mkdir(parents=True)
    for fn in REQUIRED_E2_RUN_FILES:
        (run_dir / fn).write_text("ok\n", encoding="utf-8")
    (run_dir / "dataset_hashes.sha256").write_text("\n".join(hash_lines) + "\n", encoding="utf-8")
    cal = {"theta_prob": 0.02, "theta_logit": 0.15}
    (run_dir / "raw" / "calibrated_thresholds.json").write_text(json.dumps(cal), encoding="utf-8")

    full_rows = {fn: [{"error": None}] * cnt for fn, cnt in EXPECTED_EXACT_RAW_COUNTS.items()}
    full_rows["eval_shapley5.jsonl"] = [{"error": None}] * 48

    # 1. Clean local mock run passes without GPU artifacts
    r_ok = score_e2_g5(run_dir, data_dir, cal, full_rows, require_gpu_artifacts=False)
    assert r_ok["passed"] is True

    # 2. Truncated raw counts MUST fail E2-G5 even with 0 errors
    trunc_rows = dict(full_rows)
    trunc_rows["eval_delete.jsonl"] = [{"error": None}] * 179
    r_trunc = score_e2_g5(run_dir, data_dir, cal, trunc_rows, require_gpu_artifacts=False)
    assert r_trunc["passed"] is False
    assert any("eval_delete.jsonl" in m for m in r_trunc["row_count_mismatches"])

    # 3. require_gpu_artifacts=True fails when model_hashes.sha256 & server.log missing
    r_missing_gpu = score_e2_g5(run_dir, data_dir, cal, full_rows, require_gpu_artifacts=True)
    assert r_missing_gpu["passed"] is False
    assert set(r_missing_gpu["missing_gpu_artifacts"]) == {"model_hashes.sha256", "server.log"}

    # 4. Bad model.safetensors SHA-256 fails even with require_gpu_artifacts=False
    (run_dir / "model_hashes.sha256").write_text("0000deadbeef  model.safetensors\n", encoding="utf-8")
    (run_dir / "server.log").write_text("Flide started\n", encoding="utf-8")
    r_bad_sha = score_e2_g5(run_dir, data_dir, cal, full_rows, require_gpu_artifacts=False)
    assert r_bad_sha["passed"] is False
    assert r_bad_sha["model_hash_verified"] is False

    # 5. Exact pinned SHA-256 + non-empty server.log passes require_gpu_artifacts=True
    (run_dir / "model_hashes.sha256").write_text(
        f"{EXPECTED_MODEL_SAFETENSORS_SHA256}  model.safetensors\n", encoding="utf-8"
    )
    r_gpu_ok = score_e2_g5(run_dir, data_dir, cal, full_rows, require_gpu_artifacts=True)
    assert r_gpu_ok["passed"] is True
    assert r_gpu_ok["model_hash_verified"] is True


