"""Format v2 structured card builder and 6-language writer prompts (ADR-034).

Strict rules implemented from `protocols/E4-writer-lora-2026-12-05.md` §4 (Edits #1 & #2):
1. The LLM NEVER receives numeric deltas (`delta_prob`, `delta_logit`, `delta_contrast`),
   option probabilities, raw full state, or `NOTE` flags (`coverage_status`,
   `empty_state_flag`, `format_unstable`).
2. `WHY <decision> NOT <runner_up>:` is strictly a paraphrase of the `main_difference`
   fact plus its measured direction (`toward_chosen` / `against_runner_up`), NEVER an
   explanation of *why* the model reacted that way.
3. The LLM does NOT output a `NOTE:` section (inserted deterministically by `renderer.py`).
"""

from __future__ import annotations

import json
from typing import Any

SUPPORTED_LANGS: tuple[str, ...] = ("en", "ru", "es", "de", "fr", "zh")

LANG_NAMES: dict[str, str] = {
    "en": "English",
    "ru": "Russian",
    "es": "Spanish",
    "de": "German",
    "fr": "French",
    "zh": "Chinese",
}

DIRECTION_LABELS: dict[str, str] = {
    "boosted_chosen": "shifted_toward_chosen",
    "suppressed_runner_up": "weakened_runner_up",
    "both_boosted_chosen_and_suppressed_runner_up": "shifted_toward_chosen_and_weakened_runner_up",
}

SYSTEM_V2: str = (
    "You write concise, faithful explanations of automated decisions. "
    "Use ONLY the facts given in the card. "
    "Never add reasons, causes, speculation, numbers, or details that are not in the fact text. "
    "Never write a NOTE section and never claim that all causes are listed."
)

RULES_V2: str = """Write the explanation for the card below in {L}. Follow every rule exactly.

Rules:
1. Every fact listed in "for" must appear exactly once under FOR. Every fact listed in "against" must appear exactly once under AGAINST. Keep the exact order and section from the card even if surprising: placement was measured.
2. Under WHY <decision> NOT <runner_up>, write exactly one bullet for "main_difference": paraphrase ONLY the fact text and state its measured direction (toward <decision> or against <runner_up>). Do NOT explain WHY the model reacted that way and do NOT add any causal inference beyond the fact text. If "main_difference" is null, write "- NONE".
3. Each bullet starts with the fact id in square brackets, e.g. "- [F1] ...", followed by one short, natural sentence in {L} that preserves the exact meaning of the fact. If a fact is a data field like "order.paid: false" or "days_late: 11", rewrite it into natural {L} prose without copying raw field names with underscores/dots, while preserving the exact value (true/false/number).
4. If FOR, AGAINST, or WHY has no facts, write exactly one line: "- NONE".
5. Keep the section headers DECISION, FOR, AGAINST, WHY, NOT, NONE and the option names (<decision>, <runner_up>) verbatim as in the card. Write only the fact sentences in {L}.
6. Do NOT output any NOTE section, coverage statement, probability, or shift number. Stop immediately after the WHY section.

Output format:
DECISION: <decision>
FOR:
- [Fk] <sentence in {L}>
AGAINST:
- [Fk] <sentence in {L}>
WHY <decision> NOT <runner_up>:
- [Fk] <fact paraphrase + measured direction in {L}>"""

EX_CARD_V2: dict[str, Any] = {
    "question": "What should be done with this delivery compensation claim?",
    "decision": "compensate",
    "runner_up": "escalate",
    "for": [
        {"id": "F1", "fact": "delivery.days_late: 11"},
        {"id": "F3", "fact": "carrier.confirmed_delay: true"},
    ],
    "against": [
        {"id": "F2", "fact": "customer.chose_express_shipping: false"},
    ],
    "main_difference": {
        "id": "F3",
        "fact": "carrier.confirmed_delay: true",
        "measured_direction": "shifted_toward_chosen",
    },
}

EX_OUT_V2: dict[str, str] = {
    "en": (
        "DECISION: compensate\n"
        "FOR:\n"
        "- [F1] The delivery arrived 11 days late.\n"
        "- [F3] The carrier confirmed the delay.\n"
        "AGAINST:\n"
        "- [F2] The customer did not select express shipping.\n"
        "WHY compensate NOT escalate:\n"
        "- [F3] The carrier confirmed the delay, which shifted the choice toward compensate over escalate."
    ),
    "ru": (
        "DECISION: compensate\n"
        "FOR:\n"
        "- [F1] Доставка опоздала на 11 дней.\n"
        "- [F3] Перевозчик подтвердил задержку.\n"
        "AGAINST:\n"
        "- [F2] Клиент не выбирал экспресс-доставку.\n"
        "WHY compensate NOT escalate:\n"
        "- [F3] Перевозчик подтвердил задержку — этот факт сдвинул выбор в пользу compensate, а не escalate."
    ),
    "es": (
        "DECISION: compensate\n"
        "FOR:\n"
        "- [F1] La entrega llegó con 11 días de retraso.\n"
        "- [F3] El transportista confirmó el retraso.\n"
        "AGAINST:\n"
        "- [F2] El cliente no seleccionó envío exprés.\n"
        "WHY compensate NOT escalate:\n"
        "- [F3] El transportista confirmó el retraso, lo que desplazó la elección hacia compensate frente a escalate."
    ),
    "de": (
        "DECISION: compensate\n"
        "FOR:\n"
        "- [F1] Die Lieferung traf 11 Tage verspätet ein.\n"
        "- [F3] Der Versanddienstleister bestätigte die Verzögerung.\n"
        "AGAINST:\n"
        "- [F2] Der Kunde wählte keinen Expressversand.\n"
        "WHY compensate NOT escalate:\n"
        "- [F3] Der Versanddienstleister bestätigte die Verzögerung; dies verschob die Wahl hin zu compensate statt escalate."
    ),
    "fr": (
        "DECISION: compensate\n"
        "FOR:\n"
        "- [F1] La livraison est arrivée avec 11 jours de retard.\n"
        "- [F3] Le transporteur a confirmé le retard.\n"
        "AGAINST:\n"
        "- [F2] Le client n'a pas choisi la livraison express.\n"
        "WHY compensate NOT escalate:\n"
        "- [F3] Le transporteur a confirmé le retard, ce qui a orienté le choix vers compensate plutôt que escalate."
    ),
    "zh": (
        "DECISION: compensate\n"
        "FOR:\n"
        "- [F1] 货物延迟了11天送达。\n"
        "- [F3] 承运商已确认延误。\n"
        "AGAINST:\n"
        "- [F2] 客户未选择加急配送。\n"
        "WHY compensate NOT escalate:\n"
        "- [F3] 承运商已确认延误，该事实使选择偏向 compensate 而非 escalate。"
    ),
}


def _extract_question_text(measured_card: dict[str, Any]) -> str:
    q = measured_card.get("question")
    if isinstance(q, dict):
        return str(q.get("instructions") or q.get("text") or "").strip()
    return str(q or "").strip()


def build_writer_card_v2(measured_card: dict[str, Any]) -> dict[str, Any]:
    """Convert a measured attribution card into a clean LLM-facing writer card v2.

    Strips all numeric attribution deltas, option probabilities, raw state, and
    coverage/instability flags so the LLM sees ONLY measured fact spans and directions.
    """
    chosen = str(measured_card["chosen"])
    runner_up_raw = measured_card.get("runner_up")
    runner_up = str(runner_up_raw) if runner_up_raw is not None else ""

    for_items = [
        {"id": str(f["id"]), "fact": str(f["span"])}
        for f in (measured_card.get("for_factors") or [])
    ]
    against_items = [
        {"id": str(f["id"]), "fact": str(f["span"])}
        for f in (measured_card.get("against_factors") or [])
    ]

    for_ids = {str(f["id"]) for f in (measured_card.get("for_factors") or [])}
    against_ids = {str(f["id"]) for f in (measured_card.get("against_factors") or [])}

    md_raw = measured_card.get("main_difference")
    main_diff: dict[str, Any] | None = None
    if isinstance(md_raw, dict) and md_raw.get("id") and md_raw.get("span") is not None:
        md_id = str(md_raw["id"])
        dc = md_raw.get("delta_contrast")
        dl = md_raw.get("delta_logit")
        dp = md_raw.get("delta_prob")
        # ADR-038: WHY A NOT B must strictly pull toward chosen option A (never AGAINST
        # or negative contrast/shift); otherwise emit main_difference=None -> "- NONE".
        pulls_against = (
            md_id in against_ids
            or (dc is not None and float(dc) <= 0.0)
            or (dl is not None and float(dl) <= 0.0)
            or (dp is not None and float(dp) <= 0.0)
            or (bool(for_ids or against_ids) and md_id not in for_ids)
        )
        if not pulls_against:
            raw_role = str(md_raw.get("role") or "boosted_chosen")
            main_diff = {
                "id": md_id,
                "fact": str(md_raw["span"]),
                "measured_direction": DIRECTION_LABELS.get(raw_role, "shifted_toward_chosen"),
            }

    return {
        "question": _extract_question_text(measured_card),
        "decision": chosen,
        "runner_up": runner_up,
        "for": for_items,
        "against": against_items,
        "main_difference": main_diff,
    }


def build_writer_messages_v2(writer_card: dict[str, Any], lang: str) -> list[dict[str, str]]:
    """Build chat messages (system + user with 1 in-language example) for format v2."""
    if lang not in LANG_NAMES:
        raise ValueError(f"Unsupported writer language: {lang!r} (expected one of {SUPPORTED_LANGS})")
    lang_name = LANG_NAMES[lang]
    user_content = (
        RULES_V2.replace("{L}", lang_name)
        + "\n\nExample card:\n"
        + json.dumps(EX_CARD_V2, ensure_ascii=False)
        + "\n\nExample output:\n"
        + EX_OUT_V2[lang]
        + "\n\nCard:\n"
        + json.dumps(writer_card, ensure_ascii=False)
        + "\n\nOutput:"
    )
    return [
        {"role": "system", "content": SYSTEM_V2},
        {"role": "user", "content": user_content},
    ]
