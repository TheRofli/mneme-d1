"""Targeted single-retry prompt builder (`protocols/E5-critic-2026-12-07.md` §3.5).

Passes ONLY the original format-v2 writer card + short structured violation hints —
NEVER raw full state, numeric deltas, probabilities, or NOTE flags (`ADR-034`).
"""

from __future__ import annotations

from typing import Any

from mneme_d1.writer.format_v2 import LANG_NAMES, build_writer_messages_v2

_VIOLATION_HINTS: dict[str, str] = {
    "format_invalid": "Follow the exact header order DECISION, FOR, AGAINST, WHY <decision> NOT <runner_up> with no extra lines.",
    "decision_mismatch": "Keep DECISION verbatim as in the card.",
    "hit_limit_truncated": "Write concise one-sentence bullets so the full output completes cleanly.",
    "unsolicited_note": "Do NOT write any NOTE section; stop immediately after WHY.",
    "forbidden_all_causes": "Never claim that all causes or all factors are listed.",
    "thinking_leak": "Output ONLY the formatted explanation with no <think> tags.",
    "delta_leak": "Do NOT include any delta, logit, or probability numbers.",
    "bad_or_missing_ref": "Include every fact id [Fk] from the card exactly once in its assigned section, or '- NONE' if empty.",
    "section_swap_or_order": "Keep every fact [Fk] in its exact card section (FOR/AGAINST/WHY) and exact card order.",
    "illogical_why": "In WHY, reference ONLY main_difference.id from the card (or '- NONE' if null).",
    "extra_number": "Use ONLY numbers that appear in the corresponding fact text; do not invent or alter numbers.",
    "unit_percent_dropped": "Keep the percent symbol '%' (or localized percent word) whenever the fact is a percentage.",
    "code_preservation": "Copy alphanumeric record/reference codes (e.g. EVL-ZH-10421) verbatim without inserting spaces or hyphens.",
    "script_contamination": "Write the entire bullet naturally in the target language without foreign script or untranslated words.",
    "bullet_lang_invalid": "Write every bullet in the requested target language.",
    "raw_field_copy": "Rewrite structured JSON field names into natural prose without underscores or dotted paths.",
    "duplicate_bullet": "Each distinct factor [Fk] must describe its own fact span, not copy another factor's sentence.",
    "status_token_dropped": "Explicitly preserve the status meaning of the field (e.g. down/unavailable, missing, overdue, expired).",
    "semantic_added_cause": "Remove any cause, detail, policy, or claim not directly stated in the fact span.",
    "semantic_meaning_flip": "Preserve the exact polarity (true/false, zero/nonzero) and exact subject/entity of the fact span.",
    "semantic_why_unfaithful": "In WHY, state ONLY the fact paraphrase and its measured direction from the card without speculating why.",
}


def build_retry_messages_v2(
    writer_card: dict[str, Any],
    lang: str,
    prev_output: str,
    violations: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build a targeted single-retry chat message list for format v2.

    Uses the exact base format-v2 prompt as the first user turn, adds the failed draft
    as an assistant turn, and appends concise machine-generated fix items as the retry turn.
    """
    base_msgs = build_writer_messages_v2(writer_card, lang)
    lang_name = LANG_NAMES[lang]

    fix_lines: list[str] = []
    seen: set[tuple[str, str | None]] = set()
    for v in violations:
        code = str(v.get("code") or "format_invalid")
        fid = v.get("fact_id")
        key = (code, str(fid) if fid is not None else None)
        if key in seen:
            continue
        seen.add(key)
        hint = _VIOLATION_HINTS.get(code, str(v.get("detail") or "Fix the formatting or fidelity error."))
        loc = f" [{fid}]" if fid else ""
        detail = str(v.get("detail") or "").strip()
        extra = f" ({detail})" if detail and code in ("code_preservation", "extra_number") else ""
        fix_lines.append(f"- {code}{loc}: {hint}{extra}")

    if not fix_lines:
        fix_lines.append("- Rewrite cleanly following every rule and keeping exact card facts.")

    retry_instruction = (
        f"Your previous output failed automated verification. Rewrite the ENTIRE explanation in {lang_name} "
        "from the Card above, fixing these specific issues:\n"
        + "\n".join(fix_lines[:8])
        + "\n\nOutput only the corrected format-v2 explanation starting with DECISION:"
    )

    return [
        base_msgs[0],
        base_msgs[1],
        {"role": "assistant", "content": prev_output.strip()},
        {"role": "user", "content": retry_instruction},
    ]
