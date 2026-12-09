"""Proposer prompt and parser for pilot P8 (`prompt_version = p8_v1`).

The proposer never selects factors. It only writes alternative VALUES for every fragment of
the input; which fragments matter is decided solely by measurement on elephant-1.
The proposer sees the record and the decision question, but no model probabilities, no
benchmark labels and no information about which fragments were planted.
"""

from __future__ import annotations

import json
import re
from typing import Any

from mneme_d1.experiments.pilot_substitution.substitute import VALUE_FAMILIES, fragment_value_text
from mneme_d1.measure.fragments import Fragment

P8_PROMPT_VERSION: str = "p8_v1"
P8_CHUNK_SIZE: int = 6
P8_MAX_STATE_CHARS: int = 9000
P8_MAX_NEW_TOKENS: int = 1600
P8_RETRY_MAX_NEW_TOKENS: int = 500

P8_SYSTEM: str = (
    "You edit records for a counterfactual sensitivity audit. You are given a record (JSON fields or "
    "sentences), the decision question the record is used for, and a list of fragments of the record. "
    "For each listed fragment write three alternative versions of ITS VALUE ONLY:\n"
    '- "opposite": the most contrasting plausible value, i.e. what the fragment would say if the fact '
    "were the other way round (for codes, ids, sizes, names: a clearly different but valid-looking value);\n"
    '- "typical": an ordinary, unremarkable value one would most often expect in such a record;\n'
    '- "moderate": a value between the original and the opposite (a milder change).\n'
    "Rules: keep the language of the fragment; keep the same kind of information and the same format "
    "(a sentence stays exactly one sentence; a code stays a code of the same pattern; a number stays a "
    "number; snake_case stays snake_case); do not mention other fragments; do not explain anything; "
    "all three versions must differ from the original and from each other. For a JSON field give only "
    "the new value, without the key.\n"
    "Answer with one JSON object and nothing else, with exactly the listed fragment ids as keys: "
    '{"F1": {"opposite": "...", "typical": "...", "moderate": "..."}, "F2": {...}}'
)


def render_state_for_prompt(state: dict[str, Any] | str) -> str:
    txt = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=1)
    if len(txt) > P8_MAX_STATE_CHARS:
        txt = txt[:P8_MAX_STATE_CHARS] + "\n[record truncated]"
    return txt


def render_question_for_prompt(questions: dict[str, Any], primary_qid: str) -> str:
    q = questions[primary_qid]
    lines = [f"Decision question: {q.get('instructions', '')}"]
    crit = q.get("criteria")
    if isinstance(crit, dict):
        lines.append("Options:")
        for k, v in crit.items():
            lines.append(f"- {k}: {v}")
    return "\n".join(lines)


def describe_fragment(state: dict[str, Any] | str, frag: Fragment) -> str:
    val = fragment_value_text(state, frag)
    if frag.kind == "json_leaf":
        return f"{frag.id} (JSON field `{frag.key}`, current value): {val}"
    return f"{frag.id} (sentence): {val}"


P8B_PROMPT_VERSION: str = "p8b_v1"
P8B_FAMILIES: tuple[str, ...] = ("opposite_a", "opposite_b", "placebo")
P8B_SYSTEM: str = (
    "You edit records for a counterfactual sensitivity audit. You are given a record (JSON fields or "
    "sentences), the decision question the record is used for, and a list of fragments of the record. "
    "For each listed fragment write three alternative versions of ITS VALUE ONLY:\n"
    '- "opposite_a": the natural opposite of the fact on the same scale, i.e. what the fragment would say '
    "if the fact were the other way round, without exaggeration and without simply adding a negation "
    "(for codes, ids, sizes, names: a clearly different but valid-looking value);\n"
    '- "opposite_b": the same opposite fact as opposite_a, but worded differently (other words or another '
    "concrete value with the same meaning);\n"
    '- "placebo": the ORIGINAL fact with exactly the same meaning, only reworded (synonyms, word order, '
    "number or unit format). If the value cannot be reworded without changing its meaning (a code, an id, "
    "a bare number, true/false), repeat the original value unchanged.\n"
    "Rules: keep the language of the fragment and correct grammar (agreement, case, word order); keep the "
    "same kind of information and the same format (a sentence stays exactly one sentence; a code stays a "
    "code of the same pattern; a number stays a number; snake_case stays snake_case); do not mention "
    "other fragments; do not explain anything. For a JSON field give only the new value, without the key.\n"
    "Answer with one JSON object and nothing else, with exactly the listed fragment ids as keys: "
    '{"F1": {"opposite_a": "...", "opposite_b": "...", "placebo": "..."}, "F2": {...}}'
)


def build_messages(
    state: dict[str, Any] | str,
    questions: dict[str, Any],
    primary_qid: str,
    frags: list[Fragment],
    *,
    variant: str = "p8",
) -> list[dict[str, str]]:
    if variant == "p8b":
        # Single user turn: some chat templates (Gemma) have no system role.
        body = (
            P8B_SYSTEM
            + "\n\n"
            + render_question_for_prompt(questions, primary_qid)
            + "\n\nRecord:\n"
            + render_state_for_prompt(state)
            + "\n\nFragments to edit:\n"
            + "\n".join(describe_fragment(state, f) for f in frags)
        )
        return [{"role": "user", "content": body}]
    user = (
        render_question_for_prompt(questions, primary_qid)
        + "\n\nRecord:\n"
        + render_state_for_prompt(state)
        + "\n\nFragments to edit:\n"
        + "\n".join(describe_fragment(state, f) for f in frags)
    )
    return [{"role": "system", "content": P8_SYSTEM}, {"role": "user", "content": user}]


def chunk_fragments(frags: list[Fragment], size: int = P8_CHUNK_SIZE) -> list[list[Fragment]]:
    return [frags[i : i + size] for i in range(0, len(frags), size)]


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = _FENCE_RE.sub("", _THINK_RE.sub("", text)).strip()
    start = cleaned.find("{")
    if start < 0:
        return None
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(cleaned[start:])
    except json.JSONDecodeError:
        end = cleaned.rfind("}")
        if end <= start:
            return None
        try:
            obj = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
    return obj if isinstance(obj, dict) else None


def parse_proposals(
    text: str, frag_ids: list[str], families: tuple[str, ...] = VALUE_FAMILIES
) -> dict[str, dict[str, str]]:
    """Parse proposer output into `{fragment_id: {family: value_text}}` (only well-formed entries)."""
    obj = _extract_json_object(text)
    out: dict[str, dict[str, str]] = {}
    if obj is None:
        return out
    for fid in frag_ids:
        entry = obj.get(fid)
        if not isinstance(entry, dict):
            continue
        vals: dict[str, str] = {}
        for fam in families:
            v = entry.get(fam)
            if isinstance(v, bool):
                v = "true" if v else "false"
            if isinstance(v, (int, float)):
                v = str(v)
            if isinstance(v, str) and v.strip():
                vals[fam] = v.strip()
        if vals:
            out[fid] = vals
    return out
