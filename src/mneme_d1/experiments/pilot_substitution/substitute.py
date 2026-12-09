"""Value substitution of a single fragment (pilot P8, `protocols/P8-propose-verify-pilot-2026-12-09.md` §3.3).

A substitution replaces the VALUE of one fragment and keeps the shape of the input:
the number of fragments under `fragment_state()` must not change, otherwise the
proposed value is rejected as invalid (`SubstitutionError`).
"""

from __future__ import annotations

import copy
import json
from typing import Any

from mneme_d1.measure.fragments import (
    Fragment,
    _get_at_json_path,
    _set_at_json_path,
    fragment_state,
)

VALUE_FAMILIES: tuple[str, ...] = ("opposite", "typical", "moderate")
_SENT_END: str = ".!?\u3002\uff01\uff1f"


class SubstitutionError(ValueError):
    """Raised when a proposed value cannot be applied without changing the input shape."""


def fragment_value_text(state: dict[str, Any] | str, frag: Fragment) -> str:
    """Return the current value of a fragment as text (without the JSON key prefix)."""
    if frag.kind == "json_leaf":
        if not isinstance(state, dict) or frag.json_path is None:
            raise SubstitutionError(f"{frag.id}: json_leaf without dict state")
        val = _get_at_json_path(state, frag.json_path)
        if isinstance(val, bool):
            return "true" if val else "false"
        if val is None:
            return "null"
        if isinstance(val, (dict, list)):
            return json.dumps(val, ensure_ascii=False)
        return str(val)
    return frag.raw_text


def _coerce_like(original: Any, new_text: str, frag_id: str) -> Any:
    """Coerce proposed text to the JSON type of the original leaf value."""
    txt = new_text.strip()
    if isinstance(original, bool):
        low = txt.lower()
        if low in ("true", "yes"):
            return True
        if low in ("false", "no"):
            return False
        raise SubstitutionError(f"{frag_id}: cannot coerce {txt!r} to bool")
    if isinstance(original, int):
        try:
            return int(txt.replace(",", "").replace(" ", ""))
        except ValueError:
            try:
                return float(txt.replace(",", "."))
            except ValueError as exc:
                raise SubstitutionError(f"{frag_id}: cannot coerce {txt!r} to number") from exc
    if isinstance(original, float):
        try:
            return float(txt.replace(",", "."))
        except ValueError as exc:
            raise SubstitutionError(f"{frag_id}: cannot coerce {txt!r} to number") from exc
    if original is None or isinstance(original, (dict, list)):
        raise SubstitutionError(f"{frag_id}: unsupported leaf type {type(original).__name__}")
    return txt


def _apply_one(state: dict[str, Any] | str, frag: Fragment, new_text: str) -> dict[str, Any] | str:
    new_text = str(new_text).strip()
    if not new_text:
        raise SubstitutionError(f"{frag.id}: empty proposed value")
    if frag.kind in ("text_sentence", "json_text_sentence"):
        # Deterministic normalisation: a sentence keeps the terminal punctuation of the original.
        orig_tail = frag.raw_text.rstrip()[-1:] if frag.raw_text.strip() else ""
        if orig_tail in _SENT_END and new_text[-1:] not in _SENT_END:
            new_text = new_text + orig_tail
    if frag.kind == "text_sentence":
        if not isinstance(state, str) or frag.char_span is None:
            raise SubstitutionError(f"{frag.id}: text_sentence without str state")
        s, e = frag.char_span
        if state[s:e] != frag.raw_text:
            raise SubstitutionError(f"{frag.id}: char_span does not match raw_text")
        return state[:s] + new_text + state[e:]
    if not isinstance(state, dict) or frag.json_path is None:
        raise SubstitutionError(f"{frag.id}: JSON fragment without dict state")
    out = copy.deepcopy(state)
    cur = _get_at_json_path(out, frag.json_path)
    if frag.kind == "json_leaf":
        _set_at_json_path(out, frag.json_path, _coerce_like(cur, new_text, frag.id))
        return out
    if frag.kind == "json_text_sentence":
        if not isinstance(cur, str) or frag.char_span is None:
            raise SubstitutionError(f"{frag.id}: json_text_sentence without str field")
        s, e = frag.char_span
        if cur[s:e] != frag.raw_text:
            raise SubstitutionError(f"{frag.id}: char_span does not match raw_text")
        _set_at_json_path(out, frag.json_path, cur[:s] + new_text + cur[e:])
        return out
    raise SubstitutionError(f"{frag.id}: unsupported fragment kind {frag.kind!r}")


def substitute_fragments(
    state: dict[str, Any] | str,
    edits: list[tuple[Fragment, str]],
    *,
    lang: str = "en",
) -> dict[str, Any] | str:
    """Apply one or more value substitutions and verify that the input shape is preserved.

    `edits` are `(fragment, new_value_text)` pairs computed on the ORIGINAL `state`.
    Edits that share a text field are applied right-to-left so earlier spans stay valid.
    """
    if not edits:
        raise SubstitutionError("no edits")
    ids = [f.id for f, _ in edits]
    if len(set(ids)) != len(ids):
        raise SubstitutionError(f"duplicate fragment ids in edits: {ids}")
    orig_frags = fragment_state(state, lang=lang)
    orig_by_id = {f.id: f for f in orig_frags}
    for frag, new_text in edits:
        if frag.id not in orig_by_id or orig_by_id[frag.id].raw_text != frag.raw_text:
            raise SubstitutionError(f"{frag.id}: fragment does not belong to this state")
        if fragment_value_text(state, frag).strip() == str(new_text).strip():
            raise SubstitutionError(f"{frag.id}: proposed value equals the original")

    ordered = sorted(edits, key=lambda fe: (fe[0].char_span[0] if fe[0].char_span else -1), reverse=True)
    out: dict[str, Any] | str = state
    for frag, new_text in ordered:
        out = _apply_one(out, frag, new_text)

    new_frags = fragment_state(out, lang=lang)
    if len(new_frags) != len(orig_frags):
        raise SubstitutionError(
            f"fragment count changed {len(orig_frags)} -> {len(new_frags)} after editing {ids}"
        )
    edited = set(ids)
    for of, nf in zip(orig_frags, new_frags):
        if of.kind != nf.kind or of.key != nf.key:
            raise SubstitutionError(f"fragment layout changed at {of.id} after editing {ids}")
        if of.id not in edited and of.raw_text != nf.raw_text:
            raise SubstitutionError(f"untouched fragment {of.id} changed after editing {ids}")
    return out
