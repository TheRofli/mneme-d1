"""Format-preserving state fragmenter and perturbation operator (Stage E2, B2 + E1.3.3).

Stage E1.3.3 demonstrated that cosmetic edits (whitespace reformatting or JSON key
reordering) perturb `elephant-1` probabilities by p95 = 0.05–0.10. Every ablation in
this module therefore strictly preserves:
- Exact JSON key insertion order for all untouched keys.
- Exact untouched character spans, paragraphs, and newlines in plain text and long
  JSON string fields.
"""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

FragmentKind = Literal["json_leaf", "text_sentence", "json_text_sentence"]
AblationMethod = Literal["delete", "placeholder"]

# Abbreviations that never end a sentence even when followed by an uppercase word or digit.
_TIER_A_ABBREVS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "st",
        "vs",
        "no",
        "fig",
        "approx",
        "e.g",
        "i.e",
        "u.s",
        "u.k",
        # Russian non-terminal abbreviations
        "г",
        "гг",
        "ул",
        "д",
        "кв",
        "пр",
        "стр",
        "им",
        "см",
        "ст",
        "п",
        "т.е",
        # German / French / Spanish non-terminal abbreviations
        "z.b",
        "bzw",
        "nr",
        "ca",
        "d.h",
        "u.a",
        "vgl",
        "abs",
        "tel",
        "m",
        "mme",
        "mlle",
        "mm",
        "av",
        "bd",
        "env",
        "p.ex",
        "p.ej",
        "sr",
        "sra",
        "srta",
        "núm",
        "num",
        "ud",
        "uds",
    }
)

# Abbreviations that do not split before lowercase, digits, punctuation, or other abbreviations,
# but MAY terminate a sentence when followed by a normal capitalized new sentence.
_TIER_B_ABBREVS: frozenset[str] = frozenset(
    {
        "jr",
        "inc",
        "ltd",
        "corp",
        "etc",
        "usw",
        "u.s.w",
        "gmbh",
        "s.a",
        "s.l",
        "руб",
        "коп",
        "тыс",
        "млн",
        "млрд",
        "т.д",
        "т.п",
        "др",
    }
)

_ALL_ABBREVS: frozenset[str] = _TIER_A_ABBREVS | _TIER_B_ABBREVS
_CLOSING_CHARS: str = "\"'»”’)]}」』】）〉》"
_OPENING_SENT_CHARS: str = "\"'«“([•*-—「『【（〈《"
_CJK_TERMINATORS: str = "。！？"
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CJK_MIN_LONG_FIELD_CHARS: int = 45

_PLACEHOLDERS_BY_LANG: dict[str, str] = {
    "en": "[OMITTED]",
    "ru": "[ПРОПУЩЕНО]",
    "es": "[OMITIDO]",
    "de": "[AUSGELASSEN]",
    "fr": "[OMIS]",
    "zh": "[已省略]",
}

_PARAGRAPH_SPLIT_RE = re.compile(r"\r?\n[ \t]*\r?\n+")
_LINE_SPLIT_RE = re.compile(r"\r?\n")
_LIST_MARKER_RE = re.compile(r"^(?:\d{1,3}|[A-Za-zА-Яа-я])\.$")

_DELETED = object()


@dataclass(frozen=True)
class Fragment:
    """Single atomic fragment of a JSON or plain-text state."""

    id: str
    key: str
    group_id: str
    raw_text: str
    kind: FragmentKind
    char_span: tuple[int, int] | None = None
    json_path: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["char_span"] is not None:
            d["char_span"] = list(d["char_span"])
        if d["json_path"] is not None:
            d["json_path"] = list(d["json_path"])
        return d


def placeholder_for_lang(lang: str) -> str:
    """Return neutral omission placeholder for `en`, `ru`, `es`, `de`, `fr`, `zh`."""
    code = lang.strip().lower().split("-")[0].split("_")[0]
    return _PLACEHOLDERS_BY_LANG.get(code, "[OMITTED]")


def empty_state_for(state: dict[str, Any] | str) -> dict[str, Any] | str:
    """Return the canonical empty state (`{}` for dict, `""` for str)."""
    if isinstance(state, dict):
        return {}
    if isinstance(state, str):
        return ""
    raise TypeError(f"Unsupported state type for empty_state_for: {type(state).__name__}")


def _extract_word_before_dot(line: str, dot_idx: int) -> str:
    """Return the token immediately preceding `line[dot_idx]` (preserving internal dots like `e.g`)."""
    j = dot_idx - 1
    while j >= 0 and (line[j].isalnum() or line[j] in (".", "-", "_")):
        j -= 1
    return line[j + 1 : dot_idx].strip(".\"'«“([{")


def _extract_next_word(line: str, start_idx: int) -> str:
    j = start_idx
    while j < len(line) and (line[j].isalnum() or line[j] in (".", "-", "_")):
        j += 1
    return line[start_idx:j].rstrip(".").lower()


def _split_line_sentences(line: str, base_offset: int) -> list[tuple[str, tuple[int, int]]]:
    """Split a single non-newline line into sentences with exact `(start, end)` offsets."""
    n = len(line)
    # Trim outer horizontal whitespace while keeping exact offsets
    left_trim = 0
    while left_trim < n and line[left_trim] in (" ", "\t"):
        left_trim += 1
    right_trim = n
    while right_trim > left_trim and line[right_trim - 1] in (" ", "\t"):
        right_trim -= 1
    if left_trim >= right_trim:
        return []

    spans: list[tuple[str, tuple[int, int]]] = []
    sent_start = left_trim
    i = left_trim

    while i < right_trim:
        ch = line[i]
        # Full-width CJK sentence terminators split WITHOUT requiring a following space.
        if ch in _CJK_TERMINATORS:
            punct_end = i + 1
            while punct_end < right_trim and line[punct_end] in (_CJK_TERMINATORS + "!?…"):
                punct_end += 1
            close_end = punct_end
            while close_end < right_trim and line[close_end] in _CLOSING_CHARS:
                close_end += 1

            seg_end = close_end
            while seg_end > sent_start and line[seg_end - 1] in (" ", "\t", "\u3000"):
                seg_end -= 1
            if seg_end > sent_start:
                spans.append(
                    (
                        line[sent_start:seg_end],
                        (base_offset + sent_start, base_offset + seg_end),
                    )
                )

            next_non_ws = close_end
            while next_non_ws < right_trim and line[next_non_ws] in (" ", "\t", "\u3000"):
                next_non_ws += 1
            sent_start = next_non_ws
            i = next_non_ws
            continue

        if ch not in (".", "!", "?", "…"):
            i += 1
            continue

        punct_start = i
        punct_end = i + 1
        while punct_end < right_trim and line[punct_end] in (".", "!", "?", "…"):
            punct_end += 1
        punct_str = line[punct_start:punct_end]

        close_end = punct_end
        while close_end < right_trim and line[close_end] in _CLOSING_CHARS:
            close_end += 1

        if close_end >= right_trim:
            break

        # Must be followed by horizontal whitespace to split inside a line
        if line[close_end] not in (" ", "\t"):
            i = close_end
            continue

        next_non_ws = close_end
        while next_non_ws < right_trim and line[next_non_ws] in (" ", "\t"):
            next_non_ws += 1
        if next_non_ws >= right_trim:
            break

        next_ch = line[next_non_ws]
        should_split = False

        if "!" in punct_str or "?" in punct_str:
            should_split = True
        elif punct_str == ".":
            chunk_so_far = line[sent_start:punct_end].strip()
            if _LIST_MARKER_RE.match(chunk_so_far):
                should_split = False
            else:
                prev_tok = _extract_word_before_dot(line, punct_start)
                prev_lower = prev_tok.lower()
                is_single_initial = len(prev_tok) == 1 and prev_tok.isalpha() and prev_tok.isupper()
                if is_single_initial or prev_lower in _TIER_A_ABBREVS:
                    should_split = False
                elif prev_lower in _TIER_B_ABBREVS:
                    next_word = _extract_next_word(line, next_non_ws)
                    if next_ch.isupper() and next_word not in _ALL_ABBREVS:
                        should_split = True
                    else:
                        should_split = False
                else:
                    if next_ch.isupper() or next_ch.isdigit() or next_ch in _OPENING_SENT_CHARS:
                        should_split = True
                    else:
                        should_split = False
        else:
            # Ellipsis `...` or `…`: split if next char starts a new sentence
            if next_ch.isupper() or next_ch.isdigit() or next_ch in _OPENING_SENT_CHARS:
                should_split = True

        if should_split:
            seg_end = close_end
            while seg_end > sent_start and line[seg_end - 1] in (" ", "\t"):
                seg_end -= 1
            if seg_end > sent_start:
                spans.append(
                    (
                        line[sent_start:seg_end],
                        (base_offset + sent_start, base_offset + seg_end),
                    )
                )
            sent_start = next_non_ws
            i = next_non_ws
        else:
            i = close_end

    # Flush remainder of the line
    rem_start = sent_start
    while rem_start < right_trim and line[rem_start] in (" ", "\t"):
        rem_start += 1
    rem_end = right_trim
    while rem_end > rem_start and line[rem_end - 1] in (" ", "\t"):
        rem_end -= 1
    if rem_end > rem_start:
        spans.append(
            (
                line[rem_start:rem_end],
                (base_offset + rem_start, base_offset + rem_end),
            )
        )

    return spans


def split_sentences_with_spans(
    text: str,
    lang: str = "en",
) -> list[tuple[str, tuple[int, int]]]:
    """Split multilingual (`en/ru/es/de/fr/zh`) text into sentences with exact `(start, end)` spans."""
    _ = lang  # Rules are jointly multilingual (Latin/Cyrillic/CJK); kept for API consistency.
    if not text or not text.strip():
        return []

    out: list[tuple[str, tuple[int, int]]] = []
    pos = 0
    for m in _LINE_SPLIT_RE.finditer(text):
        line_start = pos
        line_end = m.start()
        if line_end > line_start:
            out.extend(_split_line_sentences(text[line_start:line_end], line_start))
        pos = m.end()
    if pos < len(text):
        out.extend(_split_line_sentences(text[pos:], pos))
    return out


def _split_paragraphs_with_spans(text: str) -> list[tuple[int, int]]:
    """Return `(start, end)` spans of non-empty paragraphs separated by blank lines."""
    if not text or not text.strip():
        return []
    para_spans: list[tuple[int, int]] = []
    pos = 0
    for m in _PARAGRAPH_SPLIT_RE.finditer(text):
        if text[pos : m.start()].strip():
            para_spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text) and text[pos:].strip():
        para_spans.append((pos, len(text)))
    return para_spans


def _fragment_plain_text(
    text: str,
    *,
    lang: str,
    flat_group_size: int,
) -> list[Fragment]:
    para_spans = _split_paragraphs_with_spans(text)
    fragments: list[Fragment] = []
    sent_global_idx = 0

    for p_idx, (p_start, p_end) in enumerate(para_spans):
        para_text = text[p_start:p_end]
        rel_sents = split_sentences_with_spans(para_text, lang=lang)
        n_sents = len(rel_sents)
        chunk_para = n_sents > 12

        for local_idx, (sent_str, (rel_s, rel_e)) in enumerate(rel_sents):
            abs_span = (p_start + rel_s, p_start + rel_e)
            if chunk_para:
                gid = f"para_{p_idx}_chunk_{local_idx // flat_group_size}"
            else:
                gid = f"para_{p_idx}"
            fragments.append(
                Fragment(
                    id=f"F{len(fragments) + 1}",
                    key=f"sent_{sent_global_idx}",
                    group_id=gid,
                    raw_text=sent_str,
                    kind="text_sentence",
                    char_span=abs_span,
                    json_path=None,
                )
            )
            sent_global_idx += 1

    return fragments


def _fragment_json(
    state: dict[str, Any],
    *,
    lang: str,
    flat_group_size: int,
    min_long_field_chars: int,
) -> list[Fragment]:
    if not state:
        return []

    raw_items: list[dict[str, Any]] = []

    def _walk(obj: Any, path: tuple[str, ...], dot: str) -> None:
        if isinstance(obj, dict):
            if not obj:
                raw_items.append(
                    {
                        "key": dot,
                        "group_id": path[0],
                        "raw_text": f"{dot}: {{}}",
                        "kind": "json_leaf",
                        "char_span": None,
                        "json_path": path,
                    }
                )
                return
            for k, v in obj.items():
                ks = str(k)
                next_dot = f"{dot}.{ks}" if dot else ks
                _walk(v, path + (ks,), next_dot)
            return

        if isinstance(obj, list):
            if not obj:
                raw_items.append(
                    {
                        "key": dot,
                        "group_id": path[0],
                        "raw_text": f"{dot}: []",
                        "kind": "json_leaf",
                        "char_span": None,
                        "json_path": path,
                    }
                )
                return
            for idx, v in enumerate(obj):
                _walk(v, path + (str(idx),), f"{dot}[{idx}]")
            return

        # Scalar leaf (CJK uses a compact >=45-char threshold because Han characters are denser)
        if isinstance(obj, str):
            eff_min_chars = (
                min(min_long_field_chars, _CJK_MIN_LONG_FIELD_CHARS)
                if _CJK_CHAR_RE.search(obj)
                else min_long_field_chars
            )
            if len(obj) >= eff_min_chars:
                sents = split_sentences_with_spans(obj, lang=lang)
                if len(sents) >= 2:
                    for s_idx, (sent_str, span) in enumerate(sents):
                        raw_items.append(
                            {
                                "key": f"{dot}[{s_idx}]",
                                "group_id": dot,
                                "raw_text": sent_str,
                                "kind": "json_text_sentence",
                                "char_span": span,
                                "json_path": path,
                            }
                        )
                    return

        raw_items.append(
            {
                "key": dot,
                "group_id": path[0],
                "raw_text": f"{dot}: {obj}",
                "kind": "json_leaf",
                "char_span": None,
                "json_path": path,
            }
        )

    for top_k, top_v in state.items():
        ks = str(top_k)
        _walk(top_v, (ks,), ks)

    # If a flat JSON has > 12 top-level scalar leaves, group consecutive ones into chunks
    # of `flat_group_size` so flat JSON benefits from hierarchical group drill-down.
    flat_scalar_indices = [
        idx
        for idx, item in enumerate(raw_items)
        if item["kind"] == "json_leaf" and len(item["json_path"]) == 1
    ]
    if len(flat_scalar_indices) > 12:
        for order_pos, item_idx in enumerate(flat_scalar_indices):
            raw_items[item_idx]["group_id"] = f"group_{order_pos // flat_group_size}"

    return [
        Fragment(
            id=f"F{idx + 1}",
            key=item["key"],
            group_id=item["group_id"],
            raw_text=item["raw_text"],
            kind=item["kind"],
            char_span=item["char_span"],
            json_path=item["json_path"],
        )
        for idx, item in enumerate(raw_items)
    ]


def fragment_state(
    state: dict[str, Any] | str,
    lang: str = "en",
    flat_group_size: int = 4,
    min_long_field_chars: int = 120,
) -> list[Fragment]:
    """Decompose a JSON dict or plain text state into atomic `Fragment` objects."""
    if flat_group_size < 1:
        raise ValueError(f"flat_group_size must be >= 1, got {flat_group_size}")
    if isinstance(state, dict):
        return _fragment_json(
            state,
            lang=lang,
            flat_group_size=flat_group_size,
            min_long_field_chars=min_long_field_chars,
        )
    if isinstance(state, str):
        return _fragment_plain_text(
            state,
            lang=lang,
            flat_group_size=flat_group_size,
        )
    raise TypeError(f"Unsupported state type for fragment_state: {type(state).__name__}")


def _apply_text_span_ablations(
    text: str,
    spans: list[tuple[int, int]],
    *,
    method: AblationMethod,
    lang: str,
) -> str:
    """Apply exact reverse-offset deletions or placeholder replacements on a string."""
    if not spans:
        return text

    # Sort descending by start offset so earlier offsets stay valid throughout splicing.
    ordered = sorted(spans, key=lambda sp: (sp[0], sp[1]), reverse=True)
    buf = text

    if method == "placeholder":
        token = placeholder_for_lang(lang)
        for start, end in ordered:
            buf = buf[:start] + token + buf[end:]
        return buf

    if method != "delete":
        raise ValueError(f"Unsupported ablation method: {method!r}")

    for start, end in ordered:
        left = buf[:start]
        right = buf[end:]

        left_line_start = left.rfind("\n") + 1
        left_on_line = left[left_line_start:]
        right_nl_idx = right.find("\n")
        right_on_line = right if right_nl_idx == -1 else right[:right_nl_idx]

        # Handle optional trailing \r on Windows CRLF lines cleanly
        left_empty = left_on_line.strip(" \t\r") == ""
        right_empty = right_on_line.strip(" \t\r") == ""

        if left_empty and right_empty:
            left_clean = left[:left_line_start]
            right_clean = "" if right_nl_idx == -1 else right[right_nl_idx + 1 :]
            if left_clean == "":
                buf = right_clean.lstrip("\r\n")
            elif right_clean == "":
                buf = left_clean.rstrip("\r\n")
            else:
                if (left_clean.endswith("\n\n") or left_clean.endswith("\r\n\r\n")) and right_clean.startswith(
                    ("\n", "\r\n")
                ):
                    buf = left_clean + right_clean.lstrip("\r\n")
                else:
                    buf = left_clean + right_clean
        else:
            if left_empty:
                buf = left + right.lstrip(" \t")
            elif right_empty:
                buf = left.rstrip(" \t") + right
            else:
                if left.endswith((" ", "\t")) and right.startswith((" ", "\t")):
                    buf = left + right.lstrip(" \t")
                else:
                    buf = left + right

    return buf


def _set_at_json_path(root: Any, path: tuple[str, ...], value: Any) -> None:
    cur = root
    for step in path[:-1]:
        if isinstance(cur, dict):
            cur = cur[step]
        elif isinstance(cur, list):
            cur = cur[int(step)]
        else:
            raise TypeError(f"Cannot traverse path {path!r} through {type(cur).__name__}")
    last = path[-1]
    if isinstance(cur, dict):
        cur[last] = value
    elif isinstance(cur, list):
        cur[int(last)] = value
    else:
        raise TypeError(f"Cannot assign path {path!r} on {type(cur).__name__}")


def _get_at_json_path(root: Any, path: tuple[str, ...]) -> Any:
    cur = root
    for step in path:
        if isinstance(cur, dict):
            cur = cur[step]
        elif isinstance(cur, list):
            cur = cur[int(step)]
        else:
            raise TypeError(f"Cannot traverse path {path!r} through {type(cur).__name__}")
    return cur


def _prune_deleted(node: Any, orig_node: Any) -> Any:
    """Rebuild containers in exact original order, dropping `_DELETED` leaves and newly empty ancestors."""
    if isinstance(node, dict):
        rebuilt: dict[Any, Any] = {}
        for k, v in node.items():
            if v is _DELETED:
                continue
            if isinstance(v, (dict, list)):
                cleaned = _prune_deleted(v, orig_node[k])
                if cleaned is _DELETED:
                    continue
                rebuilt[k] = cleaned
            else:
                rebuilt[k] = v
        if len(rebuilt) == 0 and len(orig_node) > 0:
            return _DELETED
        return rebuilt

    if isinstance(node, list):
        rebuilt_list: list[Any] = []
        for idx, v in enumerate(node):
            if v is _DELETED:
                continue
            if isinstance(v, (dict, list)):
                cleaned = _prune_deleted(v, orig_node[idx])
                if cleaned is not _DELETED:
                    rebuilt_list.append(cleaned)
            else:
                rebuilt_list.append(v)
        if len(rebuilt_list) == 0 and len(orig_node) > 0:
            return _DELETED
        return rebuilt_list

    return node


def ablate_state(
    state: dict[str, Any] | str,
    fragments: list[Fragment],
    remove_ids: set[str],
    method: AblationMethod = "delete",
    lang: str = "en",
) -> dict[str, Any] | str:
    """Return a perturbed copy of `state` with `remove_ids` deleted or replaced by placeholder.

    Strictly preserves untouched JSON key order and untouched plain-text whitespace/newlines.
    """
    if method not in ("delete", "placeholder"):
        raise ValueError(f"Unsupported ablation method: {method!r}")

    if isinstance(state, str):
        if not remove_ids:
            return state
        spans = [
            f.char_span
            for f in fragments
            if f.id in remove_ids and f.char_span is not None
        ]
        return _apply_text_span_ablations(state, spans, method=method, lang=lang)

    if isinstance(state, dict):
        out = copy.deepcopy(state)
        if not remove_ids:
            return out

        placeholder = placeholder_for_lang(lang)

        # Group all json_text_sentence fragments by their leaf json_path
        all_text_sents_by_path: dict[tuple[str, ...], list[Fragment]] = {}
        rem_text_sents_by_path: dict[tuple[str, ...], list[Fragment]] = {}
        rem_leaf_paths: list[tuple[str, ...]] = []

        for f in fragments:
            if f.kind == "json_text_sentence" and f.json_path is not None:
                all_text_sents_by_path.setdefault(f.json_path, []).append(f)
                if f.id in remove_ids:
                    rem_text_sents_by_path.setdefault(f.json_path, []).append(f)
            elif f.kind == "json_leaf" and f.json_path is not None and f.id in remove_ids:
                rem_leaf_paths.append(f.json_path)

        # 1. Handle long string leaves split into json_text_sentence fragments
        for path, rem_frags in rem_text_sents_by_path.items():
            all_frags = all_text_sents_by_path[path]
            if method == "delete" and len(rem_frags) == len(all_frags):
                rem_leaf_paths.append(path)
            else:
                orig_str = _get_at_json_path(out, path)
                spans = [f.char_span for f in rem_frags if f.char_span is not None]
                updated_str = _apply_text_span_ablations(
                    orig_str, spans, method=method, lang=lang
                )
                _set_at_json_path(out, path, updated_str)

        # 2. Handle full-leaf deletions or placeholder substitutions
        if method == "placeholder":
            for path in rem_leaf_paths:
                _set_at_json_path(out, path, placeholder)
            return out

        for path in rem_leaf_paths:
            _set_at_json_path(out, path, _DELETED)

        pruned = _prune_deleted(out, state)
        return {} if pruned is _DELETED else pruned

    raise TypeError(f"Unsupported state type for ablate_state: {type(state).__name__}")
