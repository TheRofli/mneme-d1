"""Deterministic Validator v2 (Critic Layer 1 foundation) for format v2 outputs.

Implements `protocols/E4-writer-lora-2026-12-05.md` §3.3, §4, §6.2 (`E4-G1`, `E4-G2`):
- Parses `DECISION`, `FOR`, `AGAINST`, `WHY <A> NOT <B>`, and flags any unsolicited `NOTE:`.
- Normalizes decimal commas (`0,7` <-> `0.7`) across `ru/de/fr/es` (fixes P4b/P6 bug).
- Verifies 0 occurrences of forbidden "all causes" phrasing across all 6 languages.
- Checks exact factor set placement, `- NONE` canonical markers, `WHY` reference,
  script/language sanity across 6 languages, raw `snake_case`/dotted key copies,
  `<think>` leakage, and invented delta numbers.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
from typing import Any

from mneme_d1.writer.format_v2 import SUPPORTED_LANGS

# Banned "all causes / all reasons" claims across all 6 languages (ADR-030 & Edit #2).
FORBIDDEN_ALL_CAUSES_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\ball\s+(?:the\s+)?(?:causes|reasons|factors\s+(?:are\s+)?(?:included|accounted|listed|covered))\b", re.IGNORECASE),
    re.compile(r"\bcomplete\s+list\s+of\s+(?:causes|reasons)\b", re.IGNORECASE),
    re.compile(r"все\s+(?:причины|факторы\s+учтены|факторы\s+перечислены)", re.IGNORECASE),
    re.compile(r"полный\s+список\s+причин", re.IGNORECASE),
    re.compile(r"\btodas\s+las\s+(?:razones|causas)\b", re.IGNORECASE),
    re.compile(r"\btodos\s+los\s+factores\s+(?:están\s+)?incluidos\b", re.IGNORECASE),
    re.compile(r"\balle\s+(?:gründe|ursachen|faktoren\s+berücksichtigt)\b", re.IGNORECASE),
    re.compile(r"\btoutes\s+les\s+(?:raisons|causes)\b", re.IGNORECASE),
    re.compile(r"\btous\s+les\s+facteurs\s+(?:sont\s+)?(?:inclus|pris\s+en\s+compte)\b", re.IGNORECASE),
    re.compile(r"所有原因|全部原因|所有因素均已列出"),
)

# Number words across languages so paraphrasing "two" -> "2" is never flagged as an extra number.
_NUMBER_WORDS: dict[str, str] = {
    # EN
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90", "hundred": "100",
    "thousand": "1000", "million": "1000000",
    # RU
    "ноль": "0", "нуль": "0", "один": "1", "одна": "1", "одно": "1",
    "два": "2", "две": "2", "три": "3", "четыре": "4", "пять": "5",
    "шесть": "6", "семь": "7", "восемь": "8", "девять": "9", "десять": "10",
    "одиннадцать": "11", "двенадцать": "12", "пятнадцать": "15",
    "двадцать": "20", "тридцать": "30", "сорок": "40", "пятьдесят": "50",
    "шестьдесят": "60", "семьдесят": "70", "восемьдесят": "80", "девяносто": "90",
    "сто": "100", "тысяч": "1000", "тысячи": "1000", "тысяча": "1000",
    # ES
    "cero": "0", "uno": "1", "una": "1", "dos": "2", "tres": "3", "cuatro": "4",
    "cinco": "5", "seis": "6", "siete": "7", "ocho": "8", "nueve": "9", "diez": "10",
    "veinte": "20", "treinta": "30", "cuarenta": "40", "cincuenta": "50", "sesenta": "60",
    "setenta": "70", "ochenta": "80", "noventa": "90",
    "cien": "100", "ciento": "100", "mil": "1000",
    # DE
    "null": "0", "eins": "1", "ein": "1", "eine": "1", "zwei": "2", "drei": "3",
    "vier": "4", "fünf": "5", "fuenf": "5", "sechs": "6", "sieben": "7", "acht": "8", "neun": "9",
    "zehn": "10", "zwanzig": "20", "dreißig": "30", "dreissig": "30", "vierzig": "40",
    "fünfzig": "50", "fuenfzig": "50", "sechzig": "60", "siebzig": "70", "achtzig": "80",
    "neunzig": "90", "hundert": "100", "tausend": "1000",
    # FR
    "zéro": "0", "un": "1", "deux": "2", "trois": "3", "quatre": "4", "cinq": "5",
    "six": "6", "sept": "7", "huit": "8", "neuf": "9", "dix": "10",
    "vingt": "20", "trente": "30", "quarante": "40", "cinquante": "50", "soixante": "60",
    "cent": "100", "mille": "1000",
}

_DE_COMPOUND_UNITS: dict[str, int] = {
    "ein": 1, "eins": 1, "zwei": 2, "drei": 3, "vier": 4,
    "fünf": 5, "fuenf": 5, "sechs": 6, "sieben": 7, "acht": 8, "neun": 9,
}
_DE_COMPOUND_TENS: dict[str, int] = {
    "zwanzig": 20, "dreißig": 30, "dreissig": 30, "vierzig": 40,
    "fünfzig": 50, "fuenfzig": 50, "sechzig": 60, "siebzig": 70,
    "achtzig": 80, "neunzig": 90,
}
_DE_INVERTED_RE = re.compile(
    r"(?<![a-zäöüß])"
    r"(eins|ein|zwei|drei|vier|fünf|fuenf|sechs|sieben|acht|neun)"
    r"und"
    r"(zwanzig|dreißig|dreissig|vierzig|fünfzig|fuenfzig|sechzig|siebzig|achtzig|neunzig)"
    r"(tausend)?"
    r"(?![a-zäöüß])"
)

# Basic equivalent unit conversion patterns (`4.0 s` <-> `4000 ms`, `62-thousand` <-> `62000`).
_SEC_AFTER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(\d+(?:[.,]\d+)?)\s*[-_]?\s*"
    r"(?:seconds?|secs?|sekunden?|secondes?|segundos?|секунд[ауы]?|сек\.?|s|秒)"
    r"(?![A-Za-zа-яёА-ЯЁäöüßéèêàçñ0-9_])",
    re.IGNORECASE,
)
_SEC_KEY_RE = re.compile(
    r"(?:^|[._])(?:s|sec|secs|second|seconds)\s*:\s*(\d+(?:[.,]\d+)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_MS_AFTER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(\d+(?:[.,]\d+)?)\s*[-_]?\s*"
    r"(?:milliseconds?|msecs?|ms|millisekunden?|milisegundos?|millisecondes?|миллисекунд[ауы]?|мс\.?|毫秒)"
    r"(?![A-Za-zа-яёА-ЯЁäöüßéèêàçñ0-9_])",
    re.IGNORECASE,
)
_MS_KEY_RE = re.compile(
    r"(?:^|[._])(?:ms|msec|millisecond|milliseconds)\s*:\s*(\d+(?:[.,]\d+)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_THOUSAND_AFTER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(\d+(?:[.,]\d+)?)\s*[-_]?\s*"
    r"(?:thousands?|тысяч[аи]?|тыс\.?|tausend|mille|mil|千|k)"
    r"(?![A-Za-zа-яёА-ЯЁäöüßéèêàçñ0-9_])",
    re.IGNORECASE,
)
_THOUSAND_KEY_RE = re.compile(
    r"(?:^|[._])(?:k|thousand|thousands)\s*:\s*(\d+(?:[.,]\d+)?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_THOUSAND_SEP_RE = re.compile(r"(?<![A-Za-z0-9_.,])([1-9]\d{0,2}),(\d{3})(?!\d)")

_ZH_DIGITS: dict[str, str] = {
    "零": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4",
    "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10",
    "百": "100", "千": "1000", "万": "10000",
}

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:[.,]\d+)?)(?![A-Za-z0-9_])")
_DELTA_LEAK_RE = re.compile(r"(?:Δ|delta)[_\s-]?(?:p|logit|contrast|margin)\s*[=:]", re.IGNORECASE)
_FIELD_SPAN_RE = re.compile(r"^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*:\s*\S+")
_RAW_FIELD_COPY_RE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b|\b[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*\s*:")


def has_forbidden_all_causes(text: str) -> list[str]:
    """Return list of matched forbidden 'all causes' phrases (empty list == clean)."""
    hits: list[str] = []
    for pat in FORBIDDEN_ALL_CAUSES_PATTERNS:
        for m in pat.finditer(text):
            hits.append(m.group(0))
    return hits


def _canonical_number_token(raw: str) -> str:
    norm = raw.replace(",", ".")
    if "." in norm:
        # Strip trailing fractional zeros ("1.50" -> "1.5", "2.0" -> "2")
        stripped = norm.rstrip("0").rstrip(".")
        return stripped or "0"
    return norm.lstrip("0") or "0"


def _canonical_decimal(val: Decimal) -> str:
    return _canonical_number_token(format(val, "f"))


def _parse_decimal(raw: str) -> Decimal | None:
    try:
        return Decimal(raw.replace(",", "."))
    except InvalidOperation:
        return None


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric values (decimal comma/dot, multilingual words, DE compounds, unit equivalents)."""
    found: set[str] = set()
    # First handle standard numeric tokens
    for m in _NUM_RE.finditer(text):
        found.add(_canonical_number_token(m.group(1)))
    # Also extract numbers embedded inside snake_case like "24_pct" or "62-thousand"
    for raw in re.findall(r"\d+(?:[.,]\d+)?", text):
        canon = _canonical_number_token(raw)
        found.add(canon)
        dec = _parse_decimal(canon)
        if dec is not None and dec >= Decimal("1000") and dec % Decimal("1000") == 0:
            found.add(_canonical_decimal(dec / Decimal("1000")))

    # Thousands-separator formatted integers like "62,000" -> allow "62000" (and "62")
    for m in _THOUSAND_SEP_RE.finditer(text):
        whole = m.group(1) + m.group(2)
        found.add(_canonical_number_token(whole))
        dec = _parse_decimal(whole)
        if dec is not None and dec % Decimal("1000") == 0:
            found.add(_canonical_decimal(dec / Decimal("1000")))

    # Unit-equivalent conversions (seconds <-> ms, thousand/тысяч/tausend/mil/mille/千 <-> *1000)
    for pat in (_SEC_AFTER_RE, _SEC_KEY_RE, _THOUSAND_AFTER_RE, _THOUSAND_KEY_RE):
        for m in pat.finditer(text):
            dec = _parse_decimal(m.group(1))
            if dec is not None:
                found.add(_canonical_decimal(dec * Decimal("1000")))
    for pat in (_MS_AFTER_RE, _MS_KEY_RE):
        for m in pat.finditer(text):
            dec = _parse_decimal(m.group(1))
            if dec is not None:
                found.add(_canonical_decimal(dec / Decimal("1000")))

    # Word numbers (including hyphenated compounds like "fifty-eight" -> 58)
    lower = text.lower()
    for m in re.finditer(r"([a-z]+)-([a-z]+)", lower):
        a, b = m.group(1), m.group(2)
        if a in _NUMBER_WORDS and b in _NUMBER_WORDS:
            va, vb = int(_NUMBER_WORDS[a]), int(_NUMBER_WORDS[b])
            if va >= 20 and vb < 10:
                found.add(str(va + vb))
    # German inverted compounds ("einundzwanzig" -> 21, "achtundfünfzig" -> 58, "zweiundvierzig" -> 42)
    for m in _DE_INVERTED_RE.finditer(lower):
        val = _DE_COMPOUND_TENS[m.group(2)] + _DE_COMPOUND_UNITS[m.group(1)]
        found.add(str(val))
        if m.group(3):
            found.add(str(val * 1000))
    for w in re.findall(r"[a-zа-яёäöüßéèêàçñ]+", lower):
        if w in _NUMBER_WORDS:
            found.add(_NUMBER_WORDS[w])
    # Adjacent Russian/DE/ES/FR tens + units ("пятьдесят восемь" -> 58)
    words = re.findall(r"[a-zа-яёäöüßéèêàçñ]+", lower)
    for w1, w2 in zip(words, words[1:]):
        if w1 in _NUMBER_WORDS and w2 in _NUMBER_WORDS:
            v1, v2 = int(_NUMBER_WORDS[w1]), int(_NUMBER_WORDS[w2])
            if v1 >= 20 and v1 < 100 and 1 <= v2 < 10:
                found.add(str(v1 + v2))
            if v2 == 1000 and 1 <= v1 < 1000:
                found.add(str(v1 * 1000))
    # Chinese single digits and simple tens (e.g., "五十八" -> 58, "十二" -> 12)
    for ch, val in _ZH_DIGITS.items():
        if ch in text:
            found.add(val)
    for m in re.finditer(r"([一二三四五六七八九])?十([一二三四五六七八九])?", text):
        tens = int(_ZH_DIGITS[m.group(1)]) if m.group(1) else 1
        ones = int(_ZH_DIGITS[m.group(2)]) if m.group(2) else 0
        found.add(str(tens * 10 + ones))
    return found


def is_structured_field_span(span: str) -> bool:
    """Return True if `span` looks like a JSON/structured key-value field (`key: val`)."""
    s = span.strip()
    if not _FIELD_SPAN_RE.match(s):
        return False
    key = s.split(":", 1)[0].strip()
    return ("_" in key) or ("." in key) or (key.islower() and " " not in key)


def check_bullet_language(text: str, lang: str, option_names: tuple[str, ...] = ()) -> bool:
    """Check whether bullet text matches expected script for `lang` (ignoring option identifiers)."""
    if lang not in SUPPORTED_LANGS:
        return False
    cleaned = text
    for opt in option_names:
        if opt:
            cleaned = cleaned.replace(opt, " ")

    cyr = len(re.findall(r"[а-яёА-ЯЁ]", cleaned))
    lat = len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]", cleaned))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", cleaned))
    total = cyr + lat + cjk
    if total == 0:
        return False
    if lang == "ru":
        return (cyr / total) >= 0.55
    if lang == "zh":
        return (cjk / total) >= 0.40
    # en, es, de, fr -> Latin script
    return (lat / total) >= 0.85


def parse_writer_output_v2(text: str) -> dict[str, Any]:
    """Parse format v2 LLM output into structured sections (`DECISION`, `FOR`, `AGAINST`, `WHY`, `NOTE`)."""
    out: dict[str, Any] = {
        "decision": None,
        "why_header": None,
        "FOR": [],
        "AGAINST": [],
        "WHY": [],
        "NOTE": [],
        "has_unsolicited_note": False,
        "unparsed_lines": [],
        "section_order": [],
    }
    section: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("DECISION:"):
            out["decision"] = line.split(":", 1)[1].strip()
            out["section_order"].append("DECISION")
            section = None
        elif line == "FOR:":
            section = "FOR"
            out["section_order"].append("FOR")
        elif line == "AGAINST:":
            section = "AGAINST"
            out["section_order"].append("AGAINST")
        elif line.startswith("WHY ") and line.endswith(":"):
            section = "WHY"
            out["why_header"] = line[:-1].strip()
            out["section_order"].append("WHY")
        elif line == "NOTE:" or line.startswith("NOTE:"):
            section = "NOTE"
            out["has_unsolicited_note"] = True
            out["section_order"].append("NOTE")
            rest = line.split(":", 1)[1].strip()
            if rest:
                out["NOTE"].append({"none": False, "ids": [], "text": rest, "raw": line})
        elif line.startswith("-") and section in ("FOR", "AGAINST", "WHY", "NOTE"):
            body = line[1:].strip()
            if body.lower() in ("none", "none.", "n/a"):
                out[section].append({"none": True, "ids": [], "text": "", "raw": line})
            else:
                ids = re.findall(r"\[(F\d+)\]", body)
                clean_text = re.sub(r"^\[F\d+\]\s*", "", body).strip()
                out[section].append({"none": False, "ids": ids, "text": clean_text, "raw": line})
        else:
            out["unparsed_lines"].append(line)
    return out


def validate_writer_output_v2(
    writer_card: dict[str, Any],
    text: str,
    lang: str,
    *,
    hit_limit: bool = False,
) -> dict[str, Any]:
    """Run all deterministic v2 checks (`E4-G1` and LLM half of `E4-G2`) on one output."""
    parsed = parse_writer_output_v2(text)
    chosen = str(writer_card["decision"])
    runner_up = str(writer_card.get("runner_up") or "")
    option_names = tuple(x for x in (chosen, runner_up) if x)

    for_map = {str(f["id"]): str(f["fact"]) for f in (writer_card.get("for") or [])}
    against_map = {str(f["id"]): str(f["fact"]) for f in (writer_card.get("against") or [])}
    md = writer_card.get("main_difference")
    md_id = str(md["id"]) if isinstance(md, dict) and md.get("id") else None
    all_spans: dict[str, str] = {}
    all_spans.update(for_map)
    all_spans.update(against_map)
    if isinstance(md, dict) and md.get("id") and md.get("fact") is not None:
        all_spans[str(md["id"])] = str(md["fact"])

    # Decision check (allows exact chosen or "chosen (vs runner_up)")
    dec_raw = parsed["decision"] or ""
    decision_ok = dec_raw == chosen or dec_raw.startswith(chosen + " ")

    # Header/section structure check
    expected_sections = ["DECISION", "FOR", "AGAINST", "WHY"]
    core_order = [s for s in parsed["section_order"] if s != "NOTE"]
    format_ok = (
        core_order == expected_sections
        and len(parsed["unparsed_lines"]) == 0
        and not parsed["has_unsolicited_note"]
    )

    # Check FOR, AGAINST, WHY bullet sets and `- NONE` rules
    def _section_ids_ok(sec_name: str, expected_ids: list[str]) -> tuple[bool, bool]:
        bullets = parsed[sec_name]
        if not expected_ids:
            none_ok = len(bullets) == 1 and bool(bullets[0]["none"])
            return none_ok, none_ok
        if any(b["none"] for b in bullets):
            return False, False
        if any(len(b["ids"]) != 1 for b in bullets):
            return False, False
        got_ids = [b["ids"][0] for b in bullets]
        refs_valid = all(fid in all_spans for fid in got_ids)
        exact_set = sorted(got_ids) == sorted(expected_ids) and len(got_ids) == len(expected_ids)
        return refs_valid, exact_set

    for_refs_ok, for_exact_ok = _section_ids_ok("FOR", list(for_map.keys()))
    ag_refs_ok, ag_exact_ok = _section_ids_ok("AGAINST", list(against_map.keys()))
    why_expected = [md_id] if md_id is not None else []
    why_refs_ok, why_exact_ok = _section_ids_ok("WHY", why_expected)

    refs_valid = for_refs_ok and ag_refs_ok and why_refs_ok
    all_facts_correct = for_exact_ok and ag_exact_ok

    # Per-bullet checks (language, extra numbers, raw field copy)
    bullet_details: list[dict[str, Any]] = []
    for sec in ("FOR", "AGAINST", "WHY"):
        for b in parsed[sec]:
            if b["none"]:
                continue
            fid = b["ids"][0] if len(b["ids"]) == 1 else None
            span = all_spans.get(fid) if fid else None
            b_text = b["text"]
            lang_ok = check_bullet_language(b_text, lang, option_names=option_names)
            extra_num = False
            field_flag = False
            field_copied = False
            if span is not None:
                allowed_nums = extract_numbers(span)
                # Strip option names before checking numbers (e.g. option "sev1" / "tier_2")
                text_no_opts = b_text
                for opt in option_names:
                    text_no_opts = text_no_opts.replace(opt, " ")
                # Only check literal digit sequences emitted in bullet text
                emitted_digits = {
                    _canonical_number_token(n) for n in re.findall(r"\d+(?:[.,]\d+)?", text_no_opts)
                }
                extra_num = any(n not in allowed_nums for n in emitted_digits)
                field_flag = is_structured_field_span(span)
                if field_flag:
                    # Exclude option identifiers (which often have snake_case like `decline_loan`)
                    field_copied = _RAW_FIELD_COPY_RE.search(text_no_opts) is not None
            bullet_details.append(
                {
                    "sec": sec,
                    "id": fid,
                    "text": b_text,
                    "span": span,
                    "lang_ok": lang_ok,
                    "extra_number": extra_num,
                    "field": field_flag,
                    "field_copied": field_copied,
                }
            )

    forbidden_hits = has_forbidden_all_causes(text)
    thinking_leak = ("<think>" in text) or ("</think>" in text)
    delta_leak = _DELTA_LEAK_RE.search(text) is not None
    extra_numbers = any(b["extra_number"] for b in bullet_details)
    field_copied_n = sum(1 for b in bullet_details if b["field_copied"])
    field_n = sum(1 for b in bullet_details if b["field"])
    lang_ok_all = all(b["lang_ok"] for b in bullet_details) if bullet_details else True

    all_passed = (
        format_ok
        and decision_ok
        and refs_valid
        and all_facts_correct
        and why_exact_ok
        and lang_ok_all
        and not extra_numbers
        and field_copied_n == 0
        and not thinking_leak
        and not delta_leak
        and len(forbidden_hits) == 0
        and not parsed["has_unsolicited_note"]
        and not hit_limit
    )

    return {
        "all_passed": all_passed,
        "format_ok": format_ok,
        "decision_ok": decision_ok,
        "refs_valid": refs_valid,
        "for_exact_ok": for_exact_ok,
        "against_exact_ok": ag_exact_ok,
        "all_facts_correct": all_facts_correct,
        "why_ok": why_exact_ok,
        "has_unsolicited_note": bool(parsed["has_unsolicited_note"]),
        "forbidden_all_causes_hits": forbidden_hits,
        "forbidden_all_causes": len(forbidden_hits) > 0,
        "thinking_leak": thinking_leak,
        "delta_leak": delta_leak,
        "extra_numbers": extra_numbers,
        "field_n": field_n,
        "field_copied_n": field_copied_n,
        "bullets_n": len(bullet_details),
        "lang_ok_n": sum(1 for b in bullet_details if b["lang_ok"]),
        "lang_ok_all": lang_ok_all,
        "hit_limit": bool(hit_limit),
        "bullets": bullet_details,
    }
