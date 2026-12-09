"""Layer 1 Deterministic Code Critic (`protocols/E5-critic-2026-12-07.md` §3.1).

Runs locally in < 10 ms/card with 0 VRAM and 0 GPU calls. Extends `validator_v2` with
high-precision deterministic guards targeting every confirmed residual defect class from
Stage E4 Iteration 3 (`reports/E4-writer-lora-2026-12-07_iter3.md` §4.1):
  1. `script_contamination`: CJK in non-ZH, Cyrillic in Latin langs, non-whitelisted Latin in ZH.
  2. `code_preservation`: verbatim structured codes (`EVL-ZH-10421`, `TRN-EN-0019`, etc.) using
     ASCII boundaries so CJK/Cyrillic adjacency never hides a split (`EV-L-ZH`).
  3. `unit_percent_dropped`: preserves `%` or localized percent word when span has `%` or `_pct`.
  4. `status_token_dropped`: preserves critical operational status (`_down`, `_overdue`, `_expired`,
     `_suspended`, `_blocked`, `_failed`, `_missing`) in JSON keys.
  5. `duplicate_bullet`: catches identical prose duplicated across distinct factor IDs (`F3 == F4`).
  6. `section_order_and_why_logic`: enforces exact factor order from card and ADR-038 `WHY` invariant.
"""

from __future__ import annotations

import re
import time
from typing import Any

from mneme_d1.writer.format_v2 import SUPPORTED_LANGS
from mneme_d1.writer.validator_v2 import (
    _DELTA_LEAK_RE,
    _RAW_FIELD_COPY_RE,
    _canonical_number_token,
    check_bullet_language,
    extract_numbers,
    has_forbidden_all_causes,
    is_structured_field_span,
    parse_writer_output_v2,
    validate_writer_output_v2,
)

ALL_LAYER1_CHECK_CODES: tuple[str, ...] = (
    "format_invalid",
    "decision_mismatch",
    "hit_limit_truncated",
    "unsolicited_note",
    "forbidden_all_causes",
    "thinking_leak",
    "delta_leak",
    "bad_or_missing_ref",
    "section_swap_or_order",
    "illogical_why",
    "extra_number",
    "unit_percent_dropped",
    "code_preservation",
    "script_contamination",
    "bullet_lang_invalid",
    "raw_field_copy",
    "duplicate_bullet",
    "status_token_dropped",
)

# ASCII-bounded structured identifier regex (works even when glued directly to CJK/Cyrillic!).
_STRUCTURED_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9_-])([A-Z]{2,5}(?:-[A-Z0-9]{2,})+)(?![A-Za-z0-9_-])"
)

# Percent key / value detection.
_PCT_KEY_RE = re.compile(r"(?:^|[._])(?:pct|percent|percentage)\b", re.IGNORECASE)
_PCT_PRESENT_RE = re.compile(
    r"%|percent(?:age)?|процент|por\s+ciento|porcentaje|prozent|pour\s+cent|pourcentage|百分比|百分",
    re.IGNORECASE,
)

# Script detection regexes.
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CYR_RE = re.compile(r"[а-яёА-ЯЁ]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")

# Common technical abbreviations legitimately used in Chinese explanations even if absent from span.
_ZH_LATIN_WHITELIST: frozenset[str] = frozenset(
    {
        "http",
        "https",
        "sla",
        "api",
        "usd",
        "eur",
        "gbp",
        "cny",
        "id",
        "sre",
        "it",
        "hr",
        "kpi",
        "soc",
        "pci",
        "iso",
        "ipc",
        "cpc",
        "dti",
        "faq",
        "kb",
        "vip",
        "ceo",
        "cfo",
        "5xx",
        "4xx",
        "xx",
        "p95",
        "p99",
        "pdf",
        "json",
        "csv",
        "url",
        "ip",
        "dns",
        "tls",
        "ssl",
        "mfa",
        "sso",
        "cpu",
        "gpu",
        "ram",
        "gb",
        "mb",
        "tb",
        "ms",
        "km",
        "utf-8",
        "sha256",
    }
)

# Critical status suffixes on structured JSON keys -> per-language marker regexes.
STATUS_SUFFIX_PATTERNS: dict[str, dict[str, re.Pattern[str]]] = {
    "_down": {
        "en": re.compile(r"\b(?:down|outage|offline|unavailable|unreachable|disrupted|affected|impacted|degraded)\b", re.IGNORECASE),
        "ru": re.compile(r"недоступ|отключ|упал|не\s+работа|сбо[йяе]|прост[оа]|пострад|отказ|вышл[аи]\s+из\s+строя", re.IGNORECASE),
        "es": re.compile(r"fuera\s+de\s+servicio|ca[íi]d|inactiv|no\s+disponib|interrump|afectad", re.IGNORECASE),
        "de": re.compile(r"ausgefallen|nicht\s+erreichbar|offline|gestört|unterbrochen|betroffen|nicht\s+verfügbar|außer\s+betrieb", re.IGNORECASE),
        "fr": re.compile(r"hors\s+ligne|indisponib|en\s+panne|interromp|hors\s+service|affect[ée]|inaccessib", re.IGNORECASE),
        "zh": re.compile(r"宕机|中断|不可用|下线|故障|离线|停机|受影响|无法访问|停运|掉线"),
    },
    "_overdue": {
        "en": re.compile(r"\b(?:overdue|past\s+due|late|delinquent|unpaid)\b", re.IGNORECASE),
        "ru": re.compile(r"просроч|задолжен|не\s+оплач|опозда", re.IGNORECASE),
        "es": re.compile(r"vencid|atrasad|moros|impagad|en\s+mora", re.IGNORECASE),
        "de": re.compile(r"überfällig|verspät|rückständig|unbezahlt|verzug", re.IGNORECASE),
        "fr": re.compile(r"en\s+retard|impay[ée]|échu|arriéré", re.IGNORECASE),
        "zh": re.compile(r"逾期|过期未付|拖欠|超期|未按期"),
    },
    "_expired": {
        "en": re.compile(r"\b(?:expir\w*|lapsed|invalid|outdated)\b", re.IGNORECASE),
        "ru": re.compile(r"ист[её]к|просроч|недейств|устаре", re.IGNORECASE),
        "es": re.compile(r"caducad|expirad|vencid|inválid", re.IGNORECASE),
        "de": re.compile(r"abgelaufen|verfallen|ungültig|erloschen", re.IGNORECASE),
        "fr": re.compile(r"expir[ée]|p[ée]rim[ée]|caduc|invalide", re.IGNORECASE),
        "zh": re.compile(r"过期|失效|到期|作废"),
    },
    "_suspended": {
        "en": re.compile(r"\b(?:suspend\w*|paused|frozen|halted|disabled)\b", re.IGNORECASE),
        "ru": re.compile(r"приостанов|заморож|отключ|останов", re.IGNORECASE),
        "es": re.compile(r"suspendid|pausad|congelad|detenid", re.IGNORECASE),
        "de": re.compile(r"ausgesetzt|gesperrt|pausiert|eingefroren|stillgelegt", re.IGNORECASE),
        "fr": re.compile(r"suspendu|gel[ée]|interrompu|d[ée]sactiv[ée]", re.IGNORECASE),
        "zh": re.compile(r"暂停|中止|停用|冻结|挂起"),
    },
    "_blocked": {
        "en": re.compile(r"\b(?:block\w*|banned|restricted|denied|locked)\b", re.IGNORECASE),
        "ru": re.compile(r"заблокир|блокир|запрещ|огранич", re.IGNORECASE),
        "es": re.compile(r"bloquead|prohibid|restringid|vetad", re.IGNORECASE),
        "de": re.compile(r"gesperrt|blockiert|verboten|eingeschränkt", re.IGNORECASE),
        "fr": re.compile(r"bloqu[ée]|interdit|restreint|verrouill[ée]", re.IGNORECASE),
        "zh": re.compile(r"封禁|拦截|阻止|冻结|屏蔽|锁定"),
    },
    "_failed": {
        "en": re.compile(r"\b(?:fail\w*|unsuccessful|error|rejected)\b", re.IGNORECASE),
        "ru": re.compile(r"неуспеш|неудач|провал|ошиб|не\s+прош", re.IGNORECASE),
        "es": re.compile(r"fall[óoi]|fracas|error|no\s+super", re.IGNORECASE),
        "de": re.compile(r"fehlgeschlagen|gescheitert|fehler|nicht\s+bestanden", re.IGNORECASE),
        "fr": re.compile(r"[ée]chou|[ée]chec|erreur|non\s+r[ée]ussi", re.IGNORECASE),
        "zh": re.compile(r"失败|未通过|故障|出错|异常"),
    },
    "_missing": {
        "en": re.compile(r"\b(?:missing|absent|lacks?|lacking|without|not\s+(?:provided|present|attached|found|available))\b", re.IGNORECASE),
        "ru": re.compile(r"отсутств|не\s+хвата|не\s+предостав|не\s+прилож|не\s+найд|\bнет\b", re.IGNORECASE),
        "es": re.compile(r"falta|faltante|ausent|carece|sin\b|no\s+(?:presenta|adjunta|consta|existe)", re.IGNORECASE),
        "de": re.compile(r"fehlt|fehlend|liegt\s+nicht\s+vor|nicht\s+(?:vorhanden|beigefügt|eingereicht)|ohne\b", re.IGNORECASE),
        "fr": re.compile(r"manqu|absent|sans\b|non\s+(?:fourni|joint|pr[ée]sent)", re.IGNORECASE),
        "zh": re.compile(r"缺少|缺失|未提供|未附|遗漏|缺乏|没有"),
    },
}


def _normalize_bullet_text(text: str) -> str:
    s = re.sub(r"\s+", " ", text.strip().lower())
    return s.rstrip(".。!?;:,")


def _extract_span_key(span: str) -> str:
    if ":" not in span:
        return ""
    return span.split(":", 1)[0].strip()


def _extract_structured_codes(span: str) -> list[str]:
    return _STRUCTURED_CODE_RE.findall(span)


def _check_script_contamination(
    b_text: str,
    span: str,
    lang: str,
    option_names: tuple[str, ...],
) -> str | None:
    """Return detail string if foreign script contamination is found, else None."""
    if lang != "zh":
        if _CJK_RE.search(b_text) and not _CJK_RE.search(span):
            found = "".join(_CJK_RE.findall(b_text)[:8])
            return f"unexpected CJK characters in {lang} bullet: {found!r}"
    if lang in ("en", "es", "de", "fr"):
        if _CYR_RE.search(b_text) and not _CYR_RE.search(span):
            found = "".join(_CYR_RE.findall(b_text)[:8])
            return f"unexpected Cyrillic characters in {lang} bullet: {found!r}"
    if lang == "zh":
        cleaned = b_text
        for opt in option_names:
            if opt:
                cleaned = cleaned.replace(opt, " ")
        for code in _extract_structured_codes(span):
            cleaned = cleaned.replace(code, " ")
        # Allow Latin tokens that appear verbatim as sub-tokens in `span` (splitting on
        # dots/underscores/hyphens) or in the small domain abbreviation whitelist.
        # Note: mangled splits like `EV-L-ZH` (`ev`, `l`) and hallucinated forms like
        # `brigading` (vs `brigade`) are NOT in `span_subtokens`, so both are caught!
        span_subtokens = {
            tok.lower()
            for tok in re.split(r"[^A-Za-z0-9]+", span)
            if tok
        }
        bad_tokens: list[str] = []
        for w in _LATIN_WORD_RE.findall(cleaned):
            wl = w.lower()
            if len(wl) < 2:
                continue
            if wl in _ZH_LATIN_WHITELIST:
                continue
            if wl in span_subtokens:
                continue
            bad_tokens.append(w)
        if bad_tokens:
            return f"unexpected Latin token(s) in zh bullet: {bad_tokens[:4]}"
    return None


def _check_status_token(b_text: str, span: str, lang: str) -> str | None:
    """For JSON spans ending with a critical status suffix, verify status marker appears in bullet."""
    if not is_structured_field_span(span):
        return None
    key = _extract_span_key(span).lower()
    for suffix, lang_map in STATUS_SUFFIX_PATTERNS.items():
        if key.endswith(suffix):
            pat = lang_map.get(lang)
            if pat is not None and pat.search(b_text) is None:
                return f"dropped status marker for key {key!r} ({suffix})"
    return None


def evaluate_layer1(
    writer_card: dict[str, Any],
    text: str,
    lang: str,
    *,
    hit_limit: bool = False,
    enable_order_check: bool = True,
    enable_script_check: bool = True,
    enable_code_check: bool = True,
    enable_unit_check: bool = True,
    enable_status_check: bool = True,
    enable_duplicate_check: bool = True,
) -> dict[str, Any]:
    """Run all Layer 1 deterministic Critic checks on one format-v2 output.

    Returns:
        {
            "passed": bool,
            "violations": [{"code": str, "section": str | None, "fact_id": str | None, "detail": str}],
            "violation_codes": list[str],   # unique sorted codes
            "v2": dict,                     # underlying `validate_writer_output_v2` result
            "wall_ms": float,
        }
    """
    t0 = time.perf_counter()
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language: {lang!r} (expected one of {SUPPORTED_LANGS})")

    v2 = validate_writer_output_v2(writer_card, text, lang, hit_limit=hit_limit)
    parsed = parse_writer_output_v2(text)
    violations: list[dict[str, Any]] = []

    def _add(code: str, detail: str, section: str | None = None, fact_id: str | None = None) -> None:
        violations.append(
            {
                "code": code,
                "section": section,
                "fact_id": fact_id,
                "detail": detail,
            }
        )

    chosen = str(writer_card["decision"])
    runner_up = str(writer_card.get("runner_up") or "")
    option_names = tuple(x for x in (chosen, runner_up) if x)

    for_list = list(writer_card.get("for") or [])
    against_list = list(writer_card.get("against") or [])
    for_ids = [str(f["id"]) for f in for_list]
    against_ids = [str(f["id"]) for f in against_list]
    for_id_set = set(for_ids)
    against_id_set = set(against_ids)

    md = writer_card.get("main_difference")
    md_id = str(md["id"]) if isinstance(md, dict) and md.get("id") else None

    all_spans: dict[str, str] = {}
    for f in for_list + against_list:
        all_spans[str(f["id"])] = str(f["fact"])
    if isinstance(md, dict) and md.get("id") and md.get("fact") is not None:
        all_spans[str(md["id"])] = str(md["fact"])

    # 1. Core structure & hard safety flags from v2
    if hit_limit:
        _add("hit_limit_truncated", "generation hit max_tokens limit")
    if parsed["has_unsolicited_note"]:
        _add("unsolicited_note", "LLM emitted unsolicited NOTE section", section="NOTE")
    if not v2["format_ok"] and not parsed["has_unsolicited_note"]:
        _add(
            "format_invalid",
            f"section_order={parsed['section_order']}, unparsed={len(parsed['unparsed_lines'])}",
        )
    if not v2["decision_ok"]:
        _add("decision_mismatch", f"got={parsed['decision']!r}, expected={chosen!r}", section="DECISION")
    if v2["thinking_leak"]:
        _add("thinking_leak", "<think> token leaked into output")
    if v2["delta_leak"]:
        _add("delta_leak", "numeric delta token leaked into output")
    if v2["forbidden_all_causes"]:
        _add("forbidden_all_causes", f"banned phrase(s): {v2['forbidden_all_causes_hits']}")

    # 2. References, section membership, exact order, and WHY logic (ADR-038)
    for sec_name, expected_ids in (
        ("FOR", for_ids),
        ("AGAINST", against_ids),
        ("WHY", [md_id] if md_id is not None else []),
    ):
        bullets = parsed[sec_name]
        if not expected_ids:
            if not (len(bullets) == 1 and bool(bullets[0]["none"])):
                _add(
                    "bad_or_missing_ref",
                    f"{sec_name} must contain exactly '- NONE'",
                    section=sec_name,
                )
            continue

        if any(b["none"] for b in bullets):
            _add("bad_or_missing_ref", f"unexpected '- NONE' in non-empty {sec_name}", section=sec_name)
            continue
        if any(len(b["ids"]) != 1 for b in bullets):
            _add("bad_or_missing_ref", f"bullet missing or having multiple [Fk] refs in {sec_name}", section=sec_name)
            continue

        got_ids = [b["ids"][0] for b in bullets]
        unknown = [fid for fid in got_ids if fid not in all_spans]
        if unknown:
            _add("bad_or_missing_ref", f"unknown ref(s) {unknown} in {sec_name}", section=sec_name, fact_id=unknown[0])
        elif len(set(got_ids)) != len(got_ids):
            _add("bad_or_missing_ref", f"duplicate ref(s) {got_ids} in {sec_name}", section=sec_name)
        elif sorted(got_ids) != sorted(expected_ids):
            # Distinguish section swap vs missing/extra ref
            if sec_name in ("FOR", "AGAINST") and (set(got_ids) & (against_id_set if sec_name == "FOR" else for_id_set)):
                _add(
                    "section_swap_or_order",
                    f"factor placed in wrong section {sec_name}: got={got_ids}, expected={expected_ids}",
                    section=sec_name,
                )
            elif sec_name == "WHY" and got_ids[0] in against_id_set:
                _add(
                    "illogical_why",
                    f"WHY references AGAINST factor {got_ids[0]} (expected {expected_ids})",
                    section="WHY",
                    fact_id=got_ids[0],
                )
            elif sec_name == "WHY" and got_ids[0] in all_spans:
                _add(
                    "section_swap_or_order",
                    f"WHY references wrong factor {got_ids[0]} (expected {expected_ids})",
                    section="WHY",
                    fact_id=got_ids[0],
                )
            else:
                _add(
                    "bad_or_missing_ref",
                    f"ref set mismatch in {sec_name}: got={got_ids}, expected={expected_ids}",
                    section=sec_name,
                )
        elif enable_order_check and got_ids != expected_ids:
            _add(
                "section_swap_or_order",
                f"factor order changed in {sec_name}: got={got_ids}, expected={expected_ids}",
                section=sec_name,
            )

    # 3. Per-bullet deterministic checks
    seen_bullets: dict[str, tuple[str, str]] = {}
    for sec in ("FOR", "AGAINST", "WHY"):
        for b in parsed[sec]:
            if b["none"]:
                continue
            fid = b["ids"][0] if len(b["ids"]) == 1 else None
            span = all_spans.get(fid) if fid else None
            b_text = b["text"]
            if not b_text.strip():
                _add("format_invalid", f"empty bullet text for {fid}", section=sec, fact_id=fid)
                continue

            text_no_opts = b_text
            for opt in option_names:
                text_no_opts = text_no_opts.replace(opt, " ")

            # 3a. Bullet language sanity
            if not check_bullet_language(b_text, lang, option_names=option_names):
                _add("bullet_lang_invalid", f"script ratio mismatch for lang={lang}", section=sec, fact_id=fid)

            if span is not None:
                # 3b. Extra / mutated numbers
                allowed_nums = extract_numbers(span)
                emitted_digits = {
                    _canonical_number_token(n) for n in re.findall(r"\d+(?:[.,]\d+)?", text_no_opts)
                }
                bad_nums = sorted(n for n in emitted_digits if n not in allowed_nums)
                if bad_nums:
                    _add("extra_number", f"ungrounded number(s) {bad_nums} not in span", section=sec, fact_id=fid)

                # 3c. Raw field copy
                if is_structured_field_span(span) and _RAW_FIELD_COPY_RE.search(text_no_opts) is not None:
                    _add("raw_field_copy", "raw snake_case or dotted field name copied into bullet", section=sec, fact_id=fid)

                # 3d. Script contamination
                if enable_script_check:
                    sc_err = _check_script_contamination(b_text, span, lang, option_names)
                    if sc_err is not None:
                        _add("script_contamination", sc_err, section=sec, fact_id=fid)

                # 3e. Structured code preservation (ASCII boundary)
                if enable_code_check:
                    for code in _extract_structured_codes(span):
                        if code not in b_text:
                            _add(
                                "code_preservation",
                                f"structured code {code!r} missing or split in bullet",
                                section=sec,
                                fact_id=fid,
                            )

                # 3f. Percent unit preservation
                if enable_unit_check:
                    key = _extract_span_key(span)
                    if ("%" in span or _PCT_KEY_RE.search(key)) and _PCT_PRESENT_RE.search(b_text) is None:
                        _add(
                            "unit_percent_dropped",
                            f"percent marker omitted for span {span!r}",
                            section=sec,
                            fact_id=fid,
                        )

                # 3g. Critical status token preservation
                if enable_status_check:
                    st_err = _check_status_token(b_text, span, lang)
                    if st_err is not None:
                        _add("status_token_dropped", st_err, section=sec, fact_id=fid)

                # 3h. Duplicate bullet across distinct factors in FOR/AGAINST
                if enable_duplicate_check and sec in ("FOR", "AGAINST") and fid is not None:
                    norm_b = _normalize_bullet_text(b_text)
                    norm_s = _normalize_bullet_text(span)
                    if norm_b in seen_bullets:
                        prev_fid, prev_span = seen_bullets[norm_b]
                        if prev_fid != fid and prev_span != norm_s:
                            _add(
                                "duplicate_bullet",
                                f"bullet text for {fid} duplicates distinct factor {prev_fid}",
                                section=sec,
                                fact_id=fid,
                            )
                    else:
                        seen_bullets[norm_b] = (fid, norm_s)

    wall_ms = (time.perf_counter() - t0) * 1000.0
    unique_codes = sorted({v["code"] for v in violations})
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "violation_codes": unique_codes,
        "v2": v2,
        "wall_ms": round(wall_ms, 4),
    }
