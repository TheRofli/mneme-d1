"""Safe deterministic code template fallback (`protocols/E5-critic-2026-12-07.md` §3.5).

Used ONLY when both Attempt 1 and Retry 1 fail the Critic. Produces a 100% faithful,
zero-hallucination format-v2 explanation purely from measured card spans without calling
any LLM, and passes every Layer 1 deterministic check across all 6 languages.
"""

from __future__ import annotations

import re
from typing import Any

from mneme_d1.writer.format_v2 import SUPPORTED_LANGS, build_writer_card_v2
from mneme_d1.writer.glossary import GLOSSARY_ENTRIES
from mneme_d1.writer.renderer import render_final_explanation
from mneme_d1.writer.validator_v2 import is_structured_field_span

_BOOL_TRUE: dict[str, str] = {
    "en": "yes",
    "ru": "да",
    "es": "sí",
    "de": "ja",
    "fr": "oui",
    "zh": "是",
}
_BOOL_FALSE: dict[str, str] = {
    "en": "no",
    "ru": "нет",
    "es": "no",
    "de": "nein",
    "fr": "non",
    "zh": "否",
}

_FIELD_TEMPLATE: dict[str, str] = {
    "en": "Measured factor ({label}): {value}.",
    "ru": "Измеренный признак «{label}» имеет значение: {value}.",
    "es": "Factor medido ({label}): {value}.",
    "de": "Gemessener Faktor ({label}): {value}.",
    "fr": "Facteur mesuré ({label}) : {value}.",
    "zh": "根据测量结果，输入字段「{label}」对应的记录取值为 {value}。",
}

_STATUS_SUFFIX_LABELS: dict[str, dict[str, str]] = {
    "_down": {
        "en": "unavailable / down",
        "ru": "недоступно",
        "es": "fuera de servicio",
        "de": "ausgefallen",
        "fr": "hors ligne",
        "zh": "不可用（宕机）",
    },
    "_overdue": {
        "en": "overdue",
        "ru": "просрочено",
        "es": "vencido",
        "de": "überfällig",
        "fr": "en retard",
        "zh": "逾期",
    },
    "_expired": {
        "en": "expired",
        "ru": "истекло",
        "es": "caducado",
        "de": "abgelaufen",
        "fr": "expiré",
        "zh": "过期",
    },
    "_suspended": {
        "en": "suspended",
        "ru": "приостановлено",
        "es": "suspendido",
        "de": "ausgesetzt",
        "fr": "suspendu",
        "zh": "暂停",
    },
    "_blocked": {
        "en": "blocked",
        "ru": "заблокировано",
        "es": "bloqueado",
        "de": "gesperrt",
        "fr": "bloqué",
        "zh": "封禁",
    },
    "_failed": {
        "en": "failed",
        "ru": "неуспешно",
        "es": "fallido",
        "de": "fehlgeschlagen",
        "fr": "échoué",
        "zh": "失败",
    },
    "_missing": {
        "en": "missing",
        "ru": "отсутствует",
        "es": "faltante",
        "de": "fehlt",
        "fr": "manquant",
        "zh": "缺失",
    },
}

_WHY_TEMPLATES: dict[str, dict[str, str]] = {
    "shifted_toward_chosen": {
        "en": "{fact_body} This shifted the choice toward {chosen} over {runner_up}.",
        "ru": "{fact_body} Этот факт сдвинул выбор в пользу {chosen}, а не {runner_up}.",
        "es": "{fact_body} Esto desplazó la elección hacia {chosen} frente a {runner_up}.",
        "de": "{fact_body} Dies verschob die Wahl hin zu {chosen} statt {runner_up}.",
        "fr": "{fact_body} Cela a orienté le choix vers {chosen} plutôt que {runner_up}.",
        "zh": "{fact_body}该事实使选择偏向 {chosen} 而非 {runner_up}。",
    },
    "weakened_runner_up": {
        "en": "{fact_body} This weakened {runner_up} relative to {chosen}.",
        "ru": "{fact_body} Этот факт ослабил вариант {runner_up} относительно {chosen}.",
        "es": "{fact_body} Esto debilitó {runner_up} frente a {chosen}.",
        "de": "{fact_body} Dies schwächte {runner_up} gegenüber {chosen}.",
        "fr": "{fact_body} Cela a affaibli {runner_up} par rapport à {chosen}.",
        "zh": "{fact_body}该事实削弱了 {runner_up} 相对于 {chosen} 的优势。",
    },
    "shifted_toward_chosen_and_weakened_runner_up": {
        "en": "{fact_body} This shifted the choice toward {chosen} and weakened {runner_up}.",
        "ru": "{fact_body} Этот факт сдвинул выбор в пользу {chosen} и ослабил {runner_up}.",
        "es": "{fact_body} Esto desplazó la elección hacia {chosen} y debilitó {runner_up}.",
        "de": "{fact_body} Dies verschob die Wahl hin zu {chosen} und schwächte {runner_up}.",
        "fr": "{fact_body} Cela a orienté le choix vers {chosen} et affaibli {runner_up}.",
        "zh": "{fact_body}该事实使选择偏向 {chosen} 并削弱了 {runner_up}。",
    },
}

_PCT_KEY_RE = re.compile(r"(?:^|[._])(?:pct|percent|percentage)\b", re.IGNORECASE)

# Small generic token dictionary to keep unseen English JSON keys legible in RU/ZH fallback.
_GENERIC_TOKENS_RU: dict[str, str] = {
    "count": "количество",
    "days": "дней",
    "hours": "часов",
    "months": "месяцев",
    "years": "лет",
    "ratio": "доля",
    "rate": "ставка",
    "pct": "процент",
    "percent": "процент",
    "score": "оценка",
    "amount": "сумма",
    "limit": "лимит",
    "status": "статус",
    "valid": "действителен",
    "active": "активен",
    "verified": "подтверждено",
    "confirmed": "подтверждено",
    "approved": "одобрено",
    "risk": "риск",
    "error": "ошибка",
    "latency": "задержка",
    "total": "итого",
    "level": "уровень",
    "type": "тип",
    "code": "код",
    "city": "город",
    "organization": "организация",
    "service": "сервис",
    "loan": "кредит",
    "post": "публикация",
    "order": "заказ",
    "account": "аккаунт",
    "customer": "клиент",
    "client": "клиент",
    "vehicle": "транспорт",
    "patent": "патент",
    "claims": "пунктов",
    "independent": "независимых",
    "priority": "приоритет",
    "doc": "документ",
    "missing": "отсутствует",
    "down": "недоступно",
    "overdue": "просрочено",
    "expired": "истекло",
    "suspended": "приостановлено",
    "blocked": "заблокировано",
    "failed": "ошибка",
}

_GENERIC_TOKENS_ZH: dict[str, str] = {
    "count": "数量",
    "days": "天数",
    "hours": "小时",
    "months": "月数",
    "years": "年数",
    "ratio": "比例",
    "rate": "比率",
    "pct": "百分比",
    "percent": "百分比",
    "score": "评分",
    "amount": "金额",
    "limit": "限额",
    "status": "状态",
    "valid": "有效",
    "active": "活跃",
    "verified": "已验证",
    "confirmed": "已确认",
    "approved": "已批准",
    "risk": "风险",
    "error": "错误",
    "latency": "延迟",
    "total": "总计",
    "level": "级别",
    "type": "类型",
    "code": "代码",
    "city": "城市",
    "organization": "机构",
    "service": "服务",
    "loan": "贷款",
    "post": "帖子",
    "order": "订单",
    "account": "账户",
    "customer": "客户",
    "client": "客户",
    "vehicle": "车辆",
    "patent": "专利",
    "claims": "权利要求",
    "independent": "独立",
    "priority": "优先权",
    "doc": "文件",
    "missing": "缺失",
    "down": "不可用",
    "overdue": "逾期",
    "expired": "过期",
    "suspended": "暂停",
    "blocked": "封禁",
    "failed": "失败",
}


_FALLBACK_GLOSSARY_OVERRIDES: dict[tuple[str, str], str] = {
    ("brigade_ratio", "zh"): "协同刷量比例",
}


def _lookup_glossary_label(raw_key: str, lang: str) -> str | None:
    leaf = raw_key.rsplit(".", 1)[-1].strip().lower()
    full = raw_key.strip().lower()
    if (leaf, lang) in _FALLBACK_GLOSSARY_OVERRIDES:
        return _FALLBACK_GLOSSARY_OVERRIDES[(leaf, lang)]
    for entry in GLOSSARY_ENTRIES.values():
        aliases_lower = {a.lower() for a in entry.aliases}
        if leaf == entry.term.lower() or leaf in aliases_lower or full in aliases_lower:
            return _FALLBACK_GLOSSARY_OVERRIDES.get((entry.term.lower(), lang), entry.canonical[lang])
    return None


def _humanize_key(raw_key: str, lang: str) -> str:
    gloss = _lookup_glossary_label(raw_key, lang)
    if gloss:
        label = gloss
    else:
        # Remove dots/underscores so raw_field_copy never triggers
        parts = [p for p in re.split(r"[._]+", raw_key.strip()) if p]
        if lang == "ru":
            mapped = [_GENERIC_TOKENS_RU.get(p.lower(), p) for p in parts]
            label = " ".join(mapped)
        elif lang == "zh":
            mapped = [_GENERIC_TOKENS_ZH.get(p.lower(), p) for p in parts]
            # Keep spaces around ASCII tokens so untranslated OOD words stay separable
            # and match `span_subtokens` cleanly without merging into fake tokens.
            out_parts: list[str] = []
            for tok in mapped:
                if out_parts and (out_parts[-1][-1].isascii() or tok[0].isascii()):
                    out_parts.append(" " + tok)
                else:
                    out_parts.append(tok)
            label = "".join(out_parts)
        else:
            label = " ".join(parts)

    # Guarantee status marker is explicitly present for critical status suffixes
    low_key = raw_key.strip().lower()
    for suffix, loc_map in _STATUS_SUFFIX_LABELS.items():
        if low_key.endswith(suffix):
            marker = loc_map[lang]
            if marker.lower() not in label.lower():
                label = f"{label} ({marker})"
            break
    return label


def _format_fallback_fact(span: str, lang: str) -> str:
    s = span.strip()
    if not is_structured_field_span(s):
        return s if s.endswith((".", "。", "!", "?")) else f"{s}."

    raw_key, raw_val = s.split(":", 1)
    key = raw_key.strip()
    val = raw_val.strip()
    val_low = val.lower()

    if val_low == "true":
        val_str = _BOOL_TRUE[lang]
    elif val_low == "false":
        val_str = _BOOL_FALSE[lang]
    else:
        val_str = val
        if _PCT_KEY_RE.search(key) and "%" not in val_str:
            val_str = f"{val_str}%"

    label = _humanize_key(key, lang)
    return _FIELD_TEMPLATE[lang].format(label=label, value=val_str)


def build_fallback_v2_output(writer_card: dict[str, Any], lang: str) -> str:
    """Build a 100% deterministic, Layer-1-compliant format-v2 text from `writer_card`."""
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language: {lang!r}")

    chosen = str(writer_card["decision"])
    runner_up = str(writer_card.get("runner_up") or "")
    lines: list[str] = [f"DECISION: {chosen}", "FOR:"]

    for_items = list(writer_card.get("for") or [])
    if not for_items:
        lines.append("- NONE")
    else:
        for item in for_items:
            lines.append(f"- [{item['id']}] {_format_fallback_fact(str(item['fact']), lang)}")

    lines.append("AGAINST:")
    ag_items = list(writer_card.get("against") or [])
    if not ag_items:
        lines.append("- NONE")
    else:
        for item in ag_items:
            lines.append(f"- [{item['id']}] {_format_fallback_fact(str(item['fact']), lang)}")

    why_hdr = f"WHY {chosen} NOT {runner_up}:" if runner_up else f"WHY {chosen}:"
    lines.append(why_hdr)
    md = writer_card.get("main_difference")
    if isinstance(md, dict) and md.get("id") and md.get("fact") is not None:
        fact_body = _format_fallback_fact(str(md["fact"]), lang)
        direction = str(md.get("measured_direction") or "shifted_toward_chosen")
        tmpl_map = _WHY_TEMPLATES.get(direction, _WHY_TEMPLATES["shifted_toward_chosen"])
        why_sentence = tmpl_map[lang].format(
            fact_body=fact_body,
            chosen=chosen,
            runner_up=runner_up or chosen,
        )
        lines.append(f"- [{md['id']}] {why_sentence}")
    else:
        lines.append("- NONE")

    return "\n".join(lines)


def render_fallback_explanation(
    measured_card: dict[str, Any],
    lang: str,
    *,
    include_metrics: bool = True,
) -> str:
    """Build deterministic fallback v2 output and render final text with numbers and `NOTE:`."""
    writer_card = build_writer_card_v2(measured_card)
    v2_text = build_fallback_v2_output(writer_card, lang)
    return render_final_explanation(v2_text, measured_card, lang, include_metrics=include_metrics)
