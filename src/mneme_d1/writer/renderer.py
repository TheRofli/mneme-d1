"""Deterministic production renderer for `mneme-d1` explanations (Клод Edit #2, ADR-034).

Code — NOT the LLM — renders:
1. Localized replacement of `- NONE` empty section markers.
2. Exact measured numbers (`Δp`, `Δlogit`, option probabilities) attached by `[Fk]`.
3. The entire `NOTE:` section from measured flags:
   - `empty_state_flag`
   - `coverage_status` (`sufficient_no_omitted` | `sufficient_with_additional` | `insufficient`)
   - `format_unstable`
Guarantees 100% accuracy on trust-critical coverage/instability notices and 0%
occurrences of forbidden "all causes" phrasing across all 6 languages.
"""

from __future__ import annotations

from typing import Any

from mneme_d1.writer.format_v2 import SUPPORTED_LANGS
from mneme_d1.writer.validator_v2 import parse_writer_output_v2

NONE_PHRASES: dict[str, str] = {
    "en": "No decisive factors identified above the noise threshold.",
    "ru": "Значимых факторов выше порога шума не выявлено.",
    "es": "No se identificaron factores decisivos por encima del umbral de ruido.",
    "de": "Es wurden keine maßgeblichen Faktoren oberhalb der Rauschschwelle festgestellt.",
    "fr": "Aucun facteur décisif n'a été détecté au-dessus du seuil de bruit.",
    "zh": "未检测到高于噪声阈值的关键因素。",
}

EMPTY_STATE_NOTES: dict[str, str] = {
    "en": "Baseline prior notice: the decision is close to the model's baseline distribution on an empty input.",
    "ru": "Базовое распределение: решение близко к исходному распределению модели на пустом входе.",
    "es": "Aviso de distribución base: la decisión es cercana a la distribución base del modelo con una entrada vacía.",
    "de": "Hinweis zur Grundverteilung: Die Entscheidung liegt nahe an der Grundverteilung des Modells bei leerer Eingabe.",
    "fr": "Avis de distribution de base : la décision est proche de la distribution de base du modèle sur une entrée vide.",
    "zh": "基线分布提示：该决策接近模型在空输入下的默认基线分布。",
}

COVERAGE_NOTES: dict[str, dict[str, str]] = {
    "sufficient_no_omitted": {
        "en": "Coverage: the main measured factors are shown; no other notable single-fragment signals above threshold were detected.",
        "ru": "Покрытие: показаны главные измеренные факторы; других заметных одиночных сигналов выше порога не обнаружено.",
        "es": "Cobertura: se muestran los principales factores medidos; no se detectaron otras señales individuales notables por encima del umbral.",
        "de": "Abdeckung: Die wichtigsten gemessenen Faktoren sind aufgeführt; weitere auffällige Einzelsignale oberhalb der Schwelle wurden nicht festgestellt.",
        "fr": "Couverture : les principaux facteurs mesurés sont affichés ; aucun autre signal individuel notable au-dessus du seuil n'a été détecté.",
        "zh": "覆盖度：已列出主要测得因素，未检测到高于阈值的其他明显单片段信号。",
    },
    "sufficient_with_additional": {
        "en": "Coverage: the shown factors are sufficient to shift the decision, though additional weaker signals are also present in the input.",
        "ru": "Покрытие: показанных факторов достаточно, чтобы изменить решение, однако во входе присутствуют и другие более слабые сигналы.",
        "es": "Cobertura: los factores mostrados bastan para cambiar la decisión, aunque también existen otras señales más débiles en la entrada.",
        "de": "Abdeckung: Die gezeigten Faktoren reichen aus, um die Entscheidung zu verändern, jedoch enthält die Eingabe weitere schwächere Signale.",
        "fr": "Couverture : les facteurs affichés suffisent à modifier la décision, mais d'autres signaux plus faibles sont également présents dans l'entrée.",
        "zh": "覆盖度：已列出的因素足以改变决策，但输入中还存在其他较弱的信号。",
    },
    "insufficient": {
        "en": "Coverage: the shown factors alone are not sufficient — the decision persists without them, and joint effects or background context may contribute.",
        "ru": "Покрытие: показанных факторов недостаточно — решение сохраняется и без них, возможны совместные эффекты или влияние фона.",
        "es": "Cobertura: los factores mostrados no son suficientes por sí solos; la decisión se mantiene sin ellos y pueden influir efectos conjuntos o el contexto general.",
        "de": "Abdeckung: Die gezeigten Faktoren reichen allein nicht aus — die Entscheidung bleibt ohne sie bestehen; gemeinsame Effekte oder der Hintergrundkontext können mitwirken.",
        "fr": "Couverture : les facteurs affichés ne suffisent pas à eux seuls — la décision subsiste sans eux, et des effets conjoints ou le contexte de fond peuvent jouer.",
        "zh": "覆盖度：仅靠已列出的因素不足以决定结果——移除这些因素后决策仍保持不变，可能存在联合效应或背景上下文影响。",
    },
}

FORMAT_UNSTABLE_NOTES: dict[str, str] = {
    "en": "Stability warning: the decision is unstable with respect to field order and input formatting.",
    "ru": "Предупреждение об устойчивости: решение неустойчиво к порядку полей и оформлению входа.",
    "es": "Advertencia de estabilidad: la decisión es inestable frente al orden de los campos y el formato de la entrada.",
    "de": "Stabilitätswarnung: Die Entscheidung ist instabil gegenüber der Feldreihenfolge und der Formatierung der Eingabe.",
    "fr": "Avertissement de stabilité : la décision est instable vis-à-vis de l'ordre des champs et de la mise en forme de l'entrée.",
    "zh": "稳定性提示：该决策对字段顺序和输入格式不稳定。",
}


def render_none_phrase(lang: str) -> str:
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language: {lang!r}")
    return NONE_PHRASES[lang]


def _extract_flags(measured_card: dict[str, Any]) -> tuple[bool, str, bool]:
    suff = measured_card.get("sufficiency") or measured_card.get("completeness") or {}
    empty_flag = bool(
        measured_card.get("empty_state_flag")
        or suff.get("empty_state_flag", False)
    )
    cov = str(suff.get("coverage_status") or "").strip()
    if cov not in COVERAGE_NOTES:
        # Backward-compatible fallback for legacy cards with only boolean `sufficient`/`complete`
        if suff.get("sufficient") or suff.get("complete"):
            cov = (
                "sufficient_with_additional"
                if suff.get("additional_signals_present")
                else "sufficient_no_omitted"
            )
        else:
            cov = "insufficient"

    fmt_stab = measured_card.get("format_stability")
    if isinstance(fmt_stab, dict):
        format_unstable = bool(fmt_stab.get("format_unstable", False))
    else:
        format_unstable = bool(measured_card.get("format_unstable", False))
    return empty_flag, cov, format_unstable


def render_note_lines(measured_card: dict[str, Any], lang: str) -> list[str]:
    """Deterministically build the canonical `NOTE:` bullet lines from measured flags."""
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language: {lang!r}")

    empty_flag, cov_status, format_unstable = _extract_flags(measured_card)
    lines: list[str] = []
    if empty_flag:
        lines.append(EMPTY_STATE_NOTES[lang])
    lines.append(COVERAGE_NOTES[cov_status][lang])
    if format_unstable:
        lines.append(FORMAT_UNSTABLE_NOTES[lang])
    return lines


def _format_factor_metrics(factor: dict[str, Any]) -> str:
    dp = factor.get("delta_prob")
    dl = factor.get("delta_logit")
    parts: list[str] = []
    if dp is not None:
        parts.append(f"Δp={float(dp):+.3f}")
    if dl is not None:
        parts.append(f"Δlogit={float(dl):+.2f}")
    return f" ({', '.join(parts)})" if parts else ""


def render_final_explanation(
    llm_text: str,
    measured_card: dict[str, Any],
    lang: str,
    *,
    include_metrics: bool = True,
) -> str:
    """Combine validated LLM paraphrases with measured numbers and deterministic `NOTE:`."""
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language: {lang!r}")

    parsed = parse_writer_output_v2(llm_text)
    chosen = str(measured_card["chosen"])
    runner_up = str(measured_card.get("runner_up") or "")
    options = measured_card.get("options") or {}

    factor_by_id: dict[str, dict[str, Any]] = {}
    for f in (measured_card.get("for_factors") or []) + (measured_card.get("against_factors") or []):
        factor_by_id[str(f["id"])] = f
    md = measured_card.get("main_difference")
    if isinstance(md, dict) and md.get("id"):
        factor_by_id.setdefault(str(md["id"]), md)

    lines: list[str] = []
    if include_metrics and chosen in options:
        p_ch = float(options[chosen])
        if runner_up and runner_up in options:
            p_ru = float(options[runner_up])
            lines.append(f"DECISION: {chosen} ({p_ch:.1%}) vs {runner_up} ({p_ru:.1%})")
        else:
            lines.append(f"DECISION: {chosen} ({p_ch:.1%})")
    else:
        lines.append(f"DECISION: {chosen}")

    def _emit_section(header: str, bullets: list[dict[str, Any]], attach_delta: bool) -> None:
        lines.append(header)
        non_none = [b for b in bullets if not b["none"]]
        if not non_none:
            lines.append(f"- {render_none_phrase(lang)}")
            return
        for b in non_none:
            fid = b["ids"][0] if b["ids"] else ""
            suffix = ""
            if include_metrics and attach_delta and fid in factor_by_id:
                suffix = _format_factor_metrics(factor_by_id[fid])
            elif include_metrics and not attach_delta and isinstance(md, dict) and str(md.get("id")) == fid:
                dc = md.get("delta_contrast")
                if dc is not None:
                    suffix = f" (Δcontrast={float(dc):+.2f})"
            prefix = f"[{fid}] " if fid else ""
            lines.append(f"- {prefix}{b['text']}{suffix}")

    _emit_section("FOR:", parsed["FOR"], attach_delta=True)
    _emit_section("AGAINST:", parsed["AGAINST"], attach_delta=True)
    why_hdr = f"WHY {chosen} NOT {runner_up}:" if runner_up else f"WHY {chosen}:"
    _emit_section(why_hdr, parsed["WHY"], attach_delta=False)

    lines.append("NOTE:")
    for note in render_note_lines(measured_card, lang):
        lines.append(f"- {note}")

    return "\n".join(lines)
