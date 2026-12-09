"""Stage E3 mandatory baseline pipelines (`docs/roadmap.md` §4, `protocols/E3-benchmark-2026-12-05.md` §6 E3-G5).

Implements all 4 baseline comparisons for Stage E3 (`dev`) and Stage E6 (`test`):
  1. `render_raw_factor_table`: pure structured factor table without LLM prose.
  2. `render_template_explanation`: deterministic 6-language (`en, ru, es, de, fr, zh`) template
     text adhering strictly to ADR-030 ("sufficient/main factors", NEVER claiming "all causes",
     emitting all 3 `coverage_status` states, `empty_state_flag`, and `format_unstable`).
  3. `build_unmeasured_writer_prompt`: unmeasured self-explanation prompt baseline (ready for E4/E6).
  4. `run_tabular_gbdt_shap_baseline`: MIT-licensed LightGBM gradient boosting + native exact
     Lundberg TreeSHAP (`pred_contrib=True`) on the tabular companion split, verifying exact
     efficiency (`sum(phi_i) + bias == raw_margin`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

SUPPORTED_LANGS: tuple[str, ...] = ("en", "ru", "es", "de", "fr", "zh")

_TEMPLATE_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "decision_hdr": "Decision: {chosen} ({p_chosen:.1%}) vs runner-up {runner_up} ({p_runner:.1%}).",
        "decision_hdr_single": "Decision: {chosen} ({p_chosen:.1%}).",
        "for_hdr": "Main measured factors supporting {chosen}:",
        "against_hdr": "Main measured factors against {chosen}:",
        "none_measured": "No individual fragments crossed the noise threshold.",
        "why_not": "Key difference ({chosen} vs {runner_up}): [{fid}] \"{span}\" (Δcontrast={dc:+.2f}, Δp={dp:+.1%}, Δlogit={dl:+.2f}).",
        "cov_sufficient_no_omitted": "Sufficient factors shown: removing them changes or collapses the chosen decision, and no other measured fragments exceeded the warning threshold.",
        "cov_sufficient_with_additional": "Sufficient factors shown: removing them changes or collapses the chosen decision, though additional weaker signals are present in the input.",
        "cov_insufficient": "Shown factors are NOT sufficient on their own: the decision persists even without them (possible joint interactions or background effect).",
        "empty_note": "Low input dependence: the decision is close to the empty-input prior (TV={tv:.2f}).",
        "unstable_note": "Format sensitivity warning: reordering fields flipped the decision to {re_chosen} (TV={ftv:.2f}).",
        "method_note": "Note: perturbation measures model sensitivity to removing fragments, not causal truth.",
        "factor_line": "- [{fid}] \"{span}\" (Δp={dp:+.1%}, Δlogit={dl:+.2f})",
    },
    "ru": {
        "decision_hdr": "Решение: {chosen} ({p_chosen:.1%}) против ближайшей альтернативы {runner_up} ({p_runner:.1%}).",
        "decision_hdr_single": "Решение: {chosen} ({p_chosen:.1%}).",
        "for_hdr": "Главные измеренные факторы в пользу {chosen}:",
        "against_hdr": "Главные измеренные факторы против {chosen}:",
        "none_measured": "Ни один отдельный фрагмент не превысил порог шума.",
        "why_not": "Главное отличие ({chosen} вместо {runner_up}): [{fid}] «{span}» (Δcontrast={dc:+.2f}, Δp={dp:+.1%}, Δlogit={dl:+.2f}).",
        "cov_sufficient_no_omitted": "Показаны достаточные факторы: их удаление меняет или снимает выбранное решение, других измеренных сигналов выше порога предупреждения не обнаружено.",
        "cov_sufficient_with_additional": "Показаны достаточные факторы: их удаление меняет или снимает выбранное решение, но во входе есть и другие более слабые сигналы.",
        "cov_insufficient": "Показанных факторов недостаточно: решение сохраняется даже без них (возможны совместные эффекты или влияние фона).",
        "empty_note": "Слабая зависимость от входа: решение близко к априору на пустом входе (TV={tv:.2f}).",
        "unstable_note": "Предупреждение об устойчивости: перестановка полей меняет решение на {re_chosen} (TV={ftv:.2f}).",
        "method_note": "Примечание: измерение показывает чувствительность модели к удалению фрагментов, а не истинную причину.",
        "factor_line": "- [{fid}] «{span}» (Δp={dp:+.1%}, Δlogit={dl:+.2f})",
    },
    "es": {
        "decision_hdr": "Decisión: {chosen} ({p_chosen:.1%}) frente a la segunda opción {runner_up} ({p_runner:.1%}).",
        "decision_hdr_single": "Decisión: {chosen} ({p_chosen:.1%}).",
        "for_hdr": "Principales factores medidos a favor de {chosen}:",
        "against_hdr": "Principales factores medidos en contra de {chosen}:",
        "none_measured": "Ningún fragmento individual superó el umbral de ruido.",
        "why_not": "Diferencia clave ({chosen} frente a {runner_up}): [{fid}] «{span}» (Δcontrast={dc:+.2f}, Δp={dp:+.1%}, Δlogit={dl:+.2f}).",
        "cov_sufficient_no_omitted": "Factores suficientes mostrados: eliminarlos cambia o anula la decisión elegida y no se detectaron otras señales medidas por encima del umbral de aviso.",
        "cov_sufficient_with_additional": "Factores suficientes mostrados: eliminarlos cambia o anula la decisión elegida, aunque existen otras señales más débiles en la entrada.",
        "cov_insufficient": "Los factores mostrados no son suficientes por sí solos: la decisión se mantiene sin ellos (posibles interacciones conjuntas o efecto del contexto).",
        "empty_note": "Baja dependencia de la entrada: la decisión es cercana al estado vacío (TV={tv:.2f}).",
        "unstable_note": "Aviso de formato: reordenar los campos cambió la decisión a {re_chosen} (TV={ftv:.2f}).",
        "method_note": "Nota: la perturbación mide la sensibilidad del modelo al eliminar fragmentos, no causalidad absoluta.",
        "factor_line": "- [{fid}] «{span}» (Δp={dp:+.1%}, Δlogit={dl:+.2f})",
    },
    "de": {
        "decision_hdr": "Entscheidung: {chosen} ({p_chosen:.1%}) gegenüber der zweitplatzierten Option {runner_up} ({p_runner:.1%}).",
        "decision_hdr_single": "Entscheidung: {chosen} ({p_chosen:.1%}).",
        "for_hdr": "Wichtigste gemessene Faktoren für {chosen}:",
        "against_hdr": "Wichtigste gemessene Faktoren gegen {chosen}:",
        "none_measured": "Kein einzelnes Fragment überschritt die Rauschschwelle.",
        "why_not": "Hauptunterschied ({chosen} statt {runner_up}): [{fid}] „{span}“ (Δcontrast={dc:+.2f}, Δp={dp:+.1%}, Δlogit={dl:+.2f}).",
        "cov_sufficient_no_omitted": "Hinreichende Faktoren gezeigt: Ihr Entfernen ändert oder hebt die gewählte Entscheidung auf, und keine weiteren gemessenen Signale überschritten die Warnschwelle.",
        "cov_sufficient_with_additional": "Hinreichende Faktoren gezeigt: Ihr Entfernen ändert oder hebt die gewählte Entscheidung auf, jedoch sind schwächere Zusatzsignale in der Eingabe vorhanden.",
        "cov_insufficient": "Die gezeigten Faktoren reichen allein nicht aus: Die Entscheidung bleibt auch ohne sie bestehen (mögliche Wechselwirkungen oder Hintergrundsignal).",
        "empty_note": "Geringe Eingabeabhängigkeit: Die Entscheidung liegt nahe am Leerzustand (TV={tv:.2f}).",
        "unstable_note": "Formatwarnung: Das Umordnen von Feldern änderte die Entscheidung auf {re_chosen} (TV={ftv:.2f}).",
        "method_note": "Hinweis: Perturbation misst die Modellsensitivität beim Entfernen von Fragmenten, keine wahre Ursache.",
        "factor_line": "- [{fid}] „{span}“ (Δp={dp:+.1%}, Δlogit={dl:+.2f})",
    },
    "fr": {
        "decision_hdr": "Décision : {chosen} ({p_chosen:.1%}) face à l'alternative {runner_up} ({p_runner:.1%}).",
        "decision_hdr_single": "Décision : {chosen} ({p_chosen:.1%}).",
        "for_hdr": "Principaux facteurs mesurés en faveur de {chosen} :",
        "against_hdr": "Principaux facteurs mesurés contre {chosen} :",
        "none_measured": "Aucun fragment individuel n'a dépassé le seuil de bruit.",
        "why_not": "Différence clé ({chosen} plutôt que {runner_up}) : [{fid}] « {span} » (Δcontrast={dc:+.2f}, Δp={dp:+.1%}, Δlogit={dl:+.2f}).",
        "cov_sufficient_no_omitted": "Facteurs suffisants affichés : leur retrait modifie ou annule la décision choisie, et aucun autre signal mesuré n'a dépassé le seuil d'alerte.",
        "cov_sufficient_with_additional": "Facteurs suffisants affichés : leur retrait modifie ou annule la décision choisie, mais d'autres signaux plus faibles sont présents dans l'entrée.",
        "cov_insufficient": "Les facteurs affichés ne suffisent pas à eux seuls : la décision persiste sans eux (interactions conjointes ou effet de contexte possibles).",
        "empty_note": "Faible dépendance à l'entrée : la décision reste proche de l'état vide (TV={tv:.2f}).",
        "unstable_note": "Alerte de format : réordonner les champs a basculé la décision vers {re_chosen} (TV={ftv:.2f}).",
        "method_note": "Note : la perturbation mesure la sensibilité du modèle au retrait de fragments, non la causalité réelle.",
        "factor_line": "- [{fid}] « {span} » (Δp={dp:+.1%}, Δlogit={dl:+.2f})",
    },
    "zh": {
        "decision_hdr": "决策结果：{chosen}（{p_chosen:.1%}），次选方案：{runner_up}（{p_runner:.1%}）。",
        "decision_hdr_single": "决策结果：{chosen}（{p_chosen:.1%}）。",
        "for_hdr": "支持 {chosen} 的主要实测因素：",
        "against_hdr": "反对 {chosen} 的主要实测因素：",
        "none_measured": "没有任何单个片段超过噪声阈值。",
        "why_not": "关键差异（为何选 {chosen} 而非 {runner_up}）：[{fid}]「{span}」（Δcontrast={dc:+.2f}，Δp={dp:+.1%}，Δlogit={dl:+.2f}）。",
        "cov_sufficient_no_omitted": "已列出充分因素：移除这些因素会改变或消除当前决策，且未检测到超过预警阈值的其他实测信号。",
        "cov_sufficient_with_additional": "已列出充分因素：移除这些因素会改变或消除当前决策，但输入中仍存在其他较弱信号。",
        "cov_insufficient": "仅靠已列出的因素不足以解释该决策：即使移除它们，当前决策仍然保持（可能存在联合交互或背景影响）。",
        "empty_note": "输入依赖度较低：当前决策接近空输入先验（TV={tv:.2f}）。",
        "unstable_note": "格式敏感性提示：调整字段顺序后决策翻转为 {re_chosen}（TV={ftv:.2f}）。",
        "method_note": "说明：扰动测量的是模型对移除片段的敏感度，而非真实因果。",
        "factor_line": "- [{fid}]「{span}」（Δp={dp:+.1%}，Δlogit={dl:+.2f}）",
    },
}

# Forbidden absolutist phrases across all 6 languages (ADR-030)
FORBIDDEN_ALL_CAUSES_PHRASES: tuple[str, ...] = (
    "all causes",
    "all reasons",
    "complete explanation",
    "все причины",
    "полное объяснение",
    "todas las causas",
    "alle ursachen",
    "toutes les causes",
    "所有原因",
    "全部原因",
)


def _norm_lang(lang: str) -> str:
    code = lang.strip().lower()[:2]
    return code if code in _TEMPLATE_STRINGS else "en"


def render_raw_factor_table(card: dict[str, Any], lang: str = "en") -> str:
    """Baseline 1: raw structured markdown table of measured selected factors (no LLM text)."""
    _ = lang
    chosen = str(card.get("chosen", ""))
    runner_up = card.get("runner_up")
    options = card.get("options", {})
    p_chosen = float(options.get(chosen, 0.0))
    suff = card.get("sufficiency") or card.get("completeness") or {}
    cov = str(suff.get("coverage_status") or ("sufficient" if suff.get("sufficient", suff.get("complete")) else "insufficient"))

    lines = [
        f"chosen={chosen} ({p_chosen:.4f}) | runner_up={runner_up} | coverage={cov}",
        "| id | direction | delta_prob | delta_logit | delta_contrast | span |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    factors = list(card.get("for_factors", [])) + list(card.get("against_factors", []))
    factors.sort(key=lambda f: -abs(float(f.get("delta_logit", 0.0))))
    for f in factors:
        span_clean = str(f.get("span", "")).replace("\n", " ").replace("|", "/")
        lines.append(
            f"| {f['id']} | {f['direction']} | {float(f['delta_prob']):+.4f} | "
            f"{float(f['delta_logit']):+.3f} | {float(f.get('delta_contrast', 0.0)):+.3f} | {span_clean} |"
        )
    if not factors:
        lines.append("| - | - | 0.0000 | 0.000 | 0.000 | (none above threshold) |")
    return "\n".join(lines)


def render_template_explanation(card: dict[str, Any], lang: str = "en") -> str:
    """Baseline 2: deterministic 6-language template explanation (strictly ADR-030 compliant)."""
    t = _TEMPLATE_STRINGS[_norm_lang(lang)]
    chosen = str(card.get("chosen", ""))
    runner_up = card.get("runner_up")
    options = card.get("options", {})
    p_chosen = float(options.get(chosen, 0.0))

    lines: list[str] = []
    if runner_up is not None and runner_up in options:
        lines.append(
            t["decision_hdr"].format(
                chosen=chosen,
                p_chosen=p_chosen,
                runner_up=runner_up,
                p_runner=float(options[runner_up]),
            )
        )
    else:
        lines.append(t["decision_hdr_single"].format(chosen=chosen, p_chosen=p_chosen))

    for_f = list(card.get("for_factors", []))
    ag_f = list(card.get("against_factors", []))

    if not for_f and not ag_f:
        lines.append(t["none_measured"])
    else:
        if for_f:
            lines.append(t["for_hdr"].format(chosen=chosen))
            for f in for_f:
                lines.append(
                    t["factor_line"].format(
                        fid=f["id"],
                        span=str(f["span"]).replace("\n", " "),
                        dp=float(f["delta_prob"]),
                        dl=float(f["delta_logit"]),
                    )
                )
        if ag_f:
            lines.append(t["against_hdr"].format(chosen=chosen))
            for f in ag_f:
                lines.append(
                    t["factor_line"].format(
                        fid=f["id"],
                        span=str(f["span"]).replace("\n", " "),
                        dp=float(f["delta_prob"]),
                        dl=float(f["delta_logit"]),
                    )
                )

    md = card.get("main_difference")
    if md and runner_up is not None:
        lines.append(
            t["why_not"].format(
                chosen=chosen,
                runner_up=runner_up,
                fid=md["id"],
                span=str(md["span"]).replace("\n", " "),
                dc=float(md.get("delta_contrast", 0.0)),
                dp=float(md.get("delta_prob", 0.0)),
                dl=float(md.get("delta_logit", 0.0)),
            )
        )

    suff = card.get("sufficiency") or card.get("completeness") or {}
    cov = suff.get("coverage_status")
    if cov == "sufficient_no_omitted":
        lines.append(t["cov_sufficient_no_omitted"])
    elif cov == "sufficient_with_additional":
        lines.append(t["cov_sufficient_with_additional"])
    elif cov == "insufficient" or not suff.get("sufficient", suff.get("complete", False)):
        lines.append(t["cov_insufficient"])
    else:
        lines.append(t["cov_sufficient_no_omitted"])

    if bool(card.get("empty_state_flag", False)):
        lines.append(t["empty_note"].format(tv=float(suff.get("tv_from_empty", 0.0))))

    fmt_stab = card.get("format_stability") or {}
    if bool(fmt_stab.get("format_unstable", False)):
        lines.append(
            t["unstable_note"].format(
                re_chosen=str(fmt_stab.get("reordered_chosen", "")),
                ftv=float(fmt_stab.get("format_tv", 0.0)),
            )
        )

    lines.append(t["method_note"])
    return "\n".join(lines)


def build_unmeasured_writer_prompt(
    state: Any,
    question: dict[str, Any],
    options: dict[str, float],
    chosen: str,
    lang: str = "en",
) -> list[dict[str, str]]:
    """Baseline 3: unmeasured self-explanation prompt (writer sees only input + decision, NO FactCard)."""
    lang_code = _norm_lang(lang)
    sys_prompts = {
        "en": "Explain concisely which input details drove the decision below. Cite exact fields or sentences from the input. Do not invent facts.",
        "ru": "Кратко объясни, какие детали входа определили указанное решение. Ссылайся на точные поля или предложения входа. Не выдумывай факты.",
        "es": "Explica brevemente qué detalles de la entrada determinaron la decisión. Cita campos o frases exactas sin inventar hechos.",
        "de": "Erkläre kurz, welche Eingabedetails die Entscheidung bestimmt haben. Zitiere genaue Felder oder Sätze ohne Fakten zu erfinden.",
        "fr": "Explique brièvement quels détails de l'entrée ont motivé la décision. Cite des champs ou phrases exacts sans inventer de faits.",
        "zh": "简要说明输入中的哪些细节促成了以下决策。请引用输入中的具体字段或句子，不要编造事实。",
    }
    probs_str = ", ".join(f"{k}={float(v):.3f}" for k, v in options.items())
    user_msg = (
        f"INPUT:\n{state}\n\n"
        f"QUESTION: {question.get('instructions', '')}\n"
        f"DECISION: {chosen} ({probs_str})\n\n"
        "List up to 5 main supporting or opposing input items and explain why the chosen option beat the runner-up."
    )
    return [
        {"role": "system", "content": sys_prompts[lang_code]},
        {"role": "user", "content": user_msg},
    ]


def run_tabular_gbdt_shap_baseline(
    rows: list[dict[str, Any]],
    *,
    seed: int = 20261205,
    n_folds: int = 5,
    top_k: int = 3,
) -> dict[str, Any]:
    """Baseline 4: MIT-licensed LightGBM GBDT + exact native TreeSHAP (`pred_contrib=True`).

    Evaluates deterministic K-fold cross-validated GBDT on tabular benchmark cases (`tabular_dev`
    or `tabular_test`), computes exact Lundberg TreeSHAP attributions per feature for the predicted
    class, verifies exact efficiency (`sum(phi_i) + bias == raw_margin`), and measures active
    planted-feature recovery in top-K against each row's `planted_feature_names`.
    """
    import lightgbm as lgb

    if not rows:
        raise ValueError("rows must be non-empty")

    # Collect stable feature vocabulary across rows (numeric + categorical encoding)
    all_feat_names = sorted({k for r in rows for k in r["features"].keys()})
    cat_maps: dict[str, dict[str, int]] = {}
    for fname in all_feat_names:
        sample_vals = [r["features"].get(fname) for r in rows]
        if any(isinstance(v, str) for v in sample_vals):
            uniq = sorted({str(v) for v in sample_vals})
            cat_maps[fname] = {val: idx for idx, val in enumerate(uniq)}

    labels_sorted = sorted({str(r["target_label"]) for r in rows})
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels_sorted)}
    n_classes = len(labels_sorted)

    X = np.zeros((len(rows), len(all_feat_names)), dtype=np.float64)
    y = np.zeros(len(rows), dtype=np.int32)
    for i, r in enumerate(rows):
        y[i] = label_to_idx[str(r["target_label"])]
        for j, fname in enumerate(all_feat_names):
            v = r["features"].get(fname, 0.0)
            if fname in cat_maps:
                X[i, j] = float(cat_maps[fname][str(v)])
            elif isinstance(v, bool):
                X[i, j] = 1.0 if v else 0.0
            else:
                X[i, j] = float(v)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(rows))
    k_folds = max(2, min(n_folds, len(rows)))
    folds = np.array_split(perm, k_folds)

    correct = 0
    max_efficiency_err = 0.0
    planted_recalls: list[float] = []
    planted_any_top_k: list[float] = []
    inert_in_top_k_flags: list[float] = []
    per_row_out: list[dict[str, Any]] = []

    for fold_idx in range(k_folds):
        val_idx = folds[fold_idx]
        tr_idx = np.concatenate([folds[k] for k in range(k_folds) if k != fold_idx])

        params: dict[str, Any] = {
            "objective": "multiclass" if n_classes > 2 else "binary",
            "learning_rate": 0.08,
            "num_leaves": 15,
            "min_data_in_leaf": max(2, min(5, len(tr_idx) // 6)),
            "feature_fraction": 1.0,
            "seed": seed + fold_idx,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
            "n_jobs": 1,
        }
        if n_classes > 2:
            params["num_class"] = n_classes

        dtrain = lgb.Dataset(X[tr_idx], label=y[tr_idx], feature_name=all_feat_names, free_raw_data=False)
        booster = lgb.train(params, dtrain, num_boost_round=40)

        raw_scores = booster.predict(X[val_idx], raw_score=True)
        contribs = booster.predict(X[val_idx], pred_contrib=True)

        for local_i, row_i in enumerate(val_idx):
            row = rows[int(row_i)]
            if n_classes > 2:
                scores_row = np.asarray(raw_scores[local_i], dtype=np.float64)
                pred_cls = int(np.argmax(scores_row))
                # LightGBM multiclass pred_contrib layout: [c0_f0..fM, c0_bias, c1_f0..fM, c1_bias, ...]
                stride = len(all_feat_names) + 1
                c_slice = np.asarray(contribs[local_i][pred_cls * stride : (pred_cls + 1) * stride], dtype=np.float64)
                phi = c_slice[:-1]
                bias = float(c_slice[-1])
                raw_target = float(scores_row[pred_cls])
            else:
                raw_target = float(raw_scores[local_i])
                pred_cls = 1 if raw_target >= 0.0 else 0
                c_slice = np.asarray(contribs[local_i], dtype=np.float64)
                phi = c_slice[:-1]
                bias = float(c_slice[-1])

            eff_err = abs(float(np.sum(phi)) + bias - raw_target)
            if eff_err > max_efficiency_err:
                max_efficiency_err = eff_err

            if pred_cls == int(y[int(row_i)]):
                correct += 1

            ranked_feats = sorted(
                zip(all_feat_names, [float(v) for v in phi]),
                key=lambda kv: (-abs(kv[1]), kv[0]),
            )
            top_feats = [name for name, val in ranked_feats[:top_k] if abs(val) > 1e-6]
            planted = set(row.get("planted_feature_names", []))
            inert = set(row.get("inert_feature_names", []))
            if planted:
                hits = len(planted & set(top_feats))
                planted_recalls.append(hits / len(planted))
                planted_any_top_k.append(1.0 if hits > 0 else 0.0)
            if inert:
                inert_in_top_k_flags.append(1.0 if (inert & set(top_feats)) else 0.0)

            per_row_out.append(
                {
                    "case_id": row["case_id"],
                    "true_label": labels_sorted[int(y[int(row_i)])],
                    "pred_label": labels_sorted[pred_cls],
                    "top_features": [{"feature": f, "shap": v} for f, v in ranked_feats[:top_k]],
                    "efficiency_err": eff_err,
                }
            )

    return {
        "model": "lightgbm_exact_treeshap",
        "license": "MIT",
        "n_rows": len(rows),
        "n_features": len(all_feat_names),
        "n_classes": n_classes,
        "cv_accuracy": correct / len(rows),
        "max_treeshap_efficiency_err": max_efficiency_err,
        "mean_planted_recall_topk": float(np.mean(planted_recalls)) if planted_recalls else 0.0,
        "any_planted_in_topk": float(np.mean(planted_any_top_k)) if planted_any_top_k else 0.0,
        "inert_in_topk_rate": float(np.mean(inert_in_top_k_flags)) if inert_in_top_k_flags else 0.0,
        "predictions": per_row_out,
    }
