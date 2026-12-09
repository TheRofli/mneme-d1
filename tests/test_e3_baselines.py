"""Unit tests for all 4 Stage E3 mandatory baseline pipelines (`eval_e3/baselines.py`)."""

from __future__ import annotations

import numpy as np

from mneme_d1.experiments.benchmark.baselines import (
    FORBIDDEN_ALL_CAUSES_PHRASES,
    SUPPORTED_LANGS,
    build_unmeasured_writer_prompt,
    render_raw_factor_table,
    render_template_explanation,
    run_tabular_gbdt_shap_baseline,
)


def _sample_card(cov: str = "sufficient_no_omitted", unstable: bool = False, empty: bool = False) -> dict:
    return {
        "chosen": "decline",
        "runner_up": "manual_review",
        "options": {"approve": 0.08, "conditional": 0.14, "manual_review": 0.34, "decline": 0.44},
        "empty_state_flag": empty,
        "for_factors": [
            {
                "id": "F1",
                "direction": "for",
                "delta_prob": 0.22,
                "delta_logit": 1.15,
                "delta_contrast": 1.40,
                "span": "debt_to_income_ratio: 0.74",
            }
        ],
        "against_factors": [
            {
                "id": "F2",
                "direction": "against",
                "delta_prob": -0.09,
                "delta_logit": -0.45,
                "delta_contrast": -0.52,
                "span": "employment_tenure_years: 9",
            }
        ],
        "main_difference": {
            "id": "F1",
            "span": "debt_to_income_ratio: 0.74",
            "delta_contrast": 1.40,
            "delta_prob": 0.22,
            "delta_logit": 1.15,
        },
        "sufficiency": {
            "sufficient": cov != "insufficient",
            "coverage_status": cov,
            "tv_from_empty": 0.08 if empty else 0.31,
        },
        "format_stability": {
            "checked": True,
            "format_unstable": unstable,
            "reordered_chosen": "manual_review" if unstable else "decline",
            "format_tv": 0.18 if unstable else 0.02,
        },
    }


def test_raw_table_and_template_all_6_langs_no_forbidden_phrases() -> None:
    for lang in SUPPORTED_LANGS:
        for cov in ("sufficient_no_omitted", "sufficient_with_additional", "insufficient"):
            card = _sample_card(cov=cov, unstable=(cov == "insufficient"), empty=(cov == "sufficient_with_additional"))
            tbl = render_raw_factor_table(card, lang=lang)
            assert "F1" in tbl and "F2" in tbl and cov in tbl

            txt = render_template_explanation(card, lang=lang)
            assert "F1" in txt and "F2" in txt
            low = txt.lower()
            for bad in FORBIDDEN_ALL_CAUSES_PHRASES:
                assert bad not in low, f"Forbidden phrase {bad!r} found in lang={lang}, cov={cov}"


def test_unmeasured_writer_prompt_all_6_langs() -> None:
    q = {"type": "choice", "instructions": "Choose underwriting decision."}
    opts = {"approve": 0.2, "decline": 0.8}
    for lang in SUPPORTED_LANGS:
        msgs = build_unmeasured_writer_prompt({"dti": 0.74}, q, opts, "decline", lang=lang)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
        assert "decline" in msgs[1]["content"]


def test_tabular_gbdt_exact_treeshap_baseline() -> None:
    rng = np.random.default_rng(42)
    rows = []
    for i in range(100):
        x1 = float(rng.uniform(-2.0, 2.0))
        x2 = float(rng.uniform(-2.0, 2.0))
        inert1 = float(rng.uniform(0.0, 100.0))
        inert2 = int(rng.integers(0, 10))
        score = 2.0 * x1 - 1.5 * x2
        if score > 1.0:
            lbl = "approve"
        elif score < -1.0:
            lbl = "decline"
        else:
            lbl = "review"
        rows.append(
            {
                "case_id": f"tab_{i:03d}",
                "features": {"f_signal_1": x1, "f_signal_2": x2, "f_inert_1": inert1, "f_inert_2": inert2},
                "target_label": lbl,
                "planted_feature_names": ["f_signal_1", "f_signal_2"],
                "inert_feature_names": ["f_inert_1", "f_inert_2"],
            }
        )
    res = run_tabular_gbdt_shap_baseline(rows, seed=20261205, n_folds=5, top_k=2)
    assert res["license"] == "MIT"
    assert res["n_rows"] == 100
    assert res["max_treeshap_efficiency_err"] < 1e-10
    assert res["cv_accuracy"] >= 0.75
    assert res["mean_planted_recall_topk"] >= 0.85
