"""Perturbation attribution engine: fragmentation, dual-scale metrics, LOO, group drill-down, and Shapley-5."""

from mneme_d1.measure.engine import (
    AttributionConfig,
    AttributionEngine,
    CompletenessVersion,
    RankingScale,
    SelectionRule,
)
from mneme_d1.measure.fragments import (
    AblationMethod,
    Fragment,
    FragmentKind,
    ablate_state,
    empty_state_for,
    fragment_state,
    placeholder_for_lang,
    split_sentences_with_spans,
)
from mneme_d1.measure.metrics import (
    compute_completeness,
    compute_completeness_v2,
    compute_fragment_shifts,
    contrast_role,
    contrast_score,
    runner_up_for,
    select_factors_relative_bg,
    total_variation,
)

__all__ = [
    "AblationMethod",
    "AttributionConfig",
    "AttributionEngine",
    "CompletenessVersion",
    "Fragment",
    "FragmentKind",
    "RankingScale",
    "SelectionRule",
    "ablate_state",
    "compute_completeness",
    "compute_completeness_v2",
    "compute_fragment_shifts",
    "contrast_role",
    "contrast_score",
    "empty_state_for",
    "fragment_state",
    "placeholder_for_lang",
    "runner_up_for",
    "select_factors_relative_bg",
    "split_sentences_with_spans",
    "total_variation",
]
