"""Structured Fact Card data model produced deterministically by code (`docs/technical-architecture.md` §6).

Only directly measured fragments on `elephant-1` may appear in `all_measured_fragments`,
`for_factors`, `against_factors`, and `main_difference` (AGENTS.md Rule 1).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class MeasuredFactor:
    """Direct perturbation measurement for a single fragment on one question."""

    id: str
    key: str
    group_id: str
    span: str
    kind: str
    delta_prob: float
    delta_logit: float
    delta_contrast: float
    delta_margin: float
    ablated_prob_chosen: float
    ablated_argmax: str
    direction: str  # "for" | "against" | "neutral"
    rank_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FactCard:
    """Canonical structured Fact Card for a single question of a decision."""

    decision_id: str
    question_id: str
    question: dict[str, Any]
    options: dict[str, float]
    chosen: str
    runner_up: str | None
    disputed: bool
    disputed_reason: str
    empty_state_flag: bool
    ranking_scale: str
    ablation_method: str
    strategy: str  # "flat_loo" | "group_drilldown" | "empty_input" | "skipped"
    for_factors: list[MeasuredFactor] = field(default_factory=list)
    against_factors: list[MeasuredFactor] = field(default_factory=list)
    main_difference: dict[str, Any] | None = None
    completeness: dict[str, Any] = field(default_factory=dict)
    all_measured_fragments: list[MeasuredFactor] = field(default_factory=list)
    group_scores: list[dict[str, Any]] = field(default_factory=list)
    shapley_top5: dict[str, Any] | None = None
    format_stability: dict[str, Any] | None = None
    selection_meta: dict[str, Any] | None = None
    timing_ms: dict[str, float] = field(default_factory=dict)
    n_forward_passes: int = 0
    margin: float = 0.0
    entropy_nats: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize FactCard into a clean JSON-ready dictionary."""
        return {
            "decision_id": self.decision_id,
            "question_id": self.question_id,
            "question": self.question,
            "options": dict(self.options),
            "chosen": self.chosen,
            "runner_up": self.runner_up,
            "margin": self.margin,
            "entropy_nats": self.entropy_nats,
            "disputed": self.disputed,
            "disputed_reason": self.disputed_reason,
            "empty_state_flag": self.empty_state_flag,
            "ranking_scale": self.ranking_scale,
            "ablation_method": self.ablation_method,
            "strategy": self.strategy,
            "for_factors": [f.to_dict() for f in self.for_factors],
            "against_factors": [f.to_dict() for f in self.against_factors],
            "main_difference": dict(self.main_difference) if self.main_difference is not None else None,
            "completeness": dict(self.completeness),
            "sufficiency": dict(self.completeness),
            "all_measured_fragments": [f.to_dict() for f in self.all_measured_fragments],
            "group_scores": [dict(g) for g in self.group_scores],
            "shapley_top5": dict(self.shapley_top5) if self.shapley_top5 is not None else None,
            "format_stability": (
                dict(self.format_stability) if self.format_stability is not None else None
            ),
            "selection_meta": (
                dict(self.selection_meta) if self.selection_meta is not None else None
            ),
            "timing_ms": dict(self.timing_ms),
            "n_forward_passes": int(self.n_forward_passes),
        }
