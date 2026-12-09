"""Disputed-decision selector implementing ADR-022 (`docs/technical-architecture.md` §4).

A decision is disputed if:
- `margin = p(A) - p(B) < tau` (default `tau = 0.5`), OR
- `chosen.lower()` is an abstention label (`idk`, `unknown`, `не знаю`, `abstain`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from mneme_d1.experiments.serving.schema import entropy_nats

DEFAULT_ABSTENTION_LABELS: tuple[str, ...] = (
    "idk",
    "unknown",
    "abstain",
    "не знаю",
    "no sé",
    "weiß nicht",
    "je ne sais pas",
    "不知道",
)


@dataclass(frozen=True)
class SelectionResult:
    """Outcome of the ADR-022 disputed-decision check for one question."""

    disputed: bool
    reason: str
    chosen: str
    runner_up: str | None
    margin: float
    entropy_nats: float
    expected_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_disputed(
    answer: dict[str, Any],
    tau: float = 0.5,
    abstention_labels: tuple[str, ...] = DEFAULT_ABSTENTION_LABELS,
) -> SelectionResult:
    """Classify whether a normalized System One answer requires explanation (ADR-022)."""
    probs_raw = answer.get("probs")
    if not isinstance(probs_raw, dict) or not probs_raw:
        raise ValueError(f"Answer missing non-empty 'probs' distribution: {answer!r}")

    probs = {str(k): float(v) for k, v in probs_raw.items()}
    ordered = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen, top1_p = ordered[0]
    if len(ordered) > 1:
        runner_up: str | None = ordered[1][0]
        margin = top1_p - ordered[1][1]
    else:
        runner_up = None
        margin = top1_p

    ent = entropy_nats(probs)
    raw_exp = answer.get("expected_score")
    expected_score = float(raw_exp) if raw_exp is not None else None

    abstention_set = {lbl.strip().lower() for lbl in abstention_labels}
    is_abstention = chosen.strip().lower() in abstention_set
    is_low_margin = margin < float(tau)

    if is_abstention and is_low_margin:
        disputed = True
        reason = "abstention_and_low_margin"
    elif is_abstention:
        disputed = True
        reason = "abstention"
    elif is_low_margin:
        disputed = True
        reason = "low_margin"
    else:
        disputed = False
        reason = "confident"

    return SelectionResult(
        disputed=disputed,
        reason=reason,
        chosen=chosen,
        runner_up=runner_up,
        margin=margin,
        entropy_nats=ent,
        expected_score=expected_score,
    )
