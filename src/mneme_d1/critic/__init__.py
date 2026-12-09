"""Stage E5 multi-layer Critic, single-retry prompt builder, deterministic fallback, and loop.

Protocol: `protocols/E5-critic-2026-12-07.md` (commit `78f0482`, `ADR-039`).
"""

from mneme_d1.critic.fallback import build_fallback_v2_output, render_fallback_explanation
from mneme_d1.critic.layer1 import (
    ALL_LAYER1_CHECK_CODES,
    evaluate_layer1,
)
from mneme_d1.critic.pipeline import CriticDecision, run_critic_loop
from mneme_d1.critic.retry import build_retry_messages_v2

__all__ = [
    "ALL_LAYER1_CHECK_CODES",
    "CriticDecision",
    "build_fallback_v2_output",
    "build_retry_messages_v2",
    "evaluate_layer1",
    "render_fallback_explanation",
    "run_critic_loop",
]
