"""Unified Stage E5 Critic orchestration loop (Layer 1 -> optional Semantic -> 1 Retry -> Fallback).

Implements `protocols/E5-critic-2026-12-07.md` §3.5 & Edit #5:
- Runs Layer 1 deterministic checks first (< 10 ms).
- Runs optional semantic checker callback (Layer 2 / Layer 3) ONLY if Layer 1 passed.
- On failure: executes at most 1 targeted retry via `build_retry_messages_v2`.
- On second failure: substitutes deterministic code fallback (`build_fallback_v2_output`).
- Never lets an unverified broken explanation pass through.
- Records full audit fields (`retries_used`, `retry_fixed`, `fallback_used`, `critic_ms_total`,
  `total_explanation_ms`, `failed_checks_attempt1`, `failed_checks_attempt2`).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

from mneme_d1.critic.fallback import build_fallback_v2_output
from mneme_d1.critic.layer1 import evaluate_layer1
from mneme_d1.critic.retry import build_retry_messages_v2
from mneme_d1.writer.format_v2 import build_writer_messages_v2
from mneme_d1.writer.renderer import render_final_explanation

# Callback types for clean local/GPU dependency injection:
# writer_fn(messages, attempt_idx) -> (text, hit_limit, gen_ms)
WriterFn = Callable[[list[dict[str, str]], int], tuple[str, bool, float]]
# semantic_fn(writer_card, text, lang) -> {"passed": bool, "violations": list[dict], "wall_ms": float, ...}
SemanticFn = Callable[[dict[str, Any], str, str], dict[str, Any]]


@dataclass
class CriticDecision:
    passed_attempt1: bool
    passed_final: bool
    retries_used: int
    retry_fixed: bool
    fallback_used: bool
    failed_checks_attempt1: list[str]
    failed_checks_attempt2: list[str]
    writer_ms_attempt1: float
    writer_ms_attempt2: float
    critic_ms_attempt1: float
    critic_ms_attempt2: float
    critic_ms_total: float
    total_explanation_ms: float
    attempt1_text: str
    attempt2_text: str | None
    final_v2_text: str
    final_rendered_text: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_critic_once(
    writer_card: dict[str, Any],
    text: str,
    lang: str,
    *,
    hit_limit: bool,
    layer1_kwargs: dict[str, Any],
    semantic_fn: SemanticFn | None,
) -> tuple[bool, list[dict[str, Any]], float]:
    l1 = evaluate_layer1(writer_card, text, lang, hit_limit=hit_limit, **layer1_kwargs)
    total_ms = float(l1["wall_ms"])
    if not l1["passed"]:
        return False, list(l1["violations"]), total_ms

    if semantic_fn is not None:
        t0 = time.perf_counter()
        sem = semantic_fn(writer_card, text, lang)
        sem_ms = float(sem.get("wall_ms", (time.perf_counter() - t0) * 1000.0))
        total_ms += sem_ms
        if not bool(sem.get("passed", True)):
            viols = list(sem.get("violations") or [{"code": "semantic_added_cause", "detail": "semantic check failed"}])
            return False, viols, total_ms

    return True, [], total_ms


def run_critic_loop(
    writer_card: dict[str, Any],
    lang: str,
    writer_fn: WriterFn,
    *,
    measured_card: dict[str, Any] | None = None,
    semantic_fn: SemanticFn | None = None,
    max_retries: int = 1,
    layer1_kwargs: dict[str, Any] | None = None,
    include_metrics: bool = True,
    precomputed_attempt1: tuple[str, bool, float] | None = None,
) -> CriticDecision:
    """Execute full write -> critic -> (optional 1 retry) -> (optional deterministic fallback)."""
    l1_kw = dict(layer1_kwargs or {})

    if precomputed_attempt1 is not None:
        text1, hit1, gen_ms1 = precomputed_attempt1
    else:
        msgs1 = build_writer_messages_v2(writer_card, lang)
        text1, hit1, gen_ms1 = writer_fn(msgs1, 1)

    ok1, viols1, c_ms1 = _run_critic_once(
        writer_card, text1, lang, hit_limit=hit1, layer1_kwargs=l1_kw, semantic_fn=semantic_fn
    )
    codes1 = sorted({str(v["code"]) for v in viols1})

    if ok1:
        final_v2 = text1
        rendered = (
            render_final_explanation(final_v2, measured_card, lang, include_metrics=include_metrics)
            if measured_card is not None
            else None
        )
        return CriticDecision(
            passed_attempt1=True,
            passed_final=True,
            retries_used=0,
            retry_fixed=False,
            fallback_used=False,
            failed_checks_attempt1=[],
            failed_checks_attempt2=[],
            writer_ms_attempt1=round(float(gen_ms1), 3),
            writer_ms_attempt2=0.0,
            critic_ms_attempt1=round(c_ms1, 4),
            critic_ms_attempt2=0.0,
            critic_ms_total=round(c_ms1, 4),
            total_explanation_ms=round(float(gen_ms1) + c_ms1, 3),
            attempt1_text=text1,
            attempt2_text=None,
            final_v2_text=final_v2,
            final_rendered_text=rendered,
        )

    text2: str | None = None
    gen_ms2 = 0.0
    c_ms2 = 0.0
    codes2: list[str] = []
    retries_used = 0
    retry_fixed = False

    if max_retries >= 1:
        retries_used = 1
        msgs2 = build_retry_messages_v2(writer_card, lang, text1, viols1)
        text2, hit2, gen_ms2 = writer_fn(msgs2, 2)
        ok2, viols2, c_ms2 = _run_critic_once(
            writer_card, text2, lang, hit_limit=hit2, layer1_kwargs=l1_kw, semantic_fn=semantic_fn
        )
        codes2 = sorted({str(v["code"]) for v in viols2})
        if ok2:
            retry_fixed = True
            final_v2 = text2
            rendered = (
                render_final_explanation(final_v2, measured_card, lang, include_metrics=include_metrics)
                if measured_card is not None
                else None
            )
            return CriticDecision(
                passed_attempt1=False,
                passed_final=True,
                retries_used=retries_used,
                retry_fixed=True,
                fallback_used=False,
                failed_checks_attempt1=codes1,
                failed_checks_attempt2=[],
                writer_ms_attempt1=round(float(gen_ms1), 3),
                writer_ms_attempt2=round(float(gen_ms2), 3),
                critic_ms_attempt1=round(c_ms1, 4),
                critic_ms_attempt2=round(c_ms2, 4),
                critic_ms_total=round(c_ms1 + c_ms2, 4),
                total_explanation_ms=round(float(gen_ms1) + c_ms1 + float(gen_ms2) + c_ms2, 3),
                attempt1_text=text1,
                attempt2_text=text2,
                final_v2_text=final_v2,
                final_rendered_text=rendered,
            )

    # Safe deterministic code fallback (always faithful & verified!)
    t_fb = time.perf_counter()
    final_v2 = build_fallback_v2_output(writer_card, lang)
    fb_ms = (time.perf_counter() - t_fb) * 1000.0
    rendered = (
        render_final_explanation(final_v2, measured_card, lang, include_metrics=include_metrics)
        if measured_card is not None
        else None
    )
    return CriticDecision(
        passed_attempt1=False,
        passed_final=True,
        retries_used=retries_used,
        retry_fixed=retry_fixed,
        fallback_used=True,
        failed_checks_attempt1=codes1,
        failed_checks_attempt2=codes2,
        writer_ms_attempt1=round(float(gen_ms1), 3),
        writer_ms_attempt2=round(float(gen_ms2), 3),
        critic_ms_attempt1=round(c_ms1, 4),
        critic_ms_attempt2=round(c_ms2 + fb_ms, 4),
        critic_ms_total=round(c_ms1 + c_ms2 + fb_ms, 4),
        total_explanation_ms=round(float(gen_ms1) + c_ms1 + float(gen_ms2) + c_ms2 + fb_ms, 3),
        attempt1_text=text1,
        attempt2_text=text2,
        final_v2_text=final_v2,
        final_rendered_text=rendered,
    )
