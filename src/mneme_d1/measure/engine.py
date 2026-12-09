"""Core Stage E2 Perturbation Attribution Engine (`protocols/E2-attribution-engine-2026-12-04.md` §§2–3).

Orchestrates:
1. Baseline evaluation `p_0` and ADR-022 disputed selection.
2. Format-preserving fragmentation (`fragments.py`) + empty-state probe (`p_empty`).
3. Direct batched LOO (`N <= direct_loo_max_fragments`) or two-stage hierarchical group
   drill-down (ADR-019) strictly enforcing AGENTS.md Rule 1 ("show only measured").
4. Dual-scale shift computation (`delta_prob`, `delta_logit`, `delta_contrast`),
   deterministic `for`/`against` split, and `WHY A NOT B` (`main_difference`).
5. Joint completeness verification (`p_{-T}`) with one-shot auto-expansion on long inputs.
6. Exact `Shapley-5` interaction attribution (2^k <= 32 subsets, 2 batches of 16).
"""

from __future__ import annotations

import copy
import json
import math
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from mneme_d1.decision.flide_client import SystemOneBackend
from mneme_d1.experiments.serving.schema import logit_clipped
from mneme_d1.facts.card import FactCard, MeasuredFactor
from mneme_d1.measure.fragments import (
    AblationMethod,
    Fragment,
    ablate_state,
    empty_state_for,
    fragment_state,
)
from mneme_d1.measure.metrics import (
    compute_completeness,
    compute_completeness_v2,
    compute_fragment_shifts,
    compute_sufficiency_v3,
    contrast_role,
    contrast_score,
    runner_up_for,
    select_factors_relative_bg,
    total_variation,
)
from mneme_d1.selection.disputed import DEFAULT_ABSTENTION_LABELS, select_disputed

RankingScale = Literal["prob", "log_odds"]
SelectionRule = Literal["threshold", "relative_bg", "relative_bg_cap"]
CompletenessVersion = Literal["v1", "v2", "v3"]

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_BLANK_LINE_RE = re.compile(r"\r?\n[ \t]*\r?\n+")


def _make_format_stability_variant(
    state: dict[str, Any] | str,
    lang: str,
) -> dict[str, Any] | str:
    """Create 1 deterministic `cosmetic_order` variant preserving 100% of content & meaning."""
    if isinstance(state, dict):
        def _rev(obj: Any) -> Any:
            if isinstance(obj, dict):
                items = list(obj.items())
                items.reverse()
                return {k: _rev(v) for k, v in items}
            if isinstance(obj, list):
                return [_rev(v) for v in obj]
            return copy.deepcopy(obj)

        return _rev(state)

    if isinstance(state, str):
        if _BLANK_LINE_RE.search(state):
            return _BLANK_LINE_RE.sub("\n", state)
        frags = fragment_state(state, lang=lang)
        sents = [f.raw_text for f in frags]
        if len(sents) >= 2:
            chunk = max(1, (len(sents) + 2) // 3)
            joiner = "" if (lang.strip().lower().startswith("zh") or _CJK_RE.search(state)) else " "
            paras = [joiner.join(sents[i : i + chunk]) for i in range(0, len(sents), chunk)]
            return "\n\n".join(paras)
        return "  " + state + "\n"

    return state


@dataclass
class AttributionConfig:
    """Configuration for `AttributionEngine.explain` and `compute_shapley_top5`."""

    tau: float = 0.5
    method: AblationMethod = "delete"
    lang: str = "en"
    ranking_scale: RankingScale = "prob"
    theta_prob: float = 0.02
    theta_logit: float = 0.15
    theta_empty: float | None = None
    direct_loo_max_fragments: int = 16
    top_k_groups: int = 3
    expand_extra_groups: int = 2
    max_drill_fragments: int = 24
    max_factors: int = 5
    max_batch_size: int = 16
    debias: int = 1
    force_explain: bool = False
    force_flat_loo: bool = False
    run_shapley5_on_incomplete: bool = False
    flat_group_size: int = 4
    min_long_field_chars: int = 120
    eps: float = 1e-6
    abstention_labels: tuple[str, ...] = DEFAULT_ABSTENTION_LABELS
    serialize_json_indent: int | None = None
    selection_rule: SelectionRule = "threshold"
    theta_min_logit: float = 0.20
    relative_bg_multiplier: float = 4.0
    theta_cap_logit: float | None = None
    warn_multiplier: float = 2.8
    theta_warn_floor: float = 0.25
    warn_cap_ratio: float = 0.70
    warn_on_unopened_groups: bool = True
    completeness_version: CompletenessVersion = "v1"
    auto_debias_multichoice: bool = False
    check_format_stability: bool = False

    def __post_init__(self) -> None:
        if self.theta_empty is None:
            self.theta_empty = 0.15 if self.completeness_version in ("v2", "v3") else 0.05

    @property
    def effective_theta_empty(self) -> float:
        assert self.theta_empty is not None
        return float(self.theta_empty)

    @property
    def threshold(self) -> float:
        if self.selection_rule in ("relative_bg", "relative_bg_cap"):
            return self.theta_min_logit
        if self.ranking_scale == "prob":
            return self.theta_prob
        if self.ranking_scale == "log_odds":
            return self.theta_logit
        raise ValueError(f"Unsupported ranking_scale: {self.ranking_scale!r}")

    @property
    def delta_key(self) -> str:
        if self.selection_rule in ("relative_bg", "relative_bg_cap"):
            return "delta_logit"
        if self.ranking_scale == "prob":
            return "delta_prob"
        if self.ranking_scale == "log_odds":
            return "delta_logit"
        raise ValueError(f"Unsupported ranking_scale: {self.ranking_scale!r}")


class AttributionEngine:
    """Perturbation attribution engine backed by any `SystemOneBackend` (Flide or mock)."""

    def __init__(self, backend: SystemOneBackend) -> None:
        self.backend = backend

    @staticmethod
    def _wire_state(state: Any, cfg: AttributionConfig) -> Any:
        if cfg.serialize_json_indent is not None and isinstance(state, dict):
            return json.dumps(state, ensure_ascii=False, indent=cfg.serialize_json_indent)
        return state

    @staticmethod
    def _effective_debias(questions: dict[str, Any], cfg: AttributionConfig) -> int:
        if not cfg.auto_debias_multichoice:
            return cfg.debias
        has_multichoice = any(
            qspec.get("type") == "choice"
            and isinstance(qspec.get("criteria"), dict)
            and len(qspec["criteria"]) >= 3
            for qspec in questions.values()
        )
        return max(3, cfg.debias) if has_multichoice else 1

    @staticmethod
    def _compute_comp(
        base_ans: dict[str, Any],
        empty_ans: dict[str, Any],
        wo_ans: dict[str, Any],
        shifts_prob: list[float],
        cfg: AttributionConfig,
        all_measured: list[MeasuredFactor] | None = None,
        selected_ids: list[str] | None = None,
        unopened_group_scores: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if cfg.completeness_version == "v3":
            return compute_sufficiency_v3(
                base_ans,
                empty_ans,
                wo_ans,
                shifts_prob,
                all_measured or [],
                selected_ids or [],
                theta_empty=cfg.effective_theta_empty,
                theta_min_logit=cfg.theta_min_logit,
                theta_cap_logit=cfg.theta_cap_logit,
                k_warn=cfg.warn_multiplier,
                theta_warn_floor=cfg.theta_warn_floor,
                warn_cap_ratio=cfg.warn_cap_ratio,
                unopened_group_scores=unopened_group_scores,
                eps=cfg.eps,
            )
        if cfg.completeness_version == "v2":
            return compute_completeness_v2(
                base_ans,
                empty_ans,
                wo_ans,
                shifts_prob,
                theta_empty=cfg.effective_theta_empty,
                eps=cfg.eps,
            )
        return compute_completeness(
            base_ans,
            empty_ans,
            wo_ans,
            shifts_prob,
            theta_empty=cfg.effective_theta_empty,
            eps=cfg.eps,
        )

    async def _eval_one(
        self,
        state: Any,
        questions: dict[str, Any],
        cfg: AttributionConfig,
    ) -> dict[str, dict[str, Any]]:
        wire = self._wire_state(state, cfg)
        db = self._effective_debias(questions, cfg)
        eval_one_fn = getattr(self.backend, "evaluate_one", None)
        if callable(eval_one_fn):
            return await eval_one_fn(wire, questions, debias=db)
        res = await self.backend.evaluate_batch(
            [(wire, questions)],
            debias=db,
            max_batch_size=cfg.max_batch_size,
        )
        return res[0]

    async def _eval_batch(
        self,
        items: list[tuple[Any, dict[str, Any]]],
        cfg: AttributionConfig,
    ) -> list[dict[str, dict[str, Any]]]:
        if not items:
            return []
        wire_items = [(self._wire_state(st, cfg), qs) for st, qs in items]
        if not cfg.auto_debias_multichoice:
            return await self.backend.evaluate_batch(
                wire_items,
                debias=cfg.debias,
                max_batch_size=cfg.max_batch_size,
            )

        debiases = [self._effective_debias(qs, cfg) for _, qs in wire_items]
        unique_db = set(debiases)
        if len(unique_db) == 1:
            return await self.backend.evaluate_batch(
                wire_items,
                debias=debiases[0],
                max_batch_size=cfg.max_batch_size,
            )

        # Split heterogeneous debias groups while restoring exact original order.
        results: list[dict[str, dict[str, Any]] | None] = [None] * len(wire_items)
        for db in sorted(unique_db):
            idxs = [i for i, d in enumerate(debiases) if d == db]
            sub_items = [wire_items[i] for i in idxs]
            sub_res = await self.backend.evaluate_batch(
                sub_items,
                debias=db,
                max_batch_size=cfg.max_batch_size,
            )
            for orig_i, r in zip(idxs, sub_res):
                results[orig_i] = r
        return [r for r in results if r is not None]

    @staticmethod
    def _build_measured_factors(
        qid: str,
        fragments: list[Fragment],
        measured_ids: set[str],
        frag_answers: dict[str, dict[str, dict[str, Any]]],
        base_ans: dict[str, Any],
        cfg: AttributionConfig,
    ) -> tuple[
        list[MeasuredFactor],
        list[MeasuredFactor],
        list[MeasuredFactor],
        list[MeasuredFactor],
        dict[str, Any] | None,
        dict[str, Any] | None,
    ]:
        """Build sorted measured factors, selected `T`, `for`/`against` lists, `main_difference`, and selection_meta."""
        frag_index = {f.id: idx for idx, f in enumerate(fragments)}
        measured: list[MeasuredFactor] = []

        for f in fragments:
            if f.id not in measured_ids or f.id not in frag_answers:
                continue
            abl_ans = frag_answers[f.id][qid]
            shifts = compute_fragment_shifts(base_ans, abl_ans, eps=cfg.eps)
            signed_primary = float(shifts[cfg.delta_key])
            rank_score = abs(signed_primary)
            if signed_primary > 0.0:
                direction = "for"
            elif signed_primary < 0.0:
                direction = "against"
            else:
                direction = "neutral"

            measured.append(
                MeasuredFactor(
                    id=f.id,
                    key=f.key,
                    group_id=f.group_id,
                    span=f.raw_text,
                    kind=f.kind,
                    delta_prob=float(shifts["delta_prob"]),
                    delta_logit=float(shifts["delta_logit"]),
                    delta_contrast=float(shifts["delta_contrast"]),
                    delta_margin=float(shifts["delta_margin"]),
                    ablated_prob_chosen=float(shifts["ablated_prob_chosen"]),
                    ablated_argmax=str(shifts["ablated_argmax"]),
                    direction=direction,
                    rank_score=rank_score,
                )
            )

        measured.sort(key=lambda m: (-m.rank_score, frag_index[m.id]))

        if cfg.selection_rule in ("relative_bg", "relative_bg_cap"):
            cap_val = cfg.theta_cap_logit if cfg.selection_rule == "relative_bg_cap" else None
            selected, bg_map = select_factors_relative_bg(
                measured,
                theta_min_logit=cfg.theta_min_logit,
                multiplier=cfg.relative_bg_multiplier,
                theta_cap_logit=cap_val,
                max_factors=cfg.max_factors,
            )
            sel_meta: dict[str, Any] | None = {
                "rule": cfg.selection_rule,
                "theta_min_logit": float(cfg.theta_min_logit),
                "multiplier": float(cfg.relative_bg_multiplier),
                "theta_cap_logit": float(cap_val) if cap_val is not None else None,
                "per_fragment_bg": bg_map,
            }
        else:
            selected = [m for m in measured if m.rank_score >= cfg.threshold][: cfg.max_factors]
            sel_meta = None

        for_factors = [m for m in selected if m.direction == "for"]
        against_factors = [m for m in selected if m.direction == "against"]

        # ADR-038: WHY A NOT B (`main_difference`) may ONLY come from a factor
        # that shifts toward the chosen option A (`for_factors`, i.e. delta_logit > 0)
        # AND increases contrast over runner_up B (`delta_contrast > 0`); otherwise None.
        pos_contrast = [m for m in for_factors if m.delta_contrast > 0.0]
        if pos_contrast:
            best = max(pos_contrast, key=lambda m: (m.delta_contrast, -frag_index[m.id]))
            chosen = str(base_ans["argmax"])
            runner_up = runner_up_for(base_ans["probs"], chosen)
            role = contrast_role(
                base_ans["probs"],
                frag_answers[best.id][qid]["probs"],
                chosen,
                runner_up,
                eps=cfg.eps,
            )
            main_diff: dict[str, Any] | None = {
                "id": best.id,
                "key": best.key,
                "span": best.span,
                "delta_contrast": best.delta_contrast,
                "delta_prob": best.delta_prob,
                "delta_logit": best.delta_logit,
                "role": role,
            }
        else:
            main_diff = None

        return measured, selected, for_factors, against_factors, main_diff, sel_meta

    @staticmethod
    def _select_shapley_candidates(
        measured: list[MeasuredFactor],
        fragments: list[Fragment],
        group_scores_sorted: list[dict[str, Any]],
        cfg: AttributionConfig,
        k_max: int = 5,
    ) -> list[str]:
        """Select up to `k_max` candidate fragment IDs strictly blindly by `|delta_logit|`."""
        _ = cfg
        frag_index = {f.id: idx for idx, f in enumerate(fragments)}
        ranked = sorted(
            measured,
            key=lambda m: (-abs(m.delta_logit), -abs(m.delta_prob), frag_index[m.id]),
        )

        candidates: list[str] = [m.id for m in ranked[:k_max]]
        seen = set(candidates)

        if len(candidates) < k_max and group_scores_sorted:
            for g in group_scores_sorted:
                for fid in g["fragment_ids"]:
                    if fid not in seen:
                        candidates.append(fid)
                        seen.add(fid)
                        if len(candidates) >= k_max:
                            return candidates

        if len(candidates) < k_max:
            for f in fragments:
                if f.id not in seen:
                    candidates.append(f.id)
                    seen.add(f.id)
                    if len(candidates) >= k_max:
                        break

        return candidates

    async def compute_shapley_top5(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        qid: str,
        fragments: list[Fragment],
        candidate_ids: list[str],
        base_ans: dict[str, Any],
        empty_ans: dict[str, Any] | None = None,
        config: AttributionConfig | None = None,
    ) -> dict[str, Any]:
        """Compute exact $2^k$ ($k \\le 5$) Shapley values over `candidate_ids`.

        Evaluates $v(U) = f(S \\setminus (C \\setminus U))$ for all $U \\subseteq C$ in
        batches of `<= max_batch_size` (at most 2 batches of 16 for $k=5$).
        Satisfies exact efficiency: $\\sum_{i \\in C} \\phi_i = f(S) - f(S \\setminus C)$.
        """
        cfg = config or AttributionConfig()
        if qid not in questions:
            raise KeyError(f"Question ID {qid!r} not found in questions")

        # Deduplicate while preserving order
        seen: set[str] = set()
        cands: list[str] = []
        for cid in candidate_ids:
            if cid not in seen:
                seen.add(cid)
                cands.append(cid)

        k = len(cands)
        if k > 5:
            raise ValueError(f"compute_shapley_top5 supports at most 5 candidates, got {k}")

        frag_by_id = {f.id: f for f in fragments}
        missing = [cid for cid in cands if cid not in frag_by_id]
        if missing:
            raise ValueError(f"Unknown candidate fragment IDs: {missing}")

        if k == 0:
            return {
                "candidate_ids": [],
                "n_subsets": 0,
                "n_forward_passes": 0,
                "values": [],
                "efficiency_prob": {"sum_phi": 0.0, "total_drop": 0.0, "max_abs_err": 0.0},
                "efficiency_logit": {"sum_phi": 0.0, "total_drop": 0.0, "max_abs_err": 0.0},
                "efficiency_contrast": {"sum_phi": 0.0, "total_drop": 0.0, "max_abs_err": 0.0},
            }

        chosen = str(base_ans["argmax"])
        runner_up = runner_up_for(base_ans["probs"], chosen)
        full_mask = (1 << k) - 1
        all_frag_ids = {f.id for f in fragments}
        can_reuse_empty = (
            empty_ans is not None
            and cfg.method == "delete"
            and set(cands) == all_frag_ids
        )

        mask_answers: dict[int, dict[str, Any]] = {full_mask: base_ans}
        if can_reuse_empty and empty_ans is not None:
            mask_answers[0] = empty_ans

        q_single = {qid: questions[qid]}
        pending_masks: list[int] = []
        pending_items: list[tuple[Any, dict[str, Any]]] = []

        for mask in range(1 << k):
            if mask in mask_answers:
                continue
            remove_ids = {cands[j] for j in range(k) if not (mask & (1 << j))}
            ablated = ablate_state(
                state,
                fragments,
                remove_ids,
                method=cfg.method,
                lang=cfg.lang,
            )
            pending_masks.append(mask)
            pending_items.append((ablated, q_single))

        if pending_items:
            batch_out = await self._eval_batch(pending_items, cfg)
            for mask, res in zip(pending_masks, batch_out):
                mask_answers[mask] = res[qid]

        v_prob: list[float] = [0.0] * (1 << k)
        v_logit: list[float] = [0.0] * (1 << k)
        v_contrast: list[float] = [0.0] * (1 << k)

        for mask in range(1 << k):
            probs = mask_answers[mask]["probs"]
            pa = float(probs[chosen])
            v_prob[mask] = pa
            v_logit[mask] = logit_clipped(pa, eps=cfg.eps)
            v_contrast[mask] = contrast_score(probs, chosen, runner_up, eps=cfg.eps)

        fact = [math.factorial(i) for i in range(k + 1)]
        values: list[dict[str, Any]] = []

        for j in range(k):
            bit = 1 << j
            phi_p = 0.0
            phi_l = 0.0
            phi_c = 0.0
            for mask in range(1 << k):
                if mask & bit:
                    continue
                u_size = mask.bit_count()
                w = (fact[u_size] * fact[k - u_size - 1]) / fact[k]
                m_with = mask | bit
                phi_p += w * (v_prob[m_with] - v_prob[mask])
                phi_l += w * (v_logit[m_with] - v_logit[mask])
                phi_c += w * (v_contrast[m_with] - v_contrast[mask])

            frag = frag_by_id[cands[j]]
            values.append(
                {
                    "id": frag.id,
                    "key": frag.key,
                    "group_id": frag.group_id,
                    "span": frag.raw_text,
                    "phi_prob": phi_p,
                    "phi_logit": phi_l,
                    "phi_contrast": phi_c,
                }
            )

        if cfg.ranking_scale == "log_odds":
            values.sort(key=lambda item: (-abs(item["phi_logit"]), -abs(item["phi_prob"]), item["id"]))
        else:
            values.sort(key=lambda item: (-abs(item["phi_prob"]), -abs(item["phi_logit"]), item["id"]))

        sum_p = sum(v["phi_prob"] for v in values)
        sum_l = sum(v["phi_logit"] for v in values)
        sum_c = sum(v["phi_contrast"] for v in values)

        drop_p = v_prob[full_mask] - v_prob[0]
        drop_l = v_logit[full_mask] - v_logit[0]
        drop_c = v_contrast[full_mask] - v_contrast[0]

        return {
            "candidate_ids": cands,
            "n_subsets": 1 << k,
            "n_forward_passes": len(pending_items),
            "values": values,
            "efficiency_prob": {
                "sum_phi": sum_p,
                "total_drop": drop_p,
                "max_abs_err": abs(sum_p - drop_p),
            },
            "efficiency_logit": {
                "sum_phi": sum_l,
                "total_drop": drop_l,
                "max_abs_err": abs(sum_l - drop_l),
            },
            "efficiency_contrast": {
                "sum_phi": sum_c,
                "total_drop": drop_c,
                "max_abs_err": abs(sum_c - drop_c),
            },
        }

    async def explain(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        config: AttributionConfig | None = None,
        decision_id: str | None = None,
    ) -> dict[str, FactCard]:
        """Run baseline decision + perturbation attribution for all target questions (B7-aware)."""
        cfg = config or AttributionConfig()
        dec_id = decision_id or f"dec_{uuid.uuid4().hex[:12]}"
        if not questions:
            return {}

        t_total0 = time.perf_counter()
        n_forward_passes = 0

        # 1. Baseline p_0 (1 forward pass with all questions)
        t0 = time.perf_counter()
        base_answers = await self._eval_one(state, questions, cfg)
        n_forward_passes += 1
        baseline_ms = (time.perf_counter() - t0) * 1000.0

        selections = {
            qid: select_disputed(
                base_answers[qid],
                tau=cfg.tau,
                abstention_labels=cfg.abstention_labels,
            )
            for qid in questions
        }

        target_qids = [
            qid for qid in questions if cfg.force_explain or selections[qid].disputed
        ]
        skipped_qids = [qid for qid in questions if qid not in target_qids]

        cards: dict[str, FactCard] = {}

        # Populate skipped cards for non-disputed questions when force_explain=False
        for qid in skipped_qids:
            sel = selections[qid]
            cards[qid] = FactCard(
                decision_id=dec_id,
                question_id=qid,
                question=questions[qid],
                options=dict(base_answers[qid]["probs"]),
                chosen=sel.chosen,
                runner_up=sel.runner_up,
                margin=sel.margin,
                entropy_nats=sel.entropy_nats,
                disputed=sel.disputed,
                disputed_reason=sel.reason,
                empty_state_flag=False,
                ranking_scale=cfg.ranking_scale,
                ablation_method=cfg.method,
                strategy="skipped",
                completeness={"checked": False},
                timing_ms={
                    "baseline_ms": baseline_ms,
                    "attribution_ms": 0.0,
                    "completeness_ms": 0.0,
                    "shapley_ms": 0.0,
                    "total_ms": (time.perf_counter() - t_total0) * 1000.0,
                },
                n_forward_passes=n_forward_passes,
            )

        if not target_qids:
            return cards

        # 2. Fragment state
        fragments = fragment_state(
            state,
            lang=cfg.lang,
            flat_group_size=cfg.flat_group_size,
            min_long_field_chars=cfg.min_long_field_chars,
        )
        empty_st = empty_state_for(state)
        target_questions = {qid: questions[qid] for qid in target_qids}

        # Handle already-empty state cleanly without redundant passes
        if not fragments:
            total_ms = (time.perf_counter() - t_total0) * 1000.0
            for qid in target_qids:
                sel = selections[qid]
                comp = self._compute_comp(
                    base_answers[qid],
                    base_answers[qid],
                    base_answers[qid],
                    [],
                    cfg,
                )
                comp.update(
                    {
                        "checked": True,
                        "selected_ids": [],
                        "expanded": False,
                        "without_selected_prob_chosen": float(base_answers[qid]["probs"][sel.chosen]),
                        "without_selected_argmax": sel.chosen,
                    }
                )
                fmt_stab = (
                    {
                        "checked": False,
                        "format_unstable": False,
                        "reordered_chosen": sel.chosen,
                        "format_tv": 0.0,
                        "wall_ms": 0.0,
                    }
                    if cfg.check_format_stability
                    else None
                )
                cards[qid] = FactCard(
                    decision_id=dec_id,
                    question_id=qid,
                    question=questions[qid],
                    options=dict(base_answers[qid]["probs"]),
                    chosen=sel.chosen,
                    runner_up=sel.runner_up,
                    margin=sel.margin,
                    entropy_nats=sel.entropy_nats,
                    disputed=sel.disputed,
                    disputed_reason=sel.reason,
                    empty_state_flag=True,
                    ranking_scale="log_odds" if cfg.selection_rule in ("relative_bg", "relative_bg_cap") else cfg.ranking_scale,
                    ablation_method=cfg.method,
                    strategy="empty_input",
                    completeness=comp,
                    format_stability=fmt_stab,
                    timing_ms={
                        "baseline_ms": baseline_ms,
                        "attribution_ms": 0.0,
                        "completeness_ms": 0.0,
                        "shapley_ms": 0.0,
                        "total_ms": total_ms,
                    },
                    n_forward_passes=n_forward_passes,
                )
            return cards

        # 3. Direct LOO vs Hierarchical Group Drill-down
        t_attr0 = time.perf_counter()
        use_flat_loo = cfg.force_flat_loo or len(fragments) <= cfg.direct_loo_max_fragments
        strategy = "flat_loo" if use_flat_loo else "group_drilldown"

        frag_answers: dict[str, dict[str, dict[str, Any]]] = {}
        direct_measured_ids_per_q: dict[str, set[str]] = {qid: set() for qid in target_qids}
        groups: dict[str, list[Fragment]] = {}
        group_ids: list[str] = []
        group_order_idx: dict[str, int] = {}
        group_shifts_per_q: dict[str, dict[str, dict[str, Any]]] = {qid: {} for qid in target_qids}
        expanded_groups_per_q: dict[str, set[str]] = {qid: set() for qid in target_qids}

        if use_flat_loo:
            items: list[tuple[Any, dict[str, Any]]] = [(empty_st, target_questions)]
            for f in fragments:
                abl_st = ablate_state(
                    state, fragments, {f.id}, method=cfg.method, lang=cfg.lang
                )
                items.append((abl_st, target_questions))

            batch_res = await self._eval_batch(items, cfg)
            n_forward_passes += len(items)
            empty_answers = batch_res[0]
            for f, res in zip(fragments, batch_res[1:]):
                frag_answers[f.id] = res
            all_ids = {f.id for f in fragments}
            for qid in target_qids:
                direct_measured_ids_per_q[qid] = set(all_ids)
        else:
            for f in fragments:
                groups.setdefault(f.group_id, []).append(f)
            group_ids = list(groups.keys())
            group_order_idx = {gid: idx for idx, gid in enumerate(group_ids)}

            # Pass 1: empty_state + all G group ablations
            pass1_items: list[tuple[Any, dict[str, Any]]] = [(empty_st, target_questions)]
            for gid in group_ids:
                rem = {f.id for f in groups[gid]}
                abl_st = ablate_state(state, fragments, rem, method=cfg.method, lang=cfg.lang)
                pass1_items.append((abl_st, target_questions))

            pass1_res = await self._eval_batch(pass1_items, cfg)
            n_forward_passes += len(pass1_items)
            empty_answers = pass1_res[0]
            group_answers = {gid: res for gid, res in zip(group_ids, pass1_res[1:])}

            # Single-fragment groups were ALREADY directly measured in Pass 1!
            for gid in group_ids:
                if len(groups[gid]) == 1:
                    single_f = groups[gid][0]
                    frag_answers[single_f.id] = group_answers[gid]
                    for qid in target_qids:
                        direct_measured_ids_per_q[qid].add(single_f.id)
                        expanded_groups_per_q[qid].add(gid)

            # Rank multi-fragment groups independently per question (preserves exact B7 parity!)
            multi_gids = [gid for gid in group_ids if len(groups[gid]) > 1]
            for qid in target_qids:
                base_q = base_answers[qid]
                empty_q = empty_answers[qid]
                for gid in group_ids:
                    group_shifts_per_q[qid][gid] = compute_fragment_shifts(
                        base_q, group_answers[gid][qid], eps=cfg.eps
                    )

                is_empty_q = (
                    total_variation(base_q["probs"], empty_q["probs"]) < cfg.effective_theta_empty
                    and str(base_q["argmax"]) == str(empty_q["argmax"])
                )

                ranked_multi = sorted(
                    multi_gids,
                    key=lambda gid: (
                        -abs(float(group_shifts_per_q[qid][gid][cfg.delta_key])),
                        group_order_idx[gid],
                    ),
                )
                above_thresh = [
                    gid
                    for gid in ranked_multi
                    if abs(float(group_shifts_per_q[qid][gid][cfg.delta_key])) >= cfg.threshold
                ][: cfg.top_k_groups]

                if not above_thresh and ranked_multi and not is_empty_q:
                    above_thresh = [ranked_multi[0]]

                drill_used = 0
                for gid in above_thresh:
                    g_frags = groups[gid]
                    if drill_used == 0 and len(g_frags) > cfg.max_drill_fragments:
                        chosen_frags = g_frags[: cfg.max_drill_fragments]
                        expanded_groups_per_q[qid].add(gid)
                        direct_measured_ids_per_q[qid].update(f.id for f in chosen_frags)
                        drill_used += len(chosen_frags)
                        break
                    if drill_used + len(g_frags) > cfg.max_drill_fragments:
                        continue
                    expanded_groups_per_q[qid].add(gid)
                    direct_measured_ids_per_q[qid].update(f.id for f in g_frags)
                    drill_used += len(g_frags)

            # Pass 2: union of individual drill fragments across all target questions
            drill_frags = [
                f
                for f in fragments
                if f.id not in frag_answers
                and any(f.id in direct_measured_ids_per_q[qid] for qid in target_qids)
            ]
            if drill_frags:
                pass2_items = [
                    (
                        ablate_state(state, fragments, {f.id}, method=cfg.method, lang=cfg.lang),
                        target_questions,
                    )
                    for f in drill_frags
                ]
                pass2_res = await self._eval_batch(pass2_items, cfg)
                n_forward_passes += len(pass2_items)
                for f, res in zip(drill_frags, pass2_res):
                    frag_answers[f.id] = res

        attribution_ms = (time.perf_counter() - t_attr0) * 1000.0

        # 4. Initial factor selection + completeness pass p_{-T}
        t_comp0 = time.perf_counter()
        measured_per_q: dict[str, list[MeasuredFactor]] = {}
        selected_per_q: dict[str, list[MeasuredFactor]] = {}
        for_per_q: dict[str, list[MeasuredFactor]] = {}
        against_per_q: dict[str, list[MeasuredFactor]] = {}
        main_diff_per_q: dict[str, dict[str, Any] | None] = {}
        sel_meta_per_q: dict[str, dict[str, Any] | None] = {}
        comp_per_q: dict[str, dict[str, Any]] = {}
        expanded_flag_per_q: dict[str, bool] = {qid: False for qid in target_qids}
        comp_cache: dict[frozenset[str], dict[str, dict[str, Any]]] = {}

        async def _evaluate_completeness_for(qids_to_check: list[str]) -> None:
            nonlocal n_forward_passes
            pending_sets: dict[frozenset[str], list[str]] = {}
            for qid in qids_to_check:
                sel_set = frozenset(m.id for m in selected_per_q[qid])
                if not sel_set:
                    continue
                if sel_set in comp_cache and qid in comp_cache[sel_set]:
                    continue
                pending_sets.setdefault(sel_set, []).append(qid)

            if pending_sets:
                ordered_sets = list(pending_sets.keys())
                comp_items: list[tuple[Any, dict[str, Any]]] = []
                for sel_set in ordered_sets:
                    q_subset = {qid: questions[qid] for qid in pending_sets[sel_set]}
                    abl_st = ablate_state(
                        state, fragments, set(sel_set), method=cfg.method, lang=cfg.lang
                    )
                    comp_items.append((abl_st, q_subset))
                comp_res = await self._eval_batch(comp_items, cfg)
                n_forward_passes += len(comp_items)
                for sel_set, res in zip(ordered_sets, comp_res):
                    comp_cache.setdefault(sel_set, {}).update(res)

            for qid in qids_to_check:
                sel_set = frozenset(m.id for m in selected_per_q[qid])
                wo_ans = base_answers[qid] if not sel_set else comp_cache[sel_set][qid]
                unopened_groups = (
                    [
                        {
                            "group_id": gid,
                            "delta_logit": float(group_shifts_per_q[qid][gid]["delta_logit"]),
                        }
                        for gid in group_ids
                        if gid not in expanded_groups_per_q[qid]
                    ]
                    if (strategy == "group_drilldown" and cfg.warn_on_unopened_groups)
                    else None
                )
                c = self._compute_comp(
                    base_answers[qid],
                    empty_answers[qid],
                    wo_ans,
                    [m.delta_prob for m in selected_per_q[qid]],
                    cfg,
                    all_measured=measured_per_q[qid],
                    selected_ids=[m.id for m in selected_per_q[qid]],
                    unopened_group_scores=unopened_groups,
                )
                chosen_k = str(base_answers[qid]["argmax"])
                c["checked"] = True
                c["selected_ids"] = [m.id for m in selected_per_q[qid]]
                c["expanded"] = expanded_flag_per_q[qid]
                c["without_selected_prob_chosen"] = float(wo_ans["probs"][chosen_k])
                c["without_selected_argmax"] = str(wo_ans["argmax"])
                comp_per_q[qid] = c

        for qid in target_qids:
            m_all, sel, f_for, f_ag, m_diff, s_meta = self._build_measured_factors(
                qid,
                fragments,
                direct_measured_ids_per_q[qid],
                frag_answers,
                base_answers[qid],
                cfg,
            )
            measured_per_q[qid] = m_all
            selected_per_q[qid] = sel
            for_per_q[qid] = f_for
            against_per_q[qid] = f_ag
            main_diff_per_q[qid] = m_diff
            sel_meta_per_q[qid] = s_meta

        await _evaluate_completeness_for(target_qids)

        # 5. One-shot auto-expansion for incomplete group_drilldown explanations (protocol §3.5)
        if strategy == "group_drilldown" and cfg.expand_extra_groups > 0:
            extra_cap = 16
            expanding_qids: list[str] = []
            for qid in target_qids:
                if comp_per_q[qid]["complete"]:
                    continue
                remaining_multi = [
                    gid
                    for gid in group_ids
                    if len(groups[gid]) > 1 and gid not in expanded_groups_per_q[qid]
                ]
                if not remaining_multi:
                    continue
                remaining_multi.sort(
                    key=lambda gid: (
                        -abs(float(group_shifts_per_q[qid][gid][cfg.delta_key])),
                        group_order_idx[gid],
                    )
                )
                extra_used = 0
                extra_groups_added = 0
                added_any = False
                for gid in remaining_multi:
                    if extra_groups_added >= cfg.expand_extra_groups:
                        break
                    g_frags = groups[gid]
                    if extra_used + len(g_frags) > extra_cap:
                        if extra_used == 0:
                            chosen_frags = g_frags[:extra_cap]
                            expanded_groups_per_q[qid].add(gid)
                            direct_measured_ids_per_q[qid].update(f.id for f in chosen_frags)
                            extra_used += len(chosen_frags)
                            extra_groups_added += 1
                            added_any = True
                        continue
                    expanded_groups_per_q[qid].add(gid)
                    direct_measured_ids_per_q[qid].update(f.id for f in g_frags)
                    extra_used += len(g_frags)
                    extra_groups_added += 1
                    added_any = True

                if added_any:
                    expanding_qids.append(qid)
                    expanded_flag_per_q[qid] = True

            if expanding_qids:
                extra_frags = [
                    f
                    for f in fragments
                    if any(
                        f.id in direct_measured_ids_per_q[qid]
                        and qid not in frag_answers.get(f.id, {})
                        for qid in expanding_qids
                    )
                ]
                if extra_frags:
                    exp_q_map = {qid: questions[qid] for qid in expanding_qids}
                    extra_items = [
                        (
                            ablate_state(state, fragments, {f.id}, method=cfg.method, lang=cfg.lang),
                            exp_q_map,
                        )
                        for f in extra_frags
                    ]
                    extra_res = await self._eval_batch(extra_items, cfg)
                    n_forward_passes += len(extra_items)
                    for f, res in zip(extra_frags, extra_res):
                        frag_answers.setdefault(f.id, {}).update(res)

                for qid in expanding_qids:
                    m_all, sel, f_for, f_ag, m_diff, s_meta = self._build_measured_factors(
                        qid,
                        fragments,
                        direct_measured_ids_per_q[qid],
                        frag_answers,
                        base_answers[qid],
                        cfg,
                    )
                    measured_per_q[qid] = m_all
                    selected_per_q[qid] = sel
                    for_per_q[qid] = f_for
                    against_per_q[qid] = f_ag
                    main_diff_per_q[qid] = m_diff
                    sel_meta_per_q[qid] = s_meta

                await _evaluate_completeness_for(expanding_qids)

        completeness_ms = (time.perf_counter() - t_comp0) * 1000.0

        # Build group_scores summaries per question
        group_scores_per_q: dict[str, list[dict[str, Any]]] = {}
        for qid in target_qids:
            if strategy != "group_drilldown":
                group_scores_per_q[qid] = []
                continue
            g_rows: list[dict[str, Any]] = []
            for gid in group_ids:
                sh = group_shifts_per_q[qid][gid]
                g_rows.append(
                    {
                        "group_id": gid,
                        "fragment_ids": [f.id for f in groups[gid]],
                        "n_fragments": len(groups[gid]),
                        "expanded": gid in expanded_groups_per_q[qid],
                        "delta_prob": float(sh["delta_prob"]),
                        "delta_logit": float(sh["delta_logit"]),
                        "delta_contrast": float(sh["delta_contrast"]),
                        "delta_margin": float(sh["delta_margin"]),
                        "ablated_prob_chosen": float(sh["ablated_prob_chosen"]),
                        "ablated_argmax": str(sh["ablated_argmax"]),
                    }
                )
            g_rows.sort(
                key=lambda row: (
                    -abs(float(row[cfg.delta_key])),
                    group_order_idx[row["group_id"]],
                )
            )
            group_scores_per_q[qid] = g_rows

        # 6. Optional exact Shapley-5 fallback when incomplete on flat_loo (and not empty_state)
        t_shap0 = time.perf_counter()
        shapley_per_q: dict[str, dict[str, Any] | None] = {qid: None for qid in target_qids}
        if cfg.run_shapley5_on_incomplete and strategy == "flat_loo":
            for qid in target_qids:
                if comp_per_q[qid]["complete"] or comp_per_q[qid]["empty_state_flag"]:
                    continue
                cands = self._select_shapley_candidates(
                    measured_per_q[qid],
                    fragments,
                    group_scores_per_q[qid],
                    cfg,
                    k_max=5,
                )
                shap_res = await self.compute_shapley_top5(
                    state,
                    questions,
                    qid,
                    fragments,
                    cands,
                    base_answers[qid],
                    empty_answers[qid],
                    cfg,
                )
                shapley_per_q[qid] = shap_res
                n_forward_passes += int(shap_res["n_forward_passes"])
        shapley_ms = (time.perf_counter() - t_shap0) * 1000.0

        # 6b. Optional lightweight format-stability probe (1 extra cosmetic_order forward pass)
        format_stability_per_q: dict[str, dict[str, Any] | None] = {qid: None for qid in target_qids}
        format_stability_ms = 0.0
        if cfg.check_format_stability:
            t_fmt0 = time.perf_counter()
            reordered_state = _make_format_stability_variant(state, cfg.lang)
            reordered_answers = await self._eval_one(reordered_state, target_questions, cfg)
            format_stability_ms = (time.perf_counter() - t_fmt0) * 1000.0
            n_forward_passes += 1
            for qid in target_qids:
                re_ans = reordered_answers[qid]
                re_chosen = str(re_ans["argmax"])
                fmt_tv = total_variation(base_answers[qid]["probs"], re_ans["probs"])
                format_stability_per_q[qid] = {
                    "checked": True,
                    "format_unstable": bool(re_chosen != selections[qid].chosen),
                    "reordered_chosen": re_chosen,
                    "format_tv": fmt_tv,
                    "wall_ms": format_stability_ms,
                }

        total_ms = (time.perf_counter() - t_total0) * 1000.0

        # 7. Assemble FactCards
        effective_scale = (
            "log_odds"
            if cfg.selection_rule in ("relative_bg", "relative_bg_cap")
            else cfg.ranking_scale
        )
        for qid in target_qids:
            sel = selections[qid]
            comp = comp_per_q[qid]
            timing_dict = {
                "baseline_ms": baseline_ms,
                "attribution_ms": attribution_ms,
                "completeness_ms": completeness_ms,
                "shapley_ms": shapley_ms,
                "total_ms": total_ms,
            }
            if cfg.check_format_stability:
                timing_dict["format_stability_ms"] = format_stability_ms
            cards[qid] = FactCard(
                decision_id=dec_id,
                question_id=qid,
                question=questions[qid],
                options=dict(base_answers[qid]["probs"]),
                chosen=sel.chosen,
                runner_up=sel.runner_up,
                margin=sel.margin,
                entropy_nats=sel.entropy_nats,
                disputed=sel.disputed,
                disputed_reason=sel.reason,
                empty_state_flag=bool(comp["empty_state_flag"]),
                ranking_scale=effective_scale,
                ablation_method=cfg.method,
                strategy=strategy,
                for_factors=for_per_q[qid],
                against_factors=against_per_q[qid],
                main_difference=main_diff_per_q[qid],
                completeness=comp,
                all_measured_fragments=measured_per_q[qid],
                group_scores=group_scores_per_q[qid],
                shapley_top5=shapley_per_q[qid],
                format_stability=format_stability_per_q[qid],
                selection_meta=sel_meta_per_q[qid],
                timing_ms=timing_dict,
                n_forward_passes=n_forward_passes,
            )

        return cards
