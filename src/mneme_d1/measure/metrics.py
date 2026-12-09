"""Dual-scale attribution and completeness math (`protocols/E2-attribution-engine-2026-12-04.md` §3).

Reuses `logit_clipped` from `mneme_d1.experiments.serving.schema` so Stage E1 and Stage E2 share a single
canonical definition of clipped log-odds.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from mneme_d1.experiments.serving.schema import logit_clipped


def total_variation(p: dict[str, float], q: dict[str, float]) -> float:
    """Compute total variation distance TV(p, q) = 0.5 * sum_k |p(k) - q(k)|."""
    keys = set(p.keys()) | set(q.keys())
    return 0.5 * sum(abs(float(p.get(k, 0.0)) - float(q.get(k, 0.0))) for k in keys)


def runner_up_for(probs: dict[str, float], chosen: str) -> str | None:
    """Return the deterministic second-highest probability option (or None if single-option)."""
    others = [(str(k), float(v)) for k, v in probs.items() if str(k) != str(chosen)]
    if not others:
        return None
    others.sort(key=lambda kv: (-kv[1], kv[0]))
    return others[0][0]


def contrast_score(
    probs: dict[str, float],
    chosen: str,
    runner_up: str | None,
    eps: float = 1e-6,
) -> float:
    """Compute c_eps(p) = log(clip(p(A), eps, 1)) - log(clip(p(B), eps, 1))."""
    if runner_up is None:
        return 0.0
    pa = min(max(float(probs[chosen]), eps), 1.0)
    pb = min(max(float(probs[runner_up]), eps), 1.0)
    return math.log(pa) - math.log(pb)


def contrast_role(
    base_probs: dict[str, float],
    ablated_probs: dict[str, float],
    chosen: str,
    runner_up: str | None,
    eps: float = 1e-6,
) -> str:
    """Classify whether a positive contrast shift primarily boosted A or suppressed B.

    Uses the exact decomposition:
        Delta c_i = [log p_0(A) - log p_{-i}(A)] + [log p_{-i}(B) - log p_0(B)]
                  = boost_A + suppress_B
    """
    if runner_up is None:
        return "boosted_chosen"
    p0_a = min(max(float(base_probs[chosen]), eps), 1.0)
    p1_a = min(max(float(ablated_probs[chosen]), eps), 1.0)
    p0_b = min(max(float(base_probs[runner_up]), eps), 1.0)
    p1_b = min(max(float(ablated_probs[runner_up]), eps), 1.0)

    boost_a = math.log(p0_a) - math.log(p1_a)
    suppress_b = math.log(p1_b) - math.log(p0_b)

    if boost_a > 0.0 and suppress_b > 0.0:
        if boost_a >= 1.5 * suppress_b:
            return "boosted_chosen"
        if suppress_b >= 1.5 * boost_a:
            return "suppressed_runner_up"
        return "both_boosted_chosen_and_suppressed_runner_up"
    if boost_a > 0.0:
        return "boosted_chosen"
    if suppress_b > 0.0:
        return "suppressed_runner_up"
    return "mixed"


def compute_fragment_shifts(
    base_ans: dict[str, Any],
    ablated_ans: dict[str, Any],
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute dual-scale (`delta_prob`, `delta_logit`) and contrastive shifts for one ablation."""
    base_probs = base_ans["probs"]
    abl_probs = ablated_ans["probs"]
    chosen = str(base_ans["argmax"])
    runner_up = runner_up_for(base_probs, chosen)

    p0_a = float(base_probs[chosen])
    p_abl_a = float(abl_probs[chosen])

    delta_prob = p0_a - p_abl_a
    delta_logit = logit_clipped(p0_a, eps=eps) - logit_clipped(p_abl_a, eps=eps)

    c0 = contrast_score(base_probs, chosen, runner_up, eps=eps)
    c_abl = contrast_score(abl_probs, chosen, runner_up, eps=eps)
    delta_contrast = c0 - c_abl

    if runner_up is not None:
        base_pair_margin = p0_a - float(base_probs[runner_up])
        abl_pair_margin = p_abl_a - float(abl_probs[runner_up])
        delta_margin = base_pair_margin - abl_pair_margin
    else:
        delta_margin = delta_prob

    return {
        "delta_prob": delta_prob,
        "delta_logit": delta_logit,
        "delta_contrast": delta_contrast,
        "delta_margin": delta_margin,
        "ablated_prob_chosen": p_abl_a,
        "ablated_argmax": str(ablated_ans["argmax"]),
    }


def compute_completeness(
    base_ans: dict[str, Any],
    empty_ans: dict[str, Any],
    without_selected_ans: dict[str, Any],
    selected_shifts_prob: Iterable[float],
    theta_empty: float = 0.05,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Evaluate empty-state flag and completeness metrics from protocol §3.3 & §3.5."""
    p0 = base_ans["probs"]
    p_empty = empty_ans["probs"]
    p_wo = without_selected_ans["probs"]
    chosen = str(base_ans["argmax"])

    p0_a = float(p0[chosen])
    p_empty_a = float(p_empty[chosen])
    p_wo_a = float(p_wo[chosen])

    tv_from_empty = total_variation(p0, p_empty)
    delta_chosen_from_empty = p0_a - p_empty_a
    abs_delta_chosen = abs(delta_chosen_from_empty)

    empty_state_flag = bool(
        tv_from_empty < float(theta_empty)
        and str(base_ans["argmax"]) == str(empty_ans["argmax"])
    )

    residual_tv = total_variation(p_wo, p_empty)
    residual_chosen = abs(p_wo_a - p_empty_a)

    joint_shift_prob = p0_a - p_wo_a

    if abs_delta_chosen >= float(theta_empty):
        sign_p = 1.0 if delta_chosen_from_empty >= 0.0 else -1.0
        explained_share_prob: float | None = sign_p * joint_shift_prob / abs_delta_chosen
    else:
        explained_share_prob = None

    l0 = logit_clipped(p0_a, eps=eps)
    l_empty = logit_clipped(p_empty_a, eps=eps)
    l_wo = logit_clipped(p_wo_a, eps=eps)
    dl_empty = l0 - l_empty
    if abs(dl_empty) >= 0.15 or (abs_delta_chosen >= float(theta_empty) and abs(dl_empty) > 1e-9):
        sign_l = 1.0 if dl_empty >= 0.0 else -1.0
        explained_share_logit: float | None = sign_l * (l0 - l_wo) / abs(dl_empty)
    else:
        explained_share_logit = None

    sum_individual = sum(float(x) for x in selected_shifts_prob)
    additive_interaction_residual = abs(joint_shift_prob - sum_individual)

    complete = bool(
        empty_state_flag
        or (
            residual_tv <= max(0.08, 0.35 * tv_from_empty)
            and residual_chosen <= max(0.06, 0.35 * abs_delta_chosen)
        )
    )

    return {
        "residual_tv": residual_tv,
        "residual_chosen": residual_chosen,
        "explained_share_prob": explained_share_prob,
        "explained_share_logit": explained_share_logit,
        "additive_interaction_residual": additive_interaction_residual,
        "complete": complete,
        "empty_state_flag": empty_state_flag,
        "empty_argmax": str(empty_ans["argmax"]),
        "tv_from_empty": tv_from_empty,
        "delta_chosen_from_empty": delta_chosen_from_empty,
    }


def _frag_id_num(fid: str) -> int:
    if fid.startswith("F") and fid[1:].isdigit():
        return int(fid[1:])
    return 10**9


def _median_sorted(sorted_vals: list[float]) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


def compute_completeness_v2(
    base_ans: dict[str, Any],
    empty_ans: dict[str, Any],
    without_selected_ans: dict[str, Any],
    selected_shifts_prob: Iterable[float],
    theta_empty: float = 0.15,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Protocol E2b §2 completeness v2 criterion (ADR-029).

    `empty_state_flag = (tv_from_empty < theta_empty) and (empty_argmax == chosen)`.
    `complete = True` iff ANY of:
      1. `empty_state_flag == True`
      2. `without_selected_argmax != chosen` (removing T flipped the decision)
      3. `residual_chosen <= 0.06` (`|p_{-T}(A) - p_empty(A)| <= 0.06`)
      4. `abs(delta_chosen_from_empty) >= 0.05` and `explained_share_prob >= 0.65`
    """
    p0 = base_ans["probs"]
    p_empty = empty_ans["probs"]
    p_wo = without_selected_ans["probs"]
    chosen = str(base_ans["argmax"])
    empty_argmax = str(empty_ans["argmax"])
    wo_argmax = str(without_selected_ans["argmax"])

    p0_a = float(p0[chosen])
    p_empty_a = float(p_empty[chosen])
    p_wo_a = float(p_wo[chosen])

    tv_from_empty = total_variation(p0, p_empty)
    delta_chosen_from_empty = p0_a - p_empty_a
    abs_delta_chosen = abs(delta_chosen_from_empty)

    empty_state_flag = bool(tv_from_empty < float(theta_empty) and empty_argmax == chosen)

    residual_tv = total_variation(p_wo, p_empty)
    residual_chosen = abs(p_wo_a - p_empty_a)
    joint_shift_prob = p0_a - p_wo_a

    if abs_delta_chosen >= 0.05:
        sign_p = 1.0 if delta_chosen_from_empty >= 0.0 else -1.0
        explained_share_prob: float | None = sign_p * joint_shift_prob / abs_delta_chosen
    else:
        explained_share_prob = None

    l0 = logit_clipped(p0_a, eps=eps)
    l_empty = logit_clipped(p_empty_a, eps=eps)
    l_wo = logit_clipped(p_wo_a, eps=eps)
    dl_empty = l0 - l_empty
    if abs(dl_empty) >= 0.15 or (abs_delta_chosen >= 0.05 and abs(dl_empty) > 1e-9):
        sign_l = 1.0 if dl_empty >= 0.0 else -1.0
        explained_share_logit: float | None = sign_l * (l0 - l_wo) / abs(dl_empty)
    else:
        explained_share_logit = None

    sum_individual = sum(float(x) for x in selected_shifts_prob)
    additive_interaction_residual = abs(joint_shift_prob - sum_individual)

    decision_flipped_without_selected = bool(wo_argmax != chosen)
    complete = bool(
        empty_state_flag
        or decision_flipped_without_selected
        or (residual_chosen <= 0.06)
        or (
            abs_delta_chosen >= 0.05
            and explained_share_prob is not None
            and explained_share_prob >= 0.65
        )
    )

    return {
        "completeness_version": "v2",
        "residual_tv": residual_tv,
        "residual_chosen": residual_chosen,
        "explained_share_prob": explained_share_prob,
        "explained_share_logit": explained_share_logit,
        "additive_interaction_residual": additive_interaction_residual,
        "complete": complete,
        "empty_state_flag": empty_state_flag,
        "empty_argmax": empty_argmax,
        "without_selected_argmax": wo_argmax,
        "decision_flipped_without_selected": decision_flipped_without_selected,
        "tv_from_empty": tv_from_empty,
        "delta_chosen_from_empty": delta_chosen_from_empty,
    }


def compute_sufficiency_v3(
    base_ans: dict[str, Any],
    empty_ans: dict[str, Any],
    without_selected_ans: dict[str, Any],
    selected_shifts_prob: Iterable[float],
    all_measured_fragments: Iterable[Any],
    selected_ids: Iterable[str],
    *,
    theta_empty: float = 0.15,
    theta_min_logit: float = 0.20,
    theta_cap_logit: float | None = None,
    k_warn: float = 2.8,
    theta_warn_floor: float = 0.25,
    warn_cap_ratio: float = 0.70,
    unopened_group_scores: Iterable[Any] | None = None,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Protocol E3 §4 sufficiency v3 + 3-state `coverage_status` (ADR-030).

    Fixes two E2b edge bugs:
      1. `empty_state_flag` only grants `sufficient=True` when `selected != []` or
         `max_i |delta_logit_i| < theta_min_logit` (prevents cancelling strong factors
         from masquerading as empty inputs).
      2. Condition 4 requires `|p_0(A) - p_empty(A)| >= 0.10` AND
         `|p_{-T}(A) - p_empty(A)| <= 0.35 * |p_0(A) - p_empty(A)|`.

    Computes 3 honest coverage states with 0 extra forward passes:
      - `sufficient_no_omitted`: `sufficient` and no unselected fragment >= `warn_thresh`
      - `sufficient_with_additional`: `sufficient`, but unselected fragments >= `warn_thresh`
      - `insufficient`: `not sufficient`
    """
    p0 = base_ans["probs"]
    p_empty = empty_ans["probs"]
    p_wo = without_selected_ans["probs"]
    chosen = str(base_ans["argmax"])
    empty_argmax = str(empty_ans["argmax"])
    wo_argmax = str(without_selected_ans["argmax"])

    p0_a = float(p0[chosen])
    p_empty_a = float(p_empty[chosen])
    p_wo_a = float(p_wo[chosen])

    tv_from_empty = total_variation(p0, p_empty)
    delta_chosen_from_empty = p0_a - p_empty_a
    abs_delta_chosen = abs(delta_chosen_from_empty)

    empty_state_flag = bool(tv_from_empty < float(theta_empty) and empty_argmax == chosen)

    residual_tv = total_variation(p_wo, p_empty)
    residual_chosen = abs(p_wo_a - p_empty_a)
    joint_shift_prob = p0_a - p_wo_a

    if abs_delta_chosen >= 0.05:
        sign_p = 1.0 if delta_chosen_from_empty >= 0.0 else -1.0
        explained_share_prob: float | None = sign_p * joint_shift_prob / abs_delta_chosen
    else:
        explained_share_prob = None

    l0 = logit_clipped(p0_a, eps=eps)
    l_empty = logit_clipped(p_empty_a, eps=eps)
    l_wo = logit_clipped(p_wo_a, eps=eps)
    dl_empty = l0 - l_empty
    if abs(dl_empty) >= 0.15 or (abs_delta_chosen >= 0.05 and abs(dl_empty) > 1e-9):
        sign_l = 1.0 if dl_empty >= 0.0 else -1.0
        explained_share_logit: float | None = sign_l * (l0 - l_wo) / abs(dl_empty)
    else:
        explained_share_logit = None

    sum_individual = sum(float(x) for x in selected_shifts_prob)
    additive_interaction_residual = abs(joint_shift_prob - sum_individual)

    def _get(obj: Any, name: str) -> Any:
        return obj[name] if isinstance(obj, dict) else getattr(obj, name)

    measured_list = list(all_measured_fragments)
    sel_set = {str(s) for s in selected_ids}
    all_abs_logits = [abs(float(_get(m, "delta_logit"))) for m in measured_list]
    max_all_abs_logit = max(all_abs_logits, default=0.0)

    decision_flipped_without_selected = bool(wo_argmax != chosen)
    empty_sufficient = bool(
        empty_state_flag and max_all_abs_logit < float(theta_min_logit)
    )
    delta_collapse_ok = bool(
        abs_delta_chosen >= 0.10 and residual_chosen <= 0.35 * abs_delta_chosen
    )
    sufficient = bool(
        empty_sufficient
        or decision_flipped_without_selected
        or (residual_chosen <= 0.06)
        or delta_collapse_ok
    )

    rem_items = [
        (str(_get(m, "id")), abs(float(_get(m, "delta_logit"))))
        for m in measured_list
        if str(_get(m, "id")) not in sel_set
    ]
    rem_sorted = sorted(v for _, v in rem_items)
    bg_remaining = _median_sorted(rem_sorted) if rem_sorted else 0.0
    warn_thresh = max(float(theta_warn_floor), float(k_warn) * bg_remaining)
    if theta_cap_logit is not None:
        warn_thresh = min(warn_thresh, float(warn_cap_ratio) * float(theta_cap_logit))

    omitted_signal_ids = [
        fid for fid, mag in sorted(rem_items, key=lambda kv: (-kv[1], _frag_id_num(kv[0]), kv[0]))
        if mag >= warn_thresh
    ]
    omitted_group_ids: list[str] = []
    if unopened_group_scores is not None:
        grp_items: list[tuple[str, float]] = []
        for g in unopened_group_scores:
            gid = str(_get(g, "group_id"))
            mag = abs(float(_get(g, "delta_logit")))
            if mag >= warn_thresh:
                grp_items.append((gid, mag))
        grp_items.sort(key=lambda kv: (-kv[1], kv[0]))
        omitted_group_ids = [gid for gid, _ in grp_items]
    additional_signals_present = bool(omitted_signal_ids or omitted_group_ids)

    if not sufficient:
        coverage_status = "insufficient"
    elif additional_signals_present:
        coverage_status = "sufficient_with_additional"
    else:
        coverage_status = "sufficient_no_omitted"

    return {
        "completeness_version": "v3",
        "residual_tv": residual_tv,
        "residual_chosen": residual_chosen,
        "explained_share_prob": explained_share_prob,
        "explained_share_logit": explained_share_logit,
        "additive_interaction_residual": additive_interaction_residual,
        "sufficient": sufficient,
        "complete": sufficient,  # backwards-compatible alias
        "coverage_status": coverage_status,
        "additional_signals_present": additional_signals_present,
        "omitted_signal_ids": omitted_signal_ids,
        "omitted_group_ids": omitted_group_ids,
        "warn_threshold_logit": warn_thresh,
        "bg_remaining_logit": bg_remaining,
        "empty_state_flag": empty_state_flag,
        "empty_argmax": empty_argmax,
        "without_selected_argmax": wo_argmax,
        "decision_flipped_without_selected": decision_flipped_without_selected,
        "tv_from_empty": tv_from_empty,
        "delta_chosen_from_empty": delta_chosen_from_empty,
    }


def select_factors_relative_bg(
    measured_fragments: Iterable[Any],
    *,
    theta_min_logit: float = 0.20,
    multiplier: float = 4.0,
    theta_cap_logit: float | None = None,
    max_factors: int = 5,
) -> tuple[list[Any], dict[str, dict[str, Any]]]:
    """Protocol E2b Rule B (`relative_bg_logit`) and Protocol E3 Rule B-cap (`theta_cap_logit`).

    Works on both `MeasuredFactor` objects and serialized `dict` entries.
    For each fragment `i`, computes `b_i = median_{j != i} |delta_logit_j|` (`0.0` if `N == 1`),
    sets `eff_thresh = max(theta_min_logit, multiplier * b_i)`, and when `theta_cap_logit` is
    provided applies `eff_thresh = min(eff_thresh, theta_cap_logit)` so multi-factor cases with
    few inert fields cannot inflate the threshold above the clean calibration ceiling.
    Returns `(selected_sorted_capped, per_frag_bg_map)`.
    """
    items = list(measured_fragments)
    n = len(items)
    if n == 0:
        return [], {}

    def _get_field(obj: Any, name: str) -> Any:
        return obj[name] if isinstance(obj, dict) else getattr(obj, name)

    ids = [str(_get_field(m, "id")) for m in items]
    abs_logits = [abs(float(_get_field(m, "delta_logit"))) for m in items]

    selected_pairs: list[tuple[float, int, str, Any]] = []
    bg_map: dict[str, dict[str, Any]] = {}

    for i, m in enumerate(items):
        fid = ids[i]
        mag = abs_logits[i]
        if n <= 1:
            b_i = 0.0
        else:
            others = sorted(abs_logits[j] for j in range(n) if j != i)
            b_i = _median_sorted(others)
        eff_thresh = max(float(theta_min_logit), float(multiplier) * b_i)
        if theta_cap_logit is not None:
            eff_thresh = min(eff_thresh, float(theta_cap_logit))
        is_sel = bool(mag >= eff_thresh)
        ratio: float | None = (mag / b_i) if b_i > 0.0 else None
        entry: dict[str, Any] = {
            "case_bg_logit": b_i,
            "effective_threshold_logit": eff_thresh,
            "relative_ratio": ratio,
            "selected_before_cap": is_sel,
        }
        if theta_cap_logit is not None:
            entry["theta_cap_logit"] = float(theta_cap_logit)
        bg_map[fid] = entry
        if is_sel:
            selected_pairs.append((-mag, _frag_id_num(fid), fid, m))

    selected_pairs.sort(key=lambda t: (t[0], t[1], t[2]))
    selected = [t[3] for t in selected_pairs[:max_factors]]
    selected_ids = {str(_get_field(m, "id")) for m in selected}
    for fid, info in bg_map.items():
        info["selected"] = fid in selected_ids

    return selected, bg_map
