"""Blind Stage E3-Test health check & sealed ground-truth generator (`protocols/E3-benchmark-2026-12-05.md` §5 Step 2).

STRICT QUARANTINE MODULE:
- NEVER imports `AttributionEngine`, `fragment_state`, `ablate_state`, `select_factors_relative_bg`,
  or `score_e3`.
- NEVER runs `delete` ablations or computes ANY `mneme-d1` attribution quality metrics on `test.jsonl`.
- NEVER prints ANY text, field values, or case contents from `test.jsonl` to stdout or logs.
- Evaluates ONLY `p_0`, `p_empty`, `state_sub_k`, and `state_sub_all` (`?debias=3` on choice>=3)
  on `elephant-1`, writes the sealed `raw/test_gt_elephant1.jsonl` + aggregate `raw/test_health_summary.json`,
  and prints ONLY the 4 aggregate health numbers + zero-overlap audit status.

CLI usage:
  python -m mneme_d1.experiments.benchmark.verify_test_health_blind \
      --base-url http://127.0.0.1:8001 \
      --data-dir data/raw/e3_staging \
      --run-dir runs/2026-12-05_E3_benchmark_a100
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from mneme_d1.decision.flide_client import MAX_CONTEXT_TOKENS, FlideClient
from mneme_d1.experiments.serving.schema import logit_clipped, read_jsonl, sha256_file
from mneme_d1.experiments.benchmark.build_e3_suite import E3_LANGS, build_substituted_state
from mneme_d1.measure.metrics import total_variation
from mneme_d1.selection.disputed import select_disputed

SUB_ACTIVE_LOGIT_MIN: float = 0.40
SUB_ACTIVE_PROB_MIN: float = 0.08
JOINT_ACTIVE_TV_MIN: float = 0.15
JOINT_ACTIVE_PROB_MIN: float = 0.10
THETA_EMPTY_E3: float = 0.15

TEST_HEALTH_MIN_DISPUTED_RATE: float = 0.55
TEST_HEALTH_MIN_JOINT_ACTIVE_RATE: float = 0.85
MULTIFACTOR_FAMILIES_E3: tuple[str, ...] = ("M2_ADD", "M3_ADD", "M_OR", "M_AND", "S7_LONG")


def _empty_state_minimal(state: dict[str, Any] | str) -> dict[str, Any] | str:
    return {} if isinstance(state, dict) else ""


def _effective_debias_for_questions(questions: dict[str, Any]) -> int:
    has_mc3 = any(
        qspec.get("type") == "choice"
        and isinstance(qspec.get("criteria"), dict)
        and len(qspec["criteria"]) >= 3
        for qspec in questions.values()
    )
    return 3 if has_mc3 else 1


def _sub_shift_metrics(
    ans_before: dict[str, Any],
    ans_after: dict[str, Any],
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Check whether substituting a value triggers the Protocol §3.2 activity criterion."""
    chosen_before = str(ans_before["argmax"])
    p_before = float(ans_before["probs"][chosen_before])
    p_after = float(ans_after["probs"][chosen_before])
    dp = abs(p_before - p_after)
    dl = abs(logit_clipped(p_before, eps=eps) - logit_clipped(p_after, eps=eps))
    flip = str(ans_after["argmax"]) != chosen_before
    active = bool(dl >= SUB_ACTIVE_LOGIT_MIN or dp >= SUB_ACTIVE_PROB_MIN or flip)
    return {
        "delta_prob": dp,
        "delta_logit": dl,
        "argmax_flip": flip,
        "active": active,
    }


def evaluate_value_substitution_gt(
    case: dict[str, Any],
    base_ans: dict[str, Any],
    sub_solo_answers: list[dict[str, Any]],
    sub_all_answer: dict[str, Any] | None,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute non-circular value-substitution ground truth (Protocol E3 §3.2 + Edit #1).

    - Solo active `gt_active_solo[k]`: shift `p_0 -> p_sub_k` passes `|Δl| >= 0.40 OR |Δp| >= 0.08 OR flip`.
    - Marginal active `gt_active_marginal[k]` (for 2-factor `M_OR` / `M_AND`, 0 extra passes):
      shift `p_sub_{partner} -> p_sub_all` passes the same criterion.
    - Combined `gt_active[k] = gt_active_solo[k] OR gt_active_marginal[k]`.
    - Joint active `gt_joint_active`: `p_0 -> p_sub_all` flips `argmax` OR `TV >= 0.15` OR `|Δp(A)| >= 0.10`.
    - Purely joint case: `gt_joint_active and not any(gt_active)`.
    """
    specs = case.get("planted_specs") or []
    k_n = len(specs)
    fam = str(case.get("trap_family", ""))

    if k_n == 0:
        return {
            "n_planted": 0,
            "slot_ids": [],
            "solo_details": [],
            "marginal_details": [],
            "gt_active_solo": [],
            "gt_active_marginal": [],
            "gt_active": [],
            "n_gt_active": 0,
            "gt_joint_active": False,
            "joint_flip": False,
            "joint_tv": 0.0,
            "joint_delta_chosen": 0.0,
            "purely_joint_case": False,
        }

    if len(sub_solo_answers) != k_n:
        raise ValueError(
            f"{case.get('case_id')}: expected {k_n} solo substitution answers, got {len(sub_solo_answers)}"
        )

    eff_all = sub_solo_answers[0] if k_n == 1 else sub_all_answer
    if eff_all is None:
        raise ValueError(f"{case.get('case_id')}: sub_all_answer required when n_planted={k_n} >= 2")

    solo_details: list[dict[str, Any]] = []
    marginal_details: list[dict[str, Any] | None] = []
    gt_active_solo: list[bool] = []
    gt_active_marginal: list[bool] = []
    gt_active: list[bool] = []

    use_marginal = fam in ("M_OR", "M_AND") and k_n == 2
    for idx in range(k_n):
        s_det = _sub_shift_metrics(base_ans, sub_solo_answers[idx], eps=eps)
        solo_details.append(s_det)
        gt_active_solo.append(bool(s_det["active"]))

        if use_marginal:
            partner_ans = sub_solo_answers[1 - idx]
            m_det = _sub_shift_metrics(partner_ans, eff_all, eps=eps)
            marginal_details.append(m_det)
            m_act = bool(m_det["active"])
        else:
            marginal_details.append(None)
            m_act = False

        gt_active_marginal.append(m_act)
        gt_active.append(bool(s_det["active"] or m_act))

    chosen = str(base_ans["argmax"])
    joint_flip = str(eff_all["argmax"]) != chosen
    joint_tv = total_variation(base_ans["probs"], eff_all["probs"])
    joint_dp = abs(float(base_ans["probs"][chosen]) - float(eff_all["probs"][chosen]))
    gt_joint_active = bool(
        joint_flip or joint_tv >= JOINT_ACTIVE_TV_MIN or joint_dp >= JOINT_ACTIVE_PROB_MIN
    )
    purely_joint = bool(gt_joint_active and not any(gt_active))

    return {
        "n_planted": k_n,
        "slot_ids": [str(sp.get("slot_id", f"P{i + 1}")) for i, sp in enumerate(specs)],
        "solo_details": solo_details,
        "marginal_details": marginal_details,
        "gt_active_solo": gt_active_solo,
        "gt_active_marginal": gt_active_marginal,
        "gt_active": gt_active,
        "n_gt_active": sum(int(x) for x in gt_active),
        "gt_joint_active": gt_joint_active,
        "joint_flip": joint_flip,
        "joint_tv": joint_tv,
        "joint_delta_chosen": joint_dp,
        "purely_joint_case": purely_joint,
    }


def _check_zero_overlap_blind(data_dir: Path, test_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify 0% overlap of domains, case_ids, and inert targets between test and calib/dev (no test text printed)."""
    test_domains = {str(r["domain"]) for r in test_cases}
    test_ids = {str(r["case_id"]) for r in test_cases}
    test_inerts = {str(im["target"]) for r in test_cases for im in r.get("inert_matchers", [])}

    other_domains: set[str] = set()
    other_ids: set[str] = set()
    other_inerts: set[str] = set()
    checked_splits: list[str] = []

    for fname in ("calib.jsonl", "dev.jsonl"):
        p = data_dir / fname
        if not p.exists():
            continue
        checked_splits.append(fname)
        for r in read_jsonl(p):
            other_domains.add(str(r["domain"]))
            other_ids.add(str(r["case_id"]))
            for im in r.get("inert_matchers", []):
                other_inerts.add(str(im["target"]))

    dom_ov = len(test_domains & other_domains)
    id_ov = len(test_ids & other_ids)
    inert_ov = len(test_inerts & other_inerts)
    return {
        "checked_against_splits": checked_splits,
        "domain_overlap_count": dom_ov,
        "case_id_overlap_count": id_ov,
        "inert_target_overlap_count": inert_ov,
        "zero_overlap_verified": bool(dom_ov == 0 and id_ov == 0 and inert_ov == 0),
    }


def _verify_test_manifest_hash(data_dir: Path) -> dict[str, Any]:
    test_path = data_dir / "test.jsonl"
    actual = sha256_file(test_path)
    manifest = data_dir / "manifest.sha256"
    expected: str | None = None
    if manifest.exists():
        for raw_line in manifest.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "test.jsonl":
                expected = parts[0]
                break
    matches = (actual == expected) if expected is not None else None
    if matches is False:
        raise RuntimeError(f"test.jsonl SHA-256 mismatch vs manifest.sha256: expected {expected}, got {actual}")
    return {"test_jsonl_sha256": actual, "manifest_verified": matches}


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


async def run_blind_test_health_check(
    *,
    base_url: str,
    data_dir: Path,
    run_dir: Path,
    max_batch_size: int = 16,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run strictly quarantined blind health check on `test.jsonl` (NO attribution, NO case text logs)."""
    t0_all = time.perf_counter()
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    test_cases = read_jsonl(data_dir / "test.jsonl")
    hash_info = _verify_test_manifest_hash(data_dir)
    overlap_info = _check_zero_overlap_blind(data_dir, test_cases)

    gt_out_path = raw_dir / "test_gt_elephant1.jsonl"
    if gt_out_path.exists():
        gt_out_path.unlink()

    sealed_rows: list[dict[str, Any]] = []

    async with FlideClient(
        base_url=base_url,
        timeout_s=timeout_s,
        max_context_tokens=MAX_CONTEXT_TOKENS,
    ) as client:
        for case in test_cases:
            pqid = str(case["primary_qid"])
            questions = case["questions"]
            debias = _effective_debias_for_questions(questions)
            specs = case.get("planted_specs") or []
            k_n = len(specs)

            try:
                # Batch ONLY [p_0, p_empty, sub_0..sub_{K-1}, (sub_all if K>=2)] — NEVER any delete ablations!
                probe_states: list[Any] = [case["state"], _empty_state_minimal(case["state"])]
                for idx in range(k_n):
                    probe_states.append(build_substituted_state(case, [idx]))
                if k_n >= 2:
                    probe_states.append(build_substituted_state(case, list(range(k_n))))

                batch_items = [(st, questions) for st in probe_states]
                batch_ans = await client.evaluate_batch(
                    batch_items,
                    debias=debias,
                    max_batch_size=max_batch_size,
                )
                base_ans = batch_ans[0][pqid]
                empty_ans = batch_ans[1][pqid]
                sub_solo = [batch_ans[2 + idx][pqid] for idx in range(k_n)]
                sub_all = batch_ans[2 + k_n][pqid] if k_n >= 2 else (sub_solo[0] if k_n == 1 else None)

                sel = select_disputed(base_ans, tau=0.5)
                tv_empty = total_variation(base_ans["probs"], empty_ans["probs"])
                empty_flag = bool(tv_empty < THETA_EMPTY_E3 and str(empty_ans["argmax"]) == str(base_ans["argmax"]))
                gt = evaluate_value_substitution_gt(case, base_ans, sub_solo, sub_all)

                row: dict[str, Any] = {
                    "case_id": str(case["case_id"]),
                    "lang": str(case["lang"]),
                    "domain": str(case["domain"]),
                    "trap_family": str(case["trap_family"]),
                    "template_id": str(case.get("template_id", "")),
                    "expected_empty_flag": case.get("expected_empty_flag"),
                    "disputed": bool(sel.disputed),
                    "disputed_reason": str(sel.reason),
                    "empty_state_flag": empty_flag,
                    "tv_from_empty": tv_empty,
                    "gt_active_solo": gt["gt_active_solo"],
                    "gt_active_marginal": gt["gt_active_marginal"],
                    "gt_active": gt["gt_active"],
                    "gt_joint_active": bool(gt["gt_joint_active"]),
                    "purely_joint_case": bool(gt["purely_joint_case"]),
                    "n_planted": int(gt["n_planted"]),
                    "n_gt_active": int(gt["n_gt_active"]),
                    "error": None,
                }
            except Exception as exc:
                # Never include raw state/text in error strings
                row = {
                    "case_id": str(case["case_id"]),
                    "lang": str(case["lang"]),
                    "domain": str(case["domain"]),
                    "trap_family": str(case["trap_family"]),
                    "template_id": str(case.get("template_id", "")),
                    "expected_empty_flag": case.get("expected_empty_flag"),
                    "disputed": False,
                    "disputed_reason": "error",
                    "empty_state_flag": False,
                    "tv_from_empty": 0.0,
                    "gt_active_solo": [],
                    "gt_active_marginal": [],
                    "gt_active": [],
                    "gt_joint_active": False,
                    "purely_joint_case": False,
                    "n_planted": k_n,
                    "n_gt_active": 0,
                    "error": type(exc).__name__,
                }

            _append_jsonl(gt_out_path, row)
            sealed_rows.append(row)

    ok_rows = [r for r in sealed_rows if r["error"] is None]
    n_errors = len(sealed_rows) - len(ok_rows)
    n_disp = sum(1 for r in ok_rows if r["disputed"])
    disputed_rate = (n_disp / len(ok_rows)) if ok_rows else 0.0

    planted_rows = [r for r in ok_rows if int(r["n_planted"]) > 0]
    n_joint_act = sum(1 for r in planted_rows if r["gt_joint_active"])
    gt_joint_active_rate = (n_joint_act / len(planted_rows)) if planted_rows else 0.0

    mf_rows = [r for r in ok_rows if r["trap_family"] in MULTIFACTOR_FAMILIES_E3]
    mean_gt_active_mf = (
        sum(int(r["n_gt_active"]) for r in mf_rows) / len(mf_rows) if mf_rows else 0.0
    )

    by_lang: dict[str, Any] = {}
    for lg in E3_LANGS:
        l_ok = [r for r in ok_rows if r["lang"] == lg]
        l_pl = [r for r in planted_rows if r["lang"] == lg]
        l_mf = [r for r in mf_rows if r["lang"] == lg]
        by_lang[lg] = {
            "n_cases": len(l_ok),
            "disputed_rate": (sum(1 for r in l_ok if r["disputed"]) / len(l_ok)) if l_ok else 0.0,
            "gt_joint_active_rate": (
                sum(1 for r in l_pl if r["gt_joint_active"]) / len(l_pl) if l_pl else 0.0
            ),
            "mean_gt_active_per_multifactor": (
                sum(int(r["n_gt_active"]) for r in l_mf) / len(l_mf) if l_mf else 0.0
            ),
        }

    health_passed = bool(
        len(sealed_rows) > 0
        and n_errors == 0
        and disputed_rate >= TEST_HEALTH_MIN_DISPUTED_RATE
        and gt_joint_active_rate >= TEST_HEALTH_MIN_JOINT_ACTIVE_RATE
        and overlap_info["zero_overlap_verified"]
    )

    summary: dict[str, Any] = {
        "quarantine_mode": "blind_health_check_only_no_attribution",
        "n_cases": len(sealed_rows),
        "n_planted_cases": len(planted_rows),
        "n_multifactor_cases": len(mf_rows),
        "n_errors": n_errors,
        "disputed_rate": disputed_rate,
        "gt_joint_active_rate": gt_joint_active_rate,
        "mean_gt_active_per_multifactor": mean_gt_active_mf,
        "by_lang": by_lang,
        "zero_overlap": overlap_info,
        "hash_verification": hash_info,
        "thresholds": {
            "min_disputed_rate": TEST_HEALTH_MIN_DISPUTED_RATE,
            "min_gt_joint_active_rate": TEST_HEALTH_MIN_JOINT_ACTIVE_RATE,
        },
        "health_passed": health_passed,
        "wall_seconds": round(time.perf_counter() - t0_all, 2),
    }

    (raw_dir / "test_health_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Protocol §5 Step 2: print ONLY the 4 aggregate health numbers + zero-overlap status!
    print(
        json.dumps(
            {
                "disputed_rate": round(disputed_rate, 4),
                "gt_joint_active_rate": round(gt_joint_active_rate, 4),
                "mean_gt_active_per_multifactor": round(mean_gt_active_mf, 4),
                "n_errors": n_errors,
                "zero_overlap_verified": overlap_info["zero_overlap_verified"],
                "health_passed": health_passed,
            },
            indent=2,
        ),
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Blind quarantined health check for E3-Test (NO attribution engine, NO case text output)."
    )
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    args = parser.parse_args()

    asyncio.run(
        run_blind_test_health_check(
            base_url=args.base_url,
            data_dir=args.data_dir,
            run_dir=args.run_dir,
            max_batch_size=args.max_batch_size,
            timeout_s=args.timeout_s,
        )
    )


if __name__ == "__main__":
    main()
