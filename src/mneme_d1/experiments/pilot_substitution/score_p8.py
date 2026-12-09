"""Pilot P8 scorer (CPU, local). All numbers are computed from `runs/<run>/raw/`.

Uses the frozen Stage E6 functions `evaluate_case_for_system` and `exact_mcnemar_test`
(`score_e6.py`, commit `8294ccd`, not modified) and the stored value-substitution ground truth
of earlier runs. Protocol: `protocols/P8-propose-verify-pilot-2026-12-09.md`.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.main_comparison.competitors import run_dummy_all_domain
from mneme_d1.experiments.main_comparison.score_e6 import evaluate_case_for_system, exact_mcnemar_test
from mneme_d1.experiments.pilot_substitution.build_inputs import DEV_STORED_DEFAULT, TEST_STORED_DEFAULT
from mneme_d1.experiments.pilot_substitution.colab_p8 import P8_BASE_PARITY_TOL
from mneme_d1.experiments.pilot_substitution.substitute import VALUE_FAMILIES

P8_MAX_FACTORS: int = 5
P8_PRIMARY_RULE: str = "R2_pair"
P8_RULES: tuple[str, ...] = ("R2_pair", "R2", "R1_pair", "R1", "R3", "OPP", "TYP_MOD", "TYP", "MOD")

# Pre-registered continuation thresholds (protocol §5), fixed before any GPU run.
G1_FH_MIN: float = 0.80
G2_CLEAN_MIN: float = 0.876
G3_MIXED_MIN: float = 0.478
G0_FULL_FRAGMENTS_MIN: float = 0.95
G0_CROSS_GPU_ARGMAX_MISMATCH_MAX: float = 0.02  # DEVIATIONS.md 2026-12-09 (pre-GPU amendment)


def _frag_stats(verify_row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for s in verify_row["subs"]:
        st = stats.setdefault(s["fid"], {"active": {}, "dl": {}, "n_valid": 0})
        if s.get("valid"):
            st["n_valid"] += 1
            st["active"][s["family"]] = bool(s["shift"]["active"])
            st["dl"][s["family"]] = float(s["shift"]["delta_logit"])
    return stats


def _passes(st: dict[str, Any], rule: str) -> bool:
    act = st["active"]
    n_act = sum(1 for v in act.values() if v)
    base = rule.replace("_pair", "")
    if base == "R2":
        return n_act >= 2
    if base == "R1":
        return n_act >= 1
    if base == "R3":
        return n_act >= 3
    if base == "OPP":
        return bool(act.get("opposite"))
    if base == "TYP":
        return bool(act.get("typical"))
    if base == "MOD":
        return bool(act.get("moderate"))
    if base == "TYP_MOD":
        return bool(act.get("typical") or act.get("moderate"))
    raise ValueError(f"unknown rule {rule!r}")


def select_fragments(verify_row: dict[str, Any], rule: str, max_factors: int = P8_MAX_FACTORS) -> list[str]:
    """Return cited fragment ids under a selection rule (protocol §3.4-3.6)."""
    stats = _frag_stats(verify_row)
    picked = [fid for fid, st in stats.items() if _passes(st, rule)]

    def _rank_key(fid: str) -> tuple[float, str]:
        dls = list(stats[fid]["dl"].values())
        return (-statistics.median(dls) if dls else 0.0, fid)

    picked.sort(key=_rank_key)
    picked = picked[:max_factors]
    if not picked and rule.endswith("_pair"):
        pairs = [m for m in verify_row.get("pair_probe", {}).get("pairs", []) if m.get("valid")]
        active_pairs = [m for m in pairs if m["shift"]["active"]]
        if active_pairs:
            best = max(active_pairs, key=lambda m: (m["shift"]["delta_logit"], tuple(m["fids"])))
            picked = list(best["fids"])
    return picked


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _rate(vals: list[bool]) -> dict[str, Any]:
    k = sum(1 for v in vals if v)
    n = len(vals)
    return {"k": k, "n": n, "rate": (k / n if n else None), "ci95": _wilson(k, n)}


def _paired(a: list[bool], b: list[bool]) -> dict[str, Any]:
    bb = sum(1 for x, y in zip(a, b) if x and not y)
    cc = sum(1 for x, y in zip(a, b) if y and not x)
    test = exact_mcnemar_test(bb, cc)
    n = len(a)
    return {
        "n": n,
        "delta": ((sum(a) - sum(b)) / n if n else None),
        "b": bb,
        "c": cc,
        "mcnemar": test,
    }


def _old_mneme_cited(split: str, stored_row: dict[str, Any]) -> list[str]:
    if split == "test":
        return list(stored_row["cited_tag_ids"])
    card = stored_row["card"]
    return [f["id"] for f in card.get("for_factors", [])] + [f["id"] for f in card.get("against_factors", [])]


def score_split(
    split: str,
    cases: dict[str, dict[str, Any]],
    stored: dict[str, dict[str, Any]],
    verify: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    d0_rows = {r["case_id"]: r for r in run_dummy_all_domain(list(cases.values()))}
    per_rule: dict[str, list[dict[str, Any]]] = {r: [] for r in P8_RULES}
    d0_eval: list[dict[str, Any]] = []
    old_eval: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    s6_noise_abstain: list[bool] = []
    n_disputed_scored = 0
    missing_verify: list[str] = []

    for cid in sorted(cases):
        case = cases[cid]
        srow = stored[cid]
        if not bool(srow["card"]["disputed"]):
            continue
        if cid not in verify:
            missing_verify.append(cid)
            continue
        vrow = verify[cid]
        gt = srow["gt_sub"]
        if case.get("trap_family") == "S6_EMPTY":
            if not (case.get("planted_specs") or []):
                s6_noise_abstain.append(len(select_fragments(vrow, P8_PRIMARY_RULE)) == 0)
            continue
        base = evaluate_case_for_system(case, gt, [])
        if not base["is_active_case"]:
            continue
        n_disputed_scored += 1
        meta.append(
            {
                "case_id": cid,
                "lang": case["lang"],
                "family": case["trap_family"],
                "clean": bool(base["is_clean_case"]),
            }
        )
        d0_eval.append(evaluate_case_for_system(case, gt, list(d0_rows[cid]["cited_ids"])))
        old_eval.append(evaluate_case_for_system(case, gt, _old_mneme_cited(split, srow)))
        for rule in P8_RULES:
            per_rule[rule].append(evaluate_case_for_system(case, gt, select_fragments(vrow, rule)))

    def _summ(evals: list[dict[str, Any]]) -> dict[str, Any]:
        fh = [bool(e["faithful_hit"]) for e in evals]
        clean = [bool(e["faithful_hit"]) for e, m in zip(evals, meta) if m["clean"]]
        mixed = [bool(e["faithful_hit"]) for e, m in zip(evals, meta) if not m["clean"]]
        by_lang: dict[str, list[bool]] = defaultdict(list)
        by_fam: dict[str, list[bool]] = defaultdict(list)
        for e, m in zip(evals, meta):
            by_lang[m["lang"]].append(bool(e["faithful_hit"]))
            by_fam[m["family"]].append(bool(e["faithful_hit"]))
        n = len(evals)
        return {
            "faithful_hit": _rate(fh),
            "clean": _rate(clean),
            "mixed": _rate(mixed),
            "miss_all_active": _rate([not e["hit_any_active"] for e in evals]),
            "any_ui_inert": _rate([bool(e["hit_ui_inert"]) for e in evals]),
            "any_inactive_planted": _rate([bool(e["hit_inactive_planted"]) for e in evals]),
            "mean_active_recall": (sum(e["active_recall"] for e in evals) / n if n else None),
            "mean_labelled_precision": (sum(e["labelled_precision"] for e in evals) / n if n else None),
            "mean_n_cited": (sum(e["n_cited"] for e in evals) / n if n else None),
            "by_lang": {k: _rate(v) for k, v in sorted(by_lang.items())},
            "by_family": {k: _rate(v) for k, v in sorted(by_fam.items())},
        }

    out: dict[str, Any] = {
        "n_scored": n_disputed_scored,
        "n_missing_verify": len(missing_verify),
        "D0": _summ(d0_eval),
        "old_mneme_deletion": _summ(old_eval),
        "rules": {},
        "s6_noise_abstain_primary": _rate(s6_noise_abstain),
    }
    d0_fh = [bool(e["faithful_hit"]) for e in d0_eval]
    old_fh = [bool(e["faithful_hit"]) for e in old_eval]
    for rule in P8_RULES:
        s = _summ(per_rule[rule])
        fh = [bool(e["faithful_hit"]) for e in per_rule[rule]]
        s["vs_D0"] = _paired(fh, d0_fh)
        s["vs_old_mneme"] = _paired(fh, old_fh)
        out["rules"][rule] = s
    return out


def integrity(verify_rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_frag = 0
    n_full = 0
    n_subs = 0
    n_valid = 0
    reasons: Counter[str] = Counter()
    worst = 0.0
    argmax_mismatch = 0
    passes: list[int] = []
    pair_triggered = 0
    for r in verify_rows:
        worst = max(worst, float(r["base_parity_max_abs_diff"]))
        argmax_mismatch += 0 if r["base_argmax_matches_stored"] else 1
        passes.append(int(r["n_forward_passes"]))
        pair_triggered += 1 if r["pair_probe"]["triggered"] else 0
        per: dict[str, int] = defaultdict(int)
        for s in r["subs"]:
            n_subs += 1
            if s["valid"]:
                n_valid += 1
                per[s["fid"]] += 1
            else:
                reasons[str(s.get("invalid_reason", "?")).split(":")[0]] += 1
        n_frag += int(r["n_fragments"])
        n_full += sum(1 for v in per.values() if v == len(VALUE_FAMILIES))
    by_split: dict[str, dict[str, Any]] = {}
    for r in verify_rows:
        d = by_split.setdefault(str(r["split"]), {"n_cases": 0, "worst_base_parity": 0.0, "base_argmax_mismatch": 0})
        d["n_cases"] += 1
        d["worst_base_parity"] = max(d["worst_base_parity"], float(r["base_parity_max_abs_diff"]))
        d["base_argmax_mismatch"] += 0 if r["base_argmax_matches_stored"] else 1
    return {
        "n_cases": len(verify_rows),
        "parity_by_split": by_split,
        "worst_base_parity": worst,
        "base_parity_tol": P8_BASE_PARITY_TOL,
        "base_argmax_mismatch": argmax_mismatch,
        "n_fragments": n_frag,
        "share_fragments_with_3_valid_values": (n_full / n_frag if n_frag else None),
        "n_subs": n_subs,
        "share_valid_subs": (n_valid / n_subs if n_subs else None),
        "invalid_reasons": dict(reasons),
        "passes_per_case_median": (statistics.median(passes) if passes else None),
        "passes_per_case_mean": (sum(passes) / len(passes) if passes else None),
        "pair_probe_triggered": pair_triggered,
    }


def decide(metrics: dict[str, Any]) -> dict[str, Any]:
    integ = metrics["integrity"]
    test = metrics["test"]["rules"][P8_PRIMARY_RULE]
    dev = metrics["dev"]["rules"][P8_PRIMARY_RULE]
    strict = set(metrics.get("strict_parity_splits", []))
    parity_ok = True
    for split, d in integ["parity_by_split"].items():
        if split in strict:
            ok = d["worst_base_parity"] <= P8_BASE_PARITY_TOL and d["base_argmax_mismatch"] == 0
        else:
            ok = d["base_argmax_mismatch"] <= G0_CROSS_GPU_ARGMAX_MISMATCH_MAX * d["n_cases"]
        parity_ok = parity_ok and bool(ok)
    g0 = bool(
        parity_ok
        and (integ["share_fragments_with_3_valid_values"] or 0.0) >= G0_FULL_FRAGMENTS_MIN
        and metrics["test"]["n_missing_verify"] == 0
        and metrics["dev"]["n_missing_verify"] == 0
    )
    vs_d0 = test["vs_D0"]
    p_d0 = float(vs_d0["mcnemar"].get("p_value", vs_d0["mcnemar"].get("p", 1.0)))
    g1 = bool((test["faithful_hit"]["rate"] or 0.0) >= G1_FH_MIN and (vs_d0["delta"] or 0.0) > 0 and p_d0 < 0.05)
    g2 = bool((test["clean"]["rate"] or 0.0) >= G2_CLEAN_MIN)
    g3 = bool((test["mixed"]["rate"] or 0.0) >= G3_MIXED_MIN)
    g4 = bool((dev["vs_D0"]["delta"] or 0.0) > 0 and (dev["vs_old_mneme"]["delta"] or 0.0) > 0)
    if not g0:
        outcome = "INCOMPLETE_INTEGRITY"
    elif g1 and g2 and g3 and g4:
        outcome = "PILOT_PASSED"
    elif (vs_d0["delta"] or 0.0) <= 0:
        outcome = "PILOT_FAILED"
    else:
        outcome = "BORDERLINE_AUTHOR_DECIDES"
    tm = metrics["test"]["rules"]["TYP_MOD"]["faithful_hit"]["rate"] or 0.0
    d0 = metrics["test"]["D0"]["faithful_hit"]["rate"] or 0.0
    return {
        "P8-G0_integrity": g0,
        "P8-G1_fh_ge_80_and_beats_D0": g1,
        "P8-G2_clean_ge_gemma": g2,
        "P8-G3_mixed_ge_old_mneme": g3,
        "P8-G4_dev_consistent": g4,
        "outcome": outcome,
        "tautology_flag_result_rests_on_opposite_family": bool(tm < d0),
        "primary_rule": P8_PRIMARY_RULE,
    }


def score_run(
    run_dir: Path,
    frozen_dir: Path,
    dev_stored: Path,
    test_stored: Path,
    strict_parity_splits: tuple[str, ...] = (),
) -> dict[str, Any]:
    verify_rows = read_jsonl(run_dir / "raw" / "verify.jsonl")
    verify = {str(r["case_id"]): r for r in verify_rows}
    metrics: dict[str, Any] = {
        "protocol": "protocols/P8-propose-verify-pilot-2026-12-09.md",
        "run_dir": str(run_dir).replace("\\", "/"),
        "verify_sha256": sha256_file(run_dir / "raw" / "verify.jsonl"),
        "integrity": integrity(verify_rows),
        "strict_parity_splits": sorted(strict_parity_splits),
    }
    for split, data_name, stored_path in (("dev", "dev.jsonl", dev_stored), ("test", "test.jsonl", test_stored)):
        cases = {str(c["case_id"]): c for c in read_jsonl(frozen_dir / data_name)}
        stored = {str(r["case_id"]): r for r in read_jsonl(stored_path)}
        metrics[split] = score_split(split, cases, stored, verify)
    metrics["decision"] = decide(metrics)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--frozen-dir", default="data/frozen/e3_v0")
    ap.add_argument("--dev-stored", default=DEV_STORED_DEFAULT)
    ap.add_argument("--test-stored", default=TEST_STORED_DEFAULT)
    ap.add_argument("--allow-partial", action="store_true", help="smoke runs: skip the decision block")
    ap.add_argument(
        "--strict-parity-splits",
        nargs="*",
        default=[],
        help="splits whose stored run used the same GPU type as this run (bitwise base parity required)",
    )
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    if args.allow_partial:
        verify_rows = read_jsonl(run_dir / "raw" / "verify.jsonl")
        out = {"integrity": integrity(verify_rows), "partial": True}
        (run_dir / "metrics_partial.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    metrics = score_run(
        run_dir,
        Path(args.frozen_dir),
        Path(args.dev_stored),
        Path(args.test_stored),
        strict_parity_splits=tuple(args.strict_parity_splits),
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"integrity": metrics["integrity"], "decision": metrics["decision"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
