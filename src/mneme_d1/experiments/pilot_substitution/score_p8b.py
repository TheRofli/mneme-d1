"""Pilot P8b scorer (CPU, local): two wordings of the opposite value + placebo paraphrase per fragment.

Protocol: `protocols/P8b-opposite-placebo-pilot-2026-12-09.md`. Rules are fixed before the GPU run.
Uses the frozen `evaluate_case_for_system` / `exact_mcnemar_test` (`score_e6.py`, `8294ccd`).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.main_comparison.competitors import run_dummy_all_domain
from mneme_d1.experiments.main_comparison.score_e6 import evaluate_case_for_system
from mneme_d1.experiments.pilot_substitution.build_inputs import DEV_STORED_DEFAULT, TEST_STORED_DEFAULT
from mneme_d1.experiments.pilot_substitution.colab_p8 import P8_BASE_PARITY_TOL
from mneme_d1.experiments.pilot_substitution.score_p8 import (
    G0_CROSS_GPU_ARGMAX_MISMATCH_MAX,
    G0_FULL_FRAGMENTS_MIN,
    G1_FH_MIN,
    G2_CLEAN_MIN,
    G3_MIXED_MIN,
    _old_mneme_cited,
    _paired,
    _rate,
    select_fragments,
)

P8B_MAX_FACTORS: int = 5
P8B_PRIMARY_RULE: str = "B2_fb"
P8B_RULES: tuple[str, ...] = ("B2_fb", "B2", "B1_fb", "B2_nosign_fb", "B2_noplacebo_fb", "X3_fb")
OPP: tuple[str, ...] = ("opposite_a", "opposite_b")
TARGET_MIXED: float = 0.60  # author's stated target (reported, not a gate)
TARGET_CLEAN: float = 0.85


def _logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def fragment_table(vrow: dict[str, Any], extra_opposites: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Per fragment: list of opposite measurements `(active, |dlogit|, sign)` and placebo `|dlogit|` (or None)."""
    chosen = str(vrow["base_ans"]["argmax"])
    l0 = _logit(vrow["base_ans"]["probs"][chosen])
    tab: dict[str, dict[str, Any]] = defaultdict(lambda: {"opp": [], "placebo": None})
    for s in vrow["subs"]:
        if not s.get("valid"):
            continue
        dl = float(s["shift"]["delta_logit"])
        if s["family"] in OPP:
            sign = 1 if _logit(s["probs"][chosen]) - l0 > 0 else -1
            tab[s["fid"]]["opp"].append((bool(s["shift"]["active"]), dl, sign))
        elif s["family"] == "placebo":
            tab[s["fid"]]["placebo"] = dl
    for fid, m in (extra_opposites or {}).items():
        tab[fid]["opp_x"] = m
    return tab


def _placebo_ok(m: dict[str, Any]) -> bool:
    if m["placebo"] is None or not m["opp"]:
        return True
    return statistics.median([x[1] for x in m["opp"]]) > float(m["placebo"])


def select_p8b(tab: dict[str, dict[str, Any]], rule: str) -> list[str]:
    use_sign = "nosign" not in rule
    use_placebo = "noplacebo" not in rule
    need = 1 if rule.startswith("B1") else 2
    picked: list[tuple[float, str]] = []
    for fid, m in tab.items():
        opp = list(m["opp"])
        if rule.startswith("X3") and m.get("opp_x") is not None:
            opp = opp + [m["opp_x"]]
        act = [x for x in opp if x[0]]
        if len(act) < need or not opp:
            continue
        if use_sign and len({x[2] for x in act}) > 1:
            continue
        if use_placebo and not _placebo_ok(m):
            continue
        picked.append((statistics.median([x[1] for x in opp]), fid))
    picked.sort(key=lambda t: (-t[0], t[1]))
    ids = [fid for _, fid in picked[:P8B_MAX_FACTORS]]
    if not ids and rule.endswith("_fb"):
        cand = [
            (max(x[1] for x in m["opp"] if x[0]), fid)
            for fid, m in tab.items()
            if any(x[0] for x in m["opp"]) and (not use_placebo or _placebo_ok(m))
        ]
        if cand:
            ids = [max(cand, key=lambda t: (t[0], t[1]))[1]]
    return ids


def _qwen_opposites(p8_row: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if p8_row is None:
        return out
    chosen = str(p8_row["base_ans"]["argmax"])
    l0 = _logit(p8_row["base_ans"]["probs"][chosen])
    for s in p8_row["subs"]:
        if s.get("valid") and s["family"] == "opposite":
            sign = 1 if _logit(s["probs"][chosen]) - l0 > 0 else -1
            out[s["fid"]] = (bool(s["shift"]["active"]), float(s["shift"]["delta_logit"]), sign)
    return out


def score_split(split, cases, stored, verify, p8_verify) -> dict[str, Any]:
    d0_rows = {r["case_id"]: r for r in run_dummy_all_domain(list(cases.values()))}
    per_rule: dict[str, list[dict[str, Any]]] = {r: [] for r in P8B_RULES}
    refs: dict[str, list[dict[str, Any]]] = {"D0": [], "old_mneme_deletion": [], "P8_R2_pair": []}
    meta: list[dict[str, Any]] = []
    s6: list[bool] = []
    missing = 0
    for cid in sorted(cases):
        case, srow = cases[cid], stored[cid]
        if not bool(srow["card"]["disputed"]):
            continue
        if cid not in verify:
            missing += 1
            continue
        gt = srow["gt_sub"]
        tab = fragment_table(verify[cid], _qwen_opposites(p8_verify.get(cid)))
        if case.get("trap_family") == "S6_EMPTY":
            if not (case.get("planted_specs") or []):
                s6.append(len(select_p8b(tab, P8B_PRIMARY_RULE)) == 0)
            continue
        base = evaluate_case_for_system(case, gt, [])
        if not base["is_active_case"]:
            continue
        meta.append({"lang": case["lang"], "family": case["trap_family"], "clean": bool(base["is_clean_case"])})
        refs["D0"].append(evaluate_case_for_system(case, gt, list(d0_rows[cid]["cited_ids"])))
        refs["old_mneme_deletion"].append(evaluate_case_for_system(case, gt, _old_mneme_cited(split, srow)))
        p8c = select_fragments(p8_verify[cid], "R2_pair") if cid in p8_verify else []
        refs["P8_R2_pair"].append(evaluate_case_for_system(case, gt, p8c))
        for rule in P8B_RULES:
            per_rule[rule].append(evaluate_case_for_system(case, gt, select_p8b(tab, rule)))

    def _summ(evals):
        n = len(evals)
        fh = [bool(e["faithful_hit"]) for e in evals]
        by_lang, by_fam = defaultdict(list), defaultdict(list)
        for e, m in zip(evals, meta):
            by_lang[m["lang"]].append(bool(e["faithful_hit"]))
            by_fam[m["family"]].append(bool(e["faithful_hit"]))
        return {
            "faithful_hit": _rate(fh),
            "clean": _rate([f for f, m in zip(fh, meta) if m["clean"]]),
            "mixed": _rate([f for f, m in zip(fh, meta) if not m["clean"]]),
            "miss_all_active": _rate([not e["hit_any_active"] for e in evals]),
            "any_ui_inert": _rate([bool(e["hit_ui_inert"]) for e in evals]),
            "any_inactive_planted": _rate([bool(e["hit_inactive_planted"]) for e in evals]),
            "mean_active_recall": (sum(e["active_recall"] for e in evals) / n if n else None),
            "mean_n_cited": (sum(e["n_cited"] for e in evals) / n if n else None),
            "by_lang": {k: _rate(v) for k, v in sorted(by_lang.items())},
            "by_family": {k: _rate(v) for k, v in sorted(by_fam.items())},
        }

    out: dict[str, Any] = {"n_scored": len(meta), "n_missing_verify": missing, "s6_noise_abstain_primary": _rate(s6)}
    for k, v in refs.items():
        out[k] = _summ(v)
    out["rules"] = {}
    for rule in P8B_RULES:
        s = _summ(per_rule[rule])
        fh = [bool(e["faithful_hit"]) for e in per_rule[rule]]
        for k, v in refs.items():
            s[f"vs_{k}"] = _paired(fh, [bool(e["faithful_hit"]) for e in v])
        out["rules"][rule] = s
    return out


def integrity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, dict[str, Any]] = {}
    n_frag = n_both = n_placebo = 0
    passes: list[int] = []
    for r in rows:
        d = by_split.setdefault(str(r["split"]), {"n_cases": 0, "worst_base_parity": 0.0, "base_argmax_mismatch": 0})
        d["n_cases"] += 1
        d["worst_base_parity"] = max(d["worst_base_parity"], float(r["base_parity_max_abs_diff"]))
        d["base_argmax_mismatch"] += 0 if r["base_argmax_matches_stored"] else 1
        passes.append(int(r["n_forward_passes"]))
        per: dict[str, set[str]] = defaultdict(set)
        for s in r["subs"]:
            if s["valid"]:
                per[s["fid"]].add(s["family"])
        n_frag += int(r["n_fragments"])
        n_both += sum(1 for v in per.values() if set(OPP) <= v)
        n_placebo += sum(1 for v in per.values() if "placebo" in v)
    return {
        "n_cases": len(rows),
        "parity_by_split": by_split,
        "n_fragments": n_frag,
        "share_fragments_with_both_opposites": (n_both / n_frag if n_frag else None),
        "share_fragments_with_placebo": (n_placebo / n_frag if n_frag else None),
        "passes_per_case_mean": (sum(passes) / len(passes) if passes else None),
    }


def decide(m: dict[str, Any]) -> dict[str, Any]:
    integ, strict = m["integrity"], set(m.get("strict_parity_splits", []))
    parity_ok = True
    for split, d in integ["parity_by_split"].items():
        if split in strict:
            ok = d["worst_base_parity"] <= P8_BASE_PARITY_TOL and d["base_argmax_mismatch"] == 0
        else:
            ok = d["base_argmax_mismatch"] <= G0_CROSS_GPU_ARGMAX_MISMATCH_MAX * d["n_cases"]
        parity_ok = parity_ok and bool(ok)
    g0 = bool(
        parity_ok
        and (integ["share_fragments_with_both_opposites"] or 0.0) >= G0_FULL_FRAGMENTS_MIN
        and m["test"]["n_missing_verify"] == 0
        and m["dev"]["n_missing_verify"] == 0
    )
    t = m["test"]["rules"][P8B_PRIMARY_RULE]
    dv = m["dev"]["rules"][P8B_PRIMARY_RULE]
    vs = t["vs_D0"]
    g1 = bool((t["faithful_hit"]["rate"] or 0) >= G1_FH_MIN and (vs["delta"] or 0) > 0 and vs["mcnemar"]["p_value"] < 0.05)
    g2 = bool((t["clean"]["rate"] or 0) >= G2_CLEAN_MIN)
    g3 = bool((t["mixed"]["rate"] or 0) >= G3_MIXED_MIN)
    g4 = bool((dv["vs_D0"]["delta"] or 0) > 0 and (dv["vs_old_mneme_deletion"]["delta"] or 0) > 0)
    if not g0:
        outcome = "INCOMPLETE_INTEGRITY"
    elif g1 and g2 and g3 and g4:
        outcome = "PILOT_PASSED"
    elif (vs["delta"] or 0) <= 0:
        outcome = "PILOT_FAILED"
    else:
        outcome = "BORDERLINE_AUTHOR_DECIDES"
    return {
        "P8b-G0_integrity": g0,
        "P8b-G1_fh_ge_80_and_beats_D0": g1,
        "P8b-G2_clean_ge_gemma": g2,
        "P8b-G3_mixed_ge_old_mneme": g3,
        "P8b-G4_dev_consistent": g4,
        "outcome": outcome,
        "author_target_mixed_ge_60_clean_ge_85": bool(
            (t["mixed"]["rate"] or 0) >= TARGET_MIXED and (t["clean"]["rate"] or 0) >= TARGET_CLEAN
        ),
        "primary_rule": P8B_PRIMARY_RULE,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--p8-run-dir", default="runs/2026-12-09_P8_propose_verify_a100_80g")
    ap.add_argument("--frozen-dir", default="data/frozen/e3_v0")
    ap.add_argument("--strict-parity-splits", nargs="*", default=[])
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    rows = read_jsonl(run_dir / "raw" / "verify.jsonl")
    verify = {str(r["case_id"]): r for r in rows}
    p8_path = Path(args.p8_run_dir) / "raw" / "verify.jsonl"
    p8_verify = {str(r["case_id"]): r for r in read_jsonl(p8_path)} if p8_path.exists() else {}
    m: dict[str, Any] = {
        "protocol": "protocols/P8b-opposite-placebo-pilot-2026-12-09.md",
        "verify_sha256": sha256_file(run_dir / "raw" / "verify.jsonl"),
        "p8_verify_used": bool(p8_verify),
        "integrity": integrity(rows),
        "strict_parity_splits": sorted(args.strict_parity_splits),
    }
    frozen = Path(args.frozen_dir)
    for split, dn, sp in (("dev", "dev.jsonl", DEV_STORED_DEFAULT), ("test", "test.jsonl", TEST_STORED_DEFAULT)):
        cases = {str(c["case_id"]): c for c in read_jsonl(frozen / dn)}
        stored = {str(r["case_id"]): r for r in read_jsonl(sp)}
        m[split] = score_split(split, cases, stored, verify, p8_verify)
    m["decision"] = decide(m)
    (run_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"integrity": m["integrity"], "decision": m["decision"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
