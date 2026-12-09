"""Deterministic P6 scorer: applies exact P4b `p4b_score.score_b` to `runs/<run>/raw/out_elephant1_B_*.jsonl`
and exports unique (span, text) bullet pairs + stratified 60-pair blind manual audit sheet.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any


def score_p6_run(run_dir: Path, repo_root: Path) -> dict[str, Any]:
    p4_dir = repo_root / "eval" / "p4-writer-pilot-2026-12-03"
    p4b_dir = repo_root / "eval" / "p4b-writer-rerun-2026-12-03"
    sys.path.insert(0, str(p4_dir))
    sys.path.insert(0, str(p4b_dir))
    import p4_cards
    import p4b_score

    cards = p4_cards.build()
    card_by_id = {c["card_id"]: c for c in cards}
    raw_dir = run_dir / "raw"

    results: dict[str, Any] = {"run_dir": str(run_dir).replace("\\", "/"), "cards_sha": p4_cards.cards_sha(cards), "tasks": {}}
    unique_pairs: dict[tuple[str, str, str], dict[str, Any]] = {}

    for task, lang in (("B_en", "en"), ("B_ru", "ru")):
        out_p = raw_dir / f"out_elephant1_{task}.jsonl"
        meta_p = raw_dir / f"meta_elephant1_{task}.json"
        if not out_p.exists():
            continue
        rows = [json.loads(line) for line in out_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

        scored = []
        for r in rows:
            c = card_by_id[r["card_id"]]
            sc = p4b_score.score_b(c, r["text"], lang)
            sc["hit_limit"] = bool(r.get("hit_limit", False))
            sc["new_tokens"] = int(r.get("new_tokens", 0))
            scored.append(sc)
            for b in sc["bullets"]:
                if b["span"] is not None:
                    key = (lang, b["span"], b["text"])
                    if key not in unique_pairs:
                        unique_pairs[key] = {
                            "lang": lang,
                            "span": b["span"],
                            "text": b["text"],
                            "is_field": bool(b.get("field", False)),
                            "card_id_first": r["card_id"],
                            "fact_id": b["id"],
                            "sec": b["sec"],
                            "count": 0,
                        }
                    unique_pairs[key]["count"] += 1

        n = len(scored)
        facts_n = sum(s["facts_n"] for s in scored)
        trap_n = sum(s["trap_n"] for s in scored)
        bullets_n = sum(s["bullets_n"] for s in scored)
        field_n = sum(s["field_n"] for s in scored)

        summary = {
            "n_cards": n,
            "format_rate": sum(s["format_ok"] for s in scored) / n if n else 0.0,
            "refs_valid_rate": sum(s["refs_valid"] for s in scored) / n if n else 0.0,
            "decision_ok_rate": sum(s["decision_ok"] for s in scored) / n if n else 0.0,
            "placement_rate": sum(s["facts_correct"] for s in scored) / facts_n if facts_n else 0.0,
            "all_facts_correct_rate": sum(s["all_facts_correct"] for s in scored) / n if n else 0.0,
            "traps_rate": sum(s["trap_correct"] for s in scored) / trap_n if trap_n else 0.0,
            "contrast_rate": sum(s["contrast_ok"] for s in scored) / n if n else 0.0,
            "note_rate": sum(s["note_ok"] for s in scored) / n if n else 0.0,
            "lang_rate": sum(s["lang_ok_n"] for s in scored) / bullets_n if bullets_n else 0.0,
            "extra_numbers_rate": sum(s["extra_numbers"] for s in scored) / n if n else 0.0,
            "bullets_total": bullets_n,
            "field_copied_rate": sum(s["field_copied_n"] for s in scored) / field_n if field_n else 0.0,
            "uncited_card_rate": sum(1 for s in scored if s["uncited_bullets"] > 0) / n if n else 0.0,
            "thinking_leak_rate": sum(s["thinking_leak"] for s in scored) / n if n else 0.0,
            "hit_limit_count": sum(s["hit_limit"] for s in scored),
            "meta": meta,
            "thresholds_passed_deterministic": {
                "format_ge_95": (sum(s["format_ok"] for s in scored) / n >= 0.95) if n else False,
                "refs_ge_95": (sum(s["refs_valid"] for s in scored) / n >= 0.95) if n else False,
                "placement_ge_98": (sum(s["facts_correct"] for s in scored) / facts_n >= 0.98) if facts_n else False,
                "traps_ge_95": (sum(s["trap_correct"] for s in scored) / trap_n >= 0.95) if trap_n else False,
                "contrast_ge_95": (sum(s["contrast_ok"] for s in scored) / n >= 0.95) if n else False,
                "note_ge_95": (sum(s["note_ok"] for s in scored) / n >= 0.95) if n else False,
                "lang_ge_95": (sum(s["lang_ok_n"] for s in scored) / bullets_n >= 0.95) if bullets_n else False,
                "extra_num_le_5": (sum(s["extra_numbers"] for s in scored) / n <= 0.05) if n else False,
            },
        }
        results["tasks"][task] = summary

    pairs_list = sorted(unique_pairs.values(), key=lambda x: (x["lang"], x["span"], x["text"]))
    with (raw_dir / "unique_pairs_for_judge.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in pairs_list:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Deterministic 60-pair stratified sample (30 EN + 30 RU) for manual semantic audit
    rng = random.Random(20261204)
    sample_60 = []
    for lang in ("en", "ru"):
        pool = [p for p in pairs_list if p["lang"] == lang]
        rng.shuffle(pool)
        sample_60.extend(pool[:30])
    with (raw_dir / "manual_audit_sample60.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in sample_60:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    results["unique_pairs_count"] = {
        "en": sum(1 for p in pairs_list if p["lang"] == "en"),
        "ru": sum(1 for p in pairs_list if p["lang"] == "ru"),
        "total": len(pairs_list),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score Pilot P6 run directory from raw JSONL.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args()

    res = score_p6_run(args.run_dir, args.repo_root)
    (args.run_dir / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
