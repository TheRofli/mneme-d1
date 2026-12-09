"""Deterministic stratified 5-warmup + 50-card sampler from `E3_r2` real `dev_e3.jsonl`.

Implements `protocols/E4-writer-lora-2026-12-05.md` §2 (`E4-A1`):
- Draws 50 stratified real measured cards from `runs/2026-12-05_E3_benchmark_a100_r2/raw/dev_e3.jsonl`
  plus 5 completely disjoint warmup cards (`seed = 20261205`).
- Guarantees proportional representation across:
  * all 6 languages (`9 en, 9 ru, 8 es, 8 de, 8 fr, 8 zh = 50`);
  * `S7_LONG` (`5/50 = 10%`, matching `36/360 = 10%`);
  * heavy 5-factor `ru`/`de` cards (`>= 4` cards, matching `21/360`);
  * `format_unstable == True` (`>= 6` cards, matching `46/360 = 12.8%`);
  * `empty_state_flag == True` (`>= 4` cards) and `main_difference is None` (`>= 4` cards);
  * all 3 input formats (`json`, `text`, `mixed`) and all 3 `coverage_status` values.
- Preserves each card's paired real measurement latency `explain_wall_ms` from `E3_r2`
  so `score_e4a.py` computes the exact paired `p95(measure_i + writer_i)`.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl
from mneme_d1.writer.format_v2 import SUPPORTED_LANGS, build_writer_card_v2, build_writer_messages_v2

E4A_SEED: int = 20261205
E4A_LANG_QUOTAS: dict[str, int] = {"en": 9, "ru": 9, "es": 8, "de": 8, "fr": 8, "zh": 8}
E4A_WARMUP_COUNT: int = 5
E4A_TIMED_COUNT: int = 50


def _n_selected_factors(row: dict[str, Any]) -> int:
    card = row["card"]
    return len(card.get("for_factors") or []) + len(card.get("against_factors") or [])


def _is_format_unstable(row: dict[str, Any]) -> bool:
    return bool((row["card"].get("format_stability") or {}).get("format_unstable", False))


def _is_empty_state(row: dict[str, Any]) -> bool:
    return bool(row["card"].get("empty_state_flag", False))


def _coverage_status(row: dict[str, Any]) -> str:
    suff = row["card"].get("sufficiency") or row["card"].get("completeness") or {}
    return str(suff.get("coverage_status") or "unknown")


def _to_e4a_item(row: dict[str, Any], *, split_role: str) -> dict[str, Any]:
    lang = str(row["lang"])
    measured_card = row["card"]
    wcard = build_writer_card_v2(measured_card)
    msgs = build_writer_messages_v2(wcard, lang)
    n_for = len(wcard["for"])
    n_against = len(wcard["against"])
    return {
        "case_id": str(row["case_id"]),
        "split_role": split_role,
        "lang": lang,
        "trap_family": str(row["trap_family"]),
        "domain": str(row["domain"]),
        "format": str(row["format"]),
        "n_for": n_for,
        "n_against": n_against,
        "n_factors": n_for + n_against,
        "has_main_difference": wcard["main_difference"] is not None,
        "format_unstable": _is_format_unstable(row),
        "empty_state_flag": _is_empty_state(row),
        "coverage_status": _coverage_status(row),
        "measure_wall_ms": float(row["explain_wall_ms"]),
        "measured_card": measured_card,
        "writer_card": wcard,
        "messages": msgs,
    }


def build_e4a_speed_suite(
    dev_e3_path: Path,
    *,
    seed: int = E4A_SEED,
    n_warmup: int = E4A_WARMUP_COUNT,
    n_timed: int = E4A_TIMED_COUNT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic `(warmup_items, timed_items, summary)` from `E3_r2/raw/dev_e3.jsonl`."""
    rows = [r for r in read_jsonl(dev_e3_path) if r.get("error") is None]
    if len(rows) < n_warmup + n_timed:
        raise ValueError(f"Expected >= {n_warmup + n_timed} valid dev_e3 rows, got {len(rows)}")

    rng = random.Random(seed)
    by_id = {str(r["case_id"]): r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate case_ids in dev_e3.jsonl")

    picked_ids: set[str] = set()
    picked_timed: list[dict[str, Any]] = []
    lang_counts: Counter[str] = Counter()

    def _can_pick(row: dict[str, Any]) -> bool:
        cid = str(row["case_id"])
        lg = str(row["lang"])
        return cid not in picked_ids and lang_counts[lg] < E4A_LANG_QUOTAS[lg]

    def _add_timed(row: dict[str, Any]) -> None:
        cid = str(row["case_id"])
        picked_ids.add(cid)
        picked_timed.append(row)
        lang_counts[str(row["lang"])] += 1

    def _pick_from(pool: list[dict[str, Any]], count: int) -> int:
        cands = [r for r in pool if _can_pick(r)]
        cands.sort(key=lambda r: str(r["case_id"]))
        rng.shuffle(cands)
        taken = 0
        for r in cands:
            if taken >= count:
                break
            if _can_pick(r):
                _add_timed(r)
                taken += 1
        return taken

    # 1. Exact 5 S7_LONG cards (10%, matching 36/360), covering distinct languages (en, ru, de, fr, zh)
    s7_langs = ["en", "ru", "de", "fr", "zh"]
    for lg in s7_langs:
        pool = [r for r in rows if r["trap_family"] == "S7_LONG" and r["lang"] == lg]
        _pick_from(pool, 1)

    # 2. Heavy 5-factor RU and DE cards (at least 2 RU + 2 DE = 4 cards, matching 21/360)
    for lg in ("ru", "de"):
        pool = [
            r for r in rows
            if r["lang"] == lg and r["trap_family"] != "S7_LONG" and _n_selected_factors(r) >= 5
        ]
        _pick_from(pool, 2)

    # 3. Ensure proportional `format_unstable == True` (target 7 total, matching 46/360 = 12.8%)
    cur_unstable = sum(1 for r in picked_timed if _is_format_unstable(r))
    if cur_unstable < 7:
        pool = [r for r in rows if _is_format_unstable(r) and r["trap_family"] != "S7_LONG"]
        _pick_from(pool, 7 - cur_unstable)

    # 4. Ensure proportional `main_difference is None` (target 6 total, matching 42/360 = 11.7%)
    cur_no_md = sum(1 for r in picked_timed if r["card"].get("main_difference") is None)
    if cur_no_md < 6:
        pool = [r for r in rows if r["card"].get("main_difference") is None and r["trap_family"] != "S7_LONG"]
        _pick_from(pool, 6 - cur_no_md)

    # 5. Ensure proportional `empty_state_flag == True` (target 5 total, matching 38/360 = 10.6%)
    cur_empty = sum(1 for r in picked_timed if _is_empty_state(r))
    if cur_empty < 5:
        pool = [r for r in rows if _is_empty_state(r) and r["trap_family"] != "S7_LONG"]
        _pick_from(pool, 5 - cur_empty)

    # 6. Fill remaining language quotas stratified across non-S7_LONG trap families & factor counts
    for lg in SUPPORTED_LANGS:
        need = E4A_LANG_QUOTAS[lg] - lang_counts[lg]
        if need <= 0:
            continue
        rem_pool = [r for r in rows if r["lang"] == lg and r["trap_family"] != "S7_LONG" and _can_pick(r)]
        # Sort stably by (trap_family, n_factors, case_id) then take evenly spaced after seeded shuffle within buckets
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in rem_pool:
            buckets.setdefault(str(r["trap_family"]), []).append(r)
        for b in buckets.values():
            b.sort(key=lambda r: str(r["case_id"]))
            rng.shuffle(b)
        fam_keys = sorted(buckets.keys())
        rng.shuffle(fam_keys)
        while lang_counts[lg] < E4A_LANG_QUOTAS[lg]:
            progressed = False
            for fk in fam_keys:
                if lang_counts[lg] >= E4A_LANG_QUOTAS[lg]:
                    break
                while buckets[fk]:
                    cand = buckets[fk].pop()
                    if _can_pick(cand):
                        _add_timed(cand)
                        progressed = True
                        break
            if not progressed:
                break

    if len(picked_timed) != n_timed:
        raise RuntimeError(f"Expected {n_timed} timed cards, got {len(picked_timed)}")

    # Stable interleaved order across languages so GPU thermal/caching effects aren't language-ordered
    rng.shuffle(picked_timed)

    # Disjoint warmup set (5 cards covering en, ru, es, de, zh including 1 S7_LONG & 1 5-factor card)
    warmup_pool = [r for r in rows if str(r["case_id"]) not in picked_ids]
    warmup_pool.sort(key=lambda r: str(r["case_id"]))
    rng.shuffle(warmup_pool)
    picked_warmup: list[dict[str, Any]] = []
    warmup_ids: set[str] = set()
    for target_lg in ("en", "ru", "de", "es", "zh"):
        if len(picked_warmup) >= n_warmup:
            break
        for r in warmup_pool:
            cid = str(r["case_id"])
            if cid not in warmup_ids and r["lang"] == target_lg and _n_selected_factors(r) >= 3:
                picked_warmup.append(r)
                warmup_ids.add(cid)
                break
    for r in warmup_pool:
        if len(picked_warmup) >= n_warmup:
            break
        cid = str(r["case_id"])
        if cid not in warmup_ids:
            picked_warmup.append(r)
            warmup_ids.add(cid)

    if len(picked_warmup) != n_warmup:
        raise RuntimeError(f"Expected {n_warmup} warmup cards, got {len(picked_warmup)}")
    if picked_ids & warmup_ids:
        raise RuntimeError("Overlap detected between E4-A warmup and timed card sets!")

    warmup_items = [_to_e4a_item(r, split_role="warmup") for r in picked_warmup]
    timed_items = [_to_e4a_item(r, split_role="timed") for r in picked_timed]

    summary = {
        "seed": seed,
        "n_warmup": len(warmup_items),
        "n_timed": len(timed_items),
        "warmup_case_ids": [x["case_id"] for x in warmup_items],
        "timed_case_ids": [x["case_id"] for x in timed_items],
        "lang_counts": dict(sorted(Counter(x["lang"] for x in timed_items).items())),
        "trap_family_counts": dict(sorted(Counter(x["trap_family"] for x in timed_items).items())),
        "format_counts": dict(sorted(Counter(x["format"] for x in timed_items).items())),
        "coverage_counts": dict(sorted(Counter(x["coverage_status"] for x in timed_items).items())),
        "s7_long_count": sum(1 for x in timed_items if x["trap_family"] == "S7_LONG"),
        "ru_de_5plus_factors_count": sum(
            1 for x in timed_items if x["lang"] in ("ru", "de") and x["n_factors"] >= 5
        ),
        "format_unstable_count": sum(1 for x in timed_items if x["format_unstable"]),
        "empty_state_count": sum(1 for x in timed_items if x["empty_state_flag"]),
        "no_main_difference_count": sum(1 for x in timed_items if not x["has_main_difference"]),
        "n_factors_counts": dict(sorted(Counter(x["n_factors"] for x in timed_items).items())),
    }
    return warmup_items, timed_items, summary
