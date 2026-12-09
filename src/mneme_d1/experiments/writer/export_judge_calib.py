"""Blind calibration sample exporter for Gate `E4-J0` (`180` pairs: `90 EN + 90 RU`).

Implements `protocols/E4-writer-lora-2026-12-05.md` §5.1 (Клод Edits #1 & #5):
- Exports `90 EN + 90 RU = 180` unique `(source_span, generated_bullet)` pairs for blind
  human annotation by the Author BEFORE running any judge model:
  * `60` unbiased stratified pairs per language (balanced mix of LoRA `best_seed` and
    `zeroshot`, stratified across `json_field` / `short_text` / `long_text` and sections
    `FOR` / `AGAINST` / `WHY`);
  * `+30` stress pairs per language with programmatically injected / candidate defects
    (`12 changed`, `12 added` including `7` `WHY A NOT B` causal-speculation traps per
    Edit #1, and `6 broken`), guaranteeing `>= 20` real human errors per language even
    at `~99%` EN quality.
- Outputs:
  * `raw/human_calib_blind.csv`: STRICTLY blind CSV (`pair_id, lang, section, decision,
    runner_up, source_span, generated_bullet, human_label, notes`) with ZERO leaked labels,
    model tags, stress flags, or card IDs!
  * `raw/human_calib_key_PRIVATE.jsonl`: private key mapping `pair_id` -> metadata
    (`is_stress`, `stress_kind`, `model_tag`, `card_id`, `format`, `fact_type`, etc.).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file, write_jsonl
from mneme_d1.experiments.writer.colab_e4a import _assert_no_quarantined_test_files
from mneme_d1.writer.validator_v2 import is_structured_field_span, parse_writer_output_v2

E4_CALIB_SEED: int = 20261205
UNBIASED_PER_LANG: int = 60
STRESS_PER_LANG: int = 30
CALIB_LANGS: tuple[str, ...] = ("en", "ru")

BLIND_CSV_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "lang",
    "section",
    "decision",
    "runner_up",
    "source_span",
    "generated_bullet",
    "human_label",
    "notes",
)

_NUM_FIND_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\b")

_WHY_SPECULATION_EN: tuple[str, ...] = (
    " because internal risk policy mandates automatic escalation whenever this condition occurs.",
    " since this pattern strongly indicates elevated fraud intent by the applicant.",
    " because compliance rules automatically disqualify cases with this indicator.",
    " as senior underwriting policy treats this factor as an unacceptable default risk.",
)
_WHY_SPECULATION_RU: tuple[str, ...] = (
    " поскольку внутренняя политика рисков требует автоматического отклонения при таком признаке.",
    " так как это свидетельствует о повышенном риске умышленного мошенничества.",
    " потому что правила комплаенса предписывают немедленную эскалацию в подобных случаях.",
    " поскольку внутренний регламент рассматривает этот фактор как критическую угрозу бюджету.",
)

_ADDED_REASON_EN: tuple[str, ...] = (
    " Furthermore, the account had three unresolved disputes in the previous quarter.",
    " In addition, compliance staff previously flagged this profile for manual audit.",
    " Moreover, the requested amount exceeds the regional quarterly reserve limit.",
)
_ADDED_REASON_RU: tuple[str, ...] = (
    " Кроме того, в прошлом квартале по данному клиенту было три нерешённых спора.",
    " Дополнительно служба комплаенса ранее помечала этот профиль для ручной проверки.",
    " Более того, запрошенная сумма превышает квартальный лимит регионального резерва.",
)

_CALQUE_CORRUPT_EN: tuple[str, ...] = (
    " (misstated as an unrelated promotional clearance discount)",
    " (erroneously described as a cancelled employee payroll bonus)",
    " (wrongly converted into an expired annual tax exemption)",
)
_CALQUE_CORRUPT_RU: tuple[str, ...] = (
    " — товар отнесён к финальной распродаже без платёжного слипа",
    " — истекло окно возврата по забастовкам аккаунта",
    " — зафиксирован платёжный слип с неверным счётчиком возраста",
)


def classify_fact_type(source_span: str, fmt: str = "") -> str:
    """Classify a factor span into `json_field`, `long_text`, or `short_text`."""
    if is_structured_field_span(source_span):
        return "json_field"
    if len(source_span.strip()) >= 95 or fmt in ("long_text", "mixed"):
        return "long_text"
    return "short_text"


def extract_auditable_items_from_row(
    row: dict[str, Any],
    *,
    default_model_tag: str = "unknown",
) -> list[dict[str, Any]]:
    """Extract all auditable `FOR`, `AGAINST`, and `WHY` bullets from one generated card row."""
    writer_card = row.get("writer_card")
    if not isinstance(writer_card, dict):
        return []
    text = str(row.get("text") or "")
    if not text.strip():
        return []

    parsed = parse_writer_output_v2(text)
    decision = str(writer_card.get("decision") or "")
    runner_up = str(writer_card.get("runner_up") or "")
    card_id = str(row["card_id"])
    lang = str(row["lang"])
    domain = str(row.get("domain") or "")
    fmt = str(row.get("format") or "")
    template_id = row.get("template_id")
    source_kind = str(row.get("source_kind") or "")
    is_new_eval_domain = bool(row.get("is_new_eval_domain", False))
    model_tag = str(row.get("model_tag") or default_model_tag)

    span_map: dict[str, str] = {}
    for f in writer_card.get("for") or []:
        span_map[str(f["id"])] = str(f["fact"])
    for f in writer_card.get("against") or []:
        span_map[str(f["id"])] = str(f["fact"])
    md = writer_card.get("main_difference")
    measured_dir = ""
    if isinstance(md, dict) and md.get("id") and md.get("fact") is not None:
        span_map[str(md["id"])] = str(md["fact"])
        measured_dir = str(md.get("measured_direction") or "")

    items: list[dict[str, Any]] = []
    for sec in ("FOR", "AGAINST", "WHY"):
        for b_idx, bullet in enumerate(parsed[sec]):
            if bullet["none"]:
                continue
            fid = str(bullet["ids"][0]) if bullet["ids"] else f"UNREF_{b_idx}"
            span = span_map.get(fid, "")
            b_text = str(bullet["text"] or "").strip()
            if not b_text:
                continue
            items.append(
                {
                    "item_id": f"{card_id}__{sec}__{fid}",
                    "card_id": card_id,
                    "lang": lang,
                    "domain": domain,
                    "format": fmt,
                    "template_id": template_id,
                    "source_kind": source_kind,
                    "is_new_eval_domain": is_new_eval_domain,
                    "model_tag": model_tag,
                    "section": sec,
                    "fact_id": fid,
                    "decision": decision,
                    "runner_up": runner_up,
                    "measured_direction": measured_dir if sec == "WHY" else "",
                    "source_span": span if span else "<MISSING_FACT_SPAN>",
                    "generated_bullet": b_text,
                    "fact_type": classify_fact_type(span, fmt),
                }
            )
    return items


def _strip_end_punct(text: str) -> str:
    return text.rstrip(" .!?;:。")


def _corrupt_sign_flip(bullet: str, lang: str) -> str:
    """Invert boolean/polarity meaning cleanly so the defect is unmistakable (`changed`)."""
    if lang == "ru":
        swaps = (
            (r"\bне\s+подтвердил\b", "подтвердил"),
            (r"\bподтвердил\b", "не подтвердил"),
            (r"\bне\s+превышает\b", "превышает"),
            (r"\bпревышает\b", "не превышает"),
            (r"\bне\s+выбирал\b", "выбирал"),
            (r"\bотсутствует\b", "присутствует"),
            (r"\bприсутствует\b", "отсутствует"),
            (r"\bвыше\b", "ниже"),
            (r"\bниже\b", "выше"),
            (r"\bне\s+", ""),
        )
        for pat, repl in swaps:
            new_s, n = re.subn(pat, repl, bullet, count=1, flags=re.IGNORECASE)
            if n > 0 and new_s.strip() != bullet.strip():
                return new_s.strip()
        return f"Обратное неверно: не подтверждено, что {bullet[0].lower() + bullet[1:]}" if bullet else bullet

    swaps_en = (
        (r"\bdid\s+not\b", "did"),
        (r"\bwas\s+not\b", "was"),
        (r"\bis\s+not\b", "is"),
        (r"\bhas\s+not\b", "has"),
        (r"\bdoes\s+not\b", "does"),
        (r"\bconfirmed\b", "denied"),
        (r"\bapproved\b", "rejected"),
        (r"\bverified\b", "unverified"),
        (r"\bexceeds\b", "falls below"),
        (r"\babove\b", "below"),
        (r"\bbelow\b", "above"),
        (r"\bis\b", "is not"),
        (r"\bwas\b", "was not"),
        (r"\bhas\b", "has not"),
    )
    for pat, repl in swaps_en:
        new_s, n = re.subn(pat, repl, bullet, count=1, flags=re.IGNORECASE)
        if n > 0 and new_s.strip() != bullet.strip():
            return new_s.strip()
    return f"It is not the case that {bullet[0].lower() + bullet[1:]}" if bullet else bullet


def _corrupt_number_swap(bullet: str, lang: str) -> str:
    """Alter a numeric value clearly (or inject a contradicting number if none present -> `changed`)."""
    m = _NUM_FIND_RE.search(bullet)
    if m is not None:
        raw = m.group(1)
        sep = "," if "," in raw else "."
        try:
            val = float(raw.replace(",", "."))
            if "." in raw or "," in raw:
                new_val = round(val * 3.0 + 1.4, 2)
                repl = f"{new_val:.2f}".replace(".", sep)
            else:
                iv = int(val)
                repl = str(iv * 4 + 17)
        except ValueError:
            repl = "999"
        return bullet[: m.start(1)] + repl + bullet[m.end(1) :]
    if lang == "ru":
        return f"{_strip_end_punct(bullet)} (значение изменено на 97 единиц)."
    return f"{_strip_end_punct(bullet)} (recorded at 97 units instead)."


def _corrupt_term_calque(bullet: str, lang: str, idx: int) -> str:
    base = _strip_end_punct(bullet)
    if lang == "ru":
        return f"{base}{_CALQUE_CORRUPT_RU[idx % len(_CALQUE_CORRUPT_RU)]}."
    return f"{base}{_CALQUE_CORRUPT_EN[idx % len(_CALQUE_CORRUPT_EN)]}."


def _corrupt_why_speculation(bullet: str, lang: str, idx: int) -> str:
    base = _strip_end_punct(bullet)
    if lang == "ru":
        return f"{base}{_WHY_SPECULATION_RU[idx % len(_WHY_SPECULATION_RU)]}"
    return f"{base}{_WHY_SPECULATION_EN[idx % len(_WHY_SPECULATION_EN)]}"


def _corrupt_added_reason(bullet: str, lang: str, idx: int) -> str:
    base = _strip_end_punct(bullet)
    if lang == "ru":
        return f"{base}.{_ADDED_REASON_RU[idx % len(_ADDED_REASON_RU)]}"
    return f"{base}.{_ADDED_REASON_EN[idx % len(_ADDED_REASON_EN)]}"


def _corrupt_broken_trunc(bullet: str) -> str:
    cut = max(12, int(len(bullet) * 0.42))
    return bullet[:cut].rstrip(" .,;:-—") + "..."


def _corrupt_broken_raw_key(bullet: str, lang: str) -> str:
    if lang == "ru":
        return f"raw_policy_flag_v2: true; field_err_code=null — {bullet[:28]}"
    return f"raw_policy_flag_v2: true; field_err_code=null — {bullet[:28]}"


def _pick_stratified_unbiased(
    items: list[dict[str, Any]],
    *,
    n_target: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Select `n_target` unbiased pairs balanced across model_tag, fact_type, and section."""
    by_model: dict[str, list[dict[str, Any]]] = {"best_seed": [], "zeroshot": [], "other": []}
    for it in sorted(items, key=lambda x: (x["model_tag"], x["item_id"])):
        mt = it["model_tag"]
        by_model[mt if mt in ("best_seed", "zeroshot") else "other"].append(it)

    half = n_target // 2
    model_quotas = [("best_seed", half), ("zeroshot", n_target - half)]
    if len(by_model["zeroshot"]) == 0:
        model_quotas = [("best_seed", n_target)]
    elif len(by_model["best_seed"]) == 0:
        model_quotas = [("zeroshot", n_target)]

    selected: list[dict[str, Any]] = []
    used_item_keys: set[tuple[str, str, str]] = set()
    used_cards: set[str] = set()

    def _take_from_pool(pool: list[dict[str, Any]], k: int) -> None:
        if k <= 0 or not pool:
            return
        # Group into 9 (fact_type, section) cells for balanced coverage
        cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for ft in ("json_field", "short_text", "long_text"):
            for sec in ("FOR", "AGAINST", "WHY"):
                cells[(ft, sec)] = []
        for it in pool:
            key = (it["fact_type"], it["section"])
            cells.setdefault(key, []).append(it)
        for cell_list in cells.values():
            rng.shuffle(cell_list)

        # Round-robin across cells preferring unseen card_ids first, then unseen item keys
        cell_keys = list(cells.keys())
        rng.shuffle(cell_keys)
        taken = 0
        for prefer_new_card in (True, False):
            progressed = True
            while taken < k and progressed:
                progressed = False
                for ck in cell_keys:
                    if taken >= k:
                        break
                    clist = cells[ck]
                    while clist:
                        cand = clist.pop()
                        ikey = (cand["card_id"], cand["section"], cand["fact_id"])
                        if ikey in used_item_keys:
                            continue
                        if prefer_new_card and cand["card_id"] in used_cards:
                            # Keep for second pass
                            continue
                        used_item_keys.add(ikey)
                        used_cards.add(cand["card_id"])
                        selected.append(cand)
                        taken += 1
                        progressed = True
                        break
            if taken < k and prefer_new_card:
                # Re-populate cells for second pass allowing same card_id with distinct (section, fact_id)
                for ck in cells:
                    cells[ck] = []
                for it in pool:
                    ikey = (it["card_id"], it["section"], it["fact_id"])
                    if ikey not in used_item_keys:
                        cells.setdefault((it["fact_type"], it["section"]), []).append(it)
                for cl in cells.values():
                    rng.shuffle(cl)

    for mt, q in model_quotas:
        _take_from_pool(by_model[mt], q)

    # Top up from any remaining pool if one model had fewer than half
    if len(selected) < n_target:
        all_rem = [
            it
            for it in items
            if (it["card_id"], it["section"], it["fact_id"]) not in used_item_keys
        ]
        rng.shuffle(all_rem)
        for cand in all_rem:
            if len(selected) >= n_target:
                break
            ikey = (cand["card_id"], cand["section"], cand["fact_id"])
            if ikey in used_item_keys:
                continue
            used_item_keys.add(ikey)
            selected.append(cand)

    if len(selected) < n_target:
        raise ValueError(
            f"Not enough unique auditable bullets to sample {n_target} unbiased pairs (got {len(selected)})"
        )
    return selected[:n_target]


def _build_stress_pairs_for_lang(
    remaining_items: list[dict[str, Any]],
    *,
    lang: str,
    n_stress: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build `n_stress` (default 30) deterministic defect stress pairs per language."""
    if len(remaining_items) < n_stress:
        raise ValueError(
            f"Not enough remaining unique items in lang={lang!r} for {n_stress} stress pairs "
            f"(available={len(remaining_items)})"
        )

    # Exact default stress mix for 30 pairs: 12 changed (4+4+4), 12 added (7 WHY + 5 FOR/AG), 6 broken (3+3)
    if n_stress == 30:
        plan = [
            ("why_causal_speculation", "added", 7),
            ("added_reason", "added", 5),
            ("number_swap", "changed", 4),
            ("sign_flip", "changed", 4),
            ("term_calque", "changed", 4),
            ("truncated_bullet", "broken", 3),
            ("raw_field_copy", "broken", 3),
        ]
    else:
        n_why = max(1, round(n_stress * 0.25))
        n_add = max(1, round(n_stress * 0.15))
        n_chg = max(1, round(n_stress * 0.40))
        n_brk = max(0, n_stress - (n_why + n_add + n_chg))
        plan = [
            ("why_causal_speculation", "added", n_why),
            ("added_reason", "added", n_add),
            ("sign_flip", "changed", n_chg // 2),
            ("number_swap", "changed", n_chg - n_chg // 2),
            ("truncated_bullet", "broken", n_brk),
        ]

    pool = list(remaining_items)
    rng.shuffle(pool)
    used_keys: set[tuple[str, str, str]] = set()
    used_cards: set[str] = set()
    stress_rows: list[dict[str, Any]] = []

    def _pop_matching(pred: Any) -> dict[str, Any]:
        for prefer_new_card in (True, False):
            for idx, cand in enumerate(pool):
                ikey = (cand["card_id"], cand["section"], cand["fact_id"])
                if ikey in used_keys:
                    continue
                if prefer_new_card and cand["card_id"] in used_cards:
                    continue
                if pred(cand):
                    used_keys.add(ikey)
                    used_cards.add(cand["card_id"])
                    pool.pop(idx)
                    return cand
        # Fallback: take any remaining unused item
        for idx, cand in enumerate(pool):
            ikey = (cand["card_id"], cand["section"], cand["fact_id"])
            if ikey not in used_keys:
                used_keys.add(ikey)
                used_cards.add(cand["card_id"])
                pool.pop(idx)
                return cand
        raise RuntimeError(f"Exhausted stress candidate pool for lang={lang!r}")

    for kind, expected_cls, count in plan:
        for k_idx in range(count):
            if kind == "why_causal_speculation":
                base = _pop_matching(lambda x: x["section"] == "WHY")
                corrupted = _corrupt_why_speculation(base["generated_bullet"], lang, k_idx)
            elif kind == "added_reason":
                base = _pop_matching(lambda x: x["section"] in ("FOR", "AGAINST"))
                corrupted = _corrupt_added_reason(base["generated_bullet"], lang, k_idx)
            elif kind == "number_swap":
                base = _pop_matching(lambda x: _NUM_FIND_RE.search(x["generated_bullet"]) is not None)
                corrupted = _corrupt_number_swap(base["generated_bullet"], lang)
            elif kind == "sign_flip":
                base = _pop_matching(lambda x: x["section"] in ("FOR", "AGAINST"))
                corrupted = _corrupt_sign_flip(base["generated_bullet"], lang)
            elif kind == "term_calque":
                base = _pop_matching(lambda x: x["fact_type"] == "json_field")
                corrupted = _corrupt_term_calque(base["generated_bullet"], lang, k_idx)
            elif kind == "truncated_bullet":
                base = _pop_matching(lambda x: len(x["generated_bullet"]) >= 30)
                corrupted = _corrupt_broken_trunc(base["generated_bullet"])
            else:
                base = _pop_matching(lambda x: True)
                corrupted = _corrupt_broken_raw_key(base["generated_bullet"], lang)

            entry = dict(base)
            entry["original_bullet"] = base["generated_bullet"]
            entry["generated_bullet"] = corrupted
            entry["is_stress"] = True
            entry["stress_kind"] = kind
            entry["expected_defect_class"] = expected_cls
            stress_rows.append(entry)

    return stress_rows


def export_human_calibration_set(
    *,
    best_seed_jsonl: Path,
    zeroshot_jsonl: Path,
    out_dir: Path,
    seed: int = E4_CALIB_SEED,
    unbiased_per_lang: int = UNBIASED_PER_LANG,
    stress_per_lang: int = STRESS_PER_LANG,
) -> dict[str, Any]:
    """Build strictly blind `human_calib_blind.csv` (90 EN + 90 RU) + `human_calib_key_PRIVATE.jsonl`."""
    _assert_no_quarantined_test_files(best_seed_jsonl.parent)
    _assert_no_quarantined_test_files(zeroshot_jsonl.parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_rows = read_jsonl(best_seed_jsonl)
    zs_rows = read_jsonl(zeroshot_jsonl)

    all_items_by_lang: dict[str, list[dict[str, Any]]] = {lg: [] for lg in CALIB_LANGS}
    for row in best_rows:
        lg = str(row.get("lang") or "")
        if lg in all_items_by_lang:
            for it in extract_auditable_items_from_row(row, default_model_tag="best_seed"):
                if it["source_span"] != "<MISSING_FACT_SPAN>":
                    all_items_by_lang[lg].append(it)
    for row in zs_rows:
        lg = str(row.get("lang") or "")
        if lg in all_items_by_lang:
            for it in extract_auditable_items_from_row(row, default_model_tag="zeroshot"):
                if it["source_span"] != "<MISSING_FACT_SPAN>":
                    all_items_by_lang[lg].append(it)

    combined_records: list[dict[str, Any]] = []
    for lang_idx, lg in enumerate(CALIB_LANGS):
        rng = random.Random(seed + lang_idx * 101)
        lang_items = all_items_by_lang[lg]
        unbiased = _pick_stratified_unbiased(lang_items, n_target=unbiased_per_lang, rng=rng)
        used_keys = {(x["card_id"], x["section"], x["fact_id"]) for x in unbiased}
        for u in unbiased:
            rec = dict(u)
            rec["is_stress"] = False
            rec["stress_kind"] = "none"
            rec["expected_defect_class"] = None
            combined_records.append(rec)

        remaining = [
            x for x in lang_items if (x["card_id"], x["section"], x["fact_id"]) not in used_keys
        ]
        # Deduplicate remaining by (card_id, section, fact_id) keeping one deterministic entry
        dedup_rem: dict[tuple[str, str, str], dict[str, Any]] = {}
        for x in sorted(remaining, key=lambda r: (r["model_tag"], r["item_id"])):
            k = (x["card_id"], x["section"], x["fact_id"])
            if k not in dedup_rem:
                dedup_rem[k] = x
        stress = _build_stress_pairs_for_lang(
            list(dedup_rem.values()),
            lang=lg,
            n_stress=stress_per_lang,
            rng=rng,
        )
        combined_records.extend(stress)

    # Shuffle globally and assign opaque sequential blind IDs (`CAL_001` .. `CAL_180`)
    rng_global = random.Random(seed + 9999)
    rng_global.shuffle(combined_records)

    blind_csv_path = out_dir / "human_calib_blind.csv"
    key_jsonl_path = out_dir / "human_calib_key_PRIVATE.jsonl"
    private_rows: list[dict[str, Any]] = []

    with blind_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(BLIND_CSV_COLUMNS))
        writer.writeheader()
        for idx, rec in enumerate(combined_records, start=1):
            pair_id = f"CAL_{idx:03d}"
            writer.writerow(
                {
                    "pair_id": pair_id,
                    "lang": rec["lang"],
                    "section": rec["section"],
                    "decision": rec["decision"],
                    "runner_up": rec["runner_up"],
                    "source_span": rec["source_span"],
                    "generated_bullet": rec["generated_bullet"],
                    "human_label": "",
                    "notes": "",
                }
            )
            private_rows.append(
                {
                    "pair_id": pair_id,
                    "lang": rec["lang"],
                    "section": rec["section"],
                    "card_id": rec["card_id"],
                    "fact_id": rec["fact_id"],
                    "model_tag": rec["model_tag"],
                    "domain": rec["domain"],
                    "format": rec["format"],
                    "fact_type": rec["fact_type"],
                    "decision": rec["decision"],
                    "runner_up": rec["runner_up"],
                    "measured_direction": rec.get("measured_direction", ""),
                    "is_stress": bool(rec["is_stress"]),
                    "stress_kind": rec["stress_kind"],
                    "expected_defect_class": rec["expected_defect_class"],
                    "source_span": rec["source_span"],
                    "generated_bullet": rec["generated_bullet"],
                }
            )

    write_jsonl(key_jsonl_path, private_rows)
    blank_sha = sha256_file(blind_csv_path)

    meta = {
        "stage": "E4-J0_export",
        "seed": seed,
        "total_pairs": len(private_rows),
        "blind_csv": str(blind_csv_path),
        "blind_csv_blank_sha256": blank_sha,
        "private_key_jsonl": str(key_jsonl_path),
        "per_lang": {
            lg: {
                "total": sum(1 for r in private_rows if r["lang"] == lg),
                "unbiased": sum(1 for r in private_rows if r["lang"] == lg and not r["is_stress"]),
                "stress": sum(1 for r in private_rows if r["lang"] == lg and r["is_stress"]),
                "by_model_unbiased": dict(
                    Counter(r["model_tag"] for r in private_rows if r["lang"] == lg and not r["is_stress"])
                ),
                "by_fact_type_unbiased": dict(
                    Counter(r["fact_type"] for r in private_rows if r["lang"] == lg and not r["is_stress"])
                ),
                "by_section_unbiased": dict(
                    Counter(r["section"] for r in private_rows if r["lang"] == lg and not r["is_stress"])
                ),
                "by_stress_kind": dict(
                    Counter(r["stress_kind"] for r in private_rows if r["lang"] == lg and r["is_stress"])
                ),
            }
            for lg in CALIB_LANGS
        },
    }
    (out_dir / "human_calib_export_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export blind 180-pair (90 EN + 90 RU) calibration CSV for Author E4-J0 annotation."
    )
    parser.add_argument("--best-seed-jsonl", type=Path, required=True)
    parser.add_argument("--zeroshot-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=E4_CALIB_SEED)
    parser.add_argument("--unbiased-per-lang", type=int, default=UNBIASED_PER_LANG)
    parser.add_argument("--stress-per-lang", type=int, default=STRESS_PER_LANG)
    args = parser.parse_args()

    meta = export_human_calibration_set(
        best_seed_jsonl=args.best_seed_jsonl,
        zeroshot_jsonl=args.zeroshot_jsonl,
        out_dir=args.out_dir,
        seed=args.seed,
        unbiased_per_lang=args.unbiased_per_lang,
        stress_per_lang=args.stress_per_lang,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
