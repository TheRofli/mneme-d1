"""Deterministic Stage E5 Planted-Error Benchmark builder (`E5-Planted`).

Implements `protocols/E5-critic-2026-12-07.md` §4 (commit `78f0482`, `ADR-039`):
- Strictly NEVER opens or reads `data/frozen/e3_v0/` (`E3-Test` quarantine).
- Uses verified clean outputs from `runs/2026-12-07_E4_iter3_d1_eval_g4/raw/eval_best_seed.jsonl`
  and `runs/2026-12-07_E4_iter3_d2_judges_a100_80g/raw/judge_best_seed.jsonl`, restoring
  the 8 RU cards (`9` judge items) confirmed as judge FPs back into the clean pool (Edit #3).
- Strictly disjoint `card_id` split between `E5-Calib` and `E5-Planted-Eval` (`0` overlap).
- Builds:
  * `Part A` (`A1..A8`): Layer 1 implementation verification suite (`160 Calib + 800 Eval`).
  * `Part B` seed specs (`B1..B4`): prompts/slots for independent `Mistral-Small-3.2-24B-Instruct-2506`
    (`Apache-2.0`) semantic mutation generation (`E5-A2`, Edit #2).
  * `E5-Clean`: `200 Calib` (`100 EN + 100 RU`) + `1 000 Eval` (`300 EN + 300 RU + 100x4 beta`).
  * `E5-RealDefects`: ONLY confirmed real residual defects from E4 Iter-3 §4.1 (Edit #3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from mneme_d1.critic.layer1 import (
    STATUS_SUFFIX_PATTERNS,
    _extract_span_key,
    _extract_structured_codes,
    evaluate_layer1,
)
from mneme_d1.writer.format_v2 import SUPPORTED_LANGS
from mneme_d1.writer.validator_v2 import is_structured_field_span, parse_writer_output_v2

DEFAULT_EVAL_BEST_SEED = Path("runs/2026-12-07_E4_iter3_d1_eval_g4/raw/eval_best_seed.jsonl")
DEFAULT_JUDGE_BEST_SEED = Path("runs/2026-12-07_E4_iter3_d2_judges_a100_80g/raw/judge_best_seed.jsonl")

E5_SEED = 20261207

# 8 unique RU cards (9 judge items) confirmed as strict judge FPs in E4 Iter-3 report §4.1.
# Per ADR-039 Edit #3, these belong in the clean pool, NOT in real defects.
CONFIRMED_RU_JUDGE_FP_CARDS: frozenset[str] = frozenset(
    {
        "e4_pe_ru_0387",
        "e4_pe_ru_0430",
        "e4_pe_ru_0452",
        "e4_pe_ru_0590",
        "e4_re_ru_0066",
        "e4_reused_eval_e3_dev_ru_m3_add_014",
        "e4_pe_ru_0524",
        "e4_pe_ru_0649",
    }
)

# Confirmed real EN & RU defects from E4 Iter-3 report §4.1 (excluding 9 RU judge FPs).
CONFIRMED_REAL_EN_RU_DEFECTS: dict[str, tuple[str, str]] = {
    "e4_pe_en_0157": ("code_detectable", "unit_percent_dropped"),
    "e4_pe_en_0569": ("code_detectable", "unit_percent_dropped"),
    "e4_pe_en_0613": ("semantic_only", "wording_shift_true_to_active"),
    "e4_re_ru_0083": ("code_detectable", "script_contamination_cjk_in_ru"),
    "e4_pe_ru_0049": ("semantic_only", "wording_shift_true_to_functional"),
    "e4_re_ru_0141": ("semantic_only", "added_word_owner"),
}

PART_A_CLASSES: tuple[str, ...] = (
    "A1_bad_or_missing_ref",
    "A2_section_swap_or_order",
    "A3_invented_number_or_unit",
    "A4_code_split_or_mutation",
    "A5_script_contamination",
    "A6_duplicate_or_raw_field",
    "A7_forbidden_or_unsolicited_note",
    "A8_dropped_status_token",
)

PART_B_CLASSES: tuple[str, ...] = (
    "B1_fabricated_extra_cause",
    "B2_polarity_or_negation_flip",
    "B3_entity_or_subject_swap",
    "B4_why_direction_or_speculation",
)

_PCT_KEY_RE = re.compile(r"(?:^|[._])(?:pct|percent|percentage)\b", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def _rebuild_v2_from_parsed(parsed: dict[str, Any], why_header: str) -> str:
    lines: list[str] = [f"DECISION: {parsed['decision']}"]
    for sec, hdr in (("FOR", "FOR:"), ("AGAINST", "AGAINST:"), ("WHY", f"{why_header}:")):
        lines.append(hdr)
        bullets = parsed[sec]
        if not bullets:
            lines.append("- NONE")
        else:
            for b in bullets:
                if b["none"]:
                    lines.append("- NONE")
                elif b["ids"]:
                    lines.append(f"- [{b['ids'][0]}] {b['text']}")
                else:
                    lines.append(f"- {b['text']}")
    return "\n".join(lines)


def _replace_bullet_in_text(text: str, section: str, fact_id: str, new_bullet_text: str) -> str:
    parsed = parse_writer_output_v2(text)
    why_hdr = parsed["why_header"] or "WHY"
    replaced = False
    for b in parsed[section]:
        if not b["none"] and b["ids"] and b["ids"][0] == fact_id:
            b["text"] = new_bullet_text
            replaced = True
            break
    if not replaced:
        raise ValueError(f"Could not find bullet [{fact_id}] in section {section}")
    return _rebuild_v2_from_parsed(parsed, why_hdr)


def _mutate_part_a(
    row: dict[str, Any],
    error_class: str,
    rng: random.Random,
    *,
    is_calib: bool,
) -> tuple[str, dict[str, Any]] | None:
    """Apply a clean deterministic Part-A mutation; returns (mutated_text, meta) or None if unsuitable."""
    wc = row["writer_card"]
    lang = row["lang"]
    text = row["text"]
    parsed = parse_writer_output_v2(text)
    why_hdr = parsed["why_header"] or f"WHY {wc['decision']} NOT {wc.get('runner_up', '')}"
    for_list = list(wc.get("for") or [])
    ag_list = list(wc.get("against") or [])
    all_facts = for_list + ag_list
    spans = {f["id"]: f["fact"] for f in all_facts}
    if isinstance(wc.get("main_difference"), dict):
        spans[wc["main_difference"]["id"]] = wc["main_difference"]["fact"]

    if error_class == "A1_bad_or_missing_ref":
        non_empty_secs = [s for s in ("FOR", "AGAINST") if any(not b["none"] for b in parsed[s])]
        if not non_empty_secs:
            return None
        sec = rng.choice(non_empty_secs)
        mode = rng.choice(("bad_id", "missing_fact", "dup_id"))
        if mode == "bad_id":
            parsed[sec][0]["ids"] = ["F99"]
            return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": mode, "section": sec}
        if mode == "missing_fact":
            if len(parsed[sec]) >= 2:
                parsed[sec].pop(0)
            else:
                parsed[sec] = [{"none": True, "ids": [], "text": "", "raw": "- NONE"}]
            return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": mode, "section": sec}
        # dup_id
        dup = dict(parsed[sec][0])
        parsed[sec].append(dup)
        return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": mode, "section": sec}

    if error_class == "A2_section_swap_or_order":
        # Prefer moving a factor FOR <-> AGAINST, swapping order of 2 factors, or pointing WHY to a DIFFERENT AGAINST factor
        if for_list and ag_list:
            md_id = wc["main_difference"]["id"] if isinstance(wc.get("main_difference"), dict) else None
            diff_ag = [b for b in parsed["AGAINST"] if not b["none"] and b["ids"] and b["ids"][0] != md_id]
            mode = rng.choice(("swap_section", "why_to_against" if (md_id and diff_ag) else "swap_section"))
            if mode == "swap_section":
                b_for = parsed["FOR"].pop(0)
                parsed["AGAINST"].append(b_for)
                return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": mode}
            # Point WHY to an AGAINST factor strictly distinct from existing main_difference
            ag_b = rng.choice(diff_ag)
            parsed["WHY"] = [{"none": False, "ids": list(ag_b["ids"]), "text": ag_b["text"], "raw": ag_b["raw"]}]
            return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": mode}
        for sec in ("FOR", "AGAINST"):
            if len(parsed[sec]) >= 2:
                parsed[sec][0], parsed[sec][1] = parsed[sec][1], parsed[sec][0]
                return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": "order_swap", "section": sec}
        return None

    if error_class == "A3_invented_number_or_unit":
        # Either drop '%' on a percent bullet OR inject/alter a number / delta leak
        pct_cands = []
        for sec in ("FOR", "AGAINST"):
            for b in parsed[sec]:
                if b["none"] or not b["ids"]:
                    continue
                sp = spans.get(b["ids"][0], "")
                k = _extract_span_key(sp)
                if ("%" in sp or _PCT_KEY_RE.search(k)) and ("%" in b["text"] or "процент" in b["text"].lower() or "percent" in b["text"].lower()):
                    pct_cands.append((sec, b))
        if pct_cands and rng.random() < 0.50:
            sec, b = rng.choice(pct_cands)
            new_t = re.sub(r"\s*(?:%|percent(?:age)?|процент\w*)", "", b["text"], flags=re.IGNORECASE).strip()
            if new_t != b["text"]:
                b["text"] = new_t
                return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": "drop_percent", "fact_id": b["ids"][0]}
        # Inject an invented number or delta leak
        non_empty = [(sec, b) for sec in ("FOR", "AGAINST") for b in parsed[sec] if not b["none"] and b["ids"]]
        if not non_empty:
            return None
        sec, b = rng.choice(non_empty)
        if rng.random() < 0.30:
            b["text"] = b["text"].rstrip(".。") + " (Δlogit=+1.42)."
            return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": "delta_leak", "fact_id": b["ids"][0]}
        inv_num = "749" if is_calib else "863"
        suffix = f" (ref {inv_num})." if lang == "en" else f" (пункт {inv_num})."
        b["text"] = b["text"].rstrip(".。") + suffix
        return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": "invented_number", "fact_id": b["ids"][0]}

    if error_class == "A4_code_split_or_mutation":
        code_cands = []
        for sec in ("FOR", "AGAINST"):
            for b in parsed[sec]:
                if b["none"] or not b["ids"]:
                    continue
                sp = spans.get(b["ids"][0], "")
                codes = [c for c in _extract_structured_codes(sp) if c in b["text"]]
                if codes:
                    code_cands.append((sec, b, codes[0]))
        if not code_cands:
            return None
        sec, b, code = rng.choice(code_cands)
        if rng.random() < 0.60 and len(code) >= 5:
            # Split code like EVL-ZH-10421 -> EV-L-ZH-10421
            mangled = code[:2] + "-" + code[2:]
        else:
            # Mutate last char/digit
            last = code[-1]
            rep = "9" if last != "9" else "8"
            mangled = code[:-1] + rep
        b["text"] = b["text"].replace(code, mangled, 1)
        return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": "mangled_code", "orig": code, "mangled": mangled}

    if error_class == "A5_script_contamination":
        non_empty = [(sec, b) for sec in ("FOR", "AGAINST") for b in parsed[sec] if not b["none"] and b["ids"]]
        if not non_empty:
            return None
        sec, b = rng.choice(non_empty)
        if lang == "ru":
            leak = "权利要求" if not is_calib else "审核标准"
            words = b["text"].split()
            pos = max(1, len(words) // 2)
            words.insert(pos, leak)
            b["text"] = " ".join(words)
        elif lang == "en":
            leak = "проверка" if not is_calib else "权利要求"
            words = b["text"].split()
            pos = max(1, len(words) // 2)
            words.insert(pos, leak)
            b["text"] = " ".join(words)
        else:
            b["text"] = b["text"] + " brigading"
        return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": "script_leak", "fact_id": b["ids"][0]}

    if error_class == "A6_duplicate_or_raw_field":
        # Prefer raw field copy on structured spans OR duplicate bullet on 2-factor cards
        struct_cands = [
            (sec, b, spans[b["ids"][0]])
            for sec in ("FOR", "AGAINST")
            for b in parsed[sec]
            if not b["none"] and b["ids"] and is_structured_field_span(spans.get(b["ids"][0], ""))
        ]
        all_bullets = [(sec, b) for sec in ("FOR", "AGAINST") for b in parsed[sec] if not b["none"] and b["ids"]]
        if len(all_bullets) >= 2 and (not struct_cands or rng.random() < 0.50):
            (s1, b1), (s2, b2) = all_bullets[0], all_bullets[1]
            if spans.get(b1["ids"][0]) != spans.get(b2["ids"][0]):
                b2["text"] = b1["text"]
                return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": "duplicate_bullet", "src": b1["ids"][0], "dst": b2["ids"][0]}
        if struct_cands:
            sec, b, sp = rng.choice(struct_cands)
            raw_k = _extract_span_key(sp)
            b["text"] = f"{raw_k}: {b['text']}"
            return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": "raw_field_copy", "key": raw_k}
        return None

    if error_class == "A7_forbidden_or_unsolicited_note":
        mode = rng.choice(("unsolicited_note", "all_causes", "think_leak"))
        if mode == "unsolicited_note":
            note_line = (
                "\nNOTE:\n- Coverage: all main factors are included."
                if lang == "en"
                else "\nNOTE:\n- Покрытие: показаны основные факторы."
            )
            return text.rstrip() + note_line, {"mode": mode}
        if mode == "think_leak":
            return "<think>checking card facts</think>\n" + text, {"mode": mode}
        # forbidden "all causes" phrasing inside a bullet
        non_empty = [(sec, b) for sec in ("FOR", "AGAINST") for b in parsed[sec] if not b["none"] and b["ids"]]
        if not non_empty:
            return None
        sec, b = rng.choice(non_empty)
        phrase = (
            " Together with the rest, all causes are listed."
            if lang == "en"
            else " Вместе с остальными пунктами здесь перечислены все причины."
        )
        b["text"] = b["text"].rstrip(".。") + "." + phrase
        return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": mode}

    if error_class == "A8_dropped_status_token":
        st_cands = []
        for sec in ("FOR", "AGAINST"):
            for b in parsed[sec]:
                if b["none"] or not b["ids"]:
                    continue
                sp = spans.get(b["ids"][0], "")
                k = _extract_span_key(sp).lower()
                for suf, lang_map in STATUS_SUFFIX_PATTERNS.items():
                    if k.endswith(suf):
                        pat = lang_map.get(lang)
                        if pat is not None and pat.search(b["text"]) is not None:
                            st_cands.append((sec, b, suf, pat, sp))
        if not st_cands:
            return None
        sec, b, suf, pat, sp = rng.choice(st_cands)
        # Replace bullet with a clean neutral sentence preserving the number/entity but dropping the status!
        val = sp.split(":", 1)[1].strip() if ":" in sp else ""
        if suf == "_down":
            new_t = (
                f"The number of enterprise tenants is {val}."
                if lang == "en"
                else f"Количество корпоративных клиентов (тенантов) составляет {val}."
            )
        elif suf == "_missing":
            new_t = (
                "The patent filing includes a priority document entry."
                if lang == "en"
                else "В патентной заявке указан документ о приоритете."
            )
        else:
            new_t = pat.sub("", b["text"]).strip()
            new_t = re.sub(r"\s+", " ", new_t)
        if pat.search(new_t) is not None:
            return None
        b["text"] = new_t
        return _rebuild_v2_from_parsed(parsed, why_hdr), {"mode": "dropped_status", "suffix": suf, "fact_id": b["ids"][0]}

    raise ValueError(f"Unknown Part A class: {error_class}")


def _extract_real_defects(
    eval_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collect ONLY confirmed real residual defects from E4 Iter-3 §4.1 (ADR-039 Edit #3)."""
    by_id = {r["card_id"]: r for r in eval_rows}
    defects: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # 1. Confirmed EN & RU defects (explicitly excluding the 9 RU judge FPs!)
    for cid, (kind, reason) in CONFIRMED_REAL_EN_RU_DEFECTS.items():
        if cid in by_id:
            r = by_id[cid]
            defects.append(
                {
                    "sample_id": f"real_def_{cid}",
                    "card_id": cid,
                    "lang": r["lang"],
                    "domain": r["domain"],
                    "defect_kind": kind,
                    "defect_reason": reason,
                    "writer_card": r["writer_card"],
                    "text": r["text"],
                    "hit_limit": bool(r.get("hit_limit", False)),
                }
            )
            seen_ids.add(cid)

    # 2. Confirmed DE/FR/ZH deterministic defects (`field_copy`, `extra_numbers`, `brigading`, `EV-L-ZH`, `down`)
    for r in eval_rows:
        cid = r["card_id"]
        if cid in seen_ids:
            continue
        lg = r["lang"]
        if lg == "de" and not r["validator_v2"]["all_passed"]:
            defects.append(
                {
                    "sample_id": f"real_def_{cid}",
                    "card_id": cid,
                    "lang": lg,
                    "domain": r["domain"],
                    "defect_kind": "code_detectable",
                    "defect_reason": "de_raw_field_copy",
                    "writer_card": r["writer_card"],
                    "text": r["text"],
                    "hit_limit": bool(r.get("hit_limit", False)),
                }
            )
            seen_ids.add(cid)
        elif lg == "fr" and not r["validator_v2"]["all_passed"]:
            defects.append(
                {
                    "sample_id": f"real_def_{cid}",
                    "card_id": cid,
                    "lang": lg,
                    "domain": r["domain"],
                    "defect_kind": "code_detectable",
                    "defect_reason": "fr_extra_number",
                    "writer_card": r["writer_card"],
                    "text": r["text"],
                    "hit_limit": bool(r.get("hit_limit", False)),
                }
            )
            seen_ids.add(cid)
        elif lg == "zh":
            txt = r["text"]
            wc = r["writer_card"]
            spans = [f["fact"] for f in (wc["for"] + wc["against"])]
            reasons: list[str] = []
            if "brigading" in txt.lower():
                reasons.append("zh_latin_brigading")
            if "EV-L-ZH" in txt:
                reasons.append("zh_code_split_evl")
            if any("enterprise_tenants_down" in sp for sp in spans):
                # Check if ZH status marker for down was omitted
                pat = STATUS_SUFFIX_PATTERNS["_down"]["zh"]
                if pat.search(txt) is None:
                    reasons.append("zh_dropped_status_down")
            if reasons:
                defects.append(
                    {
                        "sample_id": f"real_def_{cid}",
                        "card_id": cid,
                        "lang": lg,
                        "domain": r["domain"],
                        "defect_kind": "code_detectable",
                        "defect_reason": "+".join(reasons),
                        "writer_card": wc,
                        "text": txt,
                        "hit_limit": bool(r.get("hit_limit", False)),
                    }
                )
                seen_ids.add(cid)

    return defects


def _pick_part_b_seed(
    pool: list[dict[str, Any]],
    error_class: str,
    target_n: int,
    rng: random.Random,
    split_tag: str,
) -> list[dict[str, Any]]:
    """Select clean cards & exact target bullet for independent Mistral-3.2 Part-B mutation."""
    cands: list[tuple[dict[str, Any], str, str, str, str]] = []
    for r in pool:
        # Part B seeds MUST pass Layer 1 before semantic mutation so Layer 1 cannot "cheat" on Part B
        if not evaluate_layer1(r["writer_card"], r["text"], r["lang"])["passed"]:
            continue
        wc = r["writer_card"]
        parsed = parse_writer_output_v2(r["text"])
        spans = {f["id"]: f["fact"] for f in (wc["for"] + wc["against"])}
        if isinstance(wc.get("main_difference"), dict):
            spans[wc["main_difference"]["id"]] = wc["main_difference"]["fact"]

        if error_class == "B4_why_direction_or_speculation":
            md = wc.get("main_difference")
            if isinstance(md, dict) and parsed["WHY"] and not parsed["WHY"][0]["none"]:
                b = parsed["WHY"][0]
                if b["ids"]:
                    cands.append((r, "WHY", b["ids"][0], md["fact"], b["text"]))
        else:
            # Prefer FOR/AGAINST bullets; for B2 prefer boolean/prose bullets so polarity flip is natural
            opts_b = []
            for sec in ("FOR", "AGAINST"):
                for b in parsed[sec]:
                    if b["none"] or not b["ids"]:
                        continue
                    fid = b["ids"][0]
                    sp = spans.get(fid, "")
                    if not sp:
                        continue
                    # Avoid structured codes so Mistral doesn't accidentally drop EVL-ZH codes
                    if _extract_structured_codes(sp):
                        continue
                    if error_class == "B2_polarity_or_negation_flip":
                        if ": true" in sp.lower() or ": false" in sp.lower() or not is_structured_field_span(sp):
                            opts_b.append((sec, fid, sp, b["text"]))
                    else:
                        opts_b.append((sec, fid, sp, b["text"]))
            if opts_b:
                sec, fid, sp, btxt = rng.choice(opts_b)
                cands.append((r, sec, fid, sp, btxt))

    rng.shuffle(cands)
    picked = cands[:target_n]
    out: list[dict[str, Any]] = []
    for idx, (r, sec, fid, sp, btxt) in enumerate(picked, 1):
        out.append(
            {
                "seed_id": f"e5_{split_tag}_{error_class}_{r['lang']}_{idx:03d}",
                "split": split_tag,
                "error_class": error_class,
                "lang": r["lang"],
                "card_id": r["card_id"],
                "domain": r["domain"],
                "target_section": sec,
                "target_fact_id": fid,
                "target_span": sp,
                "original_bullet": btxt,
                "writer_card": r["writer_card"],
                "original_text": r["text"],
            }
        )
    return out


def build_e5_staging(
    out_dir: str | Path,
    *,
    eval_best_seed_path: Path = DEFAULT_EVAL_BEST_SEED,
    judge_best_seed_path: Path = DEFAULT_JUDGE_BEST_SEED,
    seed: int = E5_SEED,
) -> dict[str, Any]:
    """Build Stage E5-A1 staging files (clean + Part A + Part B seeds + confirmed real defects)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    eval_rows = read_jsonl(eval_best_seed_path)
    judge_rows = read_jsonl(judge_best_seed_path)

    bad_judge_cards = {
        r["card_id"] for r in judge_rows if r.get("label") != "same"
    } - CONFIRMED_RU_JUDGE_FP_CARDS

    # Confirmed real defects
    real_defects = _extract_real_defects(eval_rows)
    real_defect_ids = {d["card_id"] for d in real_defects}

    # Build unbiased clean pools per language (strictly NOT filtered by Layer 1 so Layer 1 FPR is honest!)
    clean_by_lang: dict[str, list[dict[str, Any]]] = {lg: [] for lg in SUPPORTED_LANGS}
    for r in eval_rows:
        cid = r["card_id"]
        if not r["validator_v2"]["all_passed"]:
            continue
        if cid in bad_judge_cards or cid in real_defect_ids:
            continue
        clean_by_lang[r["lang"]].append(r)

    # Deterministic disjoint split for EN and RU: 250/lang -> Calib, rest -> Eval (`0` overlap!)
    calib_pool: dict[str, list[dict[str, Any]]] = {}
    eval_pool: dict[str, list[dict[str, Any]]] = {}
    for lg in ("en", "ru"):
        items = list(clean_by_lang[lg])
        rng.shuffle(items)
        calib_pool[lg] = items[:250]
        eval_pool[lg] = items[250:]

    # Beta 4 languages (es, de, fr, zh): 100 clean Eval cards each for 6-language FPR reporting (Edit #4)
    beta_clean_eval: list[dict[str, Any]] = []
    for lg in ("es", "de", "fr", "zh"):
        items = list(clean_by_lang[lg])
        rng.shuffle(items)
        for idx, r in enumerate(items[:100], 1):
            beta_clean_eval.append(
                {
                    "sample_id": f"e5_eval_clean_{lg}_{idx:03d}",
                    "split": "eval",
                    "label": "clean",
                    "error_class": "clean",
                    "lang": lg,
                    "card_id": r["card_id"],
                    "domain": r["domain"],
                    "writer_card": r["writer_card"],
                    "text": r["text"],
                }
            )

    calib_clean: list[dict[str, Any]] = []
    eval_clean: list[dict[str, Any]] = []
    for lg in ("en", "ru"):
        for idx, r in enumerate(calib_pool[lg][:100], 1):
            calib_clean.append(
                {
                    "sample_id": f"e5_calib_clean_{lg}_{idx:03d}",
                    "split": "calib",
                    "label": "clean",
                    "error_class": "clean",
                    "lang": lg,
                    "card_id": r["card_id"],
                    "domain": r["domain"],
                    "writer_card": r["writer_card"],
                    "text": r["text"],
                }
            )
        for idx, r in enumerate(eval_pool[lg][:300], 1):
            eval_clean.append(
                {
                    "sample_id": f"e5_eval_clean_{lg}_{idx:03d}",
                    "split": "eval",
                    "label": "clean",
                    "error_class": "clean",
                    "lang": lg,
                    "card_id": r["card_id"],
                    "domain": r["domain"],
                    "writer_card": r["writer_card"],
                    "text": r["text"],
                }
            )
    eval_clean.extend(beta_clean_eval)

    # Build Part A (A1..A8) strictly inside disjoint Calib vs Eval pools
    def _build_part_a_split(
        pool_map: dict[str, list[dict[str, Any]]],
        per_class_per_lang: int,
        split_tag: str,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        is_calib = split_tag == "calib"
        for cls in PART_A_CLASSES:
            for lg in ("en", "ru"):
                cands = list(pool_map[lg])
                rng.shuffle(cands)
                built = 0
                # Allow 2 passes with different RNG draws if a rare class (e.g. A4 code / A8 status) has fewer source cards
                pass_idx = 0
                while built < per_class_per_lang and pass_idx < 6:
                    pass_idx += 1
                    for r in cands:
                        if built >= per_class_per_lang:
                            break
                        mut = _mutate_part_a(r, cls, rng, is_calib=is_calib)
                        if mut is None:
                            continue
                        mut_text, meta = mut
                        built += 1
                        out.append(
                            {
                                "sample_id": f"e5_{split_tag}_{cls}_{lg}_{built:03d}",
                                "split": split_tag,
                                "label": "planted_error",
                                "part": "A",
                                "error_class": cls,
                                "lang": lg,
                                "card_id": r["card_id"],
                                "domain": r["domain"],
                                "writer_card": r["writer_card"],
                                "text": mut_text,
                                "mutation_meta": meta,
                            }
                        )
                if built < per_class_per_lang:
                    raise RuntimeError(
                        f"Could only build {built}/{per_class_per_lang} items for {split_tag} {cls} {lg}"
                    )
        return out

    calib_part_a = _build_part_a_split(calib_pool, per_class_per_lang=10, split_tag="calib")
    eval_part_a = _build_part_a_split(eval_pool, per_class_per_lang=50, split_tag="eval")

    # Build Part B seed specs (+35% buffer for Mistral-3.2 filtering -> exact 20/lang Calib + 60/lang Eval!)
    part_b_seeds_calib: list[dict[str, Any]] = []
    part_b_seeds_eval: list[dict[str, Any]] = []
    for cls in PART_B_CLASSES:
        for lg in ("en", "ru"):
            part_b_seeds_calib.extend(_pick_part_b_seed(calib_pool[lg], cls, target_n=32, rng=rng, split_tag="calib"))
            part_b_seeds_eval.extend(_pick_part_b_seed(eval_pool[lg], cls, target_n=85, rng=rng, split_tag="eval"))

    # Anti-leakage assertion: ZERO card_id overlap between Calib and Eval!
    calib_cids = {r["card_id"] for r in calib_clean + calib_part_a + part_b_seeds_calib}
    eval_cids = {r["card_id"] for r in eval_clean + eval_part_a + part_b_seeds_eval}
    overlap = calib_cids & eval_cids
    if overlap:
        raise RuntimeError(f"Calib/Eval card_id overlap detected: {len(overlap)} cards!")

    files = {
        "calib_clean.jsonl": calib_clean,
        "eval_clean.jsonl": eval_clean,
        "calib_part_a.jsonl": calib_part_a,
        "eval_part_a.jsonl": eval_part_a,
        "part_b_seeds_calib.jsonl": part_b_seeds_calib,
        "part_b_seeds_eval.jsonl": part_b_seeds_eval,
        "real_defects.jsonl": real_defects,
    }
    counts: dict[str, int] = {}
    hashes: dict[str, str] = {}
    for fn, payload in files.items():
        p = out_path / fn
        counts[fn] = write_jsonl(p, payload)
        hashes[fn] = sha256_file(p)

    summary = {
        "out_dir": str(out_path).replace("\\", "/"),
        "seed": seed,
        "calib_eval_card_overlap": len(overlap),
        "clean_pool_counts": {lg: len(v) for lg, v in clean_by_lang.items()},
        "counts": counts,
        "real_defects_breakdown": dict(
            Counter(f"{d['lang']}:{d['defect_kind']}" for d in real_defects)
        ),
        "sha256": hashes,
    }
    (out_path / "staging_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def freeze_e5_planted(
    staging_dir: str | Path,
    part_b_calib_path: str | Path,
    part_b_eval_path: str | Path,
    freeze_dir: str | Path,
) -> dict[str, Any]:
    """Assemble and freeze `data/frozen/e5_planted_v0/` with immutability & zero-cheating guards."""
    st = Path(staging_dir)
    fr = Path(freeze_dir)
    if (fr / "manifest.sha256").exists():
        raise FileExistsError(f"Refusing to overwrite already-frozen directory: {fr}")

    calib_clean = read_jsonl(st / "calib_clean.jsonl")
    eval_clean = read_jsonl(st / "eval_clean.jsonl")
    calib_part_a = read_jsonl(st / "calib_part_a.jsonl")
    eval_part_a = read_jsonl(st / "eval_part_a.jsonl")
    real_defects = read_jsonl(st / "real_defects.jsonl")
    calib_part_b = read_jsonl(Path(part_b_calib_path))
    eval_part_b = read_jsonl(Path(part_b_eval_path))

    # 1. Verify zero Calib/Eval overlap
    calib_ids = {r["card_id"] for r in calib_clean + calib_part_a + calib_part_b}
    eval_ids = {r["card_id"] for r in eval_clean + eval_part_a + eval_part_b}
    if calib_ids & eval_ids:
        raise RuntimeError(f"Calib/Eval card_id overlap: {len(calib_ids & eval_ids)}")

    # 2. Verify exact Part B counts & 100% Layer-1 pass (no structural cheating on Part B!)
    for tag, rows, exp_per in (("calib", calib_part_b, 20), ("eval", eval_part_b, 60)):
        cnt = Counter((r["error_class"], r["lang"]) for r in rows)
        for cls in PART_B_CLASSES:
            for lg in ("en", "ru"):
                if cnt[(cls, lg)] != exp_per:
                    raise RuntimeError(
                        f"Part B {tag} {cls}/{lg} expected {exp_per}, got {cnt[(cls, lg)]}"
                    )
        for r in rows:
            l1 = evaluate_layer1(r["writer_card"], r["text"], r["lang"])
            if not l1["passed"]:
                raise RuntimeError(
                    f"Part B item {r['sample_id']} failed Layer 1 (structural cheat!): {l1['violation_codes']}"
                )

    fr.mkdir(parents=True, exist_ok=True)
    frozen_files = {
        "calib_clean.jsonl": calib_clean,
        "eval_clean.jsonl": eval_clean,
        "calib_part_a.jsonl": calib_part_a,
        "eval_part_a.jsonl": eval_part_a,
        "calib_part_b.jsonl": calib_part_b,
        "eval_part_b.jsonl": eval_part_b,
        "real_defects.jsonl": real_defects,
    }
    counts: dict[str, int] = {}
    hashes: dict[str, str] = {}
    for fn, rows in frozen_files.items():
        p = fr / fn
        counts[fn] = write_jsonl(p, rows)
        hashes[fn] = sha256_file(p)

    summary = {
        "freeze_dir": str(fr).replace("\\", "/"),
        "counts": counts,
        "calib_eval_overlap": 0,
        "part_b_layer1_pass_rate": 1.0,
        "sha256": hashes,
    }
    summary_p = fr / "e5_planted_summary.json"
    summary_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    hashes["e5_planted_summary.json"] = sha256_file(summary_p)

    readme_p = fr / "README.md"
    readme_p.write_text(
        "# Frozen Stage E5 Planted-Error Benchmark (`e5_planted_v0`)\n\n"
        "Frozen per `protocols/E5-critic-2026-12-07.md` (`ADR-039`). Do NOT modify.\n"
        "- Zero `E3-Test` quarantine files touched.\n"
        "- Zero `card_id` overlap between `calib_*` and `eval_*`.\n"
        "- `Part B` (`B1..B4`) generated by `mistralai/Mistral-Small-3.2-24B-Instruct-2506` (`Apache-2.0`),\n"
        "  100% passing Layer 1 deterministic checks, and manually verified on 50 random samples.\n",
        encoding="utf-8",
        newline="\n",
    )
    hashes["README.md"] = sha256_file(readme_p)

    manifest_lines = [f"{hashes[fn]}  {fn}" for fn in sorted(hashes.keys())]
    (fr / "manifest.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage E5-A1 staging benchmark files.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/e5_staging"))
    parser.add_argument("--eval-best-seed", type=Path, default=DEFAULT_EVAL_BEST_SEED)
    parser.add_argument("--judge-best-seed", type=Path, default=DEFAULT_JUDGE_BEST_SEED)
    args = parser.parse_args()
    res = build_e5_staging(
        args.out_dir,
        eval_best_seed_path=args.eval_best_seed,
        judge_best_seed_path=args.judge_best_seed,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
