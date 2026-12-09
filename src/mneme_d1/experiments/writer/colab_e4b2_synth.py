"""Stage `Э4-B2` H100 `vLLM` pipeline: Teacher (`Qwen3.5-27B`) + 3rd Semantic Filter (`EuroLLM-22B`).

Implements `protocols/E4-writer-lora-2026-12-05.md` §3.3–3.4 (with Клод Edits #1, #2, #3):
- STRICT anti-circularity guard: NEVER allows `openai/gpt-oss-120b` or `Mistral-Small-3.2`
  anywhere in Stage E4-B2 (those are reserved strictly for held-out `E4-Eval`!).
- Pinned HF models (verified in `reports/E0-licenses-2026-12-04.md`):
  * Teacher: `Qwen/Qwen3.5-27B` @ `81a287ca484a5e71148f5beb7f367bb5286d70f9` (`Apache-2.0`)
    Fallback (`--teacher-fallback`): `Qwen/Qwen3-32B` @ `9216db5781bf21249d130ec9da846c4624c16137`
  * 3rd semantic filter: `utter-project/EuroLLM-22B-Instruct-2512` @ `8c6ed5c8d18527d9daed994f645032b86c53f0bb` (`Apache-2.0`)
    Fallback (`--filter-fallback`): `zai-org/GLM-4-32B-0414` @ `077b5c2f5c43bd3239fd605a0600229e8facbd4a`
- Clean H100 memory isolation: runs Teacher (`--stage teacher_gen`) and EuroLLM Filter
  (`--stage eurollm_filter`) in separate Python subprocesses, waiting for VRAM `< 1.0 GiB`
  between stages so 100% of H100 VRAM is guaranteed free before loading the next model.
- Canonical prompt hygiene: teacher receives optional glossary hints / retry feedback ONLY
  during synthesis; final training/val JSONLs ALWAYS store canonical clean
  `build_writer_messages_v2(writer_card, lang)` so LoRA trains on exact production prompts.
- Strict stratified quotas (`--stage select_final`):
  * `raw/e4_train_final.jsonl`: exact `7 200` (`1 200`/lang, `>= 400`/lang real = `>= 2 400`)
  * `raw/e4_val_final.jsonl`: exact `600` (`100`/lang, `>= 40`/lang real = `>= 240`)
  * `raw/teacher_rejected.jsonl`: all rejected drafts with `reject_stage` (`stage1_code` | `stage2_eurollm`)
  * `raw/rejection_stats.json`: overall, Stage 1/2, per-6-lang, and real-vs-procedural stats.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file, write_jsonl
from mneme_d1.experiments.writer.colab_e4a import (
    QUARANTINED_TEST_FILES,
    _assert_no_quarantined_test_files,
    _run_with_stderr_log,
)
from mneme_d1.experiments.pilot_single_process.colab_p7 import (
    _capture,
    _log,
    _query_vram_gib,
    _set_log_file,
    _wait_for_gpu_release,
)
from mneme_d1.writer.format_v2 import (
    LANG_NAMES,
    SUPPORTED_LANGS,
    build_writer_card_v2,
    build_writer_messages_v2,
)
from mneme_d1.writer.validator_v2 import validate_writer_output_v2

# Safe optional import of parallel `glossary.py` (owned by `benchmark-architect`)
try:
    from mneme_d1.writer.glossary import (
        check_glossary_compliance,
        get_glossary_hints_for_card,
    )

    GLOSSARY_AVAILABLE = True
except ImportError:  # Fallback for isolated unit tests before parallel branch merge
    GLOSSARY_AVAILABLE = False

    def get_glossary_hints_for_card(writer_card: dict[str, Any], lang: str) -> list[str]:
        _ = (writer_card, lang)
        return []

    def check_glossary_compliance(
        writer_card: dict[str, Any],
        text: str,
        lang: str,
    ) -> dict[str, Any]:
        _ = (writer_card, text, lang)
        return {"passed": True, "violations": [], "checked_terms": 0}


E4B2_SEED: int = 20261205
DEFAULT_E4B2_BUDGET_LIMIT_S: float = 5400.0  # 80% auto-stop at 4320s (~21 CU on H100)

# Exact pinned Hugging Face models (verified Apache-2.0 / MIT in E0)
TEACHER_PRIMARY_REPO: str = "Qwen/Qwen3.5-27B"
TEACHER_PRIMARY_REV: str = "81a287ca484a5e71148f5beb7f367bb5286d70f9"
TEACHER_FALLBACK_REPO: str = "Qwen/Qwen3-32B"
TEACHER_FALLBACK_REV: str = "9216db5781bf21249d130ec9da846c4624c16137"

FILTER_PRIMARY_REPO: str = "utter-project/EuroLLM-22B-Instruct-2512"
FILTER_PRIMARY_REV: str = "8c6ed5c8d18527d9daed994f645032b86c53f0bb"
FILTER_FALLBACK_REPO: str = "zai-org/GLM-4-32B-0414"
FILTER_FALLBACK_REV: str = "077b5c2f5c43bd3239fd605a0600229e8facbd4a"

PINNED_REVISIONS: dict[str, str] = {
    TEACHER_PRIMARY_REPO: TEACHER_PRIMARY_REV,
    TEACHER_FALLBACK_REPO: TEACHER_FALLBACK_REV,
    FILTER_PRIMARY_REPO: FILTER_PRIMARY_REV,
    FILTER_FALLBACK_REPO: FILTER_FALLBACK_REV,
}

# Eval-only cross-family judges strictly forbidden in Train/Val synthesis (Edit #3)
FORBIDDEN_EVAL_JUDGE_SUBSTRINGS: tuple[str, ...] = (
    "gpt-oss",
    "mistral-small",
    "mistralai/",
)

# Exact protocol §3.1 quotas
E4_TRAIN_PER_LANG: int = 1200
E4_TRAIN_MIN_REAL_PER_LANG: int = 400
E4_VAL_PER_LANG: int = 100
E4_VAL_MIN_REAL_PER_LANG: int = 40

EUROLLM_VALID_ISSUE_TYPES: frozenset[str] = frozenset(
    {"none", "changed", "added", "terminology", "causal_speculation_why", "broken"}
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _assert_not_eval_judge_model(model_id: str, role: str = "model") -> None:
    """Fail fast if any Eval-only judge (`gpt-oss-120b`, `Mistral-Small-3.2`) is configured for Train."""
    low = model_id.strip().lower()
    for bad in FORBIDDEN_EVAL_JUDGE_SUBSTRINGS:
        if bad in low:
            raise RuntimeError(
                f"CIRCULARITY VIOLATION: {role}={model_id!r} matches forbidden E4-Eval judge "
                f"pattern {bad!r}. Eval judges MUST NEVER touch E4-Train/E4-Val synthesis!"
            )


def _is_real_source(row: dict[str, Any]) -> bool:
    sk = str(row.get("source_kind") or "").strip().lower()
    return sk == "real_elephant1" or sk.startswith("real")


def _extract_writer_card(row: dict[str, Any]) -> dict[str, Any]:
    if isinstance(row.get("writer_card"), dict):
        return row["writer_card"]
    if isinstance(row.get("measured_card"), dict):
        return build_writer_card_v2(row["measured_card"])
    raise KeyError(f"Candidate record {row.get('card_id')!r} missing both 'writer_card' and 'measured_card'")


def _normalize_glossary_hints(raw: Any) -> str:
    if not raw:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, dict):
        lines = [f"- {k}: {v}" for k, v in raw.items() if str(v).strip()]
        return "\n".join(lines)
    if isinstance(raw, (list, tuple)):
        lines = []
        for item in raw:
            if isinstance(item, dict):
                src = item.get("term") or item.get("en") or item.get("source") or ""
                tgt = item.get("translation") or item.get("target") or item.get("hint") or ""
                if src and tgt:
                    lines.append(f"- {src} -> {tgt}")
                else:
                    lines.append(f"- {json.dumps(item, ensure_ascii=False)}")
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                lines.append(f"- {item[0]} -> {item[1]}")
            elif str(item).strip():
                lines.append(f"- {str(item).strip()}")
        return "\n".join(lines)
    return str(raw).strip()


def _normalize_glossary_check(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bool):
        return {"passed": raw, "violations": [] if raw else ["glossary_violation"]}
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        ok = bool(raw[0])
        viols = list(raw[1]) if isinstance(raw[1], (list, tuple)) else [str(raw[1])]
        return {"passed": ok, "violations": viols}
    if isinstance(raw, dict):
        passed = True
        for key in ("passed", "ok", "all_passed", "compliant", "glossary_ok"):
            if key in raw:
                passed = bool(raw[key])
                break
        viols: list[Any] = []
        for key in ("violations", "missing", "errors", "issues"):
            if key in raw and raw[key]:
                val = raw[key]
                viols = list(val) if isinstance(val, (list, tuple)) else [val]
                break
        if viols and all(k not in raw for k in ("passed", "ok", "all_passed", "compliant", "glossary_ok")):
            passed = False
        return {"passed": passed, "violations": viols, "raw": raw}
    return {"passed": True, "violations": []}


def build_teacher_messages(
    writer_card: dict[str, Any],
    lang: str,
    *,
    glossary_hints: Any = None,
    retry_feedback: str | None = None,
) -> list[dict[str, str]]:
    """Build teacher synthesis prompt (may include glossary hints / retry feedback; NOT saved to train JSONL)."""
    msgs = copy.deepcopy(build_writer_messages_v2(writer_card, lang))
    hints_block = _normalize_glossary_hints(glossary_hints)
    user_txt = msgs[1]["content"]

    # Teacher-only Edit #1 & literal-fidelity guardrails (NEVER saved to canonical training/val JSONL)
    why_guard = (
        "\n\nStrict WHY & literal-fidelity rules (for this draft):\n"
        "- In WHY <decision> NOT <runner_up>, write ONLY a concise factual paraphrase of main_difference.fact "
        "plus the measured direction (shifted toward <decision> or weakened <runner_up>). NEVER explain why "
        "the model reacted that way, NEVER cite policy/risk/intent, and NEVER use causal conjunctions "
        "('because', 'since', 'as', 'поскольку', 'так как', 'потому что', 'porque', 'weil', 'parce que', '因为').\n"
        "- When translating JSON key-value facts, stay strictly literal to the key and value: NEVER invent extra "
        "qualifiers, status words, or explanations absent from the source (e.g. do not add 'and ready', "
        "'operational/active', 'accredited', 'without a sensitivity warning', 'revenue', or 'complaints' unless "
        "explicitly written in the source fact).\n"
        "- Copy every alphanumeric code or record ID character-for-character without inserting or removing hyphens."
    )
    marker = "\n\nCard:\n"
    if marker in user_txt:
        user_txt = user_txt.replace(marker, why_guard + marker, 1)
    else:
        user_txt = user_txt + why_guard

    if hints_block:
        lang_name = LANG_NAMES[lang]
        guide = (
            f"\n\nDomain terminology guide for {lang_name} "
            f"(use these exact natural {lang_name} terms when translating matching fields/concepts; "
            f"never copy raw snake_case keys):\n{hints_block}"
        )
        if marker in user_txt:
            user_txt = user_txt.replace(marker, guide + marker, 1)
        else:
            user_txt = user_txt + guide

    if retry_feedback and retry_feedback.strip():
        fb = (
            "\n\nCorrection notice (previous draft was rejected):\n"
            f"- {retry_feedback.strip()}\n"
            "Fix every issue strictly. Use ONLY the facts in the Card; do NOT add causal "
            "explanations in WHY <decision> NOT <runner_up> beyond the fact paraphrase and measured direction."
        )
        out_marker = "\n\nOutput:"
        if out_marker in user_txt:
            user_txt = user_txt.replace(out_marker, fb + out_marker, 1)
        else:
            user_txt = user_txt + fb

    msgs[1]["content"] = user_txt
    return msgs


def validate_stage1_candidate(
    writer_card: dict[str, Any],
    output_text: str,
    lang: str,
    *,
    hit_limit: bool = False,
) -> dict[str, Any]:
    """Run deterministic Stage 1 gate (`validate_writer_output_v2` + `check_glossary_compliance`)."""
    v2 = validate_writer_output_v2(writer_card, output_text, lang, hit_limit=hit_limit)
    g_raw = check_glossary_compliance(writer_card, output_text, lang)
    g_res = _normalize_glossary_check(g_raw)

    reasons: list[str] = []
    if not v2["format_ok"]:
        reasons.append("format_invalid_or_unparsed_lines")
    if not v2["decision_ok"]:
        reasons.append("decision_mismatch")
    if not v2["refs_valid"]:
        reasons.append("invalid_fact_refs")
    if not v2["all_facts_correct"]:
        reasons.append("wrong_for_against_fact_set")
    if not v2["why_ok"]:
        reasons.append("wrong_why_fact_or_none")
    if not v2["lang_ok_all"]:
        reasons.append(f"wrong_language_script({lang})")
    if v2["extra_numbers"]:
        reasons.append("extra_invented_number")
    if v2["field_copied_n"] > 0:
        reasons.append(f"raw_field_key_copied({v2['field_copied_n']})")
    if v2["thinking_leak"]:
        reasons.append("thinking_tag_leak")
    if v2["delta_leak"]:
        reasons.append("delta_number_leak")
    if v2["forbidden_all_causes"]:
        reasons.append("forbidden_all_causes_phrase")
    if v2["has_unsolicited_note"]:
        reasons.append("unsolicited_note_section")
    if v2["hit_limit"]:
        reasons.append("hit_max_tokens_limit")
    if not g_res["passed"]:
        reasons.append(f"glossary_violation({g_res['violations'][:3]})")

    passed = bool(v2["all_passed"]) and bool(g_res["passed"])
    return {
        "passed": passed,
        "validator_v2": v2,
        "glossary": g_res,
        "reason": "; ".join(reasons) if reasons else "ok",
    }


EUROLLM_FILTER_SYSTEM: str = (
    "You are a strict multilingual faithfulness auditor for automated decision explanations. "
    "Compare EVERY bullet in FOR, AGAINST, and WHY <decision> NOT <runner_up> against its exact "
    "source fact span in the JSON Card. Respond ONLY with a single compact JSON object."
)


def build_eurollm_filter_messages(
    writer_card: dict[str, Any],
    output_text: str,
    lang: str,
) -> list[dict[str, str]]:
    """Build Stage 2 semantic filter prompt for `utter-project/EuroLLM-22B-Instruct-2512` (Edit #3)."""
    lang_name = LANG_NAMES.get(lang, lang)
    user_content = (
        f"Audit this {lang_name} ({lang}) explanation against the JSON Card.\n\n"
        "Strict REJECT criteria (reject if ANY single bullet violates ANY rule):\n"
        "1. changed: wrong number, flipped boolean/negation, altered condition, wrong entity, or distorted fact meaning.\n"
        "2. terminology: inaccurate, awkward, or literal mistranslation of domain/technical/financial/legal terms (especially JSON fields in Russian or other languages).\n"
        "3. added: any detail, reason, consequence, or policy rule NOT stated in the corresponding source fact span.\n"
        "4. causal_speculation_why: In the WHY <decision> NOT <runner_up> section, the bullet is REQUIRED to paraphrase main_difference.fact AND state main_difference.measured_direction (e.g., 'shifted the choice toward <decision>', 'weakened <runner_up>', 'сдвинул выбор к <decision>', 'ослабил <runner_up>', 'a orienté le choix vers <decision>', 'verschob die Wahl hin zu <decision>', 'desplazó la elección hacia <decision>', '使选择偏向 <decision>'). Stating that measured direction from the Card is ALLOWED and MUST PASS! Reject as causal_speculation_why ONLY if the bullet invents a domain/policy reason explaining WHY the model reacted that way (e.g., 'because internal policy mandates...', 'since this indicates fraud...', 'поскольку регламент требует...') beyond the fact + measured_direction.\n"
        "5. broken: truncated text, garbled grammar, raw snake_case key left untranslated, wrong language, unsolicited NOTE section, or 'all causes' claim.\n\n"
        "Respond with ONLY one JSON object and nothing else:\n"
        '{"verdict": "PASS" | "REJECT", "issue_type": "none" | "changed" | "added" | "terminology" | "causal_speculation_why" | "broken", "reason": "<short reason under 25 words>"}\n\n'
        f"Card:\n{json.dumps(writer_card, ensure_ascii=False)}\n\n"
        f"Explanation ({lang_name}):\n{output_text.strip()}\n\n"
        "JSON verdict:"
    )
    return [
        {"role": "system", "content": EUROLLM_FILTER_SYSTEM},
        {"role": "user", "content": user_content},
    ]


def _extract_balanced_json_objects(text: str) -> list[str]:
    """Scan balanced `{ ... }` JSON object substrings while respecting string quotes & escapes."""
    objs: list[str] = []
    depth = 0
    start_idx = -1
    in_str = False
    escaped = False
    for idx, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx >= 0:
                objs.append(text[start_idx : idx + 1])
                start_idx = -1
    return objs


def parse_eurollm_verdict(raw_text: str) -> dict[str, Any]:
    """Parse Stage 2 EuroLLM JSON verdict cleanly; conservatively REJECT any malformed output."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {
            "verdict": "REJECT",
            "issue_type": "invalid_json",
            "reason": "Empty filter output",
            "parse_ok": False,
        }

    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    candidates: list[str] = [cleaned]
    for m in _CODE_FENCE_RE.finditer(cleaned):
        candidates.append(m.group(1).strip())
    balanced = _extract_balanced_json_objects(cleaned)
    # Prefer the last balanced object if prose precedes the final JSON verdict, then earlier ones
    candidates.extend(reversed(balanced))

    parsed_obj: dict[str, Any] | None = None
    for cand in candidates:
        if not cand or not cand.startswith("{"):
            continue
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "verdict" in obj:
            parsed_obj = obj
            break

    if parsed_obj is None:
        return {
            "verdict": "REJECT",
            "issue_type": "invalid_json",
            "reason": "Malformed or non-JSON filter output",
            "parse_ok": False,
            "raw_snippet": cleaned[:200],
        }

    verdict_raw = str(parsed_obj.get("verdict") or "").strip().upper()
    if verdict_raw not in ("PASS", "REJECT"):
        return {
            "verdict": "REJECT",
            "issue_type": "invalid_json",
            "reason": f"Unknown verdict value: {verdict_raw!r}",
            "parse_ok": False,
            "raw_snippet": cleaned[:200],
        }

    issue_raw = str(parsed_obj.get("issue_type") or "none").strip().lower()
    reason = str(parsed_obj.get("reason") or "").strip()

    # Conservative consistency rule: PASS with a non-none defect issue_type is treated as REJECT
    if verdict_raw == "PASS":
        if issue_raw in ("", "none", "null", "ok"):
            return {
                "verdict": "PASS",
                "issue_type": "none",
                "reason": reason,
                "parse_ok": True,
            }
        norm_issue = issue_raw if issue_raw in EUROLLM_VALID_ISSUE_TYPES else "broken"
        return {
            "verdict": "REJECT",
            "issue_type": norm_issue,
            "reason": reason or f"Contradictory PASS with issue_type={issue_raw}",
            "parse_ok": True,
        }

    norm_issue = (
        issue_raw
        if (issue_raw in EUROLLM_VALID_ISSUE_TYPES and issue_raw != "none")
        else "broken"
    )
    return {
        "verdict": "REJECT",
        "issue_type": norm_issue,
        "reason": reason or f"Rejected ({norm_issue})",
        "parse_ok": True,
    }


def build_canonical_training_record(
    card_record: dict[str, Any],
    output_text: str,
    *,
    teacher_model: str,
    teacher_rev: str,
    filter_model: str,
    filter_rev: str,
    filter_verdict: dict[str, Any],
    teacher_attempt: int,
) -> dict[str, Any]:
    """Build final Stage E4-C training/val record using ONLY the clean canonical prompt (no teacher hints)."""
    lang = str(card_record["lang"])
    writer_card = _extract_writer_card(card_record)
    canonical_messages = build_writer_messages_v2(writer_card, lang)
    rec: dict[str, Any] = {
        "card_id": str(card_record["card_id"]),
        "split": str(card_record["split"]),
        "source_kind": str(card_record.get("source_kind") or "procedural"),
        "lang": lang,
        "domain": str(card_record.get("domain") or ""),
        "format": str(card_record.get("format") or ""),
        "template_id": card_record.get("template_id"),
        "is_new_eval_domain": bool(card_record.get("is_new_eval_domain", False)),
        "has_reversed_sign": bool(card_record.get("has_reversed_sign", False)),
        "writer_card": writer_card,
        "messages": canonical_messages,
        "completion": output_text.strip(),
        "teacher_model": teacher_model,
        "teacher_revision": teacher_rev,
        "teacher_attempt": int(teacher_attempt),
        "filter_model": filter_model,
        "filter_revision": filter_rev,
        "filter_verdict": filter_verdict,
    }
    if card_record.get("measured_card") is not None:
        rec["measured_card"] = card_record["measured_card"]
    return rec


def check_quota_shortfall(
    accepted_rows: list[dict[str, Any]],
    *,
    train_per_lang: int = E4_TRAIN_PER_LANG,
    train_min_real_per_lang: int = E4_TRAIN_MIN_REAL_PER_LANG,
    val_per_lang: int = E4_VAL_PER_LANG,
    val_min_real_per_lang: int = E4_VAL_MIN_REAL_PER_LANG,
) -> dict[str, Any]:
    """Check whether accepted candidates cover exact Train (7200) and Val (600) quotas per language."""
    shortfalls: list[dict[str, Any]] = []
    targets = {
        "train": (train_per_lang, train_min_real_per_lang),
        "val": (val_per_lang, val_min_real_per_lang),
    }
    for split_name, (need_total, need_real) in targets.items():
        for lang in SUPPORTED_LANGS:
            pool = [
                r
                for r in accepted_rows
                if str(r.get("split")) == split_name and str(r.get("lang")) == lang
            ]
            real_n = sum(1 for r in pool if _is_real_source(r))
            tot_n = len(pool)
            if real_n < need_real or tot_n < need_total:
                shortfalls.append(
                    {
                        "split": split_name,
                        "lang": lang,
                        "have_total": tot_n,
                        "need_total": need_total,
                        "have_real": real_n,
                        "need_real": need_real,
                    }
                )
    return {"satisfied": len(shortfalls) == 0, "shortfalls": shortfalls}


def select_stratified_quotas(
    accepted_rows: list[dict[str, Any]],
    *,
    train_per_lang: int = E4_TRAIN_PER_LANG,
    train_min_real_per_lang: int = E4_TRAIN_MIN_REAL_PER_LANG,
    val_per_lang: int = E4_VAL_PER_LANG,
    val_min_real_per_lang: int = E4_VAL_MIN_REAL_PER_LANG,
    seed: int = E4B2_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically select exact stratified quotas (`7 200` Train, `600` Val) with real minimums.

    Ensures every selected record carries the clean canonical `build_writer_messages_v2` prompt
    (never leaking teacher glossary hints or retry instructions).
    """
    # Deduplicate by card_id keeping the last accepted record (e.g., if retried)
    dedup: dict[str, dict[str, Any]] = {}
    for row in accepted_rows:
        dedup[str(row["card_id"])] = row
    unique_rows = list(dedup.values())

    check = check_quota_shortfall(
        unique_rows,
        train_per_lang=train_per_lang,
        train_min_real_per_lang=train_min_real_per_lang,
        val_per_lang=val_per_lang,
        val_min_real_per_lang=val_min_real_per_lang,
    )
    if not check["satisfied"]:
        raise ValueError(
            "Insufficient Stage-2 accepted candidates to satisfy strict E4 quotas: "
            + json.dumps(check["shortfalls"], ensure_ascii=False)
        )

    def _pick_split(split_name: str, per_lang: int, min_real: int, seed_offset: int) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        for lang_idx, lang in enumerate(SUPPORTED_LANGS):
            pool = [
                r
                for r in unique_rows
                if str(r.get("split")) == split_name and str(r.get("lang")) == lang
            ]
            real_pool = sorted([r for r in pool if _is_real_source(r)], key=lambda x: str(x["card_id"]))
            proc_pool = sorted([r for r in pool if not _is_real_source(r)], key=lambda x: str(x["card_id"]))

            rng = random.Random(seed + seed_offset + lang_idx * 97)
            rng.shuffle(real_pool)
            rng.shuffle(proc_pool)

            # Prefer exact (min_real, per_lang - min_real) split; if proc is short, fill from surplus real
            n_proc = min(len(proc_pool), per_lang - min_real)
            n_real = per_lang - n_proc
            assert n_real >= min_real and n_real <= len(real_pool)
            chosen = real_pool[:n_real] + proc_pool[:n_proc]
            rng.shuffle(chosen)

            for r in chosen:
                clean = dict(r)
                wcard = _extract_writer_card(clean)
                clean["messages"] = build_writer_messages_v2(wcard, lang)
                selected.append(clean)
        return selected

    train_final = _pick_split("train", train_per_lang, train_min_real_per_lang, seed_offset=0)
    val_final = _pick_split("val", val_per_lang, val_min_real_per_lang, seed_offset=10_000)
    return train_final, val_final


def compute_rejection_stats(
    *,
    stage1_rejected: list[dict[str, Any]],
    stage2_passed: list[dict[str, Any]],
    stage2_rejected: list[dict[str, Any]],
    train_final: list[dict[str, Any]] | None = None,
    val_final: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute exact Stage 1 / Stage 2 rejection rates overall, per language, and real vs procedural."""
    # Deduplicate by card_id across outcomes: a card accepted on retry is accepted, not rejected
    accepted_ids = {str(r["card_id"]) for r in stage2_passed}
    s2_rej_final = [r for r in stage2_rejected if str(r["card_id"]) not in accepted_ids]
    s2_rej_ids = {str(r["card_id"]) for r in s2_rej_final}
    s1_rej_final = [
        r for r in stage1_rejected if str(r["card_id"]) not in accepted_ids and str(r["card_id"]) not in s2_rej_ids
    ]

    # Deduplicate each bucket by card_id
    def _dedup(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_id: dict[str, dict[str, Any]] = {}
        for r in rows:
            by_id[str(r["card_id"])] = r
        return list(by_id.values())

    acc = _dedup(stage2_passed)
    r1 = _dedup(s1_rej_final)
    r2 = _dedup(s2_rej_final)

    def _bucket_stats(a_rows: list[dict[str, Any]], r1_rows: list[dict[str, Any]], r2_rows: list[dict[str, Any]]) -> dict[str, Any]:
        n_r1 = len(r1_rows)
        n_r2 = len(r2_rows)
        n_acc = len(a_rows)
        n_s2_checked = n_acc + n_r2
        n_total = n_r1 + n_s2_checked
        return {
            "total_candidates": n_total,
            "stage1_passed": n_s2_checked,
            "stage1_rejected": n_r1,
            "stage1_reject_rate": round(n_r1 / n_total, 6) if n_total else 0.0,
            "stage2_checked": n_s2_checked,
            "stage2_passed": n_acc,
            "stage2_rejected": n_r2,
            "stage2_reject_rate": round(n_r2 / n_s2_checked, 6) if n_s2_checked else 0.0,
            "overall_accepted": n_acc,
            "overall_rejected": n_r1 + n_r2,
            "overall_reject_rate": round((n_r1 + n_r2) / n_total, 6) if n_total else 0.0,
        }

    by_lang: dict[str, dict[str, Any]] = {}
    for lang in SUPPORTED_LANGS:
        by_lang[lang] = _bucket_stats(
            [x for x in acc if str(x.get("lang")) == lang],
            [x for x in r1 if str(x.get("lang")) == lang],
            [x for x in r2 if str(x.get("lang")) == lang],
        )

    by_source = {
        "real": _bucket_stats(
            [x for x in acc if _is_real_source(x)],
            [x for x in r1 if _is_real_source(x)],
            [x for x in r2 if _is_real_source(x)],
        ),
        "procedural": _bucket_stats(
            [x for x in acc if not _is_real_source(x)],
            [x for x in r1 if not _is_real_source(x)],
            [x for x in r2 if not _is_real_source(x)],
        ),
    }

    by_split = {
        sp: _bucket_stats(
            [x for x in acc if str(x.get("split")) == sp],
            [x for x in r1 if str(x.get("split")) == sp],
            [x for x in r2 if str(x.get("split")) == sp],
        )
        for sp in ("train", "val")
    }

    issue_counter = Counter(
        str((x.get("filter_verdict") or {}).get("issue_type") or x.get("issue_type") or "unknown")
        for x in r2
    )

    def _selected_summary(rows: list[dict[str, Any]] | None) -> dict[str, Any] | None:
        if rows is None:
            return None
        n_real = sum(1 for x in rows if _is_real_source(x))
        return {
            "total": len(rows),
            "real_count": n_real,
            "real_ratio": round(n_real / len(rows), 6) if rows else 0.0,
            "per_lang_total": {lg: sum(1 for x in rows if str(x.get("lang")) == lg) for lg in SUPPORTED_LANGS},
            "per_lang_real": {
                lg: sum(1 for x in rows if str(x.get("lang")) == lg and _is_real_source(x))
                for lg in SUPPORTED_LANGS
            },
        }

    return {
        "stage": "E4-B2",
        "overall": _bucket_stats(acc, r1, r2),
        "by_stage": {
            "stage1_code": len(r1),
            "stage2_eurollm": len(r2),
        },
        "stage2_issue_types": dict(sorted(issue_counter.items())),
        "by_lang": by_lang,
        "by_source_kind": by_source,
        "by_split": by_split,
        "final_selected": {
            "train": _selected_summary(train_final),
            "val": _selected_summary(val_final),
        },
    }


def _render_vllm_prompt(tokenizer: Any, messages: list[dict[str, str]], *, disable_thinking: bool) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        return str(tokenizer.apply_chat_template(messages, **kwargs))
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return str(tokenizer.apply_chat_template(messages, **kwargs))
    except Exception:
        merged = [
            {
                "role": "user",
                "content": messages[0]["content"] + "\n\n" + messages[1]["content"],
            }
        ]
        try:
            return str(tokenizer.apply_chat_template(merged, **kwargs))
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return str(tokenizer.apply_chat_template(merged, **kwargs))


def _vllm_generate_in_chunks(
    llm: Any,
    prompts: list[str],
    sampling_params: Any,
    *,
    chunk_size: int = 256,
    label: str = "vllm",
) -> list[tuple[str, int, bool]]:
    """Run batched `vllm.LLM.generate` in chunks and return `(text, n_tokens, hit_limit)` per prompt."""
    results: list[tuple[str, int, bool]] = []
    max_toks = int(getattr(sampling_params, "max_tokens", 400))
    t0 = time.perf_counter()
    for start in range(0, len(prompts), chunk_size):
        batch = prompts[start : start + chunk_size]
        outs = llm.generate(batch, sampling_params, use_tqdm=False)
        for out in outs:
            cand = out.outputs[0]
            txt = str(cand.text)
            n_tok = len(cand.token_ids)
            hit_lim = (str(getattr(cand, "finish_reason", "")) == "length") or (n_tok >= max_toks)
            results.append((txt, n_tok, hit_lim))
        done = min(start + len(batch), len(prompts))
        elapsed = max(time.perf_counter() - t0, 1e-6)
        _log(f"  [{label}] {done}/{len(prompts)} ({done / elapsed:.2f} cards/s)")
    return results


def run_teacher_gen_stage(
    *,
    candidates_paths: list[Path],
    out_passed: Path,
    out_rejected: Path,
    teacher_repo: str,
    teacher_rev: str,
    retry_from_stage2: Path | None = None,
    max_tokens: int = 400,
    chunk_size: int = 256,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int = 4096,
    tensor_parallel_size: int = 1,
    seed: int = E4B2_SEED,
    attempt_offset: int = 1,
) -> dict[str, Any]:
    """Subprocess Stage 1: run Teacher (`Qwen3.5-27B`) via `vLLM`, validate with code + glossary, retry once."""
    _assert_not_eval_judge_model(teacher_repo, role="teacher_repo")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    candidates: list[dict[str, Any]] = []
    retry_feedback_map: dict[str, str] = {}
    if retry_from_stage2 is not None:
        for row in read_jsonl(retry_from_stage2):
            cid = str(row["card_id"])
            candidates.append(row)
            fv = row.get("filter_verdict") or {}
            retry_feedback_map[cid] = (
                f"{fv.get('issue_type', 'semantic_error')}: {fv.get('reason', row.get('reject_reason', ''))}"
            )
    else:
        for path in candidates_paths:
            candidates.extend(read_jsonl(path))

    _log(
        f"=== E4-B2 Stage 1 (teacher_gen): model={teacher_repo}@{teacher_rev}, "
        f"candidates={len(candidates)}, glossary_available={GLOSSARY_AVAILABLE} ==="
    )
    if not candidates:
        write_jsonl(out_passed, [])
        write_jsonl(out_rejected, [])
        return {"candidates": 0, "passed": 0, "rejected": 0, "elapsed_s": 0.0, "cards_per_s": 0.0}

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(teacher_repo, revision=teacher_rev)
    llm_kwargs: dict[str, Any] = {
        "model": teacher_repo,
        "revision": teacher_rev,
        "dtype": "bfloat16",
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "max_num_seqs": 256,
        "seed": seed,
        "enable_prefix_caching": True,
    }
    if "qwen3.5" in teacher_repo.lower() or "qwen3_5" in teacher_repo.lower():
        llm_kwargs["language_model_only"] = True
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("language_model_only", None)
        try:
            llm = LLM(**llm_kwargs)
        except TypeError:
            llm_kwargs.pop("enable_prefix_caching", None)
            llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t_load0
    _log(f"Loaded Teacher {teacher_repo}@{teacher_rev} in {load_s:.1f}s (VRAM={_query_vram_gib()} GiB)")

    t_gen0 = time.perf_counter()
    # Pass 1 (`temp=0.0` for initial synthesis, or `temp=0.3` if retrying Stage-2 rejections)
    pass1_temp = 0.3 if retry_from_stage2 is not None else 0.0
    prompts_p1: list[str] = []
    hints_cache: dict[str, Any] = {}
    for rec in candidates:
        cid = str(rec["card_id"])
        lang = str(rec["lang"])
        wcard = _extract_writer_card(rec)
        hints = get_glossary_hints_for_card(wcard, lang)
        hints_cache[cid] = hints
        msgs = build_teacher_messages(
            wcard,
            lang,
            glossary_hints=hints,
            retry_feedback=retry_feedback_map.get(cid),
        )
        prompts_p1.append(_render_vllm_prompt(tok, msgs, disable_thinking=True))

    sp_p1 = SamplingParams(
        temperature=pass1_temp,
        top_p=0.95 if pass1_temp > 0 else 1.0,
        max_tokens=max_tokens,
        seed=seed + attempt_offset,
    )
    outs_p1 = _vllm_generate_in_chunks(llm, prompts_p1, sp_p1, chunk_size=chunk_size, label="teacher_p1")

    passed_rows: list[dict[str, Any]] = []
    need_retry: list[tuple[dict[str, Any], str]] = []

    for rec, (txt, n_tok, hit_lim) in zip(candidates, outs_p1):
        lang = str(rec["lang"])
        wcard = _extract_writer_card(rec)
        chk = validate_stage1_candidate(wcard, txt, lang, hit_limit=hit_lim)
        if chk["passed"]:
            item = dict(rec)
            item["writer_card"] = wcard
            item["teacher_output"] = txt.strip()
            item["teacher_gen_tokens"] = n_tok
            item["teacher_attempt"] = attempt_offset
            item["teacher_model"] = teacher_repo
            item["teacher_revision"] = teacher_rev
            item["stage1_check"] = {"passed": True, "reason": "ok"}
            passed_rows.append(item)
        else:
            need_retry.append((rec, chk["reason"]))

    _log(
        f"Teacher Pass 1 complete: passed={len(passed_rows)}/{len(candidates)}, "
        f"need_retry={len(need_retry)}"
    )

    rejected_rows: list[dict[str, Any]] = []
    if need_retry:
        prompts_p2: list[str] = []
        for rec, fb_reason in need_retry:
            cid = str(rec["card_id"])
            lang = str(rec["lang"])
            wcard = _extract_writer_card(rec)
            msgs = build_teacher_messages(
                wcard,
                lang,
                glossary_hints=hints_cache.get(cid),
                retry_feedback=fb_reason,
            )
            prompts_p2.append(_render_vllm_prompt(tok, msgs, disable_thinking=True))

        sp_p2 = SamplingParams(
            temperature=0.3,
            top_p=0.95,
            max_tokens=max_tokens,
            seed=seed + attempt_offset + 100,
        )
        outs_p2 = _vllm_generate_in_chunks(llm, prompts_p2, sp_p2, chunk_size=chunk_size, label="teacher_p2_retry")

        for (rec, prev_reason), (txt, n_tok, hit_lim) in zip(need_retry, outs_p2):
            lang = str(rec["lang"])
            wcard = _extract_writer_card(rec)
            chk = validate_stage1_candidate(wcard, txt, lang, hit_limit=hit_lim)
            if chk["passed"]:
                item = dict(rec)
                item["writer_card"] = wcard
                item["teacher_output"] = txt.strip()
                item["teacher_gen_tokens"] = n_tok
                item["teacher_attempt"] = attempt_offset + 1
                item["teacher_model"] = teacher_repo
                item["teacher_revision"] = teacher_rev
                item["stage1_check"] = {"passed": True, "reason": "ok_after_retry"}
                passed_rows.append(item)
            else:
                rej = {
                    "card_id": str(rec["card_id"]),
                    "split": str(rec.get("split") or ""),
                    "source_kind": str(rec.get("source_kind") or "procedural"),
                    "lang": lang,
                    "domain": str(rec.get("domain") or ""),
                    "reject_stage": "stage1_code",
                    "reject_reason": chk["reason"],
                    "prev_attempt_reason": prev_reason,
                    "teacher_output": txt.strip(),
                    "teacher_model": teacher_repo,
                    "teacher_revision": teacher_rev,
                    "writer_card": wcard,
                }
                rejected_rows.append(rej)

    gen_s = time.perf_counter() - t_gen0
    write_jsonl(out_passed, passed_rows)
    write_jsonl(out_rejected, rejected_rows)
    stats = {
        "stage": "teacher_gen",
        "teacher_repo": teacher_repo,
        "teacher_rev": teacher_rev,
        "candidates": len(candidates),
        "passed": len(passed_rows),
        "rejected": len(rejected_rows),
        "reject_rate": round(len(rejected_rows) / len(candidates), 6) if candidates else 0.0,
        "load_s": round(load_s, 2),
        "gen_s": round(gen_s, 2),
        "cards_per_s": round(len(candidates) / max(gen_s, 1e-6), 3),
        "vram_gib": _query_vram_gib(),
    }
    _log(f"Stage 1 (teacher_gen) done: {json.dumps(stats)}")
    return stats


def run_eurollm_filter_stage(
    *,
    input_jsonl: Path,
    out_passed: Path,
    out_rejected: Path,
    filter_repo: str,
    filter_rev: str,
    max_tokens: int = 160,
    chunk_size: int = 256,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int = 4096,
    tensor_parallel_size: int = 1,
    seed: int = E4B2_SEED,
) -> dict[str, Any]:
    """Subprocess Stage 2: 3rd independent semantic filter (`EuroLLM-22B-Instruct-2512`) via `vLLM`."""
    _assert_not_eval_judge_model(filter_repo, role="filter_repo")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    items = read_jsonl(input_jsonl)
    _log(
        f"=== E4-B2 Stage 2 (eurollm_filter): model={filter_repo}@{filter_rev}, "
        f"items={len(items)} ==="
    )
    if not items:
        write_jsonl(out_passed, [])
        write_jsonl(out_rejected, [])
        return {"checked": 0, "passed": 0, "rejected": 0, "gen_s": 0.0, "cards_per_s": 0.0}

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(filter_repo, revision=filter_rev)
    f_kwargs: dict[str, Any] = {
        "model": filter_repo,
        "revision": filter_rev,
        "dtype": "bfloat16",
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "max_num_seqs": 256,
        "seed": seed,
        "enable_prefix_caching": True,
    }
    try:
        llm = LLM(**f_kwargs)
    except TypeError:
        f_kwargs.pop("enable_prefix_caching", None)
        llm = LLM(**f_kwargs)
    load_s = time.perf_counter() - t_load0
    _log(f"Loaded Filter {filter_repo}@{filter_rev} in {load_s:.1f}s (VRAM={_query_vram_gib()} GiB)")

    t_gen0 = time.perf_counter()
    prompts: list[str] = []
    for rec in items:
        wcard = _extract_writer_card(rec)
        lang = str(rec["lang"])
        out_txt = str(rec.get("teacher_output") or rec.get("completion") or "")
        msgs = build_eurollm_filter_messages(wcard, out_txt, lang)
        prompts.append(_render_vllm_prompt(tok, msgs, disable_thinking=True))

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=seed)
    outs = _vllm_generate_in_chunks(llm, prompts, sp, chunk_size=chunk_size, label="eurollm_filter")

    passed_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    for rec, (raw_verdict, _, _) in zip(items, outs):
        verdict = parse_eurollm_verdict(raw_verdict)
        out_txt = str(rec.get("teacher_output") or rec.get("completion") or "")
        if verdict["verdict"] == "PASS":
            canon = build_canonical_training_record(
                rec,
                out_txt,
                teacher_model=str(rec.get("teacher_model") or TEACHER_PRIMARY_REPO),
                teacher_rev=str(rec.get("teacher_revision") or TEACHER_PRIMARY_REV),
                filter_model=filter_repo,
                filter_rev=filter_rev,
                filter_verdict=verdict,
                teacher_attempt=int(rec.get("teacher_attempt") or 1),
            )
            passed_rows.append(canon)
        else:
            rej = dict(rec)
            rej["reject_stage"] = "stage2_eurollm"
            rej["reject_reason"] = verdict["reason"]
            rej["issue_type"] = verdict["issue_type"]
            rej["filter_model"] = filter_repo
            rej["filter_revision"] = filter_rev
            rej["filter_verdict"] = verdict
            rej["filter_raw_output"] = raw_verdict[:500]
            rejected_rows.append(rej)

    gen_s = time.perf_counter() - t_gen0
    write_jsonl(out_passed, passed_rows)
    write_jsonl(out_rejected, rejected_rows)
    stats = {
        "stage": "eurollm_filter",
        "filter_repo": filter_repo,
        "filter_rev": filter_rev,
        "checked": len(items),
        "passed": len(passed_rows),
        "rejected": len(rejected_rows),
        "reject_rate": round(len(rejected_rows) / len(items), 6) if items else 0.0,
        "load_s": round(load_s, 2),
        "gen_s": round(gen_s, 2),
        "cards_per_s": round(len(items) / max(gen_s, 1e-6), 3),
        "vram_gib": _query_vram_gib(),
    }
    _log(f"Stage 2 (eurollm_filter) done: {json.dumps(stats)}")
    return stats


def _sample_smoke_100(train_candidates: list[dict[str, Any]], seed: int = E4B2_SEED) -> list[dict[str, Any]]:
    """Deterministically sample 100 stratified Train cards across all 6 languages (~16-17/lang, mixing real+proc)."""
    by_lang: dict[str, list[dict[str, Any]]] = {lg: [] for lg in SUPPORTED_LANGS}
    for row in sorted(train_candidates, key=lambda x: str(x["card_id"])):
        lg = str(row.get("lang") or "")
        if lg in by_lang:
            by_lang[lg].append(row)

    # 17 for en/ru/es/de, 16 for fr/zh -> 100 total
    targets = {"en": 17, "ru": 17, "es": 17, "de": 17, "fr": 16, "zh": 16}
    chosen: list[dict[str, Any]] = []
    for idx, lg in enumerate(SUPPORTED_LANGS):
        pool = by_lang[lg]
        real_p = [x for x in pool if _is_real_source(x)]
        proc_p = [x for x in pool if not _is_real_source(x)]
        rng = random.Random(seed + 500 + idx)
        rng.shuffle(real_p)
        rng.shuffle(proc_p)
        k = min(targets[lg], len(pool))
        k_real = min(len(real_p), max(1, round(k * 0.35))) if real_p else 0
        k_proc = min(len(proc_p), k - k_real)
        rem = k - (k_real + k_proc)
        pick = real_p[: k_real + rem] + proc_p[:k_proc]
        chosen.extend(pick[:k])
    return chosen


def _resolve_model_pair(
    repo: str,
    rev: str | None,
    fallback_repo: str | None,
    fallback_default_rev: str,
    role: str,
) -> tuple[str, str]:
    eff_repo = fallback_repo if fallback_repo else repo
    _assert_not_eval_judge_model(eff_repo, role=role)
    if rev:
        return eff_repo, rev
    if eff_repo in PINNED_REVISIONS:
        return eff_repo, PINNED_REVISIONS[eff_repo]
    if fallback_repo:
        return eff_repo, fallback_default_rev
    raise ValueError(f"Unpinned model {eff_repo!r} for {role}: pass explicit revision via --{role.split('_')[0]}-rev")


def resolve_e4b2_candidate_files(
    candidates_dir: Path,
    real_dir: Path | None = None,
    *,
    require_val: bool = True,
) -> tuple[list[Path], list[Path]]:
    """Resolve Train and Val candidate JSONLs from either merged files or `build_e4_data` + `E4-B1` outputs.

    Supports both:
    1. Pre-merged `{candidates_dir}/train_candidates.jsonl` (+ `val_candidates.jsonl`), and
    2. Direct staging layout (`proc_train_candidates.jsonl`, `reused_real_train.jsonl`,
       `proc_val_candidates.jsonl`) paired with E4-B1 outputs (`real_train.jsonl`, `real_val.jsonl`
       in `real_dir` or `candidates_dir`).
    """
    merged_train = candidates_dir / "train_candidates.jsonl"
    merged_val = candidates_dir / "val_candidates.jsonl"
    if merged_train.is_file():
        val_files = [merged_val] if merged_val.is_file() else []
        if require_val and not val_files:
            raise FileNotFoundError(f"Missing required candidates file: {merged_val}")
        return [merged_train], val_files

    search_real = real_dir if real_dir is not None else candidates_dir
    train_files: list[Path] = []
    for p in (
        search_real / "real_train.jsonl",
        candidates_dir / "reused_real_train.jsonl",
        candidates_dir / "proc_train_candidates.jsonl",
    ):
        if p.is_file() and p not in train_files:
            train_files.append(p)
    if not train_files:
        raise FileNotFoundError(
            f"No train candidate files found in {candidates_dir} (or real_dir={search_real}). "
            "Expected train_candidates.jsonl or (real_train.jsonl + reused_real_train.jsonl + proc_train_candidates.jsonl)."
        )

    val_files = []
    for p in (
        search_real / "real_val.jsonl",
        candidates_dir / "proc_val_candidates.jsonl",
    ):
        if p.is_file() and p not in val_files:
            val_files.append(p)
    if require_val and not val_files:
        raise FileNotFoundError(
            f"No val candidate files found in {candidates_dir} (or real_dir={search_real})."
        )
    return train_files, val_files


def _write_e4b2_metadata(
    *,
    run_dir: Path,
    candidates_dir: Path,
    candidate_files: list[Path],
    src_root: Path,
    git_commit: str,
    teacher_repo: str,
    teacher_rev: str,
    filter_repo: str,
    filter_rev: str,
    smoke_100: bool,
    budget_limit_s: float | None,
    cmd_str: str,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    cfg = {
        "stage": "E4-B2",
        "protocol": "protocols/E4-writer-lora-2026-12-05.md",
        "teacher_repo": teacher_repo,
        "teacher_revision": teacher_rev,
        "filter_repo": filter_repo,
        "filter_revision": filter_rev,
        "glossary_available": GLOSSARY_AVAILABLE,
        "smoke_100": bool(smoke_100),
        "seed": E4B2_SEED,
        "quotas": {
            "train_per_lang": E4_TRAIN_PER_LANG,
            "train_min_real_per_lang": E4_TRAIN_MIN_REAL_PER_LANG,
            "val_per_lang": E4_VAL_PER_LANG,
            "val_min_real_per_lang": E4_VAL_MIN_REAL_PER_LANG,
        },
        "candidates_dir": str(candidates_dir),
        "src_root": str(src_root),
        "budget_limit_s": budget_limit_s,
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    (run_dir / "cmd.txt").write_text(cmd_str + "\n", encoding="utf-8", newline="\n")
    (run_dir / "seed.txt").write_text(f"{E4B2_SEED}\n", encoding="utf-8", newline="\n")
    (run_dir / "git_commit.txt").write_text(git_commit.strip() + "\n", encoding="utf-8", newline="\n")

    env_sections = [
        "=== platform ===",
        f"{platform.platform()} | python={sys.version}",
        "=== nvidia-smi ===",
        _capture(["nvidia-smi"]),
        "=== pip freeze ===",
        _capture([sys.executable, "-m", "pip", "freeze"]),
    ]
    (run_dir / "env.txt").write_text("\n".join(env_sections) + "\n", encoding="utf-8", newline="\n")

    hash_lines: list[str] = []
    for p in candidate_files:
        if p.is_file():
            hash_lines.append(f"{sha256_file(p)}  {p.name}")
    if hash_lines:
        (run_dir / "dataset_hashes.sha256").write_text(
            "\n".join(hash_lines) + "\n", encoding="utf-8", newline="\n"
        )


def run_full_e4b2_orchestrator(args: argparse.Namespace) -> None:
    """Orchestrate clean subprocess stages (`teacher_gen` -> GPU release -> `eurollm_filter` -> `select_final`)."""
    run_dir: Path = args.run_dir
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _set_log_file(run_dir / "stdout.log")
    t_start = time.perf_counter()
    soft_stop_s = (0.80 * float(args.budget_limit_s)) if args.budget_limit_s else None

    def _remaining_timeout(label: str) -> int | None:
        if soft_stop_s is None:
            return None
        rem = soft_stop_s - (time.perf_counter() - t_start)
        if rem <= 60.0:
            raise RuntimeError(
                f"BUDGET WATCHDOG (80%): elapsed {time.perf_counter() - t_start:.1f}s >= "
                f"{soft_stop_s:.1f}s before {label}."
            )
        return int(rem)

    try:
        _assert_no_quarantined_test_files(args.src_root)
        _assert_no_quarantined_test_files(args.candidates_dir)
        if args.real_dir is not None:
            _assert_no_quarantined_test_files(args.real_dir)

        teacher_repo, teacher_rev = _resolve_model_pair(
            args.teacher_repo,
            args.teacher_rev,
            args.teacher_fallback,
            TEACHER_FALLBACK_REV,
            role="teacher_repo",
        )
        filter_repo, filter_rev = _resolve_model_pair(
            args.filter_repo,
            args.filter_rev,
            args.filter_fallback,
            FILTER_FALLBACK_REV,
            role="filter_repo",
        )
        _log(
            f"=== Stage E4-B2 Orchestrator | teacher={teacher_repo}@{teacher_rev} | "
            f"filter={filter_repo}@{filter_rev} | smoke_100={args.smoke_100} ==="
        )

        train_cand_files, val_cand_files = resolve_e4b2_candidate_files(
            args.candidates_dir,
            args.real_dir,
            require_val=not args.smoke_100,
        )
        all_cand_files = train_cand_files + val_cand_files
        _log(
            f"Resolved E4-B2 candidate inputs: train={[p.name for p in train_cand_files]}, "
            f"val={[p.name for p in val_cand_files]}"
        )

        _write_e4b2_metadata(
            run_dir=run_dir,
            candidates_dir=args.candidates_dir,
            candidate_files=all_cand_files,
            src_root=args.src_root,
            git_commit=args.git_commit,
            teacher_repo=teacher_repo,
            teacher_rev=teacher_rev,
            filter_repo=filter_repo,
            filter_rev=filter_rev,
            smoke_100=args.smoke_100,
            budget_limit_s=args.budget_limit_s,
            cmd_str=" ".join(sys.argv),
        )

        py = sys.executable

        def _invoke_stage(stage_name: str, extra_args: list[str], stderr_name: str) -> None:
            cmd = [
                py,
                "-m",
                "mneme_d1.experiments.writer.colab_e4b2_synth",
                "--stage",
                stage_name,
                "--run-dir",
                str(run_dir),
                "--candidates-dir",
                str(args.candidates_dir),
                "--src-root",
                str(args.src_root),
                "--teacher-repo",
                teacher_repo,
                "--teacher-rev",
                teacher_rev,
                "--filter-repo",
                filter_repo,
                "--filter-rev",
                filter_rev,
                "--vllm-gpu-mem-util",
                str(args.vllm_gpu_mem_util),
                "--vllm-max-model-len",
                str(args.vllm_max_model_len),
                "--tensor-parallel-size",
                str(args.tensor_parallel_size),
                "--batch-chunk-size",
                str(args.batch_chunk_size),
                "--seed",
                str(args.seed),
            ] + extra_args
            rem = _remaining_timeout(stage_name)
            _log(f"Launching clean subprocess [{stage_name}] (stderr -> {stderr_name}): " + " ".join(cmd))
            _set_log_file(None)
            try:
                _run_with_stderr_log(cmd, stderr_log_path=run_dir / stderr_name, timeout=rem)
            finally:
                _set_log_file(run_dir / "stdout.log")

        # Mode A: `--smoke-100`
        if args.smoke_100:
            smoke_in = raw_dir / "smoke100_candidates.jsonl"
            smoke_s1_pass = raw_dir / "smoke100_stage1_passed.jsonl"
            smoke_s1_rej = raw_dir / "smoke100_stage1_rejected.jsonl"
            smoke_s2_pass = raw_dir / "smoke100_stage2_passed.jsonl"
            smoke_s2_rej = raw_dir / "smoke100_stage2_rejected.jsonl"
            smoke_t1_stats = raw_dir / "smoke100_teacher_stats.json"
            smoke_t2_stats = raw_dir / "smoke100_filter_stats.json"

            all_train_rows: list[dict[str, Any]] = []
            for p in train_cand_files:
                all_train_rows.extend(read_jsonl(p))
            sample_100 = _sample_smoke_100(all_train_rows, seed=args.seed)
            write_jsonl(smoke_in, sample_100)
            _invoke_stage(
                "teacher_gen",
                [
                    "--input-files",
                    str(smoke_in),
                    "--out-passed",
                    str(smoke_s1_pass),
                    "--out-rejected",
                    str(smoke_s1_rej),
                    "--stats-out",
                    str(smoke_t1_stats),
                ],
                stderr_name="smoke100_teacher_stderr.log",
            )
            vram_after_t = _wait_for_gpu_release(max_gib=1.0, timeout_s=60.0)
            _log(f"VRAM after smoke100 teacher release: {vram_after_t} GiB")

            _invoke_stage(
                "eurollm_filter",
                [
                    "--input-jsonl",
                    str(smoke_s1_pass),
                    "--out-passed",
                    str(smoke_s2_pass),
                    "--out-rejected",
                    str(smoke_s2_rej),
                    "--stats-out",
                    str(smoke_t2_stats),
                ],
                stderr_name="smoke100_filter_stderr.log",
            )
            _wait_for_gpu_release(max_gib=1.0, timeout_s=60.0)

            s1_rej_rows = read_jsonl(smoke_s1_rej)
            s2_pass_rows = read_jsonl(smoke_s2_pass)
            s2_rej_rows = read_jsonl(smoke_s2_rej)
            rej_stats = compute_rejection_stats(
                stage1_rejected=s1_rej_rows,
                stage2_passed=s2_pass_rows,
                stage2_rejected=s2_rej_rows,
            )
            t1_meta = json.loads(smoke_t1_stats.read_text(encoding="utf-8")) if smoke_t1_stats.is_file() else {}
            t2_meta = json.loads(smoke_t2_stats.read_text(encoding="utf-8")) if smoke_t2_stats.is_file() else {}
            samples_10 = [
                {
                    "card_id": r["card_id"],
                    "lang": r["lang"],
                    "domain": r["domain"],
                    "source_kind": r["source_kind"],
                    "completion": r["completion"],
                    "filter_verdict": r.get("filter_verdict"),
                }
                for r in s2_pass_rows[:10]
            ]
            smoke_report = {
                "mode": "smoke_100",
                "n_sampled": len(sample_100),
                "teacher_stats": t1_meta,
                "filter_stats": t2_meta,
                "rejection_stats": rej_stats,
                "sample_outputs_10": samples_10,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            }
            (raw_dir / "smoke100_report.json").write_text(
                json.dumps(smoke_report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            _log(
                f"Smoke-100 complete: overall_reject_rate={rej_stats['overall']['overall_reject_rate']:.2%}, "
                f"report saved to {raw_dir / 'smoke100_report.json'}"
            )
            if not args.continue_after_smoke:
                return

        # Mode B: Full synthesis pipeline (Teacher -> GPU release -> EuroLLM -> optional 1 retry -> select_final)
        s1_pass = raw_dir / "stage1_passed.jsonl"
        s1_rej = raw_dir / "stage1_rejected.jsonl"
        s2_pass = raw_dir / "stage2_passed.jsonl"
        s2_rej = raw_dir / "stage2_rejected.jsonl"

        _invoke_stage(
            "teacher_gen",
            [
                "--input-files",
                *[str(p) for p in all_cand_files],
                "--out-passed",
                str(s1_pass),
                "--out-rejected",
                str(s1_rej),
                "--stats-out",
                str(raw_dir / "teacher_pass1_stats.json"),
            ],
            stderr_name="teacher_gen_stderr.log",
        )
        vram_rel1 = _wait_for_gpu_release(max_gib=1.0, timeout_s=60.0)
        _log(f"VRAM after Teacher release: {vram_rel1} GiB")

        _invoke_stage(
            "eurollm_filter",
            [
                "--input-jsonl",
                str(s1_pass),
                "--out-passed",
                str(s2_pass),
                "--out-rejected",
                str(s2_rej),
                "--stats-out",
                str(raw_dir / "eurollm_pass1_stats.json"),
            ],
            stderr_name="eurollm_filter_stderr.log",
        )
        vram_rel2 = _wait_for_gpu_release(max_gib=1.0, timeout_s=60.0)
        _log(f"VRAM after EuroLLM release: {vram_rel2} GiB")

        # Optional 1 targeted Stage-2 retry if any quota bucket is short
        accepted_now = read_jsonl(s2_pass)
        s2_rej_now = read_jsonl(s2_rej)
        quota_chk = check_quota_shortfall(
            accepted_now,
            train_per_lang=args.train_per_lang,
            train_min_real_per_lang=args.train_min_real_per_lang,
            val_per_lang=args.val_per_lang,
            val_min_real_per_lang=args.val_min_real_per_lang,
        )
        if not quota_chk["satisfied"] and s2_rej_now and args.max_stage2_retries >= 1:
            _log(
                f"Quota shortfall after Pass 1 ({len(quota_chk['shortfalls'])} buckets); "
                f"launching 1 targeted retry on {len(s2_rej_now)} Stage-2 rejected candidates..."
            )
            r_s1_pass = raw_dir / "stage1_retry_passed.jsonl"
            r_s1_rej = raw_dir / "stage1_retry_rejected.jsonl"
            r_s2_pass = raw_dir / "stage2_retry_passed.jsonl"
            r_s2_rej = raw_dir / "stage2_retry_rejected.jsonl"

            _invoke_stage(
                "teacher_gen",
                [
                    "--retry-from-stage2",
                    str(s2_rej),
                    "--out-passed",
                    str(r_s1_pass),
                    "--out-rejected",
                    str(r_s1_rej),
                    "--attempt-offset",
                    "3",
                    "--stats-out",
                    str(raw_dir / "teacher_retry_stats.json"),
                ],
                stderr_name="teacher_retry_stderr.log",
            )
            _wait_for_gpu_release(max_gib=1.0, timeout_s=60.0)

            _invoke_stage(
                "eurollm_filter",
                [
                    "--input-jsonl",
                    str(r_s1_pass),
                    "--out-passed",
                    str(r_s2_pass),
                    "--out-rejected",
                    str(r_s2_rej),
                    "--stats-out",
                    str(raw_dir / "eurollm_retry_stats.json"),
                ],
                stderr_name="eurollm_retry_stderr.log",
            )
            _wait_for_gpu_release(max_gib=1.0, timeout_s=60.0)

            # Merge retry results into master stage files
            merged_s2_pass = accepted_now + read_jsonl(r_s2_pass)
            retry_acc_ids = {str(r["card_id"]) for r in merged_s2_pass}
            merged_s1_rej = read_jsonl(s1_rej) + read_jsonl(r_s1_rej)
            merged_s2_rej = [r for r in read_jsonl(r_s2_rej) if str(r["card_id"]) not in retry_acc_ids]
            write_jsonl(s2_pass, merged_s2_pass)
            write_jsonl(s1_rej, merged_s1_rej)
            write_jsonl(s2_rej, merged_s2_rej)

        # Final deterministic quota selection & rejection stats (CPU-only)
        _invoke_stage(
            "select_final",
            [
                "--train-per-lang",
                str(args.train_per_lang),
                "--train-min-real-per-lang",
                str(args.train_min_real_per_lang),
                "--val-per-lang",
                str(args.val_per_lang),
                "--val-min-real-per-lang",
                str(args.val_min_real_per_lang),
            ],
            stderr_name="select_final_stderr.log",
        )
        _log(f"Stage E4-B2 full orchestration completed in {time.perf_counter() - t_start:.1f}s.")
    finally:
        _set_log_file(None)


def run_select_final_stage(args: argparse.Namespace) -> dict[str, Any]:
    """Pure-CPU finalization stage: strict stratified quota sampling + `rejection_stats.json`."""
    raw_dir = args.run_dir / "raw"
    s1_rej = read_jsonl(raw_dir / "stage1_rejected.jsonl") if (raw_dir / "stage1_rejected.jsonl").is_file() else []
    s2_pass = read_jsonl(raw_dir / "stage2_passed.jsonl") if (raw_dir / "stage2_passed.jsonl").is_file() else []
    s2_rej = read_jsonl(raw_dir / "stage2_rejected.jsonl") if (raw_dir / "stage2_rejected.jsonl").is_file() else []

    train_final, val_final = select_stratified_quotas(
        s2_pass,
        train_per_lang=args.train_per_lang,
        train_min_real_per_lang=args.train_min_real_per_lang,
        val_per_lang=args.val_per_lang,
        val_min_real_per_lang=args.val_min_real_per_lang,
        seed=args.seed,
    )
    write_jsonl(raw_dir / "e4_train_final.jsonl", train_final)
    write_jsonl(raw_dir / "e4_val_final.jsonl", val_final)

    accepted_ids = {str(r["card_id"]) for r in s2_pass}
    all_rejected = [r for r in s1_rej if str(r["card_id"]) not in accepted_ids] + [
        r for r in s2_rej if str(r["card_id"]) not in accepted_ids
    ]
    write_jsonl(raw_dir / "teacher_rejected.jsonl", all_rejected)

    stats = compute_rejection_stats(
        stage1_rejected=s1_rej,
        stage2_passed=s2_pass,
        stage2_rejected=s2_rej,
        train_final=train_final,
        val_final=val_final,
    )
    (raw_dir / "rejection_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _log(
        f"select_final complete: train={len(train_final)}, val={len(val_final)}, "
        f"rejected={len(all_rejected)}, overall_reject_rate={stats['overall']['overall_reject_rate']:.2%}"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage E4-B2: Teacher (Qwen3.5-27B) + 3rd semantic filter (EuroLLM-22B) on H100 vLLM."
    )
    parser.add_argument(
        "--stage",
        choices=("full", "teacher_gen", "eurollm_filter", "select_final"),
        default="full",
        help="Execution stage; 'full' orchestrates separate clean subprocesses for VRAM isolation.",
    )
    parser.add_argument("--candidates-dir", type=Path, required=True)
    parser.add_argument(
        "--real-dir",
        type=Path,
        default=None,
        help="Optional directory with E4-B1 outputs (real_train.jsonl, real_val.jsonl) when using build_e4_data staging layout.",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--src-root", type=Path, default=Path("/content/e4b2/repo"))
    parser.add_argument("--git-commit", type=str, default="unknown")

    parser.add_argument("--teacher-repo", type=str, default=TEACHER_PRIMARY_REPO)
    parser.add_argument("--teacher-rev", type=str, default=None)
    parser.add_argument(
        "--teacher-fallback",
        type=str,
        default=None,
        help=f"Optional fallback teacher repo (e.g. {TEACHER_FALLBACK_REPO}).",
    )
    parser.add_argument("--filter-repo", type=str, default=FILTER_PRIMARY_REPO)
    parser.add_argument("--filter-rev", type=str, default=None)
    parser.add_argument(
        "--filter-fallback",
        type=str,
        default=None,
        help=f"Optional fallback 3rd semantic filter repo (e.g. {FILTER_FALLBACK_REPO}).",
    )

    parser.add_argument("--smoke-100", action="store_true", help="Run 100-card stratified smoke test first.")
    parser.add_argument("--continue-after-smoke", action="store_true")
    parser.add_argument("--max-stage2-retries", type=int, default=1)

    parser.add_argument("--input-files", nargs="+", type=Path, default=None)
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--retry-from-stage2", type=Path, default=None)
    parser.add_argument("--out-passed", type=Path, default=None)
    parser.add_argument("--out-rejected", type=Path, default=None)
    parser.add_argument("--stats-out", type=Path, default=None)
    parser.add_argument("--attempt-offset", type=int, default=1)

    parser.add_argument("--train-per-lang", type=int, default=E4_TRAIN_PER_LANG)
    parser.add_argument("--train-min-real-per-lang", type=int, default=E4_TRAIN_MIN_REAL_PER_LANG)
    parser.add_argument("--val-per-lang", type=int, default=E4_VAL_PER_LANG)
    parser.add_argument("--val-min-real-per-lang", type=int, default=E4_VAL_MIN_REAL_PER_LANG)

    parser.add_argument("--vllm-gpu-mem-util", type=float, default=0.90)
    parser.add_argument("--vllm-max-model-len", type=int, default=4096)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--batch-chunk-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=E4B2_SEED)
    parser.add_argument(
        "--budget-limit-s",
        type=float,
        default=DEFAULT_E4B2_BUDGET_LIMIT_S,
        help="Wall budget in seconds; auto-stops at 80%%.",
    )
    args = parser.parse_args()

    if args.stage == "full":
        run_full_e4b2_orchestrator(args)
        return

    raw_dir = args.run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _set_log_file(args.run_dir / "stdout.log")
    try:
        _assert_no_quarantined_test_files(args.src_root)
        _assert_no_quarantined_test_files(args.candidates_dir)

        if args.stage == "teacher_gen":
            t_repo, t_rev = _resolve_model_pair(
                args.teacher_repo, args.teacher_rev, args.teacher_fallback, TEACHER_FALLBACK_REV, "teacher_repo"
            )
            if args.input_files:
                in_files = args.input_files
            else:
                tr_f, va_f = resolve_e4b2_candidate_files(args.candidates_dir, args.real_dir, require_val=False)
                in_files = tr_f + va_f
            stats = run_teacher_gen_stage(
                candidates_paths=in_files,
                out_passed=args.out_passed or (raw_dir / "stage1_passed.jsonl"),
                out_rejected=args.out_rejected or (raw_dir / "stage1_rejected.jsonl"),
                teacher_repo=t_repo,
                teacher_rev=t_rev,
                retry_from_stage2=args.retry_from_stage2,
                chunk_size=args.batch_chunk_size,
                gpu_memory_utilization=args.vllm_gpu_mem_util,
                max_model_len=args.vllm_max_model_len,
                tensor_parallel_size=args.tensor_parallel_size,
                seed=args.seed,
                attempt_offset=args.attempt_offset,
            )
            if args.stats_out is not None:
                args.stats_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8", newline="\n")
        elif args.stage == "eurollm_filter":
            f_repo, f_rev = _resolve_model_pair(
                args.filter_repo, args.filter_rev, args.filter_fallback, FILTER_FALLBACK_REV, "filter_repo"
            )
            stats = run_eurollm_filter_stage(
                input_jsonl=args.input_jsonl or (raw_dir / "stage1_passed.jsonl"),
                out_passed=args.out_passed or (raw_dir / "stage2_passed.jsonl"),
                out_rejected=args.out_rejected or (raw_dir / "stage2_rejected.jsonl"),
                filter_repo=f_repo,
                filter_rev=f_rev,
                chunk_size=args.batch_chunk_size,
                gpu_memory_utilization=args.vllm_gpu_mem_util,
                max_model_len=args.vllm_max_model_len,
                tensor_parallel_size=args.tensor_parallel_size,
                seed=args.seed,
            )
            if args.stats_out is not None:
                args.stats_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8", newline="\n")
        elif args.stage == "select_final":
            run_select_final_stage(args)
    finally:
        _set_log_file(None)


if __name__ == "__main__":
    main()
