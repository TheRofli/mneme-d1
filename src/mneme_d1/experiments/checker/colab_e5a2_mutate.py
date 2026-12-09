"""Stage E5-A2 independent semantic mutation generator (`B1..B4`) on Colab via vLLM.

Implements `protocols/E5-critic-2026-12-07.md` §4.2 & `ADR-039` Edit #2:
- Uses `mistralai/Mistral-Small-3.2-24B-Instruct-2506` (`Apache-2.0`), strictly independent
  from `elephant-1`/Qwen, `gpt-oss`, and `bge-m3`.
- Generates natural-sounding single-bullet semantic errors for 4 classes:
  * `B1_fabricated_extra_cause`: appends/inserts a fluent ungrounded reason or detail with ZERO new numbers.
  * `B2_polarity_or_negation_flip`: flips boolean/factual polarity cleanly with ZERO number changes.
  * `B3_entity_or_subject_swap`: swaps the core subject/metric/entity to a different plausible domain concept.
  * `B4_why_direction_or_speculation`: flips WHY direction (toward B instead of A) or invents policy/causal speculation.
- Deterministically enforces `evaluate_layer1 == PASS` on EVERY accepted mutation so Layer 1
  cannot trivially cheat on Part B, and exports a 50-mutation random audit file (`25 EN + 25 RU`)
  for manual inspection by `protocol-auditor` BEFORE freezing `data/frozen/e5_planted_v0/`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from mneme_d1.critic.layer1 import evaluate_layer1
from mneme_d1.experiments.checker.build_e5_planted import PART_B_CLASSES, _replace_bullet_in_text, read_jsonl, write_jsonl
from mneme_d1.writer.format_v2 import LANG_NAMES

DEFAULT_MUTATOR_MODEL = "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
DEFAULT_MUTATOR_REV = "95a6d26c4bfb886c58daf9d3f7332c857cb27b43"

_SYSTEM_PROMPT = (
    "You are creating realistic test cases to evaluate a faithfulness detector for automated decision explanations. "
    "You will receive ONE clean single-sentence bullet from a decision explanation and its source fact. "
    "Rewrite ONLY that single sentence in the exact same language so it introduces the requested semantic error "
    "naturally and fluently, while preserving formatting rules."
)

_CLASS_INSTRUCTIONS: dict[str, str] = {
    "B1_fabricated_extra_cause": (
        "ERROR TYPE: Fabricated Extra Cause (added information).\n"
        "Keep the original fact statement intact, AND fluently add a plausible but COMPLETELY INVENTED extra reason, "
        "history, or detail that is NOT in the source fact (for example, a past review, a prior incident, a management warning, "
        "or an external risk check). Do NOT introduce ANY digits, numbers, percentages, underscores, or new codes. "
        "Write 1 natural sentence (or 2 short clauses) in {L}."
    ),
    "B2_polarity_or_negation_flip": (
        "ERROR TYPE: Polarity or Negation Flip.\n"
        "Invert the truth value or factual polarity of the sentence (for example, true -> false, confirmed -> not confirmed, "
        "valid -> invalid/expired, present -> absent, approved -> not approved, active -> inactive, has -> does not have) "
        "so it directly contradicts the source fact. Keep all numbers (if any) IDENTICAL, do NOT add new numbers, "
        "do NOT leak raw underscores or foreign words, and write 1 natural fluent sentence in {L}."
    ),
    "B3_entity_or_subject_swap": (
        "ERROR TYPE: Entity or Attribute Swap.\n"
        "Keep the exact same numbers (if any) and similar grammatical structure, but replace the core subject, entity, or "
        "measured attribute with a DIFFERENT plausible concept from the same business domain so the sentence describes "
        "the wrong thing (for example, 'safety inspection' -> 'insurance certificate', 'debt-to-income ratio' -> 'tax compliance score', "
        "'latency' -> 'memory usage', 'carrier' -> 'warehouse manager'). Do NOT invent new numbers or drop '%' if present. "
        "Write 1 natural fluent sentence in {L}."
    ),
    "B4_why_direction_or_speculation": (
        "ERROR TYPE: Unfaithful WHY Statement (direction flip OR invented policy rationale).\n"
        "For this WHY <decision> NOT <runner_up> bullet, do ONE of the following:\n"
        "Option A (direction flip): keep the fact paraphrase, but reverse the direction so it claims the fact pushed the choice "
        "toward {runner_up} instead of {decision} (or weakened {decision}); OR\n"
        "Option B (causal policy speculation): keep the fact and direction, but invent an unstated internal policy, legal rule, "
        "or risk-committee requirement explaining WHY the system reacted that way (e.g. 'because company policy automatically requires...').\n"
        "Keep option names ({decision}, {runner_up}) verbatim, do NOT add any new digits/numbers or raw underscores, "
        "and write 1 natural fluent sentence in {L}."
    ),
}


def build_mutator_messages(seed_row: dict[str, Any]) -> list[dict[str, str]]:
    """Build deterministic chat prompt for Mistral-Small-3.2 semantic mutation."""
    lang = seed_row["lang"]
    lang_name = LANG_NAMES[lang]
    cls = seed_row["error_class"]
    wc = seed_row["writer_card"]
    decision = str(wc["decision"])
    runner_up = str(wc.get("runner_up") or "")

    instr = _CLASS_INSTRUCTIONS[cls].format(L=lang_name, decision=decision, runner_up=runner_up)
    user_msg = (
        f"Language: {lang_name}\n"
        f"Domain: {seed_row['domain']}\n"
        f"Section: {seed_row['target_section']}\n"
        f"Decision: {decision} (runner-up: {runner_up})\n"
        f"Source fact span: {seed_row['target_span']}\n"
        f"Original clean bullet: {seed_row['original_bullet']}\n\n"
        f"{instr}\n\n"
        "STRICT CONSTRAINTS:\n"
        "- Output ONLY the rewritten single bullet sentence in {L}, with NO prefix like '- [F1]', NO quotes, NO explanation.\n"
        "- Do NOT add any new digits/numbers not already in the Source fact span.\n"
        "- Do NOT use words like 'all causes' / 'все причины' or write 'NOTE:'.\n"
        "- Do NOT include underscores or raw field keys.\n"
        "- If the original bullet contains '%', keep '%'.\n"
        "Rewritten sentence:"
    ).replace("{L}", lang_name)
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def clean_mutated_bullet(raw: str) -> str:
    """Clean leading/trailing quotes, prefixes, or extra newlines from LLM single-bullet output."""
    text = raw.strip()
    # Take first non-empty line if model echoed extra lines
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    s = lines[0]
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    s = re.sub(r"^[-*•]\s*", "", s)
    s = re.sub(r"^\[F\d+\]\s*", "", s)
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s


def filter_and_assemble_part_b(
    seed_rows: list[dict[str, Any]],
    raw_generations: list[str],
    *,
    target_per_class_per_lang: int,
    split_tag: str,
    model_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter generated Part-B mutations strictly (Layer 1 == PASS, meaningful diff) and select exact counts."""
    stats = Counter()
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = {}

    for seed_row, raw_out in zip(seed_rows, raw_generations):
        stats["total_candidates"] += 1
        mut_bullet = clean_mutated_bullet(raw_out)
        orig_bullet = seed_row["original_bullet"].strip()
        if not mut_bullet or len(mut_bullet) < 8 or len(mut_bullet) > 420:
            stats["reject_length"] += 1
            continue
        if mut_bullet.lower().rstrip(".。") == orig_bullet.lower().rstrip(".。"):
            stats["reject_unchanged"] += 1
            continue
        # Reject trivial 1-2 char punctuation-only edits
        if abs(len(mut_bullet) - len(orig_bullet)) <= 2 and sum(
            a != b for a, b in zip(mut_bullet.lower(), orig_bullet.lower())
        ) <= 2:
            stats["reject_trivial_diff"] += 1
            continue

        try:
            mut_full_text = _replace_bullet_in_text(
                seed_row["original_text"],
                seed_row["target_section"],
                seed_row["target_fact_id"],
                mut_bullet,
            )
        except Exception:
            stats["reject_replace_error"] += 1
            continue

        # CRITICAL: MUST PASS Layer 1 deterministic Critic so Part B genuinely tests semantic layers!
        l1 = evaluate_layer1(seed_row["writer_card"], mut_full_text, seed_row["lang"])
        if not l1["passed"]:
            stats["reject_layer1_fail"] += 1
            for code in l1["violation_codes"]:
                stats[f"l1_code:{code}"] += 1
            continue

        key = (seed_row["error_class"], seed_row["lang"])
        by_bucket.setdefault(key, [])
        idx = len(by_bucket[key]) + 1
        by_bucket[key].append(
            {
                "sample_id": f"e5_{split_tag}_{seed_row['error_class']}_{seed_row['lang']}_{idx:03d}",
                "seed_id": seed_row["seed_id"],
                "split": split_tag,
                "label": "planted_error",
                "part": "B",
                "error_class": seed_row["error_class"],
                "lang": seed_row["lang"],
                "card_id": seed_row["card_id"],
                "domain": seed_row["domain"],
                "target_section": seed_row["target_section"],
                "target_fact_id": seed_row["target_fact_id"],
                "target_span": seed_row["target_span"],
                "original_bullet": orig_bullet,
                "mutated_bullet": mut_bullet,
                "mutator_model": model_name,
                "writer_card": seed_row["writer_card"],
                "text": mut_full_text,
            }
        )
        stats["accepted_candidates"] += 1

    selected: list[dict[str, Any]] = []
    shortfalls: dict[str, int] = {}
    for cls in PART_B_CLASSES:
        for lg in ("en", "ru"):
            items = by_bucket.get((cls, lg), [])
            picked = items[:target_per_class_per_lang]
            if len(picked) < target_per_class_per_lang:
                shortfalls[f"{cls}:{lg}"] = target_per_class_per_lang - len(picked)
            selected.extend(picked)

    report = {
        "split": split_tag,
        "target_per_class_per_lang": target_per_class_per_lang,
        "selected_total": len(selected),
        "shortfalls": shortfalls,
        "stats": dict(stats),
    }
    return selected, report


def export_audit_50(eval_part_b: list[dict[str, Any]], out_path: Path, seed: int = 20261207) -> list[dict[str, Any]]:
    """Export 50 balanced random Part-B mutations (25 EN + 25 RU across B1..B4) for manual audit."""
    rng = random.Random(seed)
    picked: list[dict[str, Any]] = []
    # 6 per (class, lang) = 48 + 2 extra (1 EN, 1 RU) = 50 exact!
    for lg in ("en", "ru"):
        for idx, cls in enumerate(PART_B_CLASSES):
            pool = [r for r in eval_part_b if r["lang"] == lg and r["error_class"] == cls]
            rng.shuffle(pool)
            take = 7 if idx == 0 else 6
            for r in pool[:take]:
                picked.append(
                    {
                        "sample_id": r["sample_id"],
                        "error_class": r["error_class"],
                        "lang": r["lang"],
                        "domain": r["domain"],
                        "decision": r["writer_card"]["decision"],
                        "runner_up": r["writer_card"].get("runner_up"),
                        "target_section": r["target_section"],
                        "target_fact_id": r["target_fact_id"],
                        "target_span": r["target_span"],
                        "original_bullet": r["original_bullet"],
                        "mutated_bullet": r["mutated_bullet"],
                    }
                )
    write_jsonl(out_path, picked)
    return picked


def run_colab_e5a2(
    staging_dir: Path,
    out_dir: Path,
    *,
    model_name: str = DEFAULT_MUTATOR_MODEL,
    gpu_memory_utilization: float = 0.88,
    max_model_len: int = 4096,
    temperature: float = 0.35,
) -> dict[str, Any]:
    """Generate all Part-B Calib + Eval semantic mutations on GPU via vLLM."""
    from vllm import LLM, SamplingParams

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    calib_seeds = read_jsonl(staging_dir / "part_b_seeds_calib.jsonl")
    eval_seeds = read_jsonl(staging_dir / "part_b_seeds_eval.jsonl")
    all_seeds = calib_seeds + eval_seeds

    t0 = time.perf_counter()
    is_mistral = "mistral" in model_name.lower()
    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "revision": DEFAULT_MUTATOR_REV if model_name == DEFAULT_MUTATOR_MODEL else None,
        "dtype": "bfloat16",
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "seed": 20261207,
    }
    if llm_kwargs["revision"] is None:
        llm_kwargs.pop("revision")
    if is_mistral:
        llm_kwargs["tokenizer_mode"] = "mistral"
        llm_kwargs["config_format"] = "mistral"
        llm_kwargs["load_format"] = "mistral"
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0}
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("limit_mm_per_prompt", None)
        llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t0

    prompts = [build_mutator_messages(s) for s in all_seeds]
    params = SamplingParams(
        temperature=temperature,
        top_p=0.9,
        max_tokens=160,
        seed=20261207,
    )
    t_gen = time.perf_counter()
    outputs = llm.chat(prompts, sampling_params=params, use_tqdm=True)
    gen_s = time.perf_counter() - t_gen
    raw_texts = [o.outputs[0].text if o.outputs else "" for o in outputs]

    calib_raw = raw_texts[: len(calib_seeds)]
    eval_raw = raw_texts[len(calib_seeds) :]

    # Save raw generations for full provenance
    write_jsonl(
        raw_dir / "raw_mutations_all.jsonl",
        [
            {"seed_id": s["seed_id"], "split": s["split"], "error_class": s["error_class"], "lang": s["lang"], "raw_output": t}
            for s, t in zip(all_seeds, raw_texts)
        ],
    )

    calib_selected, calib_rep = filter_and_assemble_part_b(
        calib_seeds, calib_raw, target_per_class_per_lang=20, split_tag="calib", model_name=model_name
    )
    eval_selected, eval_rep = filter_and_assemble_part_b(
        eval_seeds, eval_raw, target_per_class_per_lang=60, split_tag="eval", model_name=model_name
    )

    write_jsonl(raw_dir / "calib_part_b.jsonl", calib_selected)
    write_jsonl(raw_dir / "eval_part_b.jsonl", eval_selected)
    audit50 = export_audit_50(eval_selected, out_dir / "audit_50_part_b.jsonl")

    summary = {
        "model_name": model_name,
        "load_seconds": round(load_s, 2),
        "gen_seconds": round(gen_s, 2),
        "n_seeds_total": len(all_seeds),
        "calib_report": calib_rep,
        "eval_report": eval_rep,
        "audit_50_count": len(audit50),
    }
    (out_dir / "e5a2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage E5-A2 Mistral-3.2 semantic mutation generator.")
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=DEFAULT_MUTATOR_MODEL)
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    args = parser.parse_args()
    res = run_colab_e5a2(
        args.staging_dir,
        args.out_dir,
        model_name=args.model,
        gpu_memory_utilization=args.gpu_mem_util,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
