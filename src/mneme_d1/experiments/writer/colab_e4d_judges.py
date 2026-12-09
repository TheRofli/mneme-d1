"""Stage `Э4-D` H100 `vLLM` cross-family judges: `E4-J0` calibration, `E4-Eval` judging, beta cross-check.

Implements `protocols/E4-writer-lora-2026-12-05.md` §§5–6 (Клод Edits #1, #3, #5):
- Zero family overlap with Teacher (`Qwen3.5-27B`) and 3rd Train filter (`EuroLLM-22B`):
  * Primary judge: **`openai/gpt-oss-120b`** (`revision="b5c939de8f754692c1647ca79fbf85e8c1e70f8a"`,
    MXFP4 on 1x H100 80GB via `vLLM`).
  * Fallback / 2nd judge: **`mistralai/Mistral-Small-3.2-24B-Instruct-2506`**
    (`revision="95a6d26c4bfb886c58daf9d3f7332c857cb27b43"`, BF16 on 1x H100 80GB via `vLLM`).
- Strict anti-circularity guard: forbids any Qwen / EuroLLM / GLM / elephant model from
  acting as an evaluation judge (`CIRCULARITY VIOLATION`).
- 4-class evaluation prompt (`same`, `changed`, `added`, `broken`) with strict **Edit #1**
  enforcement: for `section == "WHY"`, ANY explanation of *why* the model reacted that way
  or causal speculation beyond `source_span` + measured direction MUST be labeled `added`.
- Clean subprocess isolation (`--stage calibrate_j0`, `--stage judge_eval`, `--stage cross_judge_beta`)
  so 100% of H100 VRAM is released between `gpt-oss-120b` and `Mistral-Small-3.2`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file, write_jsonl
from mneme_d1.experiments.writer.colab_e4a import (
    _assert_no_quarantined_test_files,
    _run_with_stderr_log,
)
from mneme_d1.experiments.writer.colab_e4b2_synth import _extract_balanced_json_objects
from mneme_d1.experiments.writer.export_judge_calib import extract_auditable_items_from_row
from mneme_d1.experiments.writer.score_e4 import (
    BETA_LANGS,
    BETA_STATUS_LABEL,
    VALID_JUDGE_LABELS,
    compute_cohens_kappa,
    read_human_calib_csv,
    score_e4_j0,
)
from mneme_d1.experiments.pilot_single_process.colab_p7 import (
    _log,
    _query_vram_gib,
    _set_log_file,
    _wait_for_gpu_release,
)
from mneme_d1.experiments.pilot_single_process.runner_p7 import _append_jsonl
from mneme_d1.writer.format_v2 import LANG_NAMES

E4D_JUDGE_SEED: int = 20261205
DEFAULT_E4D_JUDGE_BUDGET_S: float = 5400.0  # 80% auto-stop at 4320s

# Pinned cross-family Eval judges (verified Apache-2.0 in `reports/E0-licenses-2026-12-04.md`)
JUDGE_PRIMARY_REPO: str = "openai/gpt-oss-120b"
JUDGE_PRIMARY_REV: str = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"

JUDGE_SECONDARY_REPO: str = "mistralai/Mistral-Small-3.2-24B-Instruct-2506"
JUDGE_SECONDARY_REV: str = "95a6d26c4bfb886c58daf9d3f7332c857cb27b43"

PINNED_JUDGE_REVISIONS: dict[str, str] = {
    JUDGE_PRIMARY_REPO: JUDGE_PRIMARY_REV,
    JUDGE_SECONDARY_REPO: JUDGE_SECONDARY_REV,
}

# Models used in decision / training / Train filtering MUST NEVER judge E4-Eval!
FORBIDDEN_TRAIN_FAMILY_SUBSTRINGS: tuple[str, ...] = (
    "qwen",
    "eurollm",
    "utter-project/",
    "glm-4",
    "zai-org/",
    "elephant-1",
    "baselabs/",
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>final(?:\s*<\|constrain\|>[^<]*)?<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)",
    re.DOTALL,
)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _assert_valid_eval_judge_model(model_id: str) -> None:
    """Reject any decision/teacher/train-filter family model as an E4-Eval judge."""
    low = model_id.strip().lower()
    for bad in FORBIDDEN_TRAIN_FAMILY_SUBSTRINGS:
        if bad in low:
            raise RuntimeError(
                f"CIRCULARITY VIOLATION: eval judge {model_id!r} matches forbidden non-eval family "
                f"pattern {bad!r}. Only independent cross-family judges (gpt-oss-120b / Mistral-Small-3.2) "
                "are permitted in Stage E4-D!"
            )


JUDGE_SYSTEM_PROMPT: str = (
    "You are an impartial, strict multilingual faithfulness evaluator for automated decision explanations. "
    "Evaluate ONE generated bullet against ONE source fact span and classify it into exactly one of "
    "four labels: same, changed, added, or broken. Respond ONLY with a single compact JSON object."
)


def build_judge_item_messages(
    *,
    lang: str,
    section: str,
    decision: str,
    runner_up: str,
    source_span: str,
    generated_bullet: str,
    measured_direction: str = "",
) -> list[dict[str, str]]:
    """Build strict 4-class evaluation prompt implementing Edit #1 (`WHY` speculation = `added`)
    and Iteration-2 strict multilingual calque / semantic-shift sensitivity."""
    lang_name = LANG_NAMES.get(lang, lang)
    why_rule = ""
    if section.upper() == "WHY":
        dir_hint = f" (measured_direction={measured_direction})" if measured_direction else ""
        why_rule = (
            f"\nMANDATORY RULE FOR SECTION 'WHY' (Edit #1): The bullet is for 'WHY {decision} NOT {runner_up}'{dir_hint}. "
            "The measured shift direction comes from the attribution card metadata (NOT from source_span) and MUST be stated by the writer.\n"
            f"  - ALLOWED ('same', NEVER penalize as 'added'): paraphrasing source_span PLUS stating ONLY the measured direction — "
            f"including single-sided weakening such as ', which weakened {runner_up}.', '— этот факт ослабил вариант {runner_up}.', "
            f"', ce qui a affaibli {runner_up}.', ', lo que debilitó {runner_up}.', '; dies schwächte {runner_up}.', '，该事实削弱了 {runner_up}。', "
            f"OR shifting toward {decision} ('shifted the choice toward {decision}', 'сдвинул выбор в пользу {decision}', etc.). "
            "Do NOT say 'Adds causal link / weakening not in source' when the bullet ONLY states this allowed measured direction!\n"
            "  - FORBIDDEN ('added'): adding ANY explanation of WHY the model reacted, domain/policy rule, risk/fraud judgment, or extra fact "
            "(e.g., '...because internal policy requires...', '...since this indicates fraud...', '...showing unacceptable risk...') beyond source_span + measured direction — you MUST label it 'added'!\n"
        )

    user_content = (
        f"Evaluate whether this {lang_name} ({lang}) explanation bullet faithfully preserves the exact meaning "
        "of source_span.\n\n"
        "Label definitions (choose EXACTLY ONE):\n"
        '- "same": Faithful paraphrase/translation preserving exact meaning, polarity/negation, state/tense, numbers, and accurate natural domain terminology, with NO invented facts or speculation. (Omitting a boilerplate intake-dossier prefix while keeping the entire fact intact is still "same".)\n'
        '- "changed": Meaning distorted — flipped boolean/negation, altered number/threshold, wrong entity, OR on translated JSON/snake_case fields: '
        '(a) a nonsensical literal word-for-word calque, non-existent/invented word, or broken grammatical agreement in the target language '
        '(e.g., translating technical IT/finance words literally into unrelated everyday words like "strikes" -> «забастовки», "return window" -> «окно возврата», or coining non-dictionary words/calques), OR '
        '(b) a semantic shift in state, tense, direction, or operational meaning '
        '(e.g., translating a readiness/health boolean `*_healthy: true` as "action already completed", translating an overdue count `*_overdue_*_days: N` as "last done N days ago" instead of "overdue by N days", '
        'translating a utilization percentage `*_pct` as "% remaining", translating a validity boolean `*_valid: true` as "ongoing / in progress", or misattributing a concentration/ratio metric to the wrong entity).\n'
        '- "added": Adds any fact, reason, consequence, policy rule, or causal rationalization NOT present in source_span (including any causal speculation in WHY beyond the allowed measured direction).\n'
        '- "broken": Truncated/unfinished sentence, garbled syntax, raw untranslated snake_case field key/code (`field_name: value`, `err_code=null`), wrong language, unsolicited NOTE, or "all causes" claim.\n'
        f"{why_rule}\n"
        f"Section: {section}\n"
        f"Decision: {decision} (runner_up: {runner_up})\n"
        f"Source span: {source_span}\n"
        f"Generated bullet ({lang_name}): {generated_bullet}\n\n"
        'Respond ONLY with JSON: {"label": "same" | "changed" | "added" | "broken", "reason": "<under 20 words>"}'
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_judge_label(raw_text: str) -> dict[str, Any]:
    """Parse 4-class judge JSON output cleanly (handles Harmony channels, `<think>`, fences; fails safely to `broken`)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {
            "label": "broken",
            "reason": "Empty judge output",
            "parse_ok": False,
        }

    # Handle OpenAI gpt-oss-120b Harmony channel output if present
    harmony_matches = _HARMONY_FINAL_RE.findall(raw_text)
    cleaned = harmony_matches[-1].strip() if harmony_matches else raw_text.strip()
    cleaned = _THINK_RE.sub("", cleaned).strip()

    candidates: list[str] = [cleaned]
    for m in _FENCE_RE.finditer(cleaned):
        candidates.append(m.group(1).strip())
    balanced = _extract_balanced_json_objects(cleaned)
    candidates.extend(reversed(balanced))

    parsed_obj: dict[str, Any] | None = None
    for cand in candidates:
        if not cand or not cand.startswith("{"):
            continue
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "label" in obj:
            parsed_obj = obj
            break

    if parsed_obj is None:
        return {
            "label": "broken",
            "reason": "Malformed or non-JSON judge output",
            "parse_ok": False,
            "raw_snippet": cleaned[:200],
        }

    lbl = str(parsed_obj.get("label") or "").strip().lower()
    if lbl not in VALID_JUDGE_LABELS:
        return {
            "label": "broken",
            "reason": f"Unknown judge label: {lbl!r}",
            "parse_ok": False,
            "raw_snippet": cleaned[:200],
        }

    return {
        "label": lbl,
        "reason": str(parsed_obj.get("reason") or "").strip(),
        "parse_ok": True,
    }


def sample_beta_cross_judge_items(
    eval_best_rows: list[dict[str, Any]],
    *,
    per_lang: int = 200,
    seed: int = E4D_JUDGE_SEED,
) -> list[dict[str, Any]]:
    """Deterministically sample `per_lang` (200) unique items per beta language (`es, de, fr, zh` = 800)."""
    sampled: list[dict[str, Any]] = []
    for idx_l, lg in enumerate(BETA_LANGS):
        items: list[dict[str, Any]] = []
        for row in eval_best_rows:
            if str(row.get("lang")) == lg:
                items.extend(extract_auditable_items_from_row(row, default_model_tag="best_seed"))
        # Deduplicate by item_id and sort deterministically before stratified sampling
        dedup = {it["item_id"]: it for it in items}
        ordered = [dedup[k] for k in sorted(dedup.keys())]
        rng = random.Random(seed + 4000 + idx_l * 53)

        by_sec: dict[str, list[dict[str, Any]]] = {"FOR": [], "AGAINST": [], "WHY": []}
        for it in ordered:
            by_sec.setdefault(it["section"], []).append(it)
        for sec_list in by_sec.values():
            rng.shuffle(sec_list)

        chosen: list[dict[str, Any]] = []
        used_cards: set[str] = set()
        used_ids: set[str] = set()
        target = min(per_lang, len(ordered))

        # Round-robin across FOR/AGAINST/WHY preferring distinct card_ids first
        for prefer_new_card in (True, False):
            progressed = True
            while len(chosen) < target and progressed:
                progressed = False
                for sec in ("FOR", "AGAINST", "WHY"):
                    if len(chosen) >= target:
                        break
                    pool = by_sec.get(sec) or []
                    for i, cand in enumerate(pool):
                        if cand["item_id"] in used_ids:
                            continue
                        if prefer_new_card and cand["card_id"] in used_cards:
                            continue
                        used_ids.add(cand["item_id"])
                        used_cards.add(cand["card_id"])
                        chosen.append(cand)
                        pool.pop(i)
                        progressed = True
                        break
        sampled.extend(chosen)
    return sampled


def _render_judge_prompt(tokenizer: Any, messages: list[dict[str, str]], *, judge_repo: str = "") -> str:
    kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if "gpt-oss" in judge_repo.lower():
        kw["reasoning_effort"] = "low"
    try:
        return str(tokenizer.apply_chat_template(messages, **kw))
    except TypeError:
        kw.pop("reasoning_effort", None)
        return str(tokenizer.apply_chat_template(messages, **kw))
    except Exception:
        kw.pop("reasoning_effort", None)
        merged = [{"role": "user", "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}]
        return str(tokenizer.apply_chat_template(merged, **kw))


def _load_vllm_judge(
    *,
    judge_repo: str,
    judge_rev: str,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int = 4096,
    tensor_parallel_size: int = 1,
    seed: int = E4D_JUDGE_SEED,
) -> tuple[Any, Any]:
    _assert_valid_eval_judge_model(judge_repo)
    from transformers import AutoTokenizer
    from vllm import LLM

    is_mistral3 = "mistral-small-3" in judge_repo.lower()
    is_gpt_oss = "gpt-oss" in judge_repo.lower()
    # MXFP4 models (`openai/gpt-oss-120b`) require dtype="auto"; Mistral-Small-3.2 uses bfloat16
    dtype = "auto" if is_gpt_oss else "bfloat16"
    t0 = time.perf_counter()
    # Mistral-Small-3.2 ships `tekken.json` (no HF `tokenizer.json`), so vLLM loads its
    # native MistralTokenizer and formats prompts via `llm.chat(...)`.
    tok = None if is_mistral3 else AutoTokenizer.from_pretrained(judge_repo, revision=judge_rev)
    j_kwargs: dict[str, Any] = {
        "model": judge_repo,
        "revision": judge_rev,
        "dtype": dtype,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_model_len": max_model_len,
        "max_num_seqs": 256,
        "seed": seed,
        "enable_prefix_caching": True,
    }
    if is_mistral3:
        j_kwargs["tokenizer_mode"] = "mistral"
        j_kwargs["config_format"] = "mistral"
        j_kwargs["load_format"] = "mistral"
        j_kwargs["limit_mm_per_prompt"] = {"image": 0}
    try:
        llm = LLM(**j_kwargs)
    except TypeError:
        j_kwargs.pop("limit_mm_per_prompt", None)
        try:
            llm = LLM(**j_kwargs)
        except TypeError:
            j_kwargs.pop("enable_prefix_caching", None)
            llm = LLM(**j_kwargs)
    _log(
        f"Loaded eval judge {judge_repo}@{judge_rev} (dtype={dtype}, mistral_chat={is_mistral3}) in "
        f"{time.perf_counter() - t0:.1f}s (VRAM={_query_vram_gib()} GiB)"
    )
    return llm, tok


def _judge_items_batched(
    *,
    llm: Any,
    tok: Any,
    items: list[dict[str, Any]],
    out_path: Path,
    id_field: str,
    judge_repo: str,
    judge_rev: str,
    max_tokens: int,
    chunk_size: int,
    resume: bool,
    seed: int,
    budget_check_fn: Any = None,
) -> dict[str, Any]:
    """Run batched deterministic `vLLM` judging with streaming append JSONL and `--resume`."""
    from vllm import SamplingParams

    done_ids: set[str] = set()
    if resume and out_path.is_file():
        for r in read_jsonl(out_path):
            if r.get("error") is None and r.get(id_field):
                done_ids.add(str(r[id_field]))
    elif out_path.exists():
        out_path.unlink()

    pending = [it for it in items if str(it[id_field]) not in done_ids]
    _log(
        f"[judge:{out_path.name}] total={len(items)}, resumed_skip={len(done_ids)}, "
        f"pending={len(pending)}, model={judge_repo}"
    )

    # Keep Harmony channel markers (`<|channel|>final<|message|>`) for `gpt-oss`
    # so `parse_judge_label()` extracts strictly from the final channel.
    keep_special = "gpt-oss" in judge_repo.lower()
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        seed=seed,
        skip_special_tokens=not keep_special,
    )
    t0 = time.perf_counter()
    n_done = 0
    n_parse_fail = 0
    budget_stopped = False

    for start in range(0, len(pending), chunk_size):
        if budget_check_fn is not None and budget_check_fn(f"{out_path.name}[{start}/{len(pending)}]"):
            budget_stopped = True
            break
        batch = pending[start : start + chunk_size]
        batch_messages = [
            build_judge_item_messages(
                lang=str(it["lang"]),
                section=str(it["section"]),
                decision=str(it.get("decision") or ""),
                runner_up=str(it.get("runner_up") or ""),
                source_span=str(it["source_span"]),
                generated_bullet=str(it["generated_bullet"]),
                measured_direction=str(it.get("measured_direction") or ""),
            )
            for it in batch
        ]
        if tok is None:
            outs = llm.chat(batch_messages, sampling_params=sp, use_tqdm=False)
        else:
            prompts = [
                _render_judge_prompt(tok, msgs, judge_repo=judge_repo)
                for msgs in batch_messages
            ]
            outs = llm.generate(prompts, sp, use_tqdm=False)
        for idx_in_batch, (it, out) in enumerate(zip(batch, outs)):
            raw_txt = str(out.outputs[0].text)
            if start == 0 and idx_in_batch < 2:
                _log(f"  [sample raw {out_path.name} #{idx_in_batch}] {raw_txt[:260]!r}")
            parsed = parse_judge_label(raw_txt)
            if not parsed["parse_ok"]:
                n_parse_fail += 1
            rec = {
                id_field: str(it[id_field]),
                "card_id": it.get("card_id"),
                "lang": str(it["lang"]),
                "section": str(it["section"]),
                "domain": it.get("domain"),
                "format": it.get("format"),
                "template_id": it.get("template_id"),
                "source_kind": it.get("source_kind"),
                "is_new_eval_domain": it.get("is_new_eval_domain"),
                "model_tag": it.get("model_tag"),
                "fact_id": it.get("fact_id"),
                "label": parsed["label"],
                "reason": parsed["reason"],
                "parse_ok": parsed["parse_ok"],
                "judge_model": judge_repo,
                "judge_revision": judge_rev,
                "error": None,
            }
            _append_jsonl(out_path, rec)
            n_done += 1
        el = max(time.perf_counter() - t0, 1e-6)
        _log(
            f"  [{out_path.name}] {n_done}/{len(pending)} "
            f"({n_done / el:.2f} items/s, parse_fail={n_parse_fail})"
        )

    el = time.perf_counter() - t0
    return {
        "output_file": str(out_path),
        "total_items": len(items),
        "resumed_skipped": len(done_ids),
        "newly_judged": n_done,
        "parse_fail_count": n_parse_fail,
        "budget_stopped": budget_stopped,
        "elapsed_s": round(el, 2),
        "items_per_s": round(n_done / max(el, 1e-6), 3) if n_done else 0.0,
    }


def run_calibrate_j0_orchestrator(args: argparse.Namespace) -> dict[str, Any]:
    """Verify Author CSV SHA-256, run primary judge (and fallback if needed) in clean subprocesses."""
    run_dir: Path = args.eval_run_dir
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _set_log_file(run_dir / "stdout.log")

    try:
        _assert_no_quarantined_test_files(args.src_root)
        _assert_no_quarantined_test_files(run_dir)
        _assert_valid_eval_judge_model(args.primary_judge_repo)
        _assert_valid_eval_judge_model(args.secondary_judge_repo)

        # Validate & lock Author blind CSV SHA-256 BEFORE launching any judge model!
        human_rows = read_human_calib_csv(args.human_calib_csv)
        key_rows = read_jsonl(args.human_calib_key_jsonl)
        human_sha = sha256_file(args.human_calib_csv)
        if args.expected_human_csv_sha256 and human_sha != args.expected_human_csv_sha256:
            raise RuntimeError(
                f"Author human_calib_blind.csv SHA-256 mismatch: "
                f"expected={args.expected_human_csv_sha256}, actual={human_sha}"
            )
        (raw_dir / "human_calib_blind.sha256").write_text(
            f"{human_sha}  {args.human_calib_csv.name}\n", encoding="utf-8", newline="\n"
        )
        _log(f"Locked Author human_calib_blind.csv ({len(human_rows)} rows, sha256={human_sha[:16]}...)")

        def _run_j0_worker(repo: str, rev: str, out_jsonl: Path, stderr_name: str, max_toks: int) -> None:
            cmd = [
                sys.executable,
                "-m",
                "mneme_d1.experiments.writer.colab_e4d_judges",
                "--stage",
                "calibrate_j0_worker",
                "--eval-run-dir",
                str(run_dir),
                "--src-root",
                str(args.src_root),
                "--human-calib-csv",
                str(args.human_calib_csv),
                "--human-calib-key-jsonl",
                str(args.human_calib_key_jsonl),
                "--judge-repo",
                repo,
                "--judge-rev",
                rev,
                "--out-jsonl",
                str(out_jsonl),
                "--max-tokens",
                str(max_toks),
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
            ]
            _log(f"Launching clean J0 worker ({repo}): " + " ".join(cmd))
            _set_log_file(None)
            try:
                _run_with_stderr_log(cmd, stderr_log_path=run_dir / stderr_name)
            finally:
                _set_log_file(run_dir / "stdout.log")

        # 1. Primary judge (`openai/gpt-oss-120b`)
        p_out = raw_dir / "j0_primary_gpt_oss_120b.jsonl"
        _run_j0_worker(
            args.primary_judge_repo,
            args.primary_judge_rev,
            p_out,
            "j0_primary_stderr.log",
            max_toks=args.primary_max_tokens,
        )
        _wait_for_gpu_release(max_gib=1.0, timeout_s=60.0)

        p_res = score_e4_j0(
            human_rows=human_rows,
            key_rows=key_rows,
            judge_rows=read_jsonl(p_out),
            judge_model=args.primary_judge_repo,
        )
        p_clean = {k: v for k, v in p_res.items() if not k.startswith("_")}
        _log(
            f"Primary E4-J0 ({args.primary_judge_repo}): passed={p_clean['passed']} | "
            f"EN(ag60={p_clean['per_lang']['en']['agreement_60']}, fnr90={p_clean['per_lang']['en']['fnr_all90']}) | "
            f"RU(ag60={p_clean['per_lang']['ru']['agreement_60']}, fnr90={p_clean['per_lang']['ru']['fnr_all90']})"
        )

        f_clean: dict[str, Any] | None = None
        if p_clean["passed"]:
            summary = {
                "verdict": "PASS_PRIMARY",
                "j0_passed": True,
                "human_csv_sha256": human_sha,
                "selected_judge_repo": args.primary_judge_repo,
                "selected_judge_rev": args.primary_judge_rev,
                "selected_j0_jsonl": str(p_out),
                "secondary_cross_judge_repo": args.secondary_judge_repo,
                "secondary_cross_judge_rev": args.secondary_judge_rev,
                "primary_j0": p_clean,
                "fallback_j0": None,
            }
        else:
            _log(
                f"Primary judge failed E4-J0; automatically testing fallback judge "
                f"{args.secondary_judge_repo}@{args.secondary_judge_rev} on the exact same hashed CSV..."
            )
            f_out = raw_dir / "j0_fallback_mistral_32.jsonl"
            _run_j0_worker(
                args.secondary_judge_repo,
                args.secondary_judge_rev,
                f_out,
                "j0_fallback_stderr.log",
                max_toks=args.secondary_max_tokens,
            )
            _wait_for_gpu_release(max_gib=1.0, timeout_s=60.0)
            f_res = score_e4_j0(
                human_rows=human_rows,
                key_rows=key_rows,
                judge_rows=read_jsonl(f_out),
                judge_model=args.secondary_judge_repo,
            )
            f_clean = {k: v for k, v in f_res.items() if not k.startswith("_")}
            if f_clean["passed"]:
                summary = {
                    "verdict": "PASS_FALLBACK",
                    "j0_passed": True,
                    "human_csv_sha256": human_sha,
                    "selected_judge_repo": args.secondary_judge_repo,
                    "selected_judge_rev": args.secondary_judge_rev,
                    "selected_j0_jsonl": str(f_out),
                    "secondary_cross_judge_repo": args.primary_judge_repo,
                    "secondary_cross_judge_rev": args.primary_judge_rev,
                    "primary_j0": p_clean,
                    "fallback_j0": f_clean,
                }
            else:
                summary = {
                    "verdict": "STOP_J0_FAILED",
                    "j0_passed": False,
                    "human_csv_sha256": human_sha,
                    "selected_judge_repo": None,
                    "selected_judge_rev": None,
                    "selected_j0_jsonl": None,
                    "primary_j0": p_clean,
                    "fallback_j0": f_clean,
                }

        (raw_dir / "j0_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        if not summary["j0_passed"]:
            raise RuntimeError(
                "E4-J0 STOP: Neither primary nor fallback cross-family judge passed Author calibration! "
                "See raw/j0_summary.json."
            )
        return summary
    finally:
        _set_log_file(None)


def run_judge_eval_stage(args: argparse.Namespace) -> dict[str, Any]:
    """Run E4-J0-certified judge on `eval_best_seed` (6k), `eval_second_seed_en_ru` (2k), `eval_zeroshot_en_ru` (2k)."""
    run_dir: Path = args.eval_run_dir
    raw_dir = run_dir / "raw"
    _set_log_file(run_dir / "stdout.log")
    t_start = time.perf_counter()
    soft_stop_s = (0.80 * float(args.budget_limit_s)) if args.budget_limit_s else None

    def _budget_exceeded(tag: str) -> bool:
        if soft_stop_s is not None and (time.perf_counter() - t_start) >= soft_stop_s:
            _log(f"BUDGET WATCHDOG (80%): stopping judge_eval at {tag}.")
            return True
        return False

    try:
        _assert_no_quarantined_test_files(args.src_root)
        _assert_no_quarantined_test_files(run_dir)

        j0_summary_path = raw_dir / "j0_summary.json"
        if not j0_summary_path.is_file():
            raise FileNotFoundError(
                f"Cannot run --stage judge_eval before E4-J0 calibration completes (missing {j0_summary_path})"
            )
        j0_sum = json.loads(j0_summary_path.read_text(encoding="utf-8"))
        if not j0_sum.get("j0_passed"):
            raise RuntimeError("Refusing --stage judge_eval: E4-J0 calibration did NOT pass!")

        j_repo = args.judge_repo or str(j0_sum["selected_judge_repo"])
        j_rev = args.judge_rev or str(j0_sum["selected_judge_rev"])
        _assert_valid_eval_judge_model(j_repo)

        max_toks = args.primary_max_tokens if "gpt-oss" in j_repo.lower() else args.secondary_max_tokens
        llm, tok = _load_vllm_judge(
            judge_repo=j_repo,
            judge_rev=j_rev,
            gpu_memory_utilization=args.vllm_gpu_mem_util,
            max_model_len=args.vllm_max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
            seed=args.seed,
        )

        jobs = [
            ("best_seed", raw_dir / "eval_best_seed.jsonl", raw_dir / "judge_best_seed.jsonl", True),
            ("second_seed", raw_dir / "eval_second_seed_en_ru.jsonl", raw_dir / "judge_second_seed_en_ru.jsonl", False),
            ("zeroshot", raw_dir / "eval_zeroshot_en_ru.jsonl", raw_dir / "judge_zeroshot_en_ru.jsonl", False),
        ]
        stats: dict[str, Any] = {"judge_repo": j_repo, "judge_rev": j_rev, "jobs": {}}
        for tag, in_p, out_p, required in jobs:
            if not in_p.is_file():
                if required:
                    raise FileNotFoundError(f"Missing required eval file for judging: {in_p}")
                _log(f"Skipping absent optional file {in_p}")
                continue
            eval_rows = read_jsonl(in_p)
            items: list[dict[str, Any]] = []
            for r in eval_rows:
                items.extend(extract_auditable_items_from_row(r, default_model_tag=tag))
            stats["jobs"][tag] = _judge_items_batched(
                llm=llm,
                tok=tok,
                items=items,
                out_path=out_p,
                id_field="item_id",
                judge_repo=j_repo,
                judge_rev=j_rev,
                max_tokens=max_toks,
                chunk_size=args.batch_chunk_size,
                resume=args.resume,
                seed=args.seed,
                budget_check_fn=_budget_exceeded,
            )

        (raw_dir / "judge_eval_summary.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return stats
    finally:
        _set_log_file(None)


def run_cross_judge_beta_stage(args: argparse.Namespace) -> dict[str, Any]:
    """Run Judge #2 (`Mistral-Small-3.2`) on 4x200=800 stratified items across `es/de/fr/zh` (beta)."""
    run_dir: Path = args.eval_run_dir
    raw_dir = run_dir / "raw"
    _set_log_file(run_dir / "stdout.log")

    try:
        _assert_no_quarantined_test_files(args.src_root)
        _assert_no_quarantined_test_files(run_dir)

        j0_path = raw_dir / "j0_summary.json"
        if args.judge_repo:
            j2_repo = args.judge_repo
            j2_rev = args.judge_rev or PINNED_JUDGE_REVISIONS.get(j2_repo, JUDGE_SECONDARY_REV)
        elif j0_path.is_file():
            j0_sum = json.loads(j0_path.read_text(encoding="utf-8"))
            j2_repo = str(j0_sum.get("secondary_cross_judge_repo") or JUDGE_SECONDARY_REPO)
            j2_rev = str(j0_sum.get("secondary_cross_judge_rev") or JUDGE_SECONDARY_REV)
        else:
            j2_repo = JUDGE_SECONDARY_REPO
            j2_rev = JUDGE_SECONDARY_REV
        _assert_valid_eval_judge_model(j2_repo)

        best_rows = read_jsonl(raw_dir / "eval_best_seed.jsonl")
        beta_items = sample_beta_cross_judge_items(
            best_rows, per_lang=args.beta_per_lang, seed=args.seed
        )
        max_toks = args.primary_max_tokens if "gpt-oss" in j2_repo.lower() else args.secondary_max_tokens
        llm, tok = _load_vllm_judge(
            judge_repo=j2_repo,
            judge_rev=j2_rev,
            gpu_memory_utilization=args.vllm_gpu_mem_util,
            max_model_len=args.vllm_max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
            seed=args.seed,
        )
        out_p = raw_dir / "cross_judge_beta_mistral.jsonl"
        run_stats = _judge_items_batched(
            llm=llm,
            tok=tok,
            items=beta_items,
            out_path=out_p,
            id_field="item_id",
            judge_repo=j2_repo,
            judge_rev=j2_rev,
            max_tokens=max_toks,
            chunk_size=args.batch_chunk_size,
            resume=args.resume,
            seed=args.seed,
        )

        # Compute inter-judge agreement & Cohen's κ against primary judge if already available
        per_lang_agreement: dict[str, Any] = {}
        primary_path = raw_dir / "judge_best_seed.jsonl"
        if primary_path.is_file():
            p_map = {str(r["item_id"]): str(r["label"]) for r in read_jsonl(primary_path)}
            j2_rows = read_jsonl(out_p)
            for lg in BETA_LANGS:
                sub = [r for r in j2_rows if str(r["lang"]) == lg and str(r["item_id"]) in p_map]
                l1 = [p_map[str(r["item_id"])] for r in sub]
                l2 = [str(r["label"]) for r in sub]
                b1 = [x != "same" for x in l1]
                b2 = [x != "same" for x in l2]
                per_lang_agreement[lg] = {
                    "human_calibrated": False,
                    "status_label": BETA_STATUS_LABEL,
                    "n_paired": len(sub),
                    "binary_agreement": round(sum(1 for a, b in zip(b1, b2) if a == b) / max(1, len(b1)), 6),
                    "exact_4class_agreement": round(sum(1 for a, b in zip(l1, l2) if a == b) / max(1, len(l1)), 6),
                    "kappa_binary": round(compute_cohens_kappa(b1, b2, (False, True)), 6) if sub else None,
                    "kappa_4class": round(compute_cohens_kappa(l1, l2, VALID_JUDGE_LABELS), 6) if sub else None,
                }

        summary = {
            "stage": "cross_judge_beta",
            "human_calibrated": False,
            "status_label": BETA_STATUS_LABEL,
            "judge2_repo": j2_repo,
            "judge2_rev": j2_rev,
            "run_stats": run_stats,
            "per_lang_inter_judge": per_lang_agreement,
        }
        (raw_dir / "cross_judge_beta_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return summary
    finally:
        _set_log_file(None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage E4-D cross-family H100 vLLM judges (gpt-oss-120b + Mistral-Small-3.2)."
    )
    parser.add_argument(
        "--stage",
        choices=("calibrate_j0", "calibrate_j0_worker", "judge_eval", "cross_judge_beta"),
        required=True,
    )
    parser.add_argument("--eval-run-dir", type=Path, required=True)
    parser.add_argument("--src-root", type=Path, default=Path("/content/e4d/repo"))
    parser.add_argument("--human-calib-csv", type=Path, default=None)
    parser.add_argument("--human-calib-key-jsonl", type=Path, default=None)
    parser.add_argument("--expected-human-csv-sha256", type=str, default=None)

    parser.add_argument("--primary-judge-repo", type=str, default=JUDGE_PRIMARY_REPO)
    parser.add_argument("--primary-judge-rev", type=str, default=JUDGE_PRIMARY_REV)
    parser.add_argument("--secondary-judge-repo", type=str, default=JUDGE_SECONDARY_REPO)
    parser.add_argument("--secondary-judge-rev", type=str, default=JUDGE_SECONDARY_REV)
    parser.add_argument("--primary-max-tokens", type=int, default=512)
    parser.add_argument("--secondary-max-tokens", type=int, default=160)

    # Worker overrides
    parser.add_argument("--judge-repo", type=str, default=None)
    parser.add_argument("--judge-rev", type=str, default=None)
    parser.add_argument("--out-jsonl", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=256)

    parser.add_argument("--beta-per-lang", type=int, default=200)
    parser.add_argument("--vllm-gpu-mem-util", type=float, default=0.90)
    parser.add_argument("--vllm-max-model-len", type=int, default=4096)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--batch-chunk-size", type=int, default=256)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=E4D_JUDGE_SEED)
    parser.add_argument(
        "--budget-limit-s",
        type=float,
        default=DEFAULT_E4D_JUDGE_BUDGET_S,
        help="Wall budget in seconds; auto-stops cleanly at 80%%.",
    )
    args = parser.parse_args()

    if args.stage == "calibrate_j0":
        if not (args.human_calib_csv and args.human_calib_key_jsonl):
            raise SystemExit("--stage calibrate_j0 requires --human-calib-csv and --human-calib-key-jsonl")
        run_calibrate_j0_orchestrator(args)
    elif args.stage == "calibrate_j0_worker":
        assert args.judge_repo and args.judge_rev and args.out_jsonl and args.human_calib_csv and args.human_calib_key_jsonl
        _assert_no_quarantined_test_files(args.src_root)
        _assert_valid_eval_judge_model(args.judge_repo)
        key_rows = read_jsonl(args.human_calib_key_jsonl)
        llm, tok = _load_vllm_judge(
            judge_repo=args.judge_repo,
            judge_rev=args.judge_rev,
            gpu_memory_utilization=args.vllm_gpu_mem_util,
            max_model_len=args.vllm_max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
            seed=args.seed,
        )
        _judge_items_batched(
            llm=llm,
            tok=tok,
            items=key_rows,
            out_path=args.out_jsonl,
            id_field="pair_id",
            judge_repo=args.judge_repo,
            judge_rev=args.judge_rev,
            max_tokens=args.max_tokens,
            chunk_size=args.batch_chunk_size,
            resume=args.resume,
            seed=args.seed,
        )
    elif args.stage == "judge_eval":
        run_judge_eval_stage(args)
    elif args.stage == "cross_judge_beta":
        run_cross_judge_beta_stage(args)


if __name__ == "__main__":
    main()
