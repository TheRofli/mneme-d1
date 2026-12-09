"""Stage `Э4-C` H100 training pipeline: unmerged PEFT LoRA writer over `baselabs/elephant-1`.

Implements `protocols/E4-writer-lora-2026-12-05.md` §6.1:
- Frozen base: `baselabs/elephant-1@2e80345f1e41b2c1eaff8ae2538c0ac657210c44` in standard causal
  mode (`Qwen3_5ForConditionalGeneration`, BF16, `flash-linear-attention==0.6.1`, NO
  `install_noncausal`, `merge_adapter` STRICTLY FORBIDDEN). Verifies `model.safetensors`
  SHA-256 (`682f0234...81d0ba`) both before and after training.
- Unmerged PEFT LoRA: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, 7 target modules
  (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`, exact `128` modules).
- Strict completion-only cross-entropy loss (`tokenize_completion_only`): masks prompt prefix
  (including `add_generation_prompt=True` with `enable_thinking=False`) with `labels = -100`
  and computes loss ONLY over assistant response tokens + terminating `<|im_end|>`.
- Hyperparameters: `AdamW`, `lr=1e-4`, cosine schedule, `warmup_ratio=0.05`,
  `effective_batch_size=32` (`micro_batch=4, grad_accum=8`), `3` epochs, 2 independent seeds
  (`20261205` and `20261206` via `--seed`).
- End-of-epoch `E4-Val` evaluation: exact token-weighted completion-only val loss on all `600`
  cards + greedy `validator_v2` generation (`180` stratified `30`/lang on epochs 1–2, all `600`
  on final & best epoch). Selects best checkpoint strictly by `E4-Val` (`min val_loss` among
  epochs with `validator_v2 >= 98%`, else max `(validator_v2, -val_loss)`).
- Saves unmerged adapter (`adapter_model.safetensors`, `adapter_config.json`), SHA-256 hashes,
  `raw/train_history.json`, and `raw/val_metrics.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file, write_jsonl
from mneme_d1.experiments.writer.colab_e4a import (
    FLA_VERSION,
    QUARANTINED_TEST_FILES,
    _assert_no_quarantined_test_files,
)
from mneme_d1.experiments.writer.kernels import inspect_qwen35_kernels
from mneme_d1.experiments.pilot_single_process.colab_p7 import (
    ELEPHANT_REPO,
    ELEPHANT_REV,
    EXPECTED_MODEL_SAFETENSORS_SHA256,
    _capture,
    _log,
    _query_vram_gib,
    _set_log_file,
    _verify_cached_model_hashes,
    ensure_elephant_downloaded,
)
from mneme_d1.experiments.pilot_single_process.runner_p7 import (
    P7_LORA_ALPHA,
    P7_LORA_R,
    P7_LORA_TARGET_MODULES,
)
from mneme_d1.writer.format_v2 import (
    SUPPORTED_LANGS,
    build_writer_card_v2,
    build_writer_messages_v2,
)
from mneme_d1.writer.validator_v2 import validate_writer_output_v2

E4C_SEED_1: int = 20261205
E4C_SEED_2: int = 20261206
E4C_LORA_R: int = P7_LORA_R  # 16
E4C_LORA_ALPHA: int = P7_LORA_ALPHA  # 32
E4C_LORA_DROPOUT: float = 0.05
E4C_EXPECTED_LORA_MODULES: int = 128
E4C_LR: float = 1e-4
E4C_WARMUP_RATIO: float = 0.05
E4C_EFFECTIVE_BATCH_SIZE: int = 32
E4C_EPOCHS: int = 3
E4C_MAX_LENGTH: int = 2048
E4C_MAX_NEW_TOKENS: int = 400
E4C_MIN_VALIDATOR_FOR_LOSS_SEL: float = 0.98
DEFAULT_E4C_BUDGET_LIMIT_S: float = 4500.0  # 80% auto-stop at 3600s (~16-18 CU on H100)

QUARANTINED_TEST_DOMAINS: frozenset[str] = frozenset(
    {"insurance_claim", "clinical_triage", "procurement_approval"}
)


def _assert_no_quarantined_domains(rows: list[dict[str, Any]], label: str) -> None:
    bad = sorted(
        {str(r.get("domain")) for r in rows if str(r.get("domain") or "") in QUARANTINED_TEST_DOMAINS}
    )
    if bad:
        raise RuntimeError(
            f"QUARANTINE VIOLATION in E4-C {label}: found forbidden E3-Test domains {bad}!"
        )


def render_prompt_no_thinking(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Render prompt with `add_generation_prompt=True` and `enable_thinking=False`."""
    kw: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    try:
        return str(tokenizer.apply_chat_template(messages, **kw))
    except TypeError:
        kw.pop("enable_thinking", None)
        return str(tokenizer.apply_chat_template(messages, **kw))
    except Exception:
        merged = [
            {
                "role": "user",
                "content": messages[0]["content"] + "\n\n" + messages[1]["content"],
            }
        ]
        try:
            return str(tokenizer.apply_chat_template(merged, **kw))
        except TypeError:
            kw.pop("enable_thinking", None)
            return str(tokenizer.apply_chat_template(merged, **kw))


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    if hasattr(ids, "ids"):
        ids = ids.ids
    return [int(x) for x in ids]


def _resolve_eos_token_id(tokenizer: Any, eos_token_str: str = "<|im_end|>") -> int | None:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    if eos_id is not None:
        return int(eos_id)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        cand = tokenizer.convert_tokens_to_ids(eos_token_str)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(cand, int) and cand >= 0 and cand != unk_id:
            return int(cand)
    return None


def tokenize_completion_only(
    tokenizer: Any,
    messages: list[dict[str, str]],
    completion_text: str,
    *,
    max_length: int = E4C_MAX_LENGTH,
    eos_token_str: str = "<|im_end|>",
) -> dict[str, Any]:
    """Tokenize `(messages, completion_text)` with strict completion-only labels.

    Invariants guaranteed:
    - Prompt prefix is rendered via `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`
      matching production inference 1-to-1.
    - Every prompt prefix token (`0 .. prompt_len-1`) receives `labels = -100`.
    - Every assistant completion token + terminating `<|im_end|>` (`prompt_len .. end`) receives
      exact `labels[i] == input_ids[i] != -100`.
    """
    if not isinstance(completion_text, str) or not completion_text.strip():
        raise ValueError("completion_text must be a non-empty string")

    prompt_str = render_prompt_no_thinking(tokenizer, messages)
    prompt_ids = _encode_no_special(tokenizer, prompt_str)
    if not prompt_ids:
        raise ValueError("Rendered prompt tokenized to 0 tokens")

    clean_comp = completion_text
    if eos_token_str and clean_comp.endswith(eos_token_str):
        clean_comp = clean_comp[: -len(eos_token_str)]

    comp_ids = _encode_no_special(tokenizer, clean_comp)
    eos_id = _resolve_eos_token_id(tokenizer, eos_token_str=eos_token_str)
    if eos_id is not None:
        if not comp_ids or comp_ids[-1] != eos_id:
            comp_ids.append(eos_id)
    elif eos_token_str:
        comp_ids.extend(_encode_no_special(tokenizer, eos_token_str))

    if not comp_ids:
        raise ValueError("Completion tokenized to 0 tokens")

    prompt_len = len(prompt_ids)
    input_ids = prompt_ids + comp_ids
    labels = ([-100] * prompt_len) + list(comp_ids)
    attention_mask = [1] * len(input_ids)

    truncated = False
    if len(input_ids) > max_length:
        if prompt_len >= max_length - 1:
            raise ValueError(
                f"Prompt length {prompt_len} leaves no room for completion within max_length={max_length}"
            )
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]
        attention_mask = attention_mask[:max_length]
        truncated = True

    n_loss_tokens = sum(1 for x in labels if x != -100)
    if n_loss_tokens <= 0:
        raise RuntimeError("Internal error: 0 non-masked completion tokens in tokenize_completion_only")

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_len": prompt_len,
        "completion_len": n_loss_tokens,
        "eos_token_id": eos_id,
        "truncated": truncated,
    }


def collate_completion_batch(
    examples: list[dict[str, Any]],
    *,
    pad_token_id: int,
) -> dict[str, list[list[int]]]:
    """Right-pad a batch of `tokenize_completion_only` dicts (padding masked with `labels=-100`)."""
    max_len = max(len(ex["input_ids"]) for ex in examples)
    batch_ids: list[list[int]] = []
    batch_mask: list[list[int]] = []
    batch_labels: list[list[int]] = []
    for ex in examples:
        pad_n = max_len - len(ex["input_ids"])
        batch_ids.append(ex["input_ids"] + [int(pad_token_id)] * pad_n)
        batch_mask.append(ex["attention_mask"] + [0] * pad_n)
        batch_labels.append(ex["labels"] + [-100] * pad_n)
    return {
        "input_ids": batch_ids,
        "attention_mask": batch_mask,
        "labels": batch_labels,
    }


def choose_best_epoch(
    history: list[dict[str, Any]],
    *,
    min_validator_pass_rate: float = E4C_MIN_VALIDATOR_FOR_LOSS_SEL,
) -> dict[str, Any]:
    """Select best checkpoint strictly by `E4-Val` protocol rule.

    Rule (`protocols/E4-writer-lora-2026-12-05.md` §6.1):
    - Among epochs with `val_validator_v2_pass_rate >= 0.98`, pick minimum `val_loss`.
    - If no epoch reaches `0.98`, pick maximum `(val_validator_v2_pass_rate, -val_loss)`.
    """
    if not history:
        raise ValueError("Cannot select best epoch from empty training history")

    qualifying = [
        ep
        for ep in history
        if float(ep["val_validator_v2_pass_rate"]) >= float(min_validator_pass_rate)
    ]
    if qualifying:
        return min(
            qualifying,
            key=lambda ep: (
                float(ep["val_loss"]),
                -float(ep["val_validator_v2_pass_rate"]),
                int(ep["epoch"]),
            ),
        )
    return max(
        history,
        key=lambda ep: (
            float(ep["val_validator_v2_pass_rate"]),
            -float(ep["val_loss"]),
            -int(ep["epoch"]),
        ),
    )


def sample_val_gen_subset(
    val_rows: list[dict[str, Any]],
    *,
    per_lang: int = 30,
    seed: int = E4C_SEED_1,
) -> list[dict[str, Any]]:
    """Deterministically sample `per_lang` stratified `E4-Val` cards per language (`180` total for 6 langs)."""
    out: list[dict[str, Any]] = []
    for idx, lg in enumerate(SUPPORTED_LANGS):
        pool = sorted(
            [r for r in val_rows if str(r.get("lang")) == lg],
            key=lambda x: str(x.get("card_id")),
        )
        rng = random.Random(seed + 700 + idx * 31)
        rng.shuffle(pool)
        out.extend(pool[: min(per_lang, len(pool))])
    return out


def _extract_canonical_messages_and_card(row: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]], str]:
    lang = str(row["lang"])
    if isinstance(row.get("writer_card"), dict):
        wcard = row["writer_card"]
    elif isinstance(row.get("measured_card"), dict):
        wcard = build_writer_card_v2(row["measured_card"])
    else:
        raise KeyError(f"Training/val row {row.get('card_id')!r} missing writer_card")
    # Always build canonical v2 messages (guarantees zero teacher-hint leakage even if raw file carried extra fields)
    msgs = build_writer_messages_v2(wcard, lang)
    comp = str(row.get("completion") or row.get("output") or "")
    return wcard, msgs, comp


def _cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _load_elephant_causal_bf16(model_dir: Path) -> tuple[Any, Any, str]:
    """Load frozen `baselabs/elephant-1` in standard causal BF16 mode (`Qwen3_5ForConditionalGeneration`)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
        )
        loader = "AutoModelForImageTextToText"
    except Exception as exc:
        _log(f"AutoModelForImageTextToText fallback ({type(exc).__name__}): {str(exc)[:180]}")
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
        )
        loader = "AutoModelForCausalLM"

    return model, tok, loader


def _compute_val_loss_exact(
    model: Any,
    val_examples: list[dict[str, Any]],
    *,
    pad_token_id: int,
    batch_size: int,
    device: Any,
) -> dict[str, Any]:
    """Compute exact token-weighted completion-only cross-entropy loss on all `E4-Val` cards."""
    import torch
    import torch.nn.functional as F

    model.eval()
    total_nll = 0.0
    total_tokens = 0
    t0 = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, len(val_examples), batch_size):
            chunk = val_examples[start : start + batch_size]
            batch = collate_completion_batch(chunk, pad_token_id=pad_token_id)
            input_ids = torch.tensor(batch["input_ids"], dtype=torch.long, device=device)
            attention_mask = torch.tensor(batch["attention_mask"], dtype=torch.long, device=device)
            labels = torch.tensor(batch["labels"], dtype=torch.long, device=device)

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            logits = out.logits
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            valid_mask = shift_labels != -100
            n_valid = int(valid_mask.sum().item())
            if n_valid > 0:
                loss_sum = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_nll += float(loss_sum.item())
                total_tokens += n_valid
            del out, logits, shift_logits, shift_labels, input_ids, attention_mask, labels

    val_loss = total_nll / max(1, total_tokens)
    return {
        "val_loss": round(val_loss, 6),
        "val_ppl": round(math.exp(min(val_loss, 20.0)), 4),
        "val_completion_tokens": total_tokens,
        "val_loss_n_cards": len(val_examples),
        "val_loss_wall_s": round(time.perf_counter() - t0, 2),
    }


def _evaluate_val_generations(
    model: Any,
    tok: Any,
    val_rows: list[dict[str, Any]],
    *,
    batch_size: int = 16,
    max_new_tokens: int = E4C_MAX_NEW_TOKENS,
    device: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run greedy causal generation on `val_rows` and score with `validate_writer_output_v2`."""
    import torch

    model.eval()
    prev_padding_side = tok.padding_side
    tok.padding_side = "left"
    prev_use_cache = getattr(model.config, "use_cache", None)
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if was_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = True

    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _gen_subbatch(sub_rows: list[dict[str, Any]]) -> list[tuple[str, int, bool]]:
        prompts = [
            render_prompt_no_thinking(tok, _extract_canonical_messages_and_card(r)[1])
            for r in sub_rows
        ]
        try:
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            prompt_width = int(enc["input_ids"].shape[1])
            with torch.inference_mode():
                gen_kw = dict(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                )
                try:
                    out_ids = model.generate(**gen_kw)
                except (TypeError, AttributeError):
                    inner = getattr(getattr(model, "base_model", None), "model", None)
                    if inner is None or inner is model:
                        raise
                    out_ids = inner.generate(**gen_kw)
            res: list[tuple[str, int, bool]] = []
            for j in range(len(sub_rows)):
                new_ids = out_ids[j, prompt_width:]
                # Count non-pad generated tokens
                non_pad = new_ids[new_ids != tok.pad_token_id]
                n_tok = int(non_pad.numel())
                hit_lim = n_tok >= max_new_tokens and (
                    n_tok == 0
                    or tok.eos_token_id is None
                    or int(non_pad[-1].item()) != int(tok.eos_token_id)
                )
                txt = str(tok.decode(new_ids, skip_special_tokens=True))
                res.append((txt, n_tok, hit_lim))
            del enc, out_ids
            return res
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if len(sub_rows) == 1:
                raise
            half = len(sub_rows) // 2
            _log(f"Val generation OOM at batch={len(sub_rows)}, splitting -> {half}")
            return _gen_subbatch(sub_rows[:half]) + _gen_subbatch(sub_rows[half:])

    try:
        for start in range(0, len(val_rows), batch_size):
            chunk = val_rows[start : start + batch_size]
            outs = _gen_subbatch(chunk)
            for r, (txt, n_tok, hit_lim) in zip(chunk, outs):
                lang = str(r["lang"])
                wcard, _, _ = _extract_canonical_messages_and_card(r)
                v2 = validate_writer_output_v2(wcard, txt, lang, hit_limit=hit_lim)
                records.append(
                    {
                        "card_id": str(r["card_id"]),
                        "lang": lang,
                        "domain": str(r.get("domain") or ""),
                        "source_kind": str(r.get("source_kind") or ""),
                        "gen_tokens": n_tok,
                        "hit_limit": hit_lim,
                        "text": txt,
                        "validator_v2": {
                            "all_passed": v2["all_passed"],
                            "format_ok": v2["format_ok"],
                            "decision_ok": v2["decision_ok"],
                            "refs_valid": v2["refs_valid"],
                            "all_facts_correct": v2["all_facts_correct"],
                            "why_ok": v2["why_ok"],
                            "lang_ok_all": v2["lang_ok_all"],
                            "extra_numbers": v2["extra_numbers"],
                            "field_copied_n": v2["field_copied_n"],
                            "thinking_leak": v2["thinking_leak"],
                            "delta_leak": v2["delta_leak"],
                            "forbidden_all_causes": v2["forbidden_all_causes"],
                            "has_unsolicited_note": v2["has_unsolicited_note"],
                            "hit_limit": v2["hit_limit"],
                        },
                    }
                )
    finally:
        tok.padding_side = prev_padding_side
        if hasattr(model, "config") and prev_use_cache is not None:
            model.config.use_cache = prev_use_cache
        if was_gc and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    n = len(records)
    n_pass = sum(1 for r in records if r["validator_v2"]["all_passed"])
    n_trunc = sum(1 for r in records if r["hit_limit"])
    n_think = sum(1 for r in records if r["validator_v2"]["thinking_leak"])
    n_extra_num = sum(1 for r in records if r["validator_v2"]["extra_numbers"])
    n_field_copy = sum(1 for r in records if r["validator_v2"]["field_copied_n"] > 0)
    n_unsol_note = sum(1 for r in records if r["validator_v2"]["has_unsolicited_note"])
    n_forbid = sum(1 for r in records if r["validator_v2"]["forbidden_all_causes"])

    per_lang: dict[str, dict[str, Any]] = {}
    for lg in SUPPORTED_LANGS:
        sub = [r for r in records if r["lang"] == lg]
        if sub:
            lp = sum(1 for r in sub if r["validator_v2"]["all_passed"])
            per_lang[lg] = {
                "n": len(sub),
                "passed": lp,
                "pass_rate": round(lp / len(sub), 6),
                "truncations": sum(1 for r in sub if r["hit_limit"]),
            }

    summary = {
        "n_evaluated": n,
        "val_validator_v2_pass_rate": round(n_pass / max(1, n), 6),
        "val_validator_v2_passed": n_pass,
        "truncation_rate": round(n_trunc / max(1, n), 6),
        "thinking_leak_count": n_think,
        "extra_numbers_rate": round(n_extra_num / max(1, n), 6),
        "field_copy_rate": round(n_field_copy / max(1, n), 6),
        "unsolicited_note_rate": round(n_unsol_note / max(1, n), 6),
        "forbidden_all_causes_count": n_forbid,
        "per_lang": per_lang,
        "val_gen_wall_s": round(time.perf_counter() - t0, 2),
    }
    return summary, records


def _write_e4c_metadata(
    *,
    run_dir: Path,
    model_dir: Path,
    train_jsonl: Path,
    val_jsonl: Path,
    src_root: Path,
    git_commit: str,
    seed: int,
    args: argparse.Namespace,
    cmd_str: str,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    cfg = {
        "stage": "E4-C",
        "protocol": "protocols/E4-writer-lora-2026-12-05.md",
        "model_repo": ELEPHANT_REPO,
        "model_revision": ELEPHANT_REV,
        "expected_model_safetensors_sha256": EXPECTED_MODEL_SAFETENSORS_SHA256,
        "merge_adapter_allowed": False,
        "lora": {
            "r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "bias": "none",
            "target_modules": list(P7_LORA_TARGET_MODULES),
            "expected_modules": E4C_EXPECTED_LORA_MODULES,
        },
        "training": {
            "loss": "completion_only_cross_entropy",
            "optimizer": "AdamW",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "schedule": "cosine",
            "warmup_ratio": args.warmup_ratio,
            "effective_batch_size": args.micro_batch_size * args.grad_accum_steps,
            "micro_batch_size": args.micro_batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "max_grad_norm": args.max_grad_norm,
            "gradient_checkpointing": bool(args.gradient_checkpointing),
            "epochs": args.epochs,
            "max_length": args.max_length,
            "val_gen_per_lang_mid": args.val_gen_per_lang_mid,
            "seed": seed,
        },
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "model_dir": str(model_dir),
        "src_root": str(src_root),
        "budget_limit_s": args.budget_limit_s,
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    (run_dir / "cmd.txt").write_text(cmd_str + "\n", encoding="utf-8", newline="\n")
    (run_dir / "seed.txt").write_text(f"{seed}\n", encoding="utf-8", newline="\n")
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

    ds_lines = [
        f"{sha256_file(train_jsonl)}  {train_jsonl.name}",
        f"{sha256_file(val_jsonl)}  {val_jsonl.name}",
    ]
    (run_dir / "dataset_hashes.sha256").write_text(
        "\n".join(ds_lines) + "\n", encoding="utf-8", newline="\n"
    )


def run_e4c_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one full Stage E4-C unmerged LoRA training run (`seed=20261205` or `20261206`)."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    run_dir: Path = args.run_dir
    raw_dir = run_dir / "raw"
    ckpt_root = run_dir / "checkpoints"
    adapter_out_dir = run_dir / "adapter"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    _set_log_file(run_dir / "stdout.log")
    t_start = time.perf_counter()
    soft_stop_s = (0.80 * float(args.budget_limit_s)) if args.budget_limit_s else None

    def _budget_exceeded(where: str) -> bool:
        if soft_stop_s is not None and (time.perf_counter() - t_start) >= soft_stop_s:
            _log(
                f"BUDGET WATCHDOG (80%): elapsed {time.perf_counter() - t_start:.1f}s >= "
                f"{soft_stop_s:.1f}s at {where}."
            )
            return True
        return False

    try:
        _log(f"=== Stage E4-C Unmerged LoRA Training | seed={args.seed} | run_dir={run_dir} ===")
        # Fail-fast E3-Test quarantine guards
        _assert_no_quarantined_test_files(args.src_root)
        _assert_no_quarantined_test_files(args.train_jsonl.parent)
        _assert_no_quarantined_test_files(args.val_jsonl.parent)

        if not args.train_jsonl.is_file():
            raise FileNotFoundError(f"Missing E4-Train file: {args.train_jsonl}")
        if not args.val_jsonl.is_file():
            raise FileNotFoundError(f"Missing E4-Val file: {args.val_jsonl}")

        train_rows = read_jsonl(args.train_jsonl)
        val_rows = read_jsonl(args.val_jsonl)
        _assert_no_quarantined_domains(train_rows, "E4-Train")
        _assert_no_quarantined_domains(val_rows, "E4-Val")
        _log(f"Loaded E4-Train={len(train_rows)}, E4-Val={len(val_rows)} (0 quarantined domains).")

        # Verify pinned elephant-1 weights on disk before training
        model_dir: Path = args.model_dir
        hash_file = model_dir.parent / "model_hashes.sha256"
        if not hash_file.exists() or not (model_dir / "model.safetensors").exists():
            ensure_elephant_downloaded(model_dir, hash_file)
        else:
            _verify_cached_model_hashes(hash_file)
            _log(f"Reusing verified model snapshot at {model_dir}")
        shutil.copy2(hash_file, run_dir / "model_hashes.sha256")

        _write_e4c_metadata(
            run_dir=run_dir,
            model_dir=model_dir,
            train_jsonl=args.train_jsonl,
            val_jsonl=args.val_jsonl,
            src_root=args.src_root,
            git_commit=args.git_commit,
            seed=args.seed,
            args=args,
            cmd_str=" ".join(sys.argv),
        )

        # Deterministic seeding
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        # Load frozen base model in standard causal BF16 mode
        t_load0 = time.perf_counter()
        base_model, tok, loader_cls = _load_elephant_causal_bf16(model_dir)
        kernel_audit = inspect_qwen35_kernels(base_model)
        _log(
            f"Loaded {type(base_model).__name__} via {loader_cls} in {time.perf_counter() - t_load0:.1f}s "
            f"(VRAM={_query_vram_gib()} GiB, fla_pkg={kernel_audit['packages']['flash_linear_attention']})"
        )

        if hasattr(base_model, "config"):
            base_model.config.use_cache = False
        if args.gradient_checkpointing:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()

        # Attach UNMERGED PEFT LoRA (`r=16, alpha=32, dropout=0.05`, 7 target modules = 128 modules)
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=list(P7_LORA_TARGET_MODULES),
            task_type=TaskType.CAUSAL_LM,
        )
        peft_model = get_peft_model(base_model, lora_cfg)
        n_lora_mods = sum(
            1
            for m in peft_model.modules()
            if hasattr(m, "lora_A") or hasattr(m, "lora_embedding_A")
        )
        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in peft_model.parameters())
        _log(
            f"Attached unmerged PEFT LoRA: modules={n_lora_mods} (expected={E4C_EXPECTED_LORA_MODULES}), "
            f"trainable={trainable_params:,} / {total_params:,} ({100.0 * trainable_params / total_params:.3f}%)"
        )
        if n_lora_mods != E4C_EXPECTED_LORA_MODULES:
            raise RuntimeError(
                f"Expected exact {E4C_EXPECTED_LORA_MODULES} LoRA modules matching P7/E4-A, got {n_lora_mods}"
            )
        # Ensure all non-LoRA base parameters are strictly frozen
        non_lora_trainable = [
            name for name, p in peft_model.named_parameters() if p.requires_grad and "lora_" not in name
        ]
        if non_lora_trainable:
            raise RuntimeError(f"Unexpected trainable non-LoRA base params: {non_lora_trainable[:5]}")

        # Pre-tokenize E4-Train and E4-Val with strict completion-only loss masking
        t_tok0 = time.perf_counter()
        train_examples: list[dict[str, Any]] = []
        train_trunc = 0
        for row in train_rows:
            _, msgs, comp = _extract_canonical_messages_and_card(row)
            ex = tokenize_completion_only(tok, msgs, comp, max_length=args.max_length)
            ex["card_id"] = str(row["card_id"])
            if ex["truncated"]:
                train_trunc += 1
            train_examples.append(ex)

        val_examples: list[dict[str, Any]] = []
        val_trunc = 0
        for row in val_rows:
            _, msgs, comp = _extract_canonical_messages_and_card(row)
            ex = tokenize_completion_only(tok, msgs, comp, max_length=args.max_length)
            ex["card_id"] = str(row["card_id"])
            if ex["truncated"]:
                val_trunc += 1
            val_examples.append(ex)

        total_train_comp_toks = sum(ex["completion_len"] for ex in train_examples)
        total_train_all_toks = sum(len(ex["input_ids"]) for ex in train_examples)
        _log(
            f"Tokenized completion-only datasets in {time.perf_counter() - t_tok0:.1f}s: "
            f"train_toks={total_train_all_toks:,} (completion={total_train_comp_toks:,}, trunc={train_trunc}), "
            f"val_trunc={val_trunc}"
        )

        device = next(peft_model.parameters()).device
        micro_bs = int(args.micro_batch_size)
        grad_accum = int(args.grad_accum_steps)
        eff_bs = micro_bs * grad_accum
        steps_per_epoch = math.ceil(len(train_examples) / float(eff_bs))
        total_opt_steps = steps_per_epoch * int(args.epochs)
        warmup_steps = max(1, int(round(total_opt_steps * float(args.warmup_ratio))))

        trainable_param_list = [p for p in peft_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_param_list,
            lr=args.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=args.weight_decay,
        )
        _log(
            f"Optimizer AdamW lr={args.lr}, eff_bs={eff_bs} ({micro_bs}x{grad_accum}), "
            f"epochs={args.epochs}, opt_steps={total_opt_steps}, warmup_steps={warmup_steps}"
        )

        val_mid_subset = sample_val_gen_subset(
            val_rows, per_lang=args.val_gen_per_lang_mid, seed=args.seed
        )

        history: list[dict[str, Any]] = []
        global_opt_step = 0
        budget_stopped = False
        best_full_val_records: list[dict[str, Any]] | None = None
        best_full_val_epoch: int | None = None

        for epoch in range(1, int(args.epochs) + 1):
            if _budget_exceeded(f"epoch_{epoch}_start"):
                budget_stopped = True
                break

            ep_t0 = time.perf_counter()
            order = list(range(len(train_examples)))
            random.Random(args.seed + epoch * 1009).shuffle(order)

            peft_model.train()
            if hasattr(base_model, "config"):
                base_model.config.use_cache = False

            optimizer.zero_grad(set_to_none=True)
            ep_loss_sum = 0.0
            ep_micro_batches = 0
            accum_count = 0
            cur_win_size = grad_accum
            window_loss = 0.0

            total_micro_batches = math.ceil(len(order) / float(micro_bs))
            for mb_idx, start in enumerate(range(0, len(order), micro_bs), start=1):
                batch_indices = order[start : start + micro_bs]
                chunk = [train_examples[i] for i in batch_indices]
                batch = collate_completion_batch(chunk, pad_token_id=int(tok.pad_token_id))
                input_ids = torch.tensor(batch["input_ids"], dtype=torch.long, device=device)
                attention_mask = torch.tensor(batch["attention_mask"], dtype=torch.long, device=device)
                labels = torch.tensor(batch["labels"], dtype=torch.long, device=device)

                # Determine actual accumulation divisor for this window (handles tail cleanly)
                rem_mb = total_micro_batches - (mb_idx - 1)
                if accum_count == 0:
                    cur_win_size = min(grad_accum, rem_mb)

                out = peft_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                )
                loss = out.loss
                scaled_loss = loss / float(cur_win_size)
                scaled_loss.backward()

                loss_val = float(loss.detach().item())
                ep_loss_sum += loss_val
                window_loss += loss_val
                ep_micro_batches += 1
                accum_count += 1
                del out, loss, scaled_loss, input_ids, attention_mask, labels

                if accum_count == cur_win_size:
                    lr_mult = _cosine_lr_multiplier(global_opt_step, warmup_steps, total_opt_steps)
                    cur_lr = float(args.lr) * lr_mult
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                    torch.nn.utils.clip_grad_norm_(trainable_param_list, float(args.max_grad_norm))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_opt_step += 1

                    if global_opt_step % 25 == 0 or mb_idx == total_micro_batches:
                        _log(
                            f"  [epoch {epoch}/{args.epochs}] step {global_opt_step}/{total_opt_steps} | "
                            f"loss={window_loss / cur_win_size:.4f} | lr={cur_lr:.2e} | "
                            f"vram={_query_vram_gib()} GiB"
                        )
                        if _budget_exceeded(f"epoch_{epoch}_step_{global_opt_step}"):
                            budget_stopped = True
                            break
                    accum_count = 0
                    window_loss = 0.0

            train_wall_s = time.perf_counter() - ep_t0
            mean_train_loss = ep_loss_sum / max(1, ep_micro_batches)

            # Save unmerged epoch checkpoint
            ep_ckpt_dir = ckpt_root / f"epoch_{epoch}"
            ep_ckpt_dir.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(ep_ckpt_dir))

            # End-of-epoch E4-Val exact loss (all 600) + validator_v2 generation
            val_loss_info = _compute_val_loss_exact(
                peft_model,
                val_examples,
                pad_token_id=int(tok.pad_token_id),
                batch_size=args.val_loss_batch_size,
                device=device,
            )
            eval_subset = val_rows if (epoch == int(args.epochs) or budget_stopped) else val_mid_subset
            val_gen_summary, val_gen_records = _evaluate_val_generations(
                peft_model,
                tok,
                eval_subset,
                batch_size=args.val_gen_batch_size,
                max_new_tokens=args.max_new_tokens,
                device=device,
            )
            if len(eval_subset) == len(val_rows):
                best_full_val_records = val_gen_records
                best_full_val_epoch = epoch

            ep_entry: dict[str, Any] = {
                "epoch": epoch,
                "global_opt_step": global_opt_step,
                "train_loss": round(mean_train_loss, 6),
                "train_wall_s": round(train_wall_s, 2),
                **val_loss_info,
                "val_validator_v2_pass_rate": val_gen_summary["val_validator_v2_pass_rate"],
                "val_gen_n": val_gen_summary["n_evaluated"],
                "val_gen_summary": val_gen_summary,
                "checkpoint_dir": str(ep_ckpt_dir),
                "budget_stopped_mid_epoch": budget_stopped,
                "vram_gib": _query_vram_gib(),
            }
            history.append(ep_entry)
            (raw_dir / "train_history.json").write_text(
                json.dumps(history, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            _log(
                f"Epoch {epoch} summary: train_loss={mean_train_loss:.4f}, "
                f"val_loss={val_loss_info['val_loss']:.4f}, "
                f"val_v2_pass={val_gen_summary['val_validator_v2_pass_rate']:.2%} "
                f"({val_gen_summary['val_validator_v2_passed']}/{val_gen_summary['n_evaluated']}), "
                f"trunc={val_gen_summary['truncation_rate']:.2%}"
            )
            if budget_stopped:
                break

        best_ep = choose_best_epoch(history, min_validator_pass_rate=E4C_MIN_VALIDATOR_FOR_LOSS_SEL)
        best_epoch_num = int(best_ep["epoch"])
        best_ckpt_dir = Path(best_ep["checkpoint_dir"])
        _log(
            f"Selected best checkpoint strictly by E4-Val: epoch={best_epoch_num} "
            f"(val_loss={best_ep['val_loss']}, val_v2={best_ep['val_validator_v2_pass_rate']:.2%})"
        )

        # Copy winning unmerged adapter to `run_dir / "adapter"`
        if adapter_out_dir.exists():
            shutil.rmtree(adapter_out_dir)
        shutil.copytree(best_ckpt_dir, adapter_out_dir)

        # Ensure full 600-card E4-Val validator_v2 generation metrics for the winning checkpoint
        if best_full_val_epoch == best_epoch_num and best_full_val_records is not None:
            full_val_summary = best_ep["val_gen_summary"]
            full_val_records = best_full_val_records
        else:
            _log(f"Running full {len(val_rows)}-card E4-Val generation on winning epoch {best_epoch_num} adapter...")
            # Reload winning adapter weights cleanly into existing `peft_model` (NO double-wrapping, NO merge!)
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file as load_safetensors

            best_sd = load_safetensors(str(adapter_out_dir / "adapter_model.safetensors"))
            set_peft_model_state_dict(peft_model, best_sd)
            del best_sd
            gc.collect()
            torch.cuda.empty_cache()
            full_val_summary, full_val_records = _evaluate_val_generations(
                peft_model,
                tok,
                val_rows,
                batch_size=args.val_gen_batch_size,
                max_new_tokens=args.max_new_tokens,
                device=device,
            )

        write_jsonl(raw_dir / "val_generations_best.jsonl", full_val_records)

        # Verify base `model.safetensors` on disk is bit-for-bit untouched + hash final adapter
        base_sha_after = sha256_file(model_dir / "model.safetensors")
        if base_sha_after != EXPECTED_MODEL_SAFETENSORS_SHA256:
            raise RuntimeError(
                f"CRITICAL: base model.safetensors SHA-256 changed! "
                f"expected={EXPECTED_MODEL_SAFETENSORS_SHA256}, got={base_sha_after}"
            )
        adapter_sf = adapter_out_dir / "adapter_model.safetensors"
        adapter_cfg = adapter_out_dir / "adapter_config.json"
        adapter_hashes: dict[str, str] = {
            "base_model.safetensors": base_sha_after,
        }
        hash_lines = [f"{base_sha_after}  base/model.safetensors"]
        for p in (adapter_sf, adapter_cfg):
            if p.is_file():
                d = sha256_file(p)
                adapter_hashes[p.name] = d
                hash_lines.append(f"{d}  adapter/{p.name}")
        (run_dir / "adapter_hashes.sha256").write_text(
            "\n".join(hash_lines) + "\n", encoding="utf-8", newline="\n"
        )

        val_metrics: dict[str, Any] = {
            "stage": "E4-C",
            "protocol": "protocols/E4-writer-lora-2026-12-05.md",
            "seed": int(args.seed),
            "merge_adapter_called": False,
            "base_model_safetensors_sha256": base_sha_after,
            "base_model_unchanged": True,
            "n_lora_modules": n_lora_mods,
            "trainable_params": trainable_params,
            "best_epoch": best_epoch_num,
            "best_val_loss": best_ep["val_loss"],
            "best_val_ppl": best_ep["val_ppl"],
            "best_val_full_validator_v2": full_val_summary,
            "adapter_dir": str(adapter_out_dir),
            "adapter_hashes": adapter_hashes,
            "train_truncations": train_trunc,
            "val_truncations": val_trunc,
            "budget_stopped": budget_stopped,
            "total_wall_s": round(time.perf_counter() - t_start, 2),
            "kernel_audit": kernel_audit,
        }
        (raw_dir / "val_metrics.json").write_text(
            json.dumps(val_metrics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        _log(
            f"Stage E4-C COMPLETE (seed={args.seed}): best_epoch={best_epoch_num}, "
            f"val_loss={best_ep['val_loss']:.4f}, "
            f"full_val_v2={full_val_summary['val_validator_v2_pass_rate']:.2%}, "
            f"adapter_sha256={adapter_hashes.get('adapter_model.safetensors', 'n/a')[:16]}..."
        )
        return val_metrics
    finally:
        _set_log_file(None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage E4-C: Unmerged PEFT LoRA writer training on frozen baselabs/elephant-1."
    )
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/elephant-1"))
    parser.add_argument("--src-root", type=Path, default=Path("/content/e4c/repo"))
    parser.add_argument("--git-commit", type=str, default="unknown")
    parser.add_argument(
        "--seed",
        type=int,
        default=E4C_SEED_1,
        help="Training seed (protocol uses 20261205 for seed 1 and 20261206 for seed 2).",
    )
    parser.add_argument("--lora-r", type=int, default=E4C_LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=E4C_LORA_ALPHA)
    parser.add_argument("--lora-dropout", type=float, default=E4C_LORA_DROPOUT)
    parser.add_argument("--lr", type=float, default=E4C_LR)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=E4C_WARMUP_RATIO)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=E4C_EPOCHS)
    parser.add_argument("--max-length", type=int, default=E4C_MAX_LENGTH)
    parser.add_argument("--max-new-tokens", type=int, default=E4C_MAX_NEW_TOKENS)
    parser.add_argument("--val-loss-batch-size", type=int, default=8)
    parser.add_argument("--val-gen-batch-size", type=int, default=16)
    parser.add_argument("--val-gen-per-lang-mid", type=int, default=30)
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable gradient checkpointing during BF16 LoRA training (default: enabled).",
    )
    parser.add_argument(
        "--budget-limit-s",
        type=float,
        default=DEFAULT_E4C_BUDGET_LIMIT_S,
        help="Wall budget in seconds; auto-stops cleanly at 80%%.",
    )
    args = parser.parse_args()
    run_e4c_training(args)


if __name__ == "__main__":
    main()
