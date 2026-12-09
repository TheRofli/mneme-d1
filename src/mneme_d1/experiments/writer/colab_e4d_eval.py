"""Stage `Э4-D` GPU evaluation runner: `E4-Eval` batch generation + trained-LoRA `P7` repeat (`E4-G4`).

Implements `protocols/E4-writer-lora-2026-12-05.md` §6 (with Клод Edits #2 & #4):
1. `--mode batch_eval` (H100/A100, BF16 `Qwen3_5ForConditionalGeneration` + `flash-linear-attention==0.6.1`,
   `do_sample=False`, `max_new_tokens=400`, `enable_thinking=False`, `--batch-size 32`, `--resume`):
   - Evaluates frozen `data/frozen/e4_eval_v0/e4_eval.jsonl` (`6 000` cards) on:
     * best trained unmerged LoRA (`PeftModel.from_pretrained`, `merge_adapter` FORBIDDEN)
       -> `raw/eval_best_seed.jsonl` (all `6 000`: `en, ru, es, de, fr, zh`);
     * second trained unmerged LoRA (`set_peft_model_state_dict`, NO double-wrap, NO merge)
       -> `raw/eval_second_seed_en_ru.jsonl` (`2 000`: `1 000 EN + 1 000 RU`);
     * zero-shot `baselabs/elephant-1` (`LoRA OFF`)
       -> `raw/eval_zeroshot_en_ru.jsonl` (`2 000`: `1 000 EN + 1 000 RU`);
     * deterministic 6-language template (`Baseline 2` from `eval_e3/baselines.py`)
       -> `raw/eval_template_baseline.jsonl` (all `6 000`, CPU-fast).
   - Runs `validate_writer_output_v2` and `render_final_explanation` verification on every card.
2. `--mode template_baseline`: pure-CPU execution of `Baseline 2` on `e4_eval.jsonl`.
3. `--mode repeat_p7` (**Gate `E4-G4`**, A100/H100 with TRAINED unmerged LoRA):
   - Repeats the full `P7`/`E4-A` single-process protocol (`Flide 0.2.2 --batch-invariant`,
     locked acceleration path `A2_fla_compiled_backbone` from `configs/e4_generation_path.yaml`,
     capturing `phase1_stderr.log` / `phase2_stderr.log`):
     `Ref` vs `S1_pre`, `S2_lora_idle`, `S3_post_gen` after `50` real `dev_e3` generations with
     the TRAINED LoRA adapter (`103` cases / `1 207` probs == `0.0`, `0` flips, ablation speed
     `<= 1.05x Ref`, `400/400` `data_ptr()` unchanged, `max_abs_logit_diff_causal >= 0.05`,
     `VRAM <= 28.0 GiB`, `0%` truncations).
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file
from mneme_d1.experiments.benchmark.baselines import render_template_explanation
from mneme_d1.experiments.writer.colab_e4a import (
    QUARANTINED_TEST_FILES,
    _assert_no_quarantined_test_files,
    _run_with_stderr_log,
    setup_e4a_venv,
)
from mneme_d1.experiments.writer.colab_e4c_train import (
    E4C_EXPECTED_LORA_MODULES,
    QUARANTINED_TEST_DOMAINS,
    _load_elephant_causal_bf16,
    render_prompt_no_thinking,
)
from mneme_d1.experiments.writer.kernels import (
    FastUnmergedLoraPatch,
    inspect_qwen35_kernels,
    try_enable_fla_triton_conv1d,
)
from mneme_d1.experiments.writer.runner_e4a import E4A_MAX_NEW_TOKENS, _generate_one
from mneme_d1.experiments.writer.sample_e4a import E4A_SEED, build_e4a_speed_suite
from mneme_d1.experiments.pilot_single_process.colab_p7 import (
    ELEPHANT_REPO,
    ELEPHANT_REV,
    EXPECTED_MODEL_SAFETENSORS_SHA256,
    FLIDE_VERSION,
    _capture,
    _log,
    _query_vram_gib,
    _run,
    _set_log_file,
    _verify_cached_model_hashes,
    _wait_for_gpu_release,
    _wait_for_server_and_warmup,
    ensure_elephant_downloaded,
)
from mneme_d1.experiments.pilot_single_process.runner_p7 import (
    P7_MAX_NEW_TOKENS,
    _P7Logger,
    _append_jsonl,
    _load_causal_tokenizer_and_gen_config,
    _pick_free_port,
    _render_chat_prompt,
    _wait_for_inproc_server,
    _warmup_http_endpoint,
    build_p7_causal_cards,
    build_p7_decision_suite,
    build_p7_speed_batch,
    evaluate_p4b_card,
    rebind_fused_weights_zerocopy,
    record_vram_checkpoint,
    run_decision_sweep,
    run_ref_phase,
    run_speed_benchmark,
    set_peft_adapters_enabled,
    snapshot_backbone_weight_ptrs,
)
from mneme_d1.writer.format_v2 import (
    SUPPORTED_LANGS,
    build_writer_card_v2,
    build_writer_messages_v2,
)
from mneme_d1.writer.renderer import render_final_explanation
from mneme_d1.writer.validator_v2 import (
    has_forbidden_all_causes,
    validate_writer_output_v2,
)

E4D_SEED: int = 20261205
E4D_MAX_NEW_TOKENS: int = 400
DEFAULT_E4D_BUDGET_LIMIT_S: float = 5400.0  # 80% auto-stop at 4320s
NEW_EVAL_DOMAINS: frozenset[str] = frozenset({"patent_screening", "fleet_maintenance"})


def _assert_no_quarantined_domains(rows: list[dict[str, Any]], label: str) -> None:
    bad = sorted(
        {str(r.get("domain")) for r in rows if str(r.get("domain") or "") in QUARANTINED_TEST_DOMAINS}
    )
    if bad:
        raise RuntimeError(
            f"QUARANTINE VIOLATION in E4-D {label}: found forbidden E3-Test domains {bad}!"
        )


def _verify_eval_manifest(eval_jsonl: Path) -> str:
    """Hash `e4_eval.jsonl` and cross-check against sibling `manifest.sha256` if present."""
    actual = sha256_file(eval_jsonl)
    manifest = eval_jsonl.parent / "manifest.sha256"
    if manifest.is_file():
        for raw_line in manifest.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[1] == eval_jsonl.name:
                if parts[0] != actual:
                    raise RuntimeError(
                        f"Frozen E4-Eval SHA-256 mismatch for {eval_jsonl.name}: "
                        f"manifest={parts[0]}, actual={actual}"
                    )
                _log(f"Verified frozen {eval_jsonl.name} SHA-256 against manifest: {actual[:16]}...")
                break
    return actual


def _load_completed_eval_ids(jsonl_path: Path) -> set[str]:
    done: set[str] = set()
    if not jsonl_path.is_file():
        return done
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("error") is None and row.get("card_id") and "text" in row:
                done.add(str(row["card_id"]))
    return done


def _extract_writer_and_measured_card(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    measured = row.get("measured_card") if isinstance(row.get("measured_card"), dict) else None
    if isinstance(row.get("writer_card"), dict):
        wcard = row["writer_card"]
    elif measured is not None:
        wcard = build_writer_card_v2(measured)
    else:
        raise KeyError(f"Eval row {row.get('card_id')!r} missing writer_card and measured_card")
    return wcard, measured


def _build_eval_output_row(
    *,
    card_row: dict[str, Any],
    model_tag: str,
    text: str,
    gen_tokens: int,
    gen_ms: float,
    hit_limit: bool,
    store_rendered_text: bool = False,
) -> dict[str, Any]:
    lang = str(card_row["lang"])
    domain = str(card_row.get("domain") or "")
    wcard, measured = _extract_writer_and_measured_card(card_row)
    v2 = validate_writer_output_v2(wcard, text, lang, hit_limit=hit_limit)

    renderer_check: dict[str, Any] | None = None
    rendered_text: str | None = None
    if measured is not None:
        try:
            rendered = render_final_explanation(text, measured, lang, include_metrics=True)
            forbid = has_forbidden_all_causes(rendered)
            renderer_check = {
                "rendered_ok": True,
                "has_note_section": "NOTE:" in rendered,
                "forbidden_all_causes": len(forbid) > 0,
                "forbidden_hits": forbid,
                "error": None,
            }
            if store_rendered_text:
                rendered_text = rendered
        except Exception as exc:
            renderer_check = {
                "rendered_ok": False,
                "has_note_section": False,
                "forbidden_all_causes": False,
                "forbidden_hits": [],
                "error": f"{type(exc).__name__}: {exc}",
            }

    out: dict[str, Any] = {
        "card_id": str(card_row["card_id"]),
        "lang": lang,
        "domain": domain,
        "format": str(card_row.get("format") or ""),
        "template_id": card_row.get("template_id"),
        "source_kind": str(card_row.get("source_kind") or ""),
        "is_new_eval_domain": bool(card_row.get("is_new_eval_domain", domain in NEW_EVAL_DOMAINS)),
        "has_reversed_sign": bool(card_row.get("has_reversed_sign", False)),
        "model_tag": model_tag,
        "writer_card": wcard,
        "text": text,
        "gen_tokens": int(gen_tokens),
        "gen_ms": round(float(gen_ms), 2),
        "hit_limit": bool(hit_limit),
        "validator_v2": {k: v for k, v in v2.items() if k != "bullets"},
        "renderer_check": renderer_check,
        "error": None,
    }
    if rendered_text is not None:
        out["rendered_text"] = rendered_text
    return out


def run_template_baseline_eval(
    *,
    eval_jsonl: Path,
    out_path: Path,
    resume: bool = False,
) -> dict[str, Any]:
    """Run deterministic 6-language Baseline 2 (`render_template_explanation`) on all `E4-Eval` cards (CPU)."""
    _assert_no_quarantined_test_files(eval_jsonl.parent)
    eval_rows = read_jsonl(eval_jsonl)
    _assert_no_quarantined_domains(eval_rows, "template_baseline")

    done_ids = _load_completed_eval_ids(out_path) if resume else set()
    if not resume and out_path.exists():
        out_path.unlink()

    t0 = time.perf_counter()
    n_ok = 0
    n_forbidden = 0
    for row in eval_rows:
        cid = str(row["card_id"])
        if cid in done_ids:
            continue
        lang = str(row["lang"])
        wcard, measured = _extract_writer_and_measured_card(row)
        card_for_tpl = measured if measured is not None else {
            "chosen": wcard["decision"],
            "runner_up": wcard.get("runner_up") or None,
            "options": {},
            "for_factors": [
                {"id": f["id"], "span": f["fact"], "delta_prob": 0.0, "delta_logit": 0.0}
                for f in (wcard.get("for") or [])
            ],
            "against_factors": [
                {"id": f["id"], "span": f["fact"], "delta_prob": 0.0, "delta_logit": 0.0}
                for f in (wcard.get("against") or [])
            ],
            "main_difference": (
                {
                    "id": wcard["main_difference"]["id"],
                    "span": wcard["main_difference"]["fact"],
                    "delta_contrast": 0.0,
                    "delta_prob": 0.0,
                    "delta_logit": 0.0,
                }
                if isinstance(wcard.get("main_difference"), dict)
                else None
            ),
            "sufficiency": {"coverage_status": "sufficient_no_omitted", "empty_state_flag": False},
            "format_stability": {"format_unstable": False},
        }
        t_item0 = time.perf_counter()
        tpl_text = render_template_explanation(card_for_tpl, lang=lang)
        dt_ms = (time.perf_counter() - t_item0) * 1000.0
        forbid = has_forbidden_all_causes(tpl_text)
        if forbid:
            n_forbidden += 1
        rec = {
            "card_id": cid,
            "lang": lang,
            "domain": str(row.get("domain") or ""),
            "format": str(row.get("format") or ""),
            "template_id": row.get("template_id"),
            "source_kind": str(row.get("source_kind") or ""),
            "is_new_eval_domain": bool(
                row.get("is_new_eval_domain", str(row.get("domain") or "") in NEW_EVAL_DOMAINS)
            ),
            "has_reversed_sign": bool(row.get("has_reversed_sign", False)),
            "model_tag": "template_baseline",
            "text": tpl_text,
            "gen_ms": round(dt_ms, 3),
            "forbidden_all_causes": len(forbid) > 0,
            "forbidden_hits": forbid,
            "error": None,
        }
        _append_jsonl(out_path, rec)
        n_ok += 1

    return {
        "model_tag": "template_baseline",
        "total_cards": len(eval_rows),
        "resumed_skipped": len(done_ids),
        "newly_rendered": n_ok,
        "forbidden_all_causes_count": n_forbidden,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _generate_batch_eval_pass(
    *,
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    out_path: Path,
    model_tag: str,
    batch_size: int,
    max_new_tokens: int,
    resume: bool,
    device: Any,
    store_rendered_text: bool,
    budget_check_fn: Any,
) -> dict[str, Any]:
    """Run batched greedy generation with OOM halving, streaming append JSONL, and `--resume`."""
    import torch

    done_ids = _load_completed_eval_ids(out_path) if resume else set()
    if not resume and out_path.exists():
        out_path.unlink()

    pending = [r for r in rows if str(r["card_id"]) not in done_ids]
    _log(
        f"[{model_tag}] total={len(rows)}, resumed_skip={len(done_ids)}, "
        f"pending={len(pending)}, batch_size={batch_size}"
    )

    model.eval()
    prev_pad_side = tok.padding_side
    tok.padding_side = "left"
    if hasattr(model, "config"):
        model.config.use_cache = True

    def _run_chunk(sub_rows: list[dict[str, Any]]) -> list[tuple[str, int, float, bool]]:
        prompts = []
        for r in sub_rows:
            wcard, _ = _extract_writer_and_measured_card(r)
            msgs = build_writer_messages_v2(wcard, str(r["lang"]))
            prompts.append(render_prompt_no_thinking(tok, msgs))
        try:
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            prompt_w = int(enc["input_ids"].shape[1])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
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
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            batch_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = batch_ms / max(1, len(sub_rows))

            res: list[tuple[str, int, float, bool]] = []
            for j in range(len(sub_rows)):
                new_ids = out_ids[j, prompt_w:]
                non_pad = new_ids[new_ids != tok.pad_token_id]
                n_tok = int(non_pad.numel())
                hit_lim = n_tok >= max_new_tokens and (
                    n_tok == 0
                    or tok.eos_token_id is None
                    or int(non_pad[-1].item()) != int(tok.eos_token_id)
                )
                txt = str(tok.decode(new_ids, skip_special_tokens=True))
                res.append((txt, n_tok, per_item_ms, hit_lim))
            del enc, out_ids
            return res
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if len(sub_rows) == 1:
                raise
            half = len(sub_rows) // 2
            _log(f"  [{model_tag}] OOM at batch={len(sub_rows)}, splitting -> {half}")
            return _run_chunk(sub_rows[:half]) + _run_chunk(sub_rows[half:])

    t_pass0 = time.perf_counter()
    n_ok = 0
    n_v2_pass = 0
    n_trunc = 0
    budget_stopped = False

    try:
        for start in range(0, len(pending), batch_size):
            if budget_check_fn(f"{model_tag}[{start}/{len(pending)}]"):
                budget_stopped = True
                break
            chunk = pending[start : start + batch_size]
            outs = _run_chunk(chunk)
            for card_row, (txt, n_tok, item_ms, hit_lim) in zip(chunk, outs):
                rec = _build_eval_output_row(
                    card_row=card_row,
                    model_tag=model_tag,
                    text=txt,
                    gen_tokens=n_tok,
                    gen_ms=item_ms,
                    hit_limit=hit_lim,
                    store_rendered_text=store_rendered_text,
                )
                _append_jsonl(out_path, rec)
                n_ok += 1
                if rec["validator_v2"]["all_passed"]:
                    n_v2_pass += 1
                if hit_lim:
                    n_trunc += 1
            done_now = min(start + len(chunk), len(pending))
            if done_now % max(batch_size * 4, 128) == 0 or done_now == len(pending):
                el = max(time.perf_counter() - t_pass0, 1e-6)
                _log(
                    f"  [{model_tag}] {done_now}/{len(pending)} "
                    f"({done_now / el:.2f} cards/s, v2_pass={n_v2_pass / max(1, n_ok):.2%}, "
                    f"trunc={n_trunc}, vram={_query_vram_gib()} GiB)"
                )
    finally:
        tok.padding_side = prev_pad_side

    el = time.perf_counter() - t_pass0
    return {
        "model_tag": model_tag,
        "total_cards": len(rows),
        "resumed_skipped": len(done_ids),
        "newly_generated": n_ok,
        "newly_v2_pass_rate": round(n_v2_pass / max(1, n_ok), 6) if n_ok else None,
        "newly_truncations": n_trunc,
        "budget_stopped": budget_stopped,
        "elapsed_s": round(el, 2),
        "cards_per_s": round(n_ok / max(el, 1e-6), 3) if n_ok else 0.0,
    }


def run_batch_eval_mode(args: argparse.Namespace) -> dict[str, Any]:
    """Execute `--mode batch_eval`: best seed (6k) + second seed (2k EN/RU) + zero-shot (2k) + template (6k)."""
    import torch
    from peft import PeftModel, set_peft_model_state_dict
    from safetensors.torch import load_file as load_safetensors

    run_dir: Path = args.run_dir
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _set_log_file(run_dir / "stdout.log")
    t_start = time.perf_counter()
    soft_stop_s = (0.80 * float(args.budget_limit_s)) if args.budget_limit_s else None

    def _budget_exceeded(tag: str) -> bool:
        if soft_stop_s is not None and (time.perf_counter() - t_start) >= soft_stop_s:
            _log(f"BUDGET WATCHDOG (80%): elapsed {time.perf_counter() - t_start:.1f}s >= {soft_stop_s:.1f}s at {tag}.")
            return True
        return False

    try:
        _assert_no_quarantined_test_files(args.src_root)
        _assert_no_quarantined_test_files(args.eval_jsonl.parent)
        eval_sha = _verify_eval_manifest(args.eval_jsonl)
        eval_rows = read_jsonl(args.eval_jsonl)
        _assert_no_quarantined_domains(eval_rows, "E4-Eval")
        en_ru_rows = [r for r in eval_rows if str(r.get("lang")) in ("en", "ru")]
        _log(f"Loaded frozen E4-Eval: total={len(eval_rows)}, en_ru={len(en_ru_rows)}, sha256={eval_sha[:16]}...")

        # Verify pinned elephant-1 on disk
        model_dir: Path = args.model_dir
        hash_file = model_dir.parent / "model_hashes.sha256"
        if not hash_file.exists() or not (model_dir / "model.safetensors").exists():
            ensure_elephant_downloaded(model_dir, hash_file)
        else:
            _verify_cached_model_hashes(hash_file)
        shutil.copy2(hash_file, run_dir / "model_hashes.sha256")

        # Write run metadata & hashes
        cfg = {
            "stage": "E4-D_batch_eval",
            "protocol": "protocols/E4-writer-lora-2026-12-05.md",
            "model_repo": ELEPHANT_REPO,
            "model_revision": ELEPHANT_REV,
            "expected_model_safetensors_sha256": EXPECTED_MODEL_SAFETENSORS_SHA256,
            "merge_adapter_allowed": False,
            "eval_jsonl": str(args.eval_jsonl),
            "eval_jsonl_sha256": eval_sha,
            "best_adapter_dir": str(args.best_adapter_dir) if args.best_adapter_dir else None,
            "second_adapter_dir": str(args.second_adapter_dir) if args.second_adapter_dir else None,
            "targets": list(args.targets),
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
            "enable_thinking": False,
            "resume": bool(args.resume),
            "seed": E4D_SEED,
        }
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n"
        )
        (run_dir / "cmd.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8", newline="\n")
        (run_dir / "seed.txt").write_text(f"{E4D_SEED}\n", encoding="utf-8", newline="\n")
        (run_dir / "git_commit.txt").write_text(args.git_commit.strip() + "\n", encoding="utf-8", newline="\n")
        (run_dir / "env.txt").write_text(
            "\n".join(
                [
                    "=== platform ===",
                    f"{platform.platform()} | python={sys.version}",
                    "=== nvidia-smi ===",
                    _capture(["nvidia-smi"]),
                    "=== pip freeze ===",
                    _capture([sys.executable, "-m", "pip", "freeze"]),
                ]
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        ds_hashes = [f"{eval_sha}  {args.eval_jsonl.name}"]
        adapter_hashes: dict[str, str] = {}
        for label, adir in (("best_adapter", args.best_adapter_dir), ("second_adapter", args.second_adapter_dir)):
            if adir is not None and (adir / "adapter_model.safetensors").is_file():
                d = sha256_file(adir / "adapter_model.safetensors")
                adapter_hashes[label] = d
                ds_hashes.append(f"{d}  {label}/adapter_model.safetensors")
        (run_dir / "dataset_hashes.sha256").write_text("\n".join(ds_hashes) + "\n", encoding="utf-8", newline="\n")

        summary: dict[str, Any] = {
            "stage": "E4-D_batch_eval",
            "eval_jsonl_sha256": eval_sha,
            "adapter_hashes": adapter_hashes,
            "merge_adapter_called": False,
            "targets": {},
        }

        targets = set(args.targets)
        if "template_baseline" in targets:
            summary["targets"]["template_baseline"] = run_template_baseline_eval(
                eval_jsonl=args.eval_jsonl,
                out_path=raw_dir / "eval_template_baseline.jsonl",
                resume=args.resume,
            )

        need_gpu = bool(targets & {"best_seed", "second_seed", "zeroshot"})
        if need_gpu:
            base_model, tok, loader_cls = _load_elephant_causal_bf16(model_dir)
            kernel_audit = inspect_qwen35_kernels(base_model)
            summary["loader_class"] = loader_cls
            summary["kernel_audit"] = kernel_audit
            device = next(base_model.parameters()).device

            peft_model: Any = None
            if args.best_adapter_dir is not None:
                if not (args.best_adapter_dir / "adapter_model.safetensors").is_file():
                    raise FileNotFoundError(f"Missing adapter_model.safetensors in {args.best_adapter_dir}")
                peft_model = PeftModel.from_pretrained(
                    base_model, str(args.best_adapter_dir), is_trainable=False
                )
                n_mods = sum(
                    1
                    for m in peft_model.modules()
                    if hasattr(m, "lora_A") or hasattr(m, "lora_embedding_A")
                )
                _log(f"Loaded unmerged best LoRA adapter ({n_mods} modules) from {args.best_adapter_dir}")
                if n_mods != E4C_EXPECTED_LORA_MODULES:
                    raise RuntimeError(f"Expected {E4C_EXPECTED_LORA_MODULES} LoRA modules, got {n_mods}")

            if "best_seed" in targets:
                if peft_model is None:
                    raise ValueError("--best-adapter-dir is required for target 'best_seed'")
                set_peft_adapters_enabled(peft_model, True)
                summary["targets"]["best_seed"] = _generate_batch_eval_pass(
                    model=peft_model,
                    tok=tok,
                    rows=eval_rows,
                    out_path=raw_dir / "eval_best_seed.jsonl",
                    model_tag="best_seed",
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    resume=args.resume,
                    device=device,
                    store_rendered_text=True,
                    budget_check_fn=_budget_exceeded,
                )

            if "zeroshot" in targets and not _budget_exceeded("zeroshot"):
                if peft_model is not None:
                    set_peft_adapters_enabled(peft_model, False)
                    zs_model = peft_model
                else:
                    zs_model = base_model
                summary["targets"]["zeroshot"] = _generate_batch_eval_pass(
                    model=zs_model,
                    tok=tok,
                    rows=en_ru_rows,
                    out_path=raw_dir / "eval_zeroshot_en_ru.jsonl",
                    model_tag="zeroshot",
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    resume=args.resume,
                    device=device,
                    store_rendered_text=False,
                    budget_check_fn=_budget_exceeded,
                )

            if "second_seed" in targets and not _budget_exceeded("second_seed"):
                if args.second_adapter_dir is None:
                    raise ValueError("--second-adapter-dir is required for target 'second_seed'")
                s2_sf = args.second_adapter_dir / "adapter_model.safetensors"
                if not s2_sf.is_file():
                    raise FileNotFoundError(f"Missing adapter_model.safetensors in {args.second_adapter_dir}")
                if peft_model is None:
                    peft_model = PeftModel.from_pretrained(
                        base_model, str(args.second_adapter_dir), is_trainable=False
                    )
                else:
                    # Swap LoRA state dict cleanly in-place without double-wrapping or merging!
                    sd2 = load_safetensors(str(s2_sf))
                    set_peft_model_state_dict(peft_model, sd2)
                    del sd2
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                set_peft_adapters_enabled(peft_model, True)
                summary["targets"]["second_seed"] = _generate_batch_eval_pass(
                    model=peft_model,
                    tok=tok,
                    rows=en_ru_rows,
                    out_path=raw_dir / "eval_second_seed_en_ru.jsonl",
                    model_tag="second_seed",
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    resume=args.resume,
                    device=device,
                    store_rendered_text=False,
                    budget_check_fn=_budget_exceeded,
                )

        # Verify base model.safetensors on disk is bit-for-bit untouched
        base_sha = sha256_file(model_dir / "model.safetensors")
        if base_sha != EXPECTED_MODEL_SAFETENSORS_SHA256:
            raise RuntimeError(
                f"Base model.safetensors SHA-256 mismatch after batch_eval: {base_sha}"
            )
        summary["base_model_safetensors_sha256"] = base_sha
        summary["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        summary["peak_vram_gib"] = _query_vram_gib()
        (raw_dir / "batch_eval_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        _log(f"Stage E4-D batch_eval finished in {summary['elapsed_s']:.1f}s.")
        return summary
    finally:
        _set_log_file(None)


# ---------------------------------------------------------------------------
# Mode 2: `--mode repeat_p7` (Gate `E4-G4` with TRAINED unmerged LoRA)
# ---------------------------------------------------------------------------

def run_repeat_p7_single_process_phase(
    *,
    model_dir: Path,
    adapter_dir: Path,
    data_root: Path,
    dev_e3_path: Path,
    repo_root: Path,
    run_dir: Path,
    gen_path_config: Path | None = None,
    p6_run_dir: Path | None = None,
    device: str = "cuda:0",
    port: int = 8002,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute Gate `E4-G4` Phase 2 inside ONE Python process with the TRAINED unmerged LoRA."""
    import torch
    import uvicorn
    from flide import formats
    from flide.api.serve import default_name
    from flide.api.server import create_app
    from flide.runtime.engine import Engine, model_config, resolve_model
    from flide.runtime.online import Batcher
    from peft import PeftModel

    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger = _P7Logger(run_dir / "stdout.log")

    adapter_sf = adapter_dir / "adapter_model.safetensors"
    if not adapter_sf.is_file():
        raise FileNotFoundError(f"Missing trained adapter_model.safetensors in {adapter_dir}")
    adapter_sha = sha256_file(adapter_sf)

    # Read locked acceleration mode from `configs/e4_generation_path.yaml` (default A2_fla_compiled_backbone)
    desired_accel_mode = "A2_fla_compiled_backbone"
    if gen_path_config is not None and gen_path_config.is_file():
        gcfg = yaml.safe_load(gen_path_config.read_text(encoding="utf-8")) or {}
        desired_accel_mode = str(
            (gcfg.get("causal_writer") or {}).get("chosen_accel_mode") or desired_accel_mode
        )

    vram_checkpoints: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "stage": "E4-G4",
        "protocol": "protocols/E4-writer-lora-2026-12-05.md",
        "model_dir": str(model_dir),
        "trained_adapter_dir": str(adapter_dir),
        "trained_adapter_sha256": adapter_sha,
        "dev_e3_path": str(dev_e3_path),
        "device": device,
        "batch_invariant": True,
        "desired_accel_mode": desired_accel_mode,
        "e4a_max_new_tokens": E4A_MAX_NEW_TOKENS,
        "p6_max_new_tokens": P7_MAX_NEW_TOKENS,
        "merge_adapter_called": False,
    }

    server: Any = None
    srv_thread: threading.Thread | None = None
    fast_lora_patch: FastUnmergedLoraPatch | None = None
    orig_inner_forward: Any = None
    inner_model_obj: Any = None

    try:
        logger.log(
            f"=== E4-G4 Repeat-P7 Phase 2 (SingleProc + TRAINED LoRA): "
            f"adapter={adapter_dir} (sha256={adapter_sha[:16]}...), mode={desired_accel_mode} ==="
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        resolved = resolve_model(str(model_dir))
        family = formats.detect(resolved, model_config(resolved), None)
        t_load0 = time.perf_counter()
        engine = Engine(
            resolved,
            format=family.name,
            device=device,
            dtype=None,
            budget=None,
            backbone_options={"cuda_graphs": True, "quantize": None, "tp": 1},
            session_cache_gb=0.0,
            session_min_tokens=None,
            batch_invariant=True,
        )
        causal_lm = engine.backbone.causal_lm
        meta["flide_load_seconds"] = round(time.perf_counter() - t_load0, 2)
        meta["flide_format"] = family.name
        meta["backbone_class"] = type(engine.backbone).__name__
        meta["causal_lm_class"] = type(causal_lm).__name__

        actual_port = _pick_free_port(port)
        batcher = Batcher(engine, planners=4, window_ms=0.0, gather_ms=None)
        app = create_app(engine, model_name=default_name(str(model_dir)), batcher=batcher)
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=actual_port, log_level="warning", access_log=False)
        server = uvicorn.Server(uv_cfg)
        server.install_signal_handlers = lambda: None
        srv_thread = threading.Thread(target=server.run, name="e4g4-inproc-uvicorn", daemon=True)
        srv_thread.start()

        base_url = f"http://127.0.0.1:{actual_port}"
        _wait_for_inproc_server(base_url, timeout_s=60.0)
        _warmup_http_endpoint(base_url, logger)

        cp1 = record_vram_checkpoint("after_flide_load")
        vram_checkpoints.append(cp1)

        decision_suite = build_p7_decision_suite(data_root)
        speed_items, speed_ids, speed_toks = build_p7_speed_batch(data_root)
        p6_cards = build_p7_causal_cards(repo_root, p6_run_dir=p6_run_dir)
        e4a_warmup, e4a_timed, _ = build_e4a_speed_suite(dev_e3_path, seed=E4A_SEED)

        # Step 1: S1_pre + single_speed
        asyncio.run(
            run_decision_sweep(
                base_url=base_url,
                decision_suite=decision_suite,
                out_path=raw_dir / "s1_pre_decisions.jsonl",
                tag="S1_pre",
                logger=logger,
                timeout_s=timeout_s,
            )
        )
        asyncio.run(
            run_speed_benchmark(
                base_url=base_url,
                speed_items=speed_items,
                case_ids=speed_ids,
                token_counts=speed_toks,
                out_path=raw_dir / "single_speed.jsonl",
                tag="SingleProc",
                logger=logger,
                timeout_s=max(timeout_s, 180.0),
            )
        )

        # Step 2: Zero-copy check & 400 data_ptr() snapshot
        rebind_info = rebind_fused_weights_zerocopy(engine.backbone)
        meta["rebound_tensors_count"] = rebind_info["rebound_tensors_count"]
        meta["already_shared_tensors_count"] = rebind_info["already_shared_tensors_count"]
        base_ptrs_before = snapshot_backbone_weight_ptrs(engine.backbone)
        meta["n_tracked_base_weight_ptrs"] = len(base_ptrs_before)

        cp2 = record_vram_checkpoint("after_s1_and_rebind")
        vram_checkpoints.append(cp2)

        tok = _load_causal_tokenizer_and_gen_config(model_dir, causal_lm, logger)
        bb_device = next(causal_lm.parameters()).device
        p6_prompts = {item["item_id"]: _render_chat_prompt(tok, item["messages"]) for item in p6_cards}
        warmup_prompts = [(item, _render_chat_prompt(tok, item["messages"])) for item in e4a_warmup]
        timed_prompts = [(item, _render_chat_prompt(tok, item["messages"])) for item in e4a_timed]

        # Step 3: Load TRAINED unmerged PEFT LoRA (NEVER call merge_adapter!)
        peft_model = PeftModel.from_pretrained(causal_lm, str(adapter_dir), is_trainable=False)
        peft_model.eval()
        n_toggled_off = set_peft_adapters_enabled(peft_model, False)
        meta["n_lora_modules"] = n_toggled_off
        if n_toggled_off != E4C_EXPECTED_LORA_MODULES:
            raise RuntimeError(
                f"Expected {E4C_EXPECTED_LORA_MODULES} trained LoRA modules, got {n_toggled_off}"
            )

        base_ptrs_after_attach = snapshot_backbone_weight_ptrs(engine.backbone)
        ptrs_unchanged_attach = base_ptrs_after_attach == base_ptrs_before
        meta["base_weight_ptrs_unchanged_after_attach"] = ptrs_unchanged_attach
        logger.log(
            f"Loaded TRAINED unmerged LoRA ({n_toggled_off} modules); "
            f"data_ptr invariance={ptrs_unchanged_attach}"
        )

        cp3 = record_vram_checkpoint("after_trained_lora_attach")
        vram_checkpoints.append(cp3)

        # Step 4: S2_lora_idle (103 decisions with trained LoRA attached & disabled)
        asyncio.run(
            run_decision_sweep(
                base_url=base_url,
                decision_suite=decision_suite,
                out_path=raw_dir / "s2_lora_idle_decisions.jsonl",
                tag="S2_lora_idle",
                logger=logger,
                timeout_s=timeout_s,
            )
        )

        # Step 5: Activate locked fast generation path (`A2_fla_compiled_backbone`)
        set_peft_adapters_enabled(peft_model, True)
        chosen_mode = "A0_fla_eager"
        if desired_accel_mode in ("A1_fla_fast_lora_conv", "A2_fla_compiled_backbone"):
            fast_lora_patch = FastUnmergedLoraPatch(peft_model)
            fast_lora_patch.apply()
            try_enable_fla_triton_conv1d(causal_lm, logger_fn=logger.log)
            chosen_mode = "A1_fla_fast_lora_conv"
        if desired_accel_mode == "A2_fla_compiled_backbone":
            inner_model_obj = getattr(causal_lm, "model", None)
            if inner_model_obj is not None and hasattr(inner_model_obj, "forward"):
                orig_inner_forward = inner_model_obj.forward
                try:
                    inner_model_obj.forward = torch.compile(
                        orig_inner_forward, mode="default", dynamic=True
                    )
                    for w_i in range(2):
                        _generate_one(
                            model=peft_model,
                            raw_causal_lm=causal_lm,
                            tok=tok,
                            prompt=warmup_prompts[w_i][1],
                            device=bb_device,
                            max_new_tokens=64,
                        )
                    chosen_mode = "A2_fla_compiled_backbone"
                except Exception as exc_c:
                    logger.log(f"torch.compile fallback to {chosen_mode}: {type(exc_c).__name__}: {exc_c}")
                    inner_model_obj.forward = orig_inner_forward
                    orig_inner_forward = None
        meta["chosen_accel_mode"] = chosen_mode
        meta["kernel_audit"] = inspect_qwen35_kernels(causal_lm)

        # Step 6: P6 20-card quality (LoRA OFF) + trained LoRA active logit diff check (LoRA ON)
        set_peft_adapters_enabled(peft_model, False)
        p6_base_path = raw_dir / "p6_base.jsonl"
        p6_lora_path = raw_dir / "p6_lora_on.jsonl"
        for p in (p6_base_path, p6_lora_path):
            if p.exists():
                p.unlink()

        p6_base_logits: dict[str, Any] = {}
        p6_base_texts: dict[str, str] = {}
        for item in p6_cards:
            iid = item["item_id"]
            text, n_tok, gen_ms, fl = _generate_one(
                model=peft_model,
                raw_causal_lm=causal_lm,
                tok=tok,
                prompt=p6_prompts[iid],
                device=bb_device,
                max_new_tokens=P7_MAX_NEW_TOKENS,
                capture_first_logits=True,
            )
            p6_base_logits[iid] = fl
            p6_base_texts[iid] = text
            p4b_res = evaluate_p4b_card(item["card"], text, item["lang"], repo_root)
            tps = (n_tok / (gen_ms / 1000.0)) if gen_ms > 0.0 else 0.0
            _append_jsonl(
                p6_base_path,
                {
                    "item_id": iid,
                    "card_id": item["card_id"],
                    "lang": item["lang"],
                    "accel_mode": chosen_mode,
                    "gen_tokens": n_tok,
                    "gen_ms": round(gen_ms, 2),
                    "tok_per_s": round(tps, 2),
                    "hit_limit": bool(n_tok >= P7_MAX_NEW_TOKENS),
                    "p4b_checks": {k: p4b_res[k] for k in (
                        "format_ok", "refs_valid", "decision_ok", "all_facts_correct",
                        "facts_n", "facts_correct", "trap_n", "trap_correct",
                        "contrast_ok", "note_ok", "bullets_n", "lang_ok_n",
                        "extra_numbers", "thinking_leak",
                    )},
                    "text": text,
                    "error": None,
                },
            )

        set_peft_adapters_enabled(peft_model, True)
        max_logit_diff_p6 = 0.0
        for item in p6_cards:
            iid = item["item_id"]
            text, n_tok, gen_ms, fl = _generate_one(
                model=peft_model,
                raw_causal_lm=causal_lm,
                tok=tok,
                prompt=p6_prompts[iid],
                device=bb_device,
                max_new_tokens=P7_MAX_NEW_TOKENS,
                capture_first_logits=True,
            )
            assert fl is not None and p6_base_logits[iid] is not None
            ldiff = float((fl - p6_base_logits[iid]).abs().max().item())
            max_logit_diff_p6 = max(max_logit_diff_p6, ldiff)
            tps = (n_tok / (gen_ms / 1000.0)) if gen_ms > 0.0 else 0.0
            _append_jsonl(
                p6_lora_path,
                {
                    "item_id": iid,
                    "card_id": item["card_id"],
                    "lang": item["lang"],
                    "accel_mode": chosen_mode,
                    "gen_tokens": n_tok,
                    "gen_ms": round(gen_ms, 2),
                    "tok_per_s": round(tps, 2),
                    "first_step_max_abs_logit_diff": ldiff,
                    "text_changed_vs_base": bool(text != p6_base_texts[iid]),
                    "text": text,
                    "error": None,
                },
            )
        meta["max_abs_logit_diff_causal"] = max_logit_diff_p6
        logger.log(f"Trained LoRA active check: max_abs_logit_diff_causal={max_logit_diff_p6:.6f}")

        # Step 7: 50 stratified real dev_e3 generations with TRAINED LoRA ON (5 warmups + 50 timed)
        for w_item, w_prompt in warmup_prompts:
            _generate_one(
                model=peft_model,
                raw_causal_lm=causal_lm,
                tok=tok,
                prompt=w_prompt,
                device=bb_device,
                max_new_tokens=E4A_MAX_NEW_TOKENS,
            )

        speed50_lora_path = raw_dir / "e4a_speed50_lora_on.jsonl"
        if speed50_lora_path.exists():
            speed50_lora_path.unlink()
        for idx, (item, prompt) in enumerate(timed_prompts, 1):
            text, n_tok, gen_ms, _ = _generate_one(
                model=peft_model,
                raw_causal_lm=causal_lm,
                tok=tok,
                prompt=prompt,
                device=bb_device,
                max_new_tokens=E4A_MAX_NEW_TOKENS,
            )
            hit_limit = bool(n_tok >= E4A_MAX_NEW_TOKENS)
            tps = (n_tok / (gen_ms / 1000.0)) if gen_ms > 0.0 else 0.0
            v2 = validate_writer_output_v2(item["writer_card"], text, item["lang"], hit_limit=hit_limit)
            _append_jsonl(
                speed50_lora_path,
                {
                    "case_id": item["case_id"],
                    "lang": item["lang"],
                    "trap_family": item["trap_family"],
                    "domain": item["domain"],
                    "format": item["format"],
                    "n_factors": item["n_factors"],
                    "measure_wall_ms": item["measure_wall_ms"],
                    "accel_mode": chosen_mode,
                    "lora_enabled": True,
                    "trained_adapter_sha256": adapter_sha,
                    "gen_tokens": n_tok,
                    "gen_ms": round(gen_ms, 2),
                    "tok_per_s": round(tps, 2),
                    "hit_limit": hit_limit,
                    "validator_v2": {k: v for k, v in v2.items() if k != "bullets"},
                    "text": text,
                    "error": None,
                },
            )
            if idx % 10 == 0 or idx == len(timed_prompts):
                logger.log(
                    f"  [E4-G4 speed50 trained LoRA] {idx}/{len(timed_prompts)} "
                    f"({item['case_id']}: {n_tok} tok, {gen_ms:.0f} ms, v2={v2['all_passed']})"
                )

        cp4 = record_vram_checkpoint("after_speed50_trained_lora")
        vram_checkpoints.append(cp4)

        # Step 8: Restore hooks, disable LoRA, verify 400/400 data_ptr(), run S3_post_gen
        if orig_inner_forward is not None and inner_model_obj is not None:
            inner_model_obj.forward = orig_inner_forward
            orig_inner_forward = None
        if fast_lora_patch is not None:
            fast_lora_patch.restore()
            fast_lora_patch = None
        set_peft_adapters_enabled(peft_model, False)

        base_ptrs_after_gen = snapshot_backbone_weight_ptrs(engine.backbone)
        ptrs_unchanged_post = base_ptrs_after_gen == base_ptrs_before
        meta["base_weight_ptrs_unchanged_after_gen"] = ptrs_unchanged_post
        meta["base_weight_ptrs_unchanged"] = bool(ptrs_unchanged_attach and ptrs_unchanged_post)

        asyncio.run(
            run_decision_sweep(
                base_url=base_url,
                decision_suite=decision_suite,
                out_path=raw_dir / "s3_post_gen_decisions.jsonl",
                tag="S3_post_gen",
                logger=logger,
                timeout_s=timeout_s,
            )
        )
        cp5 = record_vram_checkpoint("after_s3_post_gen")
        vram_checkpoints.append(cp5)

        vram_payload = {
            "checkpoints": vram_checkpoints,
            "peak_torch_max_allocated_gib": max(c["torch_max_allocated_gib"] for c in vram_checkpoints),
            "peak_torch_max_reserved_gib": max(c["torch_max_reserved_gib"] for c in vram_checkpoints),
            "peak_nvidia_smi_used_gib": (
                max(c["nvidia_smi_used_gib"] for c in vram_checkpoints if c["nvidia_smi_used_gib"] is not None)
                if any(c["nvidia_smi_used_gib"] is not None for c in vram_checkpoints)
                else None
            ),
        }
        (raw_dir / "vram_checkpoints.json").write_text(
            json.dumps(vram_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (raw_dir / "e4a_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        logger.log("E4-G4 Repeat-P7 Phase 2 (SingleProc + TRAINED LoRA) complete.")
        return {"phase": "single_process", "meta": meta, "vram": vram_payload}
    except Exception:
        logger.log("FATAL ERROR in E4-G4 Repeat-P7 Phase 2:\n" + traceback.format_exc())
        raise
    finally:
        if orig_inner_forward is not None and inner_model_obj is not None:
            inner_model_obj.forward = orig_inner_forward
        if fast_lora_patch is not None:
            fast_lora_patch.restore()
        if server is not None:
            server.should_exit = True
        if srv_thread is not None:
            srv_thread.join(timeout=10.0)
        gc.collect()
        logger.close()


def run_repeat_p7_colab_orchestrator(args: argparse.Namespace) -> None:
    """Orchestrate Phase 1 (`Ref Flide`) -> GPU release -> Phase 2 (`SingleProc` + TRAINED LoRA) -> score."""
    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    _set_log_file(run_dir / "stdout.log")
    t_start = time.perf_counter()

    try:
        _assert_no_quarantined_test_files(args.src_root)
        if args.best_adapter_dir is None or not (args.best_adapter_dir / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(
                f"--best-adapter-dir with trained adapter_model.safetensors is required for --mode repeat_p7 "
                f"(got {args.best_adapter_dir})"
            )

        eff_data_root = args.data_root or (args.src_root / "data" / "raw")
        eff_dev_e3 = args.dev_e3_path or (
            args.src_root / "runs" / "2026-12-05_E3_benchmark_a100_r2" / "raw" / "dev_e3.jsonl"
        )
        gen_cfg_path = args.gen_path_config or (args.src_root / "configs" / "e4_generation_path.yaml")

        hash_file = args.model_dir.parent / "model_hashes.sha256"
        if not hash_file.exists() or not (args.model_dir / "model.safetensors").exists():
            ensure_elephant_downloaded(args.model_dir, hash_file)
        else:
            _verify_cached_model_hashes(hash_file)
        shutil.copy2(hash_file, run_dir / "model_hashes.sha256")

        py, flide_bin = setup_e4a_venv(args.venv_dir, args.src_root)
        (run_dir / "cmd.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8", newline="\n")
        (run_dir / "seed.txt").write_text(f"{E4A_SEED}\n", encoding="utf-8", newline="\n")
        (run_dir / "git_commit.txt").write_text(args.git_commit.strip() + "\n", encoding="utf-8", newline="\n")

        # Phase 1: Reference Flide server
        serve_cmd = [
            str(flide_bin),
            "serve",
            "--model",
            str(args.model_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.ref_port),
            "--batch-invariant",
        ]
        _log("Launching E4-G4 Phase 1 Ref Flide server: " + " ".join(serve_cmd))
        ref_log = (run_dir / "ref_server.log").open("w", encoding="utf-8", newline="\n")
        proc = subprocess.Popen(serve_cmd, stdout=ref_log, stderr=subprocess.STDOUT)
        ref_url = f"http://127.0.0.1:{args.ref_port}"
        try:
            _wait_for_server_and_warmup(ref_url, timeout_s=360)
            ref_cmd = [
                str(py),
                "-m",
                "mneme_d1.experiments.writer.colab_e4d_eval",
                "--mode",
                "repeat_p7",
                "--repeat-p7-phase",
                "ref",
                "--base-url",
                ref_url,
                "--data-root",
                str(eff_data_root),
                "--src-root",
                str(args.src_root),
                "--run-dir",
                str(run_dir),
            ]
            _log("$ " + " ".join(ref_cmd) + " (stderr -> phase1_stderr.log)")
            _set_log_file(None)
            try:
                _run_with_stderr_log(ref_cmd, stderr_log_path=run_dir / "phase1_stderr.log")
            finally:
                _set_log_file(run_dir / "stdout.log")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            ref_log.close()

        vram_rel = _wait_for_gpu_release(max_gib=1.0, timeout_s=45.0)
        _log(f"VRAM after Phase 1 release: {vram_rel} GiB")

        # Phase 2: SingleProc with trained LoRA
        p2_cmd = [
            str(py),
            "-m",
            "mneme_d1.experiments.writer.colab_e4d_eval",
            "--mode",
            "repeat_p7",
            "--repeat-p7-phase",
            "single_process",
            "--model-dir",
            str(args.model_dir),
            "--best-adapter-dir",
            str(args.best_adapter_dir),
            "--data-root",
            str(eff_data_root),
            "--dev-e3-path",
            str(eff_dev_e3),
            "--src-root",
            str(args.src_root),
            "--run-dir",
            str(run_dir),
            "--single-port",
            str(args.single_port),
            "--gen-path-config",
            str(gen_cfg_path),
        ]
        _log("$ " + " ".join(p2_cmd) + " (stderr -> phase2_stderr.log)")
        _set_log_file(None)
        try:
            _run_with_stderr_log(p2_cmd, stderr_log_path=run_dir / "phase2_stderr.log")
        finally:
            _set_log_file(run_dir / "stdout.log")

        _run(
            [
                str(py),
                "-m",
                "mneme_d1.experiments.writer.score_e4a",
                "--run-dir",
                str(run_dir),
                "--require-gpu-artifacts",
            ]
        )
        _log(f"E4-G4 Repeat-P7 complete in {time.perf_counter() - t_start:.1f}s.")
    finally:
        _set_log_file(None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage E4-D evaluation runner: batch E4-Eval generation + trained-LoRA repeat P7 (E4-G4)."
    )
    parser.add_argument(
        "--mode",
        choices=("batch_eval", "template_baseline", "repeat_p7"),
        required=True,
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--src-root", type=Path, default=Path("/content/e4d/repo"))
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/elephant-1"))
    parser.add_argument("--eval-jsonl", type=Path, default=Path("data/frozen/e4_eval_v0/e4_eval.jsonl"))
    parser.add_argument("--best-adapter-dir", type=Path, default=None)
    parser.add_argument("--second-adapter-dir", type=Path, default=None)
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=("best_seed", "second_seed", "zeroshot", "template_baseline"),
        default=["best_seed", "second_seed", "zeroshot", "template_baseline"],
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=E4D_MAX_NEW_TOKENS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--git-commit", type=str, default="unknown")
    parser.add_argument(
        "--budget-limit-s",
        type=float,
        default=DEFAULT_E4D_BUDGET_LIMIT_S,
        help="Wall budget in seconds; auto-stops cleanly at 80%%.",
    )

    # Repeat-P7 (`E4-G4`) specific arguments
    parser.add_argument("--repeat-p7-phase", choices=("orchestrate", "ref", "single_process"), default="orchestrate")
    parser.add_argument("--venv-dir", type=Path, default=Path("/content/venvs/flide"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--dev-e3-path", type=Path, default=None)
    parser.add_argument("--gen-path-config", type=Path, default=None)
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8001")
    parser.add_argument("--ref-port", type=int, default=8001)
    parser.add_argument("--single-port", type=int, default=8002)
    args = parser.parse_args()

    if args.mode == "template_baseline":
        res = run_template_baseline_eval(
            eval_jsonl=args.eval_jsonl,
            out_path=args.run_dir / "raw" / "eval_template_baseline.jsonl",
            resume=args.resume,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.mode == "batch_eval":
        res = run_batch_eval_mode(args)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        if args.repeat_p7_phase == "ref":
            eff_data = args.data_root or (args.src_root / "data" / "raw")
            asyncio.run(run_ref_phase(base_url=args.base_url, data_root=eff_data, run_dir=args.run_dir))
        elif args.repeat_p7_phase == "single_process":
            eff_data = args.data_root or (args.src_root / "data" / "raw")
            eff_dev = args.dev_e3_path or (
                args.src_root / "runs" / "2026-12-05_E3_benchmark_a100_r2" / "raw" / "dev_e3.jsonl"
            )
            p6_cand = args.src_root / "runs" / "2026-12-04_P6_elephant_writer"
            run_repeat_p7_single_process_phase(
                model_dir=args.model_dir,
                adapter_dir=args.best_adapter_dir,
                data_root=eff_data,
                dev_e3_path=eff_dev,
                repo_root=args.src_root,
                run_dir=args.run_dir,
                gen_path_config=args.gen_path_config,
                p6_run_dir=p6_cand if p6_cand.exists() else None,
                port=args.single_port,
            )
        else:
            run_repeat_p7_colab_orchestrator(args)


if __name__ == "__main__":
    main()
