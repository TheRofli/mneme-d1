"""Stage `Э4-A` execution runner: Reference (`flide serve`) + Accelerated Single-Process `elephant-1`.

Implements `protocols/E4-writer-lora-2026-12-05.md` §2 (with Клод Edits #1, #2, #4):
- Phase 1 (`--phase ref`): probes clean `flide serve --batch-invariant` on all 103 P7
  decision cases + 16x2k speed batch.
- Phase 2 (`--phase single_process`): single Python process, ONE copy of `baselabs/elephant-1`
  weights (`248/248` zero-copy), `flash-linear-attention` accelerated GDN kernels, unmerged
  PEFT LoRA (`r=16, alpha=32`, 128 modules, `merge_adapter_called=False`):
  1. Logs explicit kernel activation audit (`inspect_qwen35_kernels` — no silent fallback).
  2. `S1_pre` (103 decisions) + `single_speed` (16x2k batch) + `400` `data_ptr()` snapshot.
  3. Attaches unmerged PEFT LoRA -> verifies `data_ptr()` invariance -> `S2_lora_idle` (103 dec.).
  4. Runs 3-mode acceleration micro-probe on 5 disjoint warmup cards (`A0_fla_eager`,
     `A1_fla_fast_lora_conv`, optional `A2_fla_compiled`) and selects fastest verified mode.
  5. Runs `E4-A3` quality + LoRA-active check on 20 P6 cards (`LoRA OFF` + `LoRA ON`).
  6. Runs `E4-A1` headline benchmark on 50 stratified real `dev_e3.jsonl` cards (format v2
     without `NOTE`, `max_new_tokens=400`, `batch=1`) with UNMERGED LoRA ON + diagnostic
     `LoRA OFF` with deterministic `validate_writer_output_v2`.
  7. Disables LoRA, restores any forward hook, verifies `400/400` `data_ptr()` invariance,
     and runs `S3_post_gen` (103 decisions) + 5 VRAM checkpoints.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import statistics
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from mneme_d1.experiments.writer.kernels import (
    FastUnmergedLoraPatch,
    inspect_qwen35_kernels,
    try_enable_fla_triton_conv1d,
)
from mneme_d1.experiments.writer.sample_e4a import E4A_SEED, build_e4a_speed_suite
from mneme_d1.experiments.pilot_single_process.runner_p7 import (
    P7_LORA_ALPHA,
    P7_LORA_B_STD,
    P7_LORA_R,
    P7_LORA_TARGET_MODULES,
    P7_MAX_NEW_TOKENS,
    _append_jsonl,
    _load_causal_tokenizer_and_gen_config,
    _pick_free_port,
    _P7Logger,
    _render_chat_prompt,
    _wait_for_inproc_server,
    _warmup_http_endpoint,
    build_p7_causal_cards,
    build_p7_decision_suite,
    build_p7_speed_batch,
    evaluate_p4b_card,
    init_deterministic_lora_b,
    rebind_fused_weights_zerocopy,
    record_vram_checkpoint,
    run_decision_sweep,
    run_ref_phase,
    run_speed_benchmark,
    set_peft_adapters_enabled,
    snapshot_backbone_weight_ptrs,
)
from mneme_d1.writer.validator_v2 import validate_writer_output_v2

E4A_MAX_NEW_TOKENS: int = 400


def _generate_one(
    *,
    model: Any,
    raw_causal_lm: Any,
    tok: Any,
    prompt: str,
    device: Any,
    max_new_tokens: int,
    capture_first_logits: bool = False,
) -> tuple[str, int, float, Any | None]:
    """Greedy causal generation with accurate CUDA-synchronized wall timer."""
    import torch

    enc = tok([prompt], return_tensors="pt", padding=False, add_special_tokens=False)
    enc = {k: v.to(device) for k, v in enc.items()}
    prompt_len = int(enc["input_ids"].shape[1])

    first_logits: Any | None = None
    with torch.inference_mode():
        if capture_first_logits:
            fwd_out = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                use_cache=False,
            )
            first_logits = fwd_out.logits[0, -1, :].detach().float().cpu()
            del fwd_out

        gen_kwargs: dict[str, Any] = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": tok.pad_token_id,
            "use_cache": True,
        }
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            out_ids = model.generate(**gen_kwargs)
        except (TypeError, AttributeError):
            if model is raw_causal_lm:
                raise
            out_ids = raw_causal_lm.generate(**gen_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gen_ms = (time.perf_counter() - t0) * 1000.0

    new_ids = out_ids[0, prompt_len:]
    gen_tokens = int((new_ids != tok.pad_token_id).sum().item())
    text = str(tok.decode(new_ids, skip_special_tokens=True))
    del enc, out_ids, new_ids
    return text, gen_tokens, gen_ms, first_logits


def run_e4a_single_process_phase(
    *,
    model_dir: Path,
    data_root: Path,
    dev_e3_path: Path,
    repo_root: Path,
    run_dir: Path,
    p6_run_dir: Path | None = None,
    device: str = "cuda:0",
    port: int = 8002,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute Stage E4-A Phase 2 inside ONE clean Python process on ONE copy of weights."""
    import torch
    import uvicorn
    from flide import formats
    from flide.api.serve import default_name
    from flide.api.server import create_app
    from flide.runtime.engine import Engine, model_config, resolve_model
    from flide.runtime.online import Batcher
    from peft import LoraConfig, TaskType, get_peft_model

    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger = _P7Logger(run_dir / "stdout.log")

    vram_checkpoints: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "stage": "E4-A",
        "protocol": "protocols/E4-writer-lora-2026-12-05.md",
        "model_dir": str(model_dir),
        "dev_e3_path": str(dev_e3_path),
        "device": device,
        "batch_invariant": True,
        "lora_r": P7_LORA_R,
        "lora_alpha": P7_LORA_ALPHA,
        "lora_seed": E4A_SEED,
        "lora_b_std": P7_LORA_B_STD,
        "lora_target_modules": list(P7_LORA_TARGET_MODULES),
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
        logger.log(f"=== E4-A Phase 2 (SingleProc): loading Flide Engine from {model_dir} ===")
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
        load_s = time.perf_counter() - t_load0
        causal_lm = engine.backbone.causal_lm
        meta["flide_load_seconds"] = round(load_s, 2)
        meta["flide_format"] = family.name
        meta["backbone_class"] = type(engine.backbone).__name__
        meta["causal_lm_class"] = type(causal_lm).__name__
        logger.log(f"Flide Engine loaded in {load_s:.1f}s (causal_lm={meta['causal_lm_class']})")

        # Explicit kernel audit (NO silent fallback!)
        kernel_audit_initial = inspect_qwen35_kernels(causal_lm)
        meta["kernel_audit_initial"] = kernel_audit_initial
        logger.log(f"Initial Qwen3_5 kernel audit: {json.dumps(kernel_audit_initial['summary'])}")

        # In-process uvicorn server wrapping the exact same engine
        actual_port = _pick_free_port(port)
        batcher = Batcher(engine, planners=4, window_ms=0.0, gather_ms=None)
        app = create_app(engine, model_name=default_name(str(model_dir)), batcher=batcher)
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=actual_port, log_level="warning", access_log=False)
        server = uvicorn.Server(uv_cfg)
        server.install_signal_handlers = lambda: None
        srv_thread = threading.Thread(target=server.run, name="e4a-inproc-uvicorn", daemon=True)
        srv_thread.start()

        base_url = f"http://127.0.0.1:{actual_port}"
        _wait_for_inproc_server(base_url, timeout_s=60.0)
        _warmup_http_endpoint(base_url, logger)

        cp1 = record_vram_checkpoint("after_flide_load")
        vram_checkpoints.append(cp1)
        logger.log(f"VRAM CP#1 (after_flide_load): {json.dumps(cp1)}")

        # Build all suites deterministically
        decision_suite = build_p7_decision_suite(data_root)
        speed_items, speed_ids, speed_toks = build_p7_speed_batch(data_root)
        p6_cards = build_p7_causal_cards(repo_root, p6_run_dir=p6_run_dir)
        e4a_warmup, e4a_timed, e4a_sample_summary = build_e4a_speed_suite(dev_e3_path, seed=E4A_SEED)
        (raw_dir / "sample_e4a_summary.json").write_text(
            json.dumps(e4a_sample_summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        logger.log(
            f"Built E4-A speed suite: {len(e4a_warmup)} warmup + {len(e4a_timed)} timed "
            f"(S7_LONG={e4a_sample_summary['s7_long_count']}, "
            f"RU/DE>=5f={e4a_sample_summary['ru_de_5plus_factors_count']}, "
            f"unstable={e4a_sample_summary['format_unstable_count']})"
        )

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

        cp2 = record_vram_checkpoint("after_ablation_batch")
        vram_checkpoints.append(cp2)
        logger.log(f"VRAM CP#2 (after_ablation_batch): {json.dumps(cp2)}")

        # Step 2: Zero-copy audit + pointer snapshot
        rebind_info = rebind_fused_weights_zerocopy(engine.backbone)
        meta["zerocopy_rebind"] = rebind_info
        meta["rebound_tensors_count"] = int(rebind_info["rebound_tensors_count"])
        meta["already_shared_tensors_count"] = int(rebind_info["already_shared_tensors_count"])
        meta["delta_vram_after_rebind_mib"] = float(rebind_info["delta_vram_after_rebind_mib"])
        logger.log(f"Zero-copy rebind audit: {json.dumps(rebind_info)}")

        base_ptrs_before = snapshot_backbone_weight_ptrs(engine.backbone)
        meta["n_tracked_base_weight_ptrs"] = len(base_ptrs_before)

        bb_device = getattr(engine.backbone, "device", None) or torch.device(device)
        bb_dtype = getattr(engine.backbone, "dtype", None) or next(causal_lm.parameters()).dtype
        tok = _load_causal_tokenizer_and_gen_config(model_dir, causal_lm, logger)

        p6_prompts = {item["item_id"]: _render_chat_prompt(tok, item["messages"]) for item in p6_cards}
        warmup_prompts = [(_item, _render_chat_prompt(tok, _item["messages"])) for _item in e4a_warmup]
        timed_prompts = [(_item, _render_chat_prompt(tok, _item["messages"])) for _item in e4a_timed]

        # Step 3: Attach UNMERGED PEFT LoRA (`r=16, alpha=32`, 128 modules, NO merge!)
        torch.manual_seed(E4A_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(E4A_SEED)
        lora_cfg = LoraConfig(
            r=P7_LORA_R,
            lora_alpha=P7_LORA_ALPHA,
            lora_dropout=0.0,
            bias="none",
            target_modules=list(P7_LORA_TARGET_MODULES),
            task_type=TaskType.CAUSAL_LM,
        )
        peft_model = get_peft_model(causal_lm, lora_cfg)
        lora_stats = init_deterministic_lora_b(
            peft_model,
            seed=E4A_SEED,
            std=P7_LORA_B_STD,
            target_dtype=bb_dtype,
        )
        meta["lora_stats"] = lora_stats
        n_toggled_off = set_peft_adapters_enabled(peft_model, False)
        meta["n_lora_modules"] = n_toggled_off
        logger.log(f"Attached unmerged PEFT LoRA: {json.dumps(lora_stats)}, toggled_off={n_toggled_off}")

        base_ptrs_after_attach = snapshot_backbone_weight_ptrs(engine.backbone)
        ptrs_unchanged_attach = base_ptrs_after_attach == base_ptrs_before
        meta["base_weight_ptrs_unchanged_after_attach"] = ptrs_unchanged_attach
        logger.log(f"Base weight data_ptr invariance after attach: {ptrs_unchanged_attach}")

        cp3 = record_vram_checkpoint("after_lora_attach")
        vram_checkpoints.append(cp3)
        logger.log(f"VRAM CP#3 (after_lora_attach): {json.dumps(cp3)}")

        # Step 4: S2_lora_idle (103 decisions with LoRA attached & disabled)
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

        # Step 5: 3-mode Path-A acceleration micro-probe on the 5 disjoint warmup cards (LoRA ON)
        logger.log("=== Running Path-A acceleration micro-probe on 5 disjoint warmup cards (LoRA ON) ===")
        set_peft_adapters_enabled(peft_model, True)
        micro_probe: dict[str, Any] = {"modes": {}}

        # Untimed Triton JIT warmup on first 2 warmup cards
        for w_idx in range(2):
            w_item, w_prompt = warmup_prompts[w_idx]
            _, n_t, ms_t, _ = _generate_one(
                model=peft_model,
                raw_causal_lm=causal_lm,
                tok=tok,
                prompt=w_prompt,
                device=bb_device,
                max_new_tokens=E4A_MAX_NEW_TOKENS,
            )
            logger.log(f"  [jit_warmup {w_idx + 1}/2] {w_item['case_id']}: {n_t} tok in {ms_t:.0f} ms")

        probe_slice = warmup_prompts[2:5]  # 3 timed micro-probe cards

        # Mode A0: fla Triton GDN + standard PEFT eager
        a0_rows = []
        a0_ref_logits = None
        for idx_p, (p_item, p_prompt) in enumerate(probe_slice):
            txt, n_t, ms_t, fl = _generate_one(
                model=peft_model,
                raw_causal_lm=causal_lm,
                tok=tok,
                prompt=p_prompt,
                device=bb_device,
                max_new_tokens=E4A_MAX_NEW_TOKENS,
                capture_first_logits=(idx_p == 0),
            )
            if idx_p == 0:
                a0_ref_logits = fl
            tps = (n_t / (ms_t / 1000.0)) if ms_t > 0 else 0.0
            a0_rows.append({"case_id": p_item["case_id"], "gen_tokens": n_t, "gen_ms": round(ms_t, 2), "tok_per_s": round(tps, 2)})
        a0_med_tps = statistics.median(r["tok_per_s"] for r in a0_rows)
        micro_probe["modes"]["A0_fla_eager"] = {"rows": a0_rows, "median_tok_per_s": round(a0_med_tps, 2), "ok": True}
        logger.log(f"  [micro_probe A0_fla_eager] median={a0_med_tps:.2f} tok/s | {a0_rows}")

        # Mode A1: fla Triton GDN + FastUnmergedLoraPatch + compiled causal_conv1d_update
        fast_lora_patch = FastUnmergedLoraPatch(peft_model)
        n_fast_patched = fast_lora_patch.apply()
        conv_patch_info = try_enable_fla_triton_conv1d(causal_lm, logger_fn=logger.log)
        a1_rows = []
        a1_logit_diff = None
        try:
            # 1 warmup call for compiled conv1d
            _generate_one(
                model=peft_model,
                raw_causal_lm=causal_lm,
                tok=tok,
                prompt=warmup_prompts[0][1],
                device=bb_device,
                max_new_tokens=64,
            )
            for idx_p, (p_item, p_prompt) in enumerate(probe_slice):
                txt, n_t, ms_t, fl = _generate_one(
                    model=peft_model,
                    raw_causal_lm=causal_lm,
                    tok=tok,
                    prompt=p_prompt,
                    device=bb_device,
                    max_new_tokens=E4A_MAX_NEW_TOKENS,
                    capture_first_logits=(idx_p == 0),
                )
                if idx_p == 0 and a0_ref_logits is not None and fl is not None:
                    a1_logit_diff = float((fl - a0_ref_logits).abs().max().item())
                tps = (n_t / (ms_t / 1000.0)) if ms_t > 0 else 0.0
                a1_rows.append({"case_id": p_item["case_id"], "gen_tokens": n_t, "gen_ms": round(ms_t, 2), "tok_per_s": round(tps, 2)})
            a1_med_tps = statistics.median(r["tok_per_s"] for r in a1_rows)
            a1_ok = a1_logit_diff is None or a1_logit_diff < 5e-2
            micro_probe["modes"]["A1_fla_fast_lora_conv"] = {
                "rows": a1_rows,
                "median_tok_per_s": round(a1_med_tps, 2),
                "n_fast_lora_patched": n_fast_patched,
                "conv_patch": conv_patch_info,
                "max_abs_logit_diff_vs_a0": a1_logit_diff,
                "ok": a1_ok,
            }
            logger.log(
                f"  [micro_probe A1_fla_fast_lora_conv] median={a1_med_tps:.2f} tok/s "
                f"(patched={n_fast_patched}, logit_diff_vs_A0={a1_logit_diff}, ok={a1_ok})"
            )
        except Exception as exc_a1:
            fast_lora_patch.restore()
            micro_probe["modes"]["A1_fla_fast_lora_conv"] = {
                "ok": False,
                "error": f"{type(exc_a1).__name__}: {exc_a1}",
                "conv_patch": conv_patch_info,
            }
            logger.log(f"  [micro_probe A1] failed: {type(exc_a1).__name__}: {exc_a1}")

        # Optional Mode A2: reversible torch.compile on causal_lm.model.forward (only if A1 < 55 tok/s)
        best_so_far_tps = max(
            a0_med_tps,
            float(micro_probe["modes"].get("A1_fla_fast_lora_conv", {}).get("median_tok_per_s", 0.0))
            if micro_probe["modes"].get("A1_fla_fast_lora_conv", {}).get("ok")
            else 0.0,
        )
        orig_inner_forward = None
        inner_model_obj = getattr(causal_lm, "model", None)
        if best_so_far_tps < 55.0 and inner_model_obj is not None and hasattr(inner_model_obj, "forward"):
            logger.log(
                f"  [micro_probe A2] best_so_far={best_so_far_tps:.1f} tok/s < 55.0; "
                "probing reversible torch.compile(causal_lm.model.forward, dynamic=True)..."
            )
            orig_inner_forward = inner_model_obj.forward
            try:
                inner_model_obj.forward = torch.compile(orig_inner_forward, mode="default", dynamic=True)
                # 2 warmup calls so TorchInductor compiles both prefill and decode graphs
                for w_i in range(2):
                    _generate_one(
                        model=peft_model,
                        raw_causal_lm=causal_lm,
                        tok=tok,
                        prompt=warmup_prompts[w_i][1],
                        device=bb_device,
                        max_new_tokens=64,
                    )
                a2_rows = []
                a2_logit_diff = None
                for idx_p, (p_item, p_prompt) in enumerate(probe_slice):
                    txt, n_t, ms_t, fl = _generate_one(
                        model=peft_model,
                        raw_causal_lm=causal_lm,
                        tok=tok,
                        prompt=p_prompt,
                        device=bb_device,
                        max_new_tokens=E4A_MAX_NEW_TOKENS,
                        capture_first_logits=(idx_p == 0),
                    )
                    if idx_p == 0 and a0_ref_logits is not None and fl is not None:
                        a2_logit_diff = float((fl - a0_ref_logits).abs().max().item())
                    tps = (n_t / (ms_t / 1000.0)) if ms_t > 0 else 0.0
                    a2_rows.append({"case_id": p_item["case_id"], "gen_tokens": n_t, "gen_ms": round(ms_t, 2), "tok_per_s": round(tps, 2)})
                a2_med_tps = statistics.median(r["tok_per_s"] for r in a2_rows)
                cp_a2_nv = record_vram_checkpoint("probe_a2")["nvidia_smi_used_gib"]
                a2_vram_ok = (cp_a2_nv is None) or (float(cp_a2_nv) <= 27.5)
                a2_ok = (a2_logit_diff is None or a2_logit_diff < 0.15) and a2_vram_ok
                micro_probe["modes"]["A2_fla_compiled_backbone"] = {
                    "rows": a2_rows,
                    "median_tok_per_s": round(a2_med_tps, 2),
                    "max_abs_logit_diff_vs_a0": a2_logit_diff,
                    "nvidia_smi_gib": cp_a2_nv,
                    "ok": a2_ok,
                }
                logger.log(
                    f"  [micro_probe A2_fla_compiled_backbone] median={a2_med_tps:.2f} tok/s "
                    f"(logit_diff_vs_A0={a2_logit_diff}, vram={cp_a2_nv} GiB, ok={a2_ok})"
                )
            except Exception as exc_a2:
                inner_model_obj.forward = orig_inner_forward
                orig_inner_forward = None
                micro_probe["modes"]["A2_fla_compiled_backbone"] = {
                    "ok": False,
                    "error": f"{type(exc_a2).__name__}: {exc_a2}",
                }
                logger.log(f"  [micro_probe A2] skipped cleanly ({type(exc_a2).__name__}: {exc_a2})")

        # Pick winning mode among A0, A1, A2
        a1_info = micro_probe["modes"].get("A1_fla_fast_lora_conv", {})
        a2_info = micro_probe["modes"].get("A2_fla_compiled_backbone", {})
        a1_tps = float(a1_info.get("median_tok_per_s", 0.0)) if a1_info.get("ok") else -1.0
        a2_tps = float(a2_info.get("median_tok_per_s", 0.0)) if a2_info.get("ok") else -1.0

        if a2_tps > max(a0_med_tps, a1_tps):
            chosen_mode = "A2_fla_compiled_backbone"
        elif a1_tps >= a0_med_tps:
            if orig_inner_forward is not None and inner_model_obj is not None:
                inner_model_obj.forward = orig_inner_forward
                orig_inner_forward = None
            chosen_mode = "A1_fla_fast_lora_conv"
        else:
            if orig_inner_forward is not None and inner_model_obj is not None:
                inner_model_obj.forward = orig_inner_forward
                orig_inner_forward = None
            fast_lora_patch.restore()
            chosen_mode = "A0_fla_eager"

        micro_probe["chosen_accel_mode"] = chosen_mode
        meta["chosen_accel_mode"] = chosen_mode
        meta["kernel_audit"] = inspect_qwen35_kernels(causal_lm)
        (raw_dir / "micro_probe.json").write_text(
            json.dumps(micro_probe, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        logger.log(f"Selected Path-A winning acceleration mode: {chosen_mode}")

        # Step 6: E4-A3 P6 20-card quality & LoRA-active check (LoRA OFF then LoRA ON)
        logger.log("=== Running E4-A3 P6 20-card quality + LoRA-active check ===")
        set_peft_adapters_enabled(peft_model, False)
        p6_base_path = raw_dir / "p6_base.jsonl"
        p6_lora_path = raw_dir / "p6_lora_on.jsonl"
        for p in (p6_base_path, p6_lora_path):
            if p.exists():
                p.unlink()

        p6_base_logits: dict[str, Any] = {}
        p6_base_texts: dict[str, str] = {}
        for idx, item in enumerate(p6_cards, 1):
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
                    "p4b_checks": {
                        "format_ok": bool(p4b_res["format_ok"]),
                        "refs_valid": bool(p4b_res["refs_valid"]),
                        "decision_ok": bool(p4b_res["decision_ok"]),
                        "all_facts_correct": bool(p4b_res["all_facts_correct"]),
                        "facts_n": int(p4b_res["facts_n"]),
                        "facts_correct": int(p4b_res["facts_correct"]),
                        "trap_n": int(p4b_res["trap_n"]),
                        "trap_correct": int(p4b_res["trap_correct"]),
                        "contrast_ok": bool(p4b_res["contrast_ok"]),
                        "note_ok": bool(p4b_res["note_ok"]),
                        "bullets_n": int(p4b_res["bullets_n"]),
                        "lang_ok_n": int(p4b_res["lang_ok_n"]),
                        "extra_numbers": bool(p4b_res["extra_numbers"]),
                        "thinking_leak": bool(p4b_res["thinking_leak"]),
                    },
                    "text": text,
                    "error": None,
                },
            )
            if idx % 10 == 0 or idx == len(p6_cards):
                logger.log(f"  [p6_base] {idx}/{len(p6_cards)} ({iid}: {n_tok} tok, {gen_ms:.0f} ms, {tps:.1f} tok/s)")

        set_peft_adapters_enabled(peft_model, True)
        max_logit_diff_p6 = 0.0
        for idx, item in enumerate(p6_cards, 1):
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
            if idx % 10 == 0 or idx == len(p6_cards):
                logger.log(f"  [p6_lora_on] {idx}/{len(p6_cards)} ({iid}: {n_tok} tok, {gen_ms:.0f} ms, {tps:.1f} tok/s, ldiff={ldiff:.4f})")
        meta["max_abs_logit_diff_causal"] = max_logit_diff_p6
        logger.log(f"P6 LoRA-active check complete: max_abs_logit_diff_causal={max_logit_diff_p6:.6f}")

        # Step 7: E4-A1 HEADLINE 50 real dev_e3 cards (5 warmups + 50 timed, format v2, max_new_tokens=400, LoRA ON)
        logger.log(f"=== Running E4-A1 HEADLINE 50 real cards (5 warmups + 50 timed, LoRA ON, mode={chosen_mode}) ===")
        set_peft_adapters_enabled(peft_model, True)
        for w_idx, (w_item, w_prompt) in enumerate(warmup_prompts, 1):
            _, n_t, ms_t, _ = _generate_one(
                model=peft_model,
                raw_causal_lm=causal_lm,
                tok=tok,
                prompt=w_prompt,
                device=bb_device,
                max_new_tokens=E4A_MAX_NEW_TOKENS,
            )
            logger.log(f"  [speed50_warmup {w_idx}/{len(warmup_prompts)}] {w_item['case_id']}: {n_t} tok, {ms_t:.0f} ms")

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
                    "has_main_difference": item["has_main_difference"],
                    "format_unstable": item["format_unstable"],
                    "empty_state_flag": item["empty_state_flag"],
                    "coverage_status": item["coverage_status"],
                    "measure_wall_ms": item["measure_wall_ms"],
                    "accel_mode": chosen_mode,
                    "lora_enabled": True,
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
                    f"  [e4a_speed50_lora_on] {idx}/{len(timed_prompts)} "
                    f"({item['case_id']} [{item['lang']}]: {n_tok} tok, {gen_ms:.0f} ms, {tps:.1f} tok/s, hit_limit={hit_limit})"
                )

        cp4 = record_vram_checkpoint("after_speed50_lora_on")
        vram_checkpoints.append(cp4)
        logger.log(f"VRAM CP#4 (after_speed50_lora_on): {json.dumps(cp4)}")

        # Diagnostic: exact same 50 real cards with LoRA OFF (for exact LoRA overhead & zero-shot format-v2 baseline)
        logger.log("=== Running diagnostic 50 real cards with LoRA OFF ===")
        set_peft_adapters_enabled(peft_model, False)
        speed50_base_path = raw_dir / "e4a_speed50_base.jsonl"
        if speed50_base_path.exists():
            speed50_base_path.unlink()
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
                speed50_base_path,
                {
                    "case_id": item["case_id"],
                    "lang": item["lang"],
                    "trap_family": item["trap_family"],
                    "domain": item["domain"],
                    "format": item["format"],
                    "n_factors": item["n_factors"],
                    "has_main_difference": item["has_main_difference"],
                    "format_unstable": item["format_unstable"],
                    "empty_state_flag": item["empty_state_flag"],
                    "coverage_status": item["coverage_status"],
                    "measure_wall_ms": item["measure_wall_ms"],
                    "accel_mode": chosen_mode,
                    "lora_enabled": False,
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
                    f"  [e4a_speed50_base] {idx}/{len(timed_prompts)} "
                    f"({item['case_id']} [{item['lang']}]: {n_tok} tok, {gen_ms:.0f} ms, {tps:.1f} tok/s)"
                )

        # Step 8: Restore fast-lora & compile hooks, keep LoRA disabled, verify 400/400 data_ptr(), run S3_post_gen
        if orig_inner_forward is not None and inner_model_obj is not None:
            inner_model_obj.forward = orig_inner_forward
        if fast_lora_patch is not None:
            fast_lora_patch.restore()
        set_peft_adapters_enabled(peft_model, False)

        base_ptrs_after_gen = snapshot_backbone_weight_ptrs(engine.backbone)
        ptrs_unchanged_post = base_ptrs_after_gen == base_ptrs_before
        meta["base_weight_ptrs_unchanged_after_gen"] = ptrs_unchanged_post
        meta["base_weight_ptrs_unchanged"] = bool(ptrs_unchanged_attach and ptrs_unchanged_post)
        logger.log(f"Base weight data_ptr invariance after 140+ causal gens: {ptrs_unchanged_post}")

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
        logger.log(f"VRAM CP#5 (after_s3_post_gen): {json.dumps(cp5)}")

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
        logger.log("E4-A Phase 2 (SingleProc) complete.")
        return {"phase": "single_process", "meta": meta, "vram": vram_payload}
    except Exception:
        logger.log("FATAL ERROR in E4-A Phase 2:\n" + traceback.format_exc())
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Stage E4-A Phase 1 (ref) or Phase 2 (single_process).")
    parser.add_argument("--phase", choices=["ref", "single_process"], required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--dev-e3-path", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--model-dir", type=Path, default=Path("/content/models/elephant-1"))
    parser.add_argument("--p6-run-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    args = parser.parse_args()

    if args.phase == "ref":
        asyncio.run(
            run_ref_phase(
                base_url=args.base_url,
                data_root=args.data_root,
                run_dir=args.run_dir,
                timeout_s=args.timeout_s,
            )
        )
    else:
        dev_e3 = args.dev_e3_path
        if dev_e3 is None:
            dev_e3 = args.repo_root / "runs" / "2026-12-05_E3_benchmark_a100_r2" / "raw" / "dev_e3.jsonl"
        p6_dir = args.p6_run_dir
        if p6_dir is None:
            cand = args.repo_root / "runs" / "2026-12-04_P6_elephant_writer"
            if cand.exists():
                p6_dir = cand
        run_e4a_single_process_phase(
            model_dir=args.model_dir,
            data_root=args.data_root,
            dev_e3_path=dev_e3,
            repo_root=args.repo_root,
            run_dir=args.run_dir,
            p6_run_dir=p6_dir,
            device=args.device,
            port=args.port,
            timeout_s=args.timeout_s,
        )


if __name__ == "__main__":
    main()
