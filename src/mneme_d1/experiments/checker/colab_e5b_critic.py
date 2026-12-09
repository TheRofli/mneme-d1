"""Single-process Colab GPU runner for Stage E5-B (Layer 2 + Layer 3 + E5-Live + Bitwise Parity).

Implements `protocols/E5-critic-2026-12-07.md` §§3–6 (`ADR-039`, commit `78f0482`):
1. Loads ONE copy of `baselabs/elephant-1@2e80345f...` on `Flide 0.2.2 --batch-invariant`.
2. Runs `S1_pre` (103 P7 decisions = 1,207 probs) and snapshots 400 backbone `data_ptr()`s.
3. Loads frozen trained E4 Iter-3 LoRA (`seed1_20261209`, unmerged, `merge_adapter_called=False`),
   verifies `data_ptr()` invariance, and runs `S2_lora_idle` (1,207 probs).
4. Evaluates Layer 2 (`elephant-1` adapter OFF, 0 extra VRAM) on ALL frozen `e5_planted_v0` splits.
5. Evaluates Layer 3 (`MoritzLaurer/bge-m3-zeroshot-v2.0-c`, MIT, `-c` commercial data, FP16)
   on the exact same frozen `e5_planted_v0` splits.
6. Calibrates thresholds strictly on `E5-Calib` (`FPR <= 1.5%`) and applies the pre-registered
   Edit #1 & Edit #4 shipping rule automatically.
7. Runs `E5-Live` (`120` clean cards across all 6 languages + `30` forced-fault cards with real
   live 1-retry + fallback), logging `retry_fixed`, `fallback_used`, `critic_ms`, and full
   `total_explanation_ms` (`p50/p95`, Edit #5).
8. Disables LoRA, verifies `400/400` `data_ptr()` invariance, and runs `S3_post_gen` (`1,207` probs).
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import threading
import time
from pathlib import Path
from typing import Any

from mneme_d1.critic.layer1 import evaluate_layer1
from mneme_d1.critic.pipeline import run_critic_loop
from mneme_d1.critic.semantic import (
    DEFAULT_LAYER3_MODEL,
    BgeM3Layer3Critic,
    FlideLayer2Critic,
    calibrate_2d_threshold_on_calib,
)
from mneme_d1.experiments.serving.schema import sha256_file
from mneme_d1.experiments.writer.colab_e4c_train import E4C_EXPECTED_LORA_MODULES
from mneme_d1.experiments.writer.kernels import FastUnmergedLoraPatch, try_enable_fla_triton_conv1d
from mneme_d1.experiments.writer.runner_e4a import E4A_MAX_NEW_TOKENS, _generate_one
from mneme_d1.experiments.checker.build_e5_planted import PART_B_CLASSES, read_jsonl, write_jsonl
from mneme_d1.experiments.pilot_single_process.runner_p7 import (
    _P7Logger,
    _load_causal_tokenizer_and_gen_config,
    _pick_free_port,
    _render_chat_prompt,
    _wait_for_inproc_server,
    _warmup_http_endpoint,
    build_p7_decision_suite,
    rebind_fused_weights_zerocopy,
    record_vram_checkpoint,
    run_decision_sweep,
    set_peft_adapters_enabled,
    snapshot_backbone_weight_ptrs,
)
from mneme_d1.writer.format_v2 import SUPPORTED_LANGS

EXPECTED_ADAPTER_SHA256 = "2dd57bf7e1c421e4f1e9fb4d6ecdd83914d6f69908a4100aede8e37e893b3822"


def _select_shipping_combo_from_scores(
    calib_clean: list[dict[str, Any]],
    calib_part_b: list[dict[str, Any]],
    eval_clean: list[dict[str, Any]],
    eval_part_b: list[dict[str, Any]],
    l2_map: dict[str, dict[str, Any]],
    l3_map: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, str]]:
    """Apply pre-registered Edit #1 & Edit #4 selection rule strictly from Calib thresholds."""
    l2_cal = calibrate_2d_threshold_on_calib(
        [(float(l2_map[r["sample_id"]]["p_added_max"]), float(l2_map[r["sample_id"]]["p_flip_max"])) for r in calib_clean],
        [(float(l2_map[r["sample_id"]]["p_added_max"]), float(l2_map[r["sample_id"]]["p_flip_max"])) for r in calib_part_b],
        max_calib_fpr=0.015,
    )
    l3_cal = calibrate_2d_threshold_on_calib(
        [(float(l3_map[r["sample_id"]]["p_fwd_max"]), float(l3_map[r["sample_id"]]["p_rev_max"])) for r in calib_clean],
        [(float(l3_map[r["sample_id"]]["p_fwd_max"]), float(l3_map[r["sample_id"]]["p_rev_max"])) for r in calib_part_b],
        max_calib_fpr=0.015,
    )

    def _rej(combo: str, sid: str) -> bool:
        r2 = l2_map[sid]
        r3 = l3_map[sid]
        rej2 = float(r2["p_added_max"]) >= l2_cal["tau_1"] or float(r2["p_flip_max"]) >= l2_cal["tau_2"]
        rej3 = float(r3["p_fwd_max"]) >= l3_cal["tau_1"] or float(r3["p_rev_max"]) >= l3_cal["tau_2"]
        if combo == "L1_L2":
            return rej2
        if combo == "L1_L3":
            return rej3
        if combo == "L1_L2_L3":
            return rej2 or rej3
        return False

    best_combo = "L1_only"
    best_key = (-1.0, -1e9)
    per_lang_mode = {lg: "L1_only" for lg in SUPPORTED_LANGS}

    for combo in ("L1_L2", "L1_L3", "L1_L2_L3"):
        min_b = 1.0
        for cls in PART_B_CLASSES:
            for lg in ("en", "ru"):
                sub = [r for r in eval_part_b if r["error_class"] == cls and r["lang"] == lg]
                rec = sum(1 for r in sub if _rej(combo, r["sample_id"])) / max(1, len(sub))
                min_b = min(min_b, rec)
        fprs = {}
        for lg in SUPPORTED_LANGS:
            sub = [r for r in eval_clean if r["lang"] == lg]
            fprs[lg] = sum(1 for r in sub if _rej(combo, r["sample_id"])) / max(1, len(sub))
        lat_ms = sorted(
            (float(l2_map[r["sample_id"]]["wall_ms"]) if "L2" in combo else 0.0)
            + (float(l3_map[r["sample_id"]]["wall_ms"]) if "L3" in combo else 0.0)
            for r in eval_clean
        )
        p95 = lat_ms[min(len(lat_ms) - 1, int(0.95 * len(lat_ms)))] if lat_ms else 0.0
        if min_b >= 0.95 and fprs["en"] <= 0.02 and fprs["ru"] <= 0.02 and p95 <= 1000.0:
            key = (min_b, -p95)
            if key > best_key:
                best_key = key
                best_combo = combo
                per_lang_mode = {
                    lg: ("L1_only" if fprs[lg] > 0.05 else combo)
                    for lg in SUPPORTED_LANGS
                }

    return best_combo, l2_cal, l3_cal, per_lang_mode


def run_e5b_single_process(
    *,
    model_dir: Path,
    adapter_dir: Path,
    frozen_e5_dir: Path,
    p7_data_root: Path,
    run_dir: Path,
    layer3_model: str = DEFAULT_LAYER3_MODEL,
    device: str = "cuda:0",
    port: int = 8004,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Run complete Stage E5-B single-process evaluation on GPU."""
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

    adapter_file = adapter_dir / "adapter_model.safetensors"
    adapter_sha = sha256_file(adapter_file)
    if adapter_sha != EXPECTED_ADAPTER_SHA256:
        raise RuntimeError(f"Adapter SHA-256 mismatch: got {adapter_sha}, expected {EXPECTED_ADAPTER_SHA256}")

    vram_checkpoints: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "stage": "E5-B",
        "protocol": "protocols/E5-critic-2026-12-07.md",
        "adapter_sha256": adapter_sha,
        "layer3_model": layer3_model,
        "merge_adapter_called": False,
        "batch_invariant": True,
    }

    server: Any = None
    srv_thread: threading.Thread | None = None
    fast_lora_patch: FastUnmergedLoraPatch | None = None

    try:
        logger.log(f"=== E5-B SingleProc: loading Flide Engine from {model_dir} ===")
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

        actual_port = _pick_free_port(port)
        batcher = Batcher(engine, planners=4, window_ms=0.0, gather_ms=None)
        app = create_app(engine, model_name=default_name(str(model_dir)), batcher=batcher)
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=actual_port, log_level="warning", access_log=False)
        server = uvicorn.Server(uv_cfg)
        server.install_signal_handlers = lambda: None
        srv_thread = threading.Thread(target=server.run, name="e5b-inproc-uvicorn", daemon=True)
        srv_thread.start()

        base_url = f"http://127.0.0.1:{actual_port}"
        _wait_for_inproc_server(base_url, timeout_s=60.0)
        _warmup_http_endpoint(base_url, logger)
        vram_checkpoints.append(record_vram_checkpoint("after_flide_load"))

        # 1. S1_pre (103 P7 decisions = 1,207 probs)
        decision_suite = build_p7_decision_suite(p7_data_root)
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

        # 2. Zero-copy audit + 400 data_ptr() snapshot + attach trained unmerged LoRA
        rebind_info = rebind_fused_weights_zerocopy(engine.backbone)
        meta["rebound_tensors_count"] = int(rebind_info["rebound_tensors_count"])
        meta["already_shared_tensors_count"] = int(rebind_info["already_shared_tensors_count"])
        base_ptrs_before = snapshot_backbone_weight_ptrs(engine.backbone)
        meta["n_tracked_base_weight_ptrs"] = len(base_ptrs_before)

        tok = _load_causal_tokenizer_and_gen_config(model_dir, causal_lm, logger)
        bb_device = next(causal_lm.parameters()).device

        peft_model = PeftModel.from_pretrained(causal_lm, str(adapter_dir), is_trainable=False)
        peft_model.eval()
        n_toggled_off = set_peft_adapters_enabled(peft_model, False)
        if n_toggled_off != E4C_EXPECTED_LORA_MODULES:
            raise RuntimeError(f"Expected {E4C_EXPECTED_LORA_MODULES} LoRA modules, got {n_toggled_off}")
        meta["n_lora_modules"] = n_toggled_off
        meta["base_weight_ptrs_unchanged_after_attach"] = (
            snapshot_backbone_weight_ptrs(engine.backbone) == base_ptrs_before
        )
        vram_checkpoints.append(record_vram_checkpoint("after_lora_attach"))

        # 3. S2_lora_idle (1,207 probs)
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

        # Load frozen E5-Planted benchmark files
        calib_clean = read_jsonl(frozen_e5_dir / "calib_clean.jsonl")
        calib_part_b = read_jsonl(frozen_e5_dir / "calib_part_b.jsonl")
        eval_clean = read_jsonl(frozen_e5_dir / "eval_clean.jsonl")
        eval_part_b = read_jsonl(frozen_e5_dir / "eval_part_b.jsonl")
        eval_part_a = read_jsonl(frozen_e5_dir / "eval_part_a.jsonl")
        real_defects = read_jsonl(frozen_e5_dir / "real_defects.jsonl")
        all_sem_rows = calib_clean + calib_part_b + eval_clean + eval_part_b + real_defects
        logger.log(f"Loaded frozen E5-Planted: total semantic eval items = {len(all_sem_rows)}")

        # 4. Layer 2 (`elephant-1` adapter OFF, 0 extra VRAM!)
        logger.log("=== Running Layer 2 (elephant-1 adapter OFF) across all E5-Planted splits ===")
        t_l2 = time.perf_counter()
        l2_critic = FlideLayer2Critic(base_url=base_url, timeout_s=timeout_s)

        async def _run_all_l2() -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for idx, r in enumerate(all_sem_rows, 1):
                sc = await l2_critic.score_card_async(r["writer_card"], r["text"], r["lang"])
                out.append(
                    {
                        "sample_id": r["sample_id"],
                        "split": r.get("split", "real_defects"),
                        "error_class": r.get("error_class", r.get("defect_kind", "")),
                        "lang": r["lang"],
                        "card_id": r["card_id"],
                        "p_added_max": sc["p_added_max"],
                        "p_flip_max": sc["p_flip_max"],
                        "score_max": sc["score_max"],
                        "bullets": sc["bullets"],
                        "wall_ms": sc["wall_ms"],
                    }
                )
                if idx % 250 == 0 or idx == len(all_sem_rows):
                    logger.log(f"[Layer 2] {idx}/{len(all_sem_rows)} elapsed={time.perf_counter()-t_l2:.1f}s")
            return out

        l2_rows = asyncio.run(_run_all_l2())
        write_jsonl(raw_dir / "layer2_scores.jsonl", l2_rows)
        cp_before_l3 = record_vram_checkpoint("after_layer2_before_layer3")
        vram_checkpoints.append(cp_before_l3)
        peak_before_l3 = max(float(c.get("nvidia_smi_used_gib", 0.0)) for c in vram_checkpoints)
        logger.log(f"Layer 2 complete in {time.perf_counter()-t_l2:.1f}s | peak VRAM before L3={peak_before_l3:.2f} GiB")

        # 5. Layer 3 (`MoritzLaurer/bge-m3-zeroshot-v2.0-c`, MIT, `-c` commercial data, FP16)
        logger.log(f"=== Running Layer 3 ({layer3_model}) across all E5-Planted splits ===")
        t_l3 = time.perf_counter()
        l3_critic = BgeM3Layer3Critic(model_name=layer3_model, device=device)
        meta["layer3_load_seconds"] = l3_critic.load_seconds
        meta["layer3_id2label"] = l3_critic.id2label
        vram_checkpoints.append(record_vram_checkpoint("after_layer3_load"))

        l3_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(all_sem_rows, 1):
            sc = l3_critic.score_card(r["writer_card"], r["text"], r["lang"])
            l3_rows.append(
                {
                    "sample_id": r["sample_id"],
                    "split": r.get("split", "real_defects"),
                    "error_class": r.get("error_class", r.get("defect_kind", "")),
                    "lang": r["lang"],
                    "card_id": r["card_id"],
                    "p_fwd_max": sc["p_fwd_max"],
                    "p_rev_max": sc["p_rev_max"],
                    "score_max": sc["score_max"],
                    "bullets": sc["bullets"],
                    "wall_ms": sc["wall_ms"],
                }
            )
            if idx % 250 == 0 or idx == len(all_sem_rows):
                logger.log(f"[Layer 3] {idx}/{len(all_sem_rows)} elapsed={time.perf_counter()-t_l3:.1f}s")
        write_jsonl(raw_dir / "layer3_scores.jsonl", l3_rows)
        vram_checkpoints.append(record_vram_checkpoint("after_layer3_eval"))
        logger.log(f"Layer 3 complete in {time.perf_counter()-t_l3:.1f}s")

        # 6. Pre-registered Edit #1 & Edit #4 shipping selection
        l2_map = {r["sample_id"]: r for r in l2_rows}
        l3_map = {r["sample_id"]: r for r in l3_rows}
        selected_combo, l2_cal, l3_cal, per_lang_mode = _select_shipping_combo_from_scores(
            calib_clean, calib_part_b, eval_clean, eval_part_b, l2_map, l3_map
        )
        meta["selected_shipping_combo"] = selected_combo
        meta["per_lang_mode_edit4"] = per_lang_mode
        meta["layer2_calib"] = l2_cal
        meta["layer3_calib"] = l3_cal
        logger.log(f"Pre-registered Edit #1 shipping selection: {selected_combo} | per_lang={per_lang_mode}")

        # Apply calibrated thresholds; free Layer 3 if not shipping!
        l2_critic.tau_added = float(l2_cal["tau_1"])
        l2_critic.tau_flip = float(l2_cal["tau_2"])
        if "L3" in selected_combo:
            l3_critic.tau_fwd = float(l3_cal["tau_1"])
            l3_critic.tau_rev = float(l3_cal["tau_2"])
        else:
            del l3_critic
            l3_critic = None  # type: ignore[assignment]
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 7. E5-Live: Real live write -> Critic -> 1 Retry -> Fallback
        logger.log("=== Running E5-Live (120 clean 6-lang + 30 forced-fault live retry/fallback) ===")
        set_peft_adapters_enabled(peft_model, True)
        fast_lora_patch = FastUnmergedLoraPatch(peft_model)
        fast_lora_patch.apply()
        try_enable_fla_triton_conv1d(causal_lm, logger_fn=logger.log)

        def _live_writer_fn(messages: list[dict[str, str]], attempt_idx: int) -> tuple[str, bool, float]:
            _ = attempt_idx
            set_peft_adapters_enabled(peft_model, True)
            prompt = _render_chat_prompt(tok, messages)
            txt, gen_toks, gen_ms, _ = _generate_one(
                model=peft_model,
                raw_causal_lm=causal_lm,
                tok=tok,
                prompt=prompt,
                device=bb_device,
                max_new_tokens=E4A_MAX_NEW_TOKENS,
            )
            return txt, bool(gen_toks >= E4A_MAX_NEW_TOKENS), float(gen_ms)

        def _make_semantic_fn(lang: str) -> Any:
            mode = per_lang_mode.get(lang, "L1_only")
            if mode == "L1_only":
                return None

            def _sem(wcard: dict[str, Any], txt: str, lg: str) -> dict[str, Any]:
                viols: list[dict[str, Any]] = []
                total_ms = 0.0
                if "L2" in mode:
                    # MUST toggle adapter OFF before calling Flide `/v1/systemone`!
                    set_peft_adapters_enabled(peft_model, False)
                    try:
                        r2 = l2_critic.score_card(wcard, txt, lg)
                    finally:
                        set_peft_adapters_enabled(peft_model, True)
                    total_ms += float(r2["wall_ms"])
                    viols.extend(r2["violations"])
                if "L3" in mode and l3_critic is not None:
                    r3 = l3_critic.score_card(wcard, txt, lg)
                    total_ms += float(r3["wall_ms"])
                    viols.extend(r3["violations"])
                return {"passed": len(viols) == 0, "violations": viols, "wall_ms": round(total_ms, 3)}

            return _sem

        # Select 120 live clean cards: 30 EN + 30 RU + 15x4 beta
        live_clean_inputs: list[dict[str, Any]] = []
        for lg, n_take in (("en", 30), ("ru", 30), ("es", 15), ("de", 15), ("fr", 15), ("zh", 15)):
            sub = [r for r in eval_clean if r["lang"] == lg][:n_take]
            live_clean_inputs.extend(sub)

        t_live = time.perf_counter()
        live_clean_out: list[dict[str, Any]] = []
        for idx, r in enumerate(live_clean_inputs, 1):
            dec = run_critic_loop(
                r["writer_card"],
                r["lang"],
                _live_writer_fn,
                semantic_fn=_make_semantic_fn(r["lang"]),
                max_retries=1,
            )
            row_out = dec.to_dict()
            row_out.update(
                {
                    "sample_id": r["sample_id"],
                    "card_id": r["card_id"],
                    "lang": r["lang"],
                    "domain": r["domain"],
                    "writer_card": r["writer_card"],
                }
            )
            live_clean_out.append(row_out)
            if idx % 20 == 0 or idx == len(live_clean_inputs):
                logger.log(f"[E5-Live clean] {idx}/{len(live_clean_inputs)} elapsed={time.perf_counter()-t_live:.1f}s")
        write_jsonl(raw_dir / "e5_live_clean.jsonl", live_clean_out)

        # Select 30 forced-fault cards (15 EN + 15 RU across all 8 Part-A classes)
        forced_inputs: list[dict[str, Any]] = []
        for lg in ("en", "ru"):
            per_cls: list[dict[str, Any]] = []
            for cls_idx, cls in enumerate(sorted({r["error_class"] for r in eval_part_a})):
                sub = [r for r in eval_part_a if r["lang"] == lg and r["error_class"] == cls]
                take = 2 if cls_idx < 7 else 1  # 7*2 + 1 = 15/lang -> 30 total!
                per_cls.extend(sub[:take])
            forced_inputs.extend(per_cls[:15])

        live_fault_out: list[dict[str, Any]] = []
        for idx, r in enumerate(forced_inputs, 1):
            dec = run_critic_loop(
                r["writer_card"],
                r["lang"],
                _live_writer_fn,
                semantic_fn=_make_semantic_fn(r["lang"]),
                max_retries=1,
                precomputed_attempt1=(r["text"], False, 3500.0),
            )
            row_out = dec.to_dict()
            row_out.update(
                {
                    "sample_id": r["sample_id"],
                    "card_id": r["card_id"],
                    "lang": r["lang"],
                    "domain": r["domain"],
                    "error_class": r["error_class"],
                    "writer_card": r["writer_card"],
                }
            )
            live_fault_out.append(row_out)
        write_jsonl(raw_dir / "e5_live_forced_faults.jsonl", live_fault_out)
        vram_checkpoints.append(record_vram_checkpoint("after_e5_live"))

        # Export 30-card audit sample (15 EN + 15 RU: 8 live clean + 7 live forced-fault each)
        audit_30: list[dict[str, Any]] = []
        for lg in ("en", "ru"):
            cl_sub = [x for x in live_clean_out if x["lang"] == lg][:8]
            ff_sub = [x for x in live_fault_out if x["lang"] == lg][:7]
            for x in cl_sub:
                audit_30.append({"audit_kind": "live_clean", **x})
            for x in ff_sub:
                audit_30.append({"audit_kind": "live_forced_fault", **x})
        write_jsonl(run_dir / "audit_30_live_cards.jsonl", audit_30)

        # 8. Restore patch, disable LoRA, verify 400/400 data_ptr() invariance, run S3_post_gen!
        if fast_lora_patch is not None:
            fast_lora_patch.restore()
            fast_lora_patch = None
        set_peft_adapters_enabled(peft_model, False)
        meta["base_weight_ptrs_unchanged_after_gen"] = (
            snapshot_backbone_weight_ptrs(engine.backbone) == base_ptrs_before
        )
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
        vram_checkpoints.append(record_vram_checkpoint("final_after_s3"))

        peak_all = max(float(c.get("nvidia_smi_used_gib", 0.0)) for c in vram_checkpoints)
        (raw_dir / "vram_checkpoints.json").write_text(
            json.dumps(
                {
                    "checkpoints": vram_checkpoints,
                    "peak_nvidia_smi_used_gib": round(peak_all, 3),
                    "peak_before_layer3_gib": round(peak_before_l3, 3),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (raw_dir / "e5b_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        logger.log(f"=== E5-B COMPLETE: selected={selected_combo}, peak_vram={peak_all:.2f} GiB (before_L3={peak_before_l3:.2f} GiB) ===")
        return meta
    finally:
        if fast_lora_patch is not None:
            try:
                fast_lora_patch.restore()
            except Exception:
                pass
        if server is not None:
            server.should_exit = True
        if srv_thread is not None:
            srv_thread.join(timeout=10.0)
        logger.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E5-B single-process GPU Critic evaluation.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--frozen-e5-dir", type=Path, required=True)
    parser.add_argument("--p7-data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--layer3-model", type=str, default=DEFAULT_LAYER3_MODEL)
    parser.add_argument("--port", type=int, default=8004)
    args = parser.parse_args()
    run_e5b_single_process(
        model_dir=args.model_dir,
        adapter_dir=args.adapter_dir,
        frozen_e5_dir=args.frozen_e5_dir,
        p7_data_root=args.p7_data_root,
        run_dir=args.run_dir,
        layer3_model=args.layer3_model,
        port=args.port,
    )


if __name__ == "__main__":
    main()
