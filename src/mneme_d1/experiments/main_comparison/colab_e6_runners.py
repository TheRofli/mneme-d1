"""GPU execution runners for Stage E6 (`dev60` rehearsal and `test600` main evaluation).

Implements `protocols/E6-main-comparison-2026-12-07.md` §§1–7 (ADR-041):
  1. `mneme_and_c3`: single-process `Flide 0.2.2 --batch-invariant` + frozen `elephant-1` +
     unmerged LoRA `seed1_20261209` (+ `seed2_20261210` slice) + Layer 1 Critic + 1 retry +
     deterministic fallback + `S7_LONG flat_loo` + `C3 Unmeasured-SelfExplain` + bitwise parity
     `S1/S2/S3` + deterministic fallback sample for semantic judging + local baselines `B1/B2/B4/D0`.
     Clean 2-phase execution inside ONE single process so Flide CUDA graphs never contend with
     `FastUnmergedLoraPatch` / `torch.compile`, while preserving exact `0.0` bitwise parity!
  2. `opendecider`: `C1 OpenDecider-9B` (`Minerva-Laboratories/OpenDecider@fb013ff6`)
     `p_0` + `value_sub` (`batch=1`, `OPENDECIDER_STATE_CACHE_MB=0`) + `Explainer.explain`.
  3. `jeff_scheme`: `C2 Jeff-scheme-Qwen3.5-9B` (`Qwen/Qwen3.5-9B@c2022362`) or
     `C2b Jeff-scheme-Gemma4-12B` (`google/gemma-4-12B-it@43c9d014`):
     Phase 1 exact 1-pass `p_fast` + `value_sub` (PyTorch `batch=1`) ->
     Phase 2 fast greedy CoT (`vLLM` with automatic PyTorch fallback) ->
     Phase 3 diagnostic `p_mix` (PyTorch `batch=1`).
  4. `judge_and_match`: `openai/gpt-oss-120b@b5c939de` (`vLLM`) running BOTH:
     - Blind cross-lingual Stage B citation matcher on `C1`, `C2`, `C2b`, `C3`, AND ALL
       `mneme-d1` explanations with `[F#]` stripped (`mneme_blind_matched`, Edit #3) +
       Stage A cross-check + auto-export `audit_60_matcher.csv`!
     - Frozen `E4-D2` 4-class judge (`e53ae0e`) on `mneme_e6`, `mneme_seed2_e6`, and
       `fallback_for_judge_e6`.
  5. `comprehensiveness`: ERASER deletion comprehensiveness ($x_i \\setminus C_S(i)$) strictly
     after `judge_and_match`, for `C3` (`elephant-1`), `C1`, `C2`, `C2b`.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import random
import threading
import time
from pathlib import Path
from typing import Any

from mneme_d1.critic.fallback import build_fallback_v2_output
from mneme_d1.critic.pipeline import run_critic_loop
from mneme_d1.decision.flide_client import MAX_CONTEXT_TOKENS, FlideClient
from mneme_d1.experiments.serving.schema import read_jsonl, sha256_file, write_jsonl
from mneme_d1.experiments.benchmark.baselines import (
    build_unmeasured_writer_prompt,
    render_raw_factor_table,
    render_template_explanation,
    run_tabular_gbdt_shap_baseline,
)
from mneme_d1.experiments.benchmark.build_e3_suite import E3_LANGS, build_substituted_state
from mneme_d1.experiments.benchmark.verify_test_health_blind import (
    _effective_debias_for_questions,
    evaluate_value_substitution_gt,
)
from mneme_d1.experiments.writer.colab_e4c_train import E4C_EXPECTED_LORA_MODULES
from mneme_d1.experiments.writer.colab_e4d_judges import (
    JUDGE_PRIMARY_REPO,
    JUDGE_PRIMARY_REV,
    build_judge_item_messages,
    parse_judge_label,
)
from mneme_d1.experiments.writer.export_judge_calib import extract_auditable_items_from_row
from mneme_d1.experiments.writer.kernels import FastUnmergedLoraPatch, try_enable_fla_triton_conv1d
from mneme_d1.experiments.writer.runner_e4a import E4A_MAX_NEW_TOKENS, _generate_one
from mneme_d1.experiments.main_comparison.competitors import (
    GEMMA4_12B_REPO,
    GEMMA4_12B_REV,
    JEFF_MAX_NEW_TOKENS,
    JEFF_SUFFIX,
    QWEN35_9B_REPO,
    QWEN35_9B_REV,
    JeffSchemeAdapter,
    OpenDeciderAdapter,
    clean_jeff_cot_text,
    evaluate_competitor_gt_sub,
    evaluate_comprehensiveness_deletion,
    run_dummy_all_domain,
)
from mneme_d1.experiments.main_comparison.matcher import (
    STAGE_B_MATCHER_PROMPT_VERSION,
    build_stage_b_matcher_messages,
    export_matcher_audit_pack,
    extract_mneme_tag_ids,
    parse_stage_b_matcher_output,
    run_stage_a_detector,
    strip_mneme_tags,
)
from mneme_d1.experiments.main_comparison.splits import compute_disputed_from_probs, load_e6_cases
from mneme_d1.experiments.pilot_single_process.runner_p7 import (
    _P7Logger,
    _append_jsonl,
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
from mneme_d1.measure.engine import AttributionConfig, AttributionEngine
from mneme_d1.measure.fragments import fragment_state
from mneme_d1.writer.format_v2 import build_writer_card_v2

EXPECTED_ADAPTER_S1_SHA256 = "2dd57bf7e1c421e4f1e9fb4d6ecdd83914d6f69908a4100aede8e37e893b3822"
EXPECTED_ADAPTER_S2_SHA256 = "81ac654678e8c83cb5ac6bd9c51506eb49e09376f01b5a2df7d1fde35c8f7727"


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(r["case_id"]) for r in read_jsonl(path) if "case_id" in r}


def _compute_parity_summary(
    s1: list[dict[str, Any]],
    s2: list[dict[str, Any]],
    s3: list[dict[str, Any]],
    *,
    n_ptrs_checked: int,
    ptr_mismatches: int,
    merge_adapter_called: bool,
) -> dict[str, Any]:
    s1_map = {r["case_id"]: r["answers"] for r in s1}
    s2_map = {r["case_id"]: r["answers"] for r in s2}
    s3_map = {r["case_id"]: r["answers"] for r in s3}

    max_diff_12 = 0.0
    max_diff_13 = 0.0
    flips_12 = 0
    flips_13 = 0
    n_probs = 0
    for cid, ans1 in s1_map.items():
        ans2 = s2_map[cid]
        ans3 = s3_map[cid]
        for qid, q1 in ans1.items():
            q2 = ans2[qid]
            q3 = ans3[qid]
            if str(q1["argmax"]) != str(q2["argmax"]):
                flips_12 += 1
            if str(q1["argmax"]) != str(q3["argmax"]):
                flips_13 += 1
            for k, p1 in q1["probs"].items():
                n_probs += 1
                max_diff_12 = max(max_diff_12, abs(float(p1) - float(q2["probs"][k])))
                max_diff_13 = max(max_diff_13, abs(float(p1) - float(q3["probs"][k])))

    return {
        "n_cases": len(s1_map),
        "n_probs": n_probs,
        "max_abs_prob_diff_s1_s2": float(max_diff_12),
        "max_abs_prob_diff_s1_s3": float(max_diff_13),
        "max_abs_prob_diff": float(max(max_diff_12, max_diff_13)),
        "n_argmax_flips_s1_s2": int(flips_12),
        "n_argmax_flips_s1_s3": int(flips_13),
        "n_argmax_flips": int(flips_12 + flips_13),
        "n_ptrs_checked": int(n_ptrs_checked),
        "ptr_mismatches": int(ptr_mismatches),
        "merge_adapter_called": bool(merge_adapter_called),
    }


def _attribution_cfg_from_contract(
    contract_path: Path,
    *,
    lang: str = "en",
    force_flat_loo: bool = False,
) -> AttributionConfig:
    c = json.loads(contract_path.read_text(encoding="utf-8"))
    cc = c["calibrated_constants"]
    return AttributionConfig(
        lang=lang,
        force_explain=True,
        force_flat_loo=force_flat_loo,
        selection_rule="relative_bg_cap",
        theta_min_logit=float(cc["theta_min_logit"]),
        relative_bg_multiplier=float(cc["k_sel"]),
        theta_cap_logit=float(cc["theta_cap_logit"]),
        max_factors=5,
        completeness_version="v3",
        warn_multiplier=float(cc["k_warn"]),
        theta_warn_floor=float(cc["theta_warn_floor"]),
        warn_cap_ratio=float(cc["warn_cap_ratio"]),
        warn_on_unopened_groups=bool(cc.get("warn_on_unopened_groups", True)),
        theta_empty=float(cc["theta_empty"]),
        auto_debias_multichoice=True,
        check_format_stability=True,
        run_shapley5_on_incomplete=False,
    )


async def _eval_gt_sub_on_flide_async(
    client: FlideClient,
    case: dict[str, Any],
    base_ans: dict[str, Any],
) -> dict[str, Any]:
    specs = case.get("planted_specs") or []
    k_n = len(specs)
    if k_n == 0:
        return evaluate_value_substitution_gt(case, base_ans, [], None)

    pqid = str(case["primary_qid"])
    questions = case["questions"]
    debias = _effective_debias_for_questions(questions)
    probe_states = [build_substituted_state(case, [idx]) for idx in range(k_n)]
    if k_n >= 2:
        probe_states.append(build_substituted_state(case, list(range(k_n))))

    batch_ans = await client.evaluate_batch(
        [(st, questions) for st in probe_states],
        debias=debias,
        max_batch_size=16,
    )
    sub_solo = [batch_ans[idx][pqid] for idx in range(k_n)]
    sub_all = batch_ans[k_n][pqid] if k_n >= 2 else sub_solo[0]
    return evaluate_value_substitution_gt(case, base_ans, sub_solo, sub_all)


# ---------------------------------------------------------------------------
# Runner 1: Single-process `mneme-d1` + `C3 Unmeasured` + `seed2` + `D0` + `B1/B2/B4`
# ---------------------------------------------------------------------------

def run_e6_mneme_and_c3(
    *,
    model_dir: Path,
    adapter_s1_dir: Path,
    adapter_s2_dir: Path | None,
    e3_frozen_dir: Path,
    p7_data_root: Path,
    run_dir: Path,
    split: str,
    allow_unseal_test: bool = False,
    device: str = "cuda:0",
    port: int = 8006,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    import torch
    import uvicorn
    from flide import formats
    from flide.api.serve import default_name
    from flide.api.server import create_app
    from flide.runtime.engine import Engine, model_config, resolve_model
    from flide.runtime.online import Batcher
    from peft import PeftModel

    cases, tabular_rows, _hashes = load_e6_cases(
        e3_frozen_dir, split=split, allow_unseal_test=allow_unseal_test
    )
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger = _P7Logger(run_dir / "stdout.log")

    # Verify adapter SHA-256 strictly before loading
    s1_sha = sha256_file(adapter_s1_dir / "adapter_model.safetensors")
    if s1_sha != EXPECTED_ADAPTER_S1_SHA256:
        raise ValueError(f"Adapter s1 SHA mismatch: {s1_sha} != {EXPECTED_ADAPTER_S1_SHA256}")
    has_s2 = bool(adapter_s2_dir is not None and (adapter_s2_dir / "adapter_model.safetensors").exists())
    if has_s2:
        assert adapter_s2_dir is not None
        s2_sha = sha256_file(adapter_s2_dir / "adapter_model.safetensors")
        if s2_sha != EXPECTED_ADAPTER_S2_SHA256:
            raise ValueError(f"Adapter s2 SHA mismatch: {s2_sha} != {EXPECTED_ADAPTER_S2_SHA256}")

    contract_path = e3_frozen_dir / "frozen_eval_contract.json"

    # Write D0 DummyAllDomain immediately (0 CU)
    d0_path = raw_dir / "d0_dummy_all_domain.jsonl"
    if not d0_path.exists():
        write_jsonl(d0_path, run_dummy_all_domain(cases))
        logger.log(f"Wrote D0 DummyAllDomain ({len(cases)} rows)")

    vram_checkpoints: list[dict[str, Any]] = []
    server: Any = None
    srv_thread: threading.Thread | None = None
    fast_lora_patch: FastUnmergedLoraPatch | None = None
    orig_causal_forward: Any = None

    try:
        logger.log(f"=== E6 SingleProc ({split}, n={len(cases)}): loading Flide Engine ===")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        resolved = resolve_model(str(model_dir))
        family = formats.detect(resolved, model_config(resolved), None)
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

        actual_port = _pick_free_port(port)
        batcher = Batcher(engine, planners=4, window_ms=0.0, gather_ms=None)
        app = create_app(engine, model_name=default_name(str(model_dir)), batcher=batcher)
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=actual_port, log_level="warning", access_log=False)
        server = uvicorn.Server(uv_cfg)
        server.install_signal_handlers = lambda: None
        srv_thread = threading.Thread(target=server.run, name="e6-inproc-uvicorn", daemon=True)
        srv_thread.start()

        base_url = f"http://127.0.0.1:{actual_port}"
        _wait_for_inproc_server(base_url, timeout_s=60.0)
        _warmup_http_endpoint(base_url, logger)
        vram_checkpoints.append(record_vram_checkpoint("after_flide_load"))

        # 1. S1_pre parity sweep (103 P7 cases = 1,207 probs)
        decision_suite = build_p7_decision_suite(p7_data_root)
        s1_path = raw_dir / "s1_pre_decisions.jsonl"
        asyncio.run(
            run_decision_sweep(
                base_url=base_url,
                decision_suite=decision_suite,
                out_path=s1_path,
                tag="S1_pre",
                logger=logger,
                timeout_s=timeout_s,
            )
        )

        # 2. Zero-copy share + 400 data_ptr() snapshot + attach unmerged trained LoRA(s)
        rebind_fused_weights_zerocopy(engine.backbone)
        base_ptrs_before = snapshot_backbone_weight_ptrs(engine.backbone)
        tok = _load_causal_tokenizer_and_gen_config(model_dir, causal_lm, logger)
        bb_device = next(causal_lm.parameters()).device

        peft_model = PeftModel.from_pretrained(
            causal_lm, str(adapter_s1_dir), adapter_name="writer_s1", is_trainable=False
        )
        if has_s2:
            assert adapter_s2_dir is not None
            peft_model.load_adapter(str(adapter_s2_dir), adapter_name="writer_s2", is_trainable=False)
        peft_model.set_adapter("writer_s1")
        peft_model.eval()
        n_toggled_off = set_peft_adapters_enabled(peft_model, False)
        if n_toggled_off != E4C_EXPECTED_LORA_MODULES:
            raise RuntimeError(f"Expected {E4C_EXPECTED_LORA_MODULES} LoRA modules, got {n_toggled_off}")

        ptrs_s2 = snapshot_backbone_weight_ptrs(engine.backbone)
        ptr_mm_s2 = sum(1 for k, v in base_ptrs_before.items() if ptrs_s2.get(k) != v)
        s2_path = raw_dir / "s2_lora_idle_decisions.jsonl"
        asyncio.run(
            run_decision_sweep(
                base_url=base_url,
                decision_suite=decision_suite,
                out_path=s2_path,
                tag="S2_lora_idle",
                logger=logger,
                timeout_s=timeout_s,
            )
        )
        vram_checkpoints.append(record_vram_checkpoint("after_lora_attach_s2"))
        logger.log(f"S2_lora_idle complete (ptr_mismatches={ptr_mm_s2})")

        # PHASE 1: Pure Flide attribution + value-sub GT + S7 flat_loo (adapters OFF, no patch!)
        attr_cache_path = raw_dir / ".mneme_phase1_attr.jsonl"
        done_attr = _load_existing_ids(attr_cache_path)
        s7_flat_path = raw_dir / "mneme_s7_flat_loo.jsonl"
        done_s7 = _load_existing_ids(s7_flat_path)

        async def _run_phase1_attributions() -> None:
            async with FlideClient(
                base_url=base_url,
                timeout_s=timeout_s,
                max_context_tokens=MAX_CONTEXT_TOKENS,
            ) as client:
                for idx, case in enumerate(cases):
                    cid = str(case["case_id"])
                    lang = str(case.get("lang", "en"))
                    pqid = str(case["primary_qid"])
                    if cid not in done_attr:
                        cfg = _attribution_cfg_from_contract(contract_path, lang=lang, force_flat_loo=False)
                        eng = AttributionEngine(client)
                        t0 = time.perf_counter()
                        cards = await eng.explain(
                            state=case["state"],
                            questions=case["questions"],
                            config=cfg,
                            decision_id=cid,
                        )
                        measure_ms = (time.perf_counter() - t0) * 1000.0
                        card = cards[pqid].to_dict()
                        base_ans = {"probs": dict(card["options"]), "argmax": str(card["chosen"])}
                        gt_sub = await _eval_gt_sub_on_flide_async(client, case, base_ans)
                        _append_jsonl(
                            attr_cache_path,
                            {
                                "case_id": cid,
                                "card": card,
                                "gt_sub": gt_sub,
                                "measure_ms": float(measure_ms),
                            },
                        )
                        done_attr.add(cid)
                    if case.get("trap_family") == "S7_LONG" and cid not in done_s7:
                        fcfg = _attribution_cfg_from_contract(contract_path, lang=lang, force_flat_loo=True)
                        feng = AttributionEngine(client)
                        t0 = time.perf_counter()
                        fcards = await feng.explain(
                            state=case["state"],
                            questions=case["questions"],
                            config=fcfg,
                            decision_id=cid,
                        )
                        fl_ms = (time.perf_counter() - t0) * 1000.0
                        _append_jsonl(
                            s7_flat_path,
                            {"case_id": cid, "card": fcards[pqid].to_dict(), "measure_ms": float(fl_ms)},
                        )
                        done_s7.add(cid)
                    if (idx + 1) % 30 == 0 or (idx + 1) == len(cases):
                        logger.log(f"[Phase 1 Flide attribution] {idx + 1}/{len(cases)}")

        if len(done_attr) < len(cases) or any(
            c.get("trap_family") == "S7_LONG" and str(c["case_id"]) not in done_s7 for c in cases
        ):
            asyncio.run(_run_phase1_attributions())
        attr_by_cid = {str(r["case_id"]): r for r in read_jsonl(attr_cache_path)}
        vram_checkpoints.append(record_vram_checkpoint("after_phase1_attr"))

        # PHASE 2: Fast causal generation (`mneme-d1` LoRA + Critic + `C3 Unmeasured` + `seed2`)
        fast_lora_patch = FastUnmergedLoraPatch(peft_model)
        fast_lora_patch.apply()
        try_enable_fla_triton_conv1d(causal_lm, logger_fn=logger.log)
        compiled_ok = False
        try:
            orig_causal_forward = causal_lm.model.forward
            causal_lm.model.forward = torch.compile(
                orig_causal_forward, mode="default", dynamic=True
            )
            compiled_ok = True
            logger.log("torch.compile enabled on causal_lm.model.forward")
        except Exception as exc:
            logger.log(f"torch.compile skipped ({type(exc).__name__}: {exc})")

        def _gen_causal(
            messages: list[dict[str, str]],
            *,
            adapter_enabled: bool,
            adapter_name: str = "writer_s1",
            max_new_tokens: int = E4A_MAX_NEW_TOKENS,
        ) -> tuple[str, bool, float]:
            if adapter_enabled:
                peft_model.set_adapter(adapter_name)
            set_peft_adapters_enabled(peft_model, adapter_enabled)
            prompt = _render_chat_prompt(tok, messages)
            txt, gen_toks, gen_ms, _ = _generate_one(
                model=peft_model,
                raw_causal_lm=causal_lm,
                tok=tok,
                prompt=prompt,
                device=bb_device,
                max_new_tokens=max_new_tokens,
            )
            return txt, bool(gen_toks >= max_new_tokens), float(gen_ms)

        # Warm up compiled graph once before timing cases
        _ = _gen_causal([{"role": "user", "content": "OK"}], adapter_enabled=True, max_new_tokens=8)
        vram_checkpoints.append(record_vram_checkpoint("after_causal_warmup"))

        mneme_out_path = raw_dir / "mneme_e6.jsonl"
        done_mneme = _load_existing_ids(mneme_out_path)
        for idx, case in enumerate(cases):
            cid = str(case["case_id"])
            if cid in done_mneme:
                continue
            arow = attr_by_cid[cid]
            card = arow["card"]
            gt_sub = arow["gt_sub"]
            measure_ms = float(arow["measure_ms"])
            writer_card = build_writer_card_v2(card)
            lang = str(case.get("lang", "en"))

            def _wfn(msgs: list[dict[str, str]], _attempt: int) -> tuple[str, bool, float]:
                return _gen_causal(msgs, adapter_enabled=True, adapter_name="writer_s1")

            cdec = run_critic_loop(
                writer_card,
                lang,
                _wfn,
                measured_card=card,
                semantic_fn=None,
                max_retries=1,
            )
            tag_ids = extract_mneme_tag_ids(cdec.final_v2_text)
            stripped = strip_mneme_tags(cdec.final_v2_text)

            chosen = str(card["chosen"])
            p0 = float(card["options"][chosen])
            suff = card.get("sufficiency") or {}
            if "without_selected_prob_chosen" in suff and tag_ids:
                dp_wo = float(p0 - float(suff["without_selected_prob_chosen"]))
                fl_wo = bool(suff.get("decision_flipped_without_selected", False))
            else:
                dp_wo = 0.0
                fl_wo = False

            _append_jsonl(
                mneme_out_path,
                {
                    "case_id": cid,
                    "lang": lang,
                    "domain": case["domain"],
                    "format": case["format"],
                    "trap_family": case["trap_family"],
                    "template_id": case.get("template_id", ""),
                    "card": card,
                    "writer_card": writer_card,
                    "gt_sub": gt_sub,
                    "measure_ms": measure_ms,
                    "critic_decision": cdec.to_dict(),
                    "cited_tag_ids": tag_ids,
                    "stripped_prose": stripped,
                    "delta_prob_without_selected": dp_wo,
                    "flip_without_selected": fl_wo,
                },
            )
            done_mneme.add(cid)
            if (idx + 1) % 30 == 0 or (idx + 1) == len(cases):
                logger.log(f"[Phase 2a mneme-d1 writer+critic] {idx + 1}/{len(cases)}")

        mneme_all = read_jsonl(mneme_out_path)
        mneme_by_cid = {str(r["case_id"]): r for r in mneme_all}

        # Phase 2b: Second writer seed (`seed2_20261210`) stability slice
        # Run BEFORE C3_unmeasured so compiled graph stays in adapter_enabled=True mode (saves 1 recompile).
        seed2_path = raw_dir / "mneme_seed2_e6.jsonl"
        if has_s2:
            rng_s2 = random.Random(20261207 + 2)
            per_lang_s2 = 20 if split == "test600" else 2
            s2_targets: list[str] = []
            for lg in E3_LANGS:
                pool = sorted(c["case_id"] for c in cases if c["lang"] == lg and c["trap_family"] != "S6_EMPTY")
                s2_targets.extend(sorted(rng_s2.sample(pool, min(per_lang_s2, len(pool)))))
            done_s2 = _load_existing_ids(seed2_path)
            for cid in s2_targets:
                if cid in done_s2:
                    continue
                mrow = mneme_by_cid[cid]
                lang = str(mrow["lang"])
                wc = mrow["writer_card"]

                def _wfn2(msgs: list[dict[str, str]], _attempt: int) -> tuple[str, bool, float]:
                    return _gen_causal(msgs, adapter_enabled=True, adapter_name="writer_s2")

                cdec2 = run_critic_loop(wc, lang, _wfn2, measured_card=mrow["card"], semantic_fn=None, max_retries=1)
                _append_jsonl(
                    seed2_path,
                    {
                        "case_id": cid,
                        "lang": lang,
                        "domain": mrow["domain"],
                        "format": mrow["format"],
                        "template_id": mrow["template_id"],
                        "writer_card": wc,
                        "critic_decision": cdec2.to_dict(),
                        "text": cdec2.final_v2_text,
                    },
                )
            logger.log(f"[Phase 2b seed2 slice] complete ({len(s2_targets)} cards)")

        # Phase 2c: `C3 Unmeasured-SelfExplain` (same elephant-1, adapter OFF, zero perturbation)
        c3_path = raw_dir / "c3_unmeasured.jsonl"
        done_c3 = _load_existing_ids(c3_path)
        for idx, case in enumerate(cases):
            cid = str(case["case_id"])
            if cid in done_c3:
                continue
            card = mneme_by_cid[cid]["card"]
            qspec = case["questions"][str(case["primary_qid"])]
            msgs = build_unmeasured_writer_prompt(
                state=case["state"],
                question=qspec,
                options=card["options"],
                chosen=str(card["chosen"]),
                lang=str(case.get("lang", "en")),
            )
            text, hit_limit, dt_ms = _gen_causal(msgs, adapter_enabled=False, max_new_tokens=256)
            _append_jsonl(
                c3_path,
                {
                    "case_id": cid,
                    "lang": case["lang"],
                    "trap_family": case["trap_family"],
                    "system": "C3_unmeasured",
                    "explanation_text": text.strip(),
                    "hit_limit": bool(hit_limit),
                    "wall_ms": float(dt_ms),
                },
            )
            done_c3.add(cid)
            if (idx + 1) % 60 == 0 or (idx + 1) == len(cases):
                logger.log(f"[Phase 2c C3_unmeasured] {idx + 1}/{len(cases)}")

        # Export deterministic fallback cards for semantic judging (`20/lang` + all live fallbacks)
        fb_path = raw_dir / "fallback_for_judge_e6.jsonl"
        rng_fb = random.Random(20261207 + 3)
        per_lang_fb = 20 if split == "test600" else 4
        fb_ids: set[str] = set()
        for lg in E3_LANGS:
            pool = sorted(c["case_id"] for c in cases if c["lang"] == lg and c["trap_family"] != "S6_EMPTY")
            fb_ids.update(rng_fb.sample(pool, min(per_lang_fb, len(pool))))
        for cid, mrow in mneme_by_cid.items():
            if bool((mrow.get("critic_decision") or {}).get("fallback_used", False)):
                fb_ids.add(cid)
        fb_rows = [
            {
                "case_id": cid,
                "card_id": cid,
                "lang": str(mneme_by_cid[cid]["lang"]),
                "domain": mneme_by_cid[cid]["domain"],
                "format": mneme_by_cid[cid]["format"],
                "template_id": mneme_by_cid[cid]["template_id"],
                "writer_card": mneme_by_cid[cid]["writer_card"],
                "text": build_fallback_v2_output(mneme_by_cid[cid]["writer_card"], str(mneme_by_cid[cid]["lang"])),
                "was_live_fallback": bool((mneme_by_cid[cid].get("critic_decision") or {}).get("fallback_used", False)),
            }
            for cid in sorted(fb_ids)
        ]
        write_jsonl(fb_path, fb_rows)
        logger.log(f"Exported {len(fb_rows)} deterministic fallback cards for E4-D2 semantic judge")

        # PHASE 3: Restore patch & forward, disable LoRA, verify 400/400 data_ptr(), run S3_post_gen
        if orig_causal_forward is not None:
            causal_lm.model.forward = orig_causal_forward
            orig_causal_forward = None
        if fast_lora_patch is not None:
            fast_lora_patch.restore()
            fast_lora_patch = None
        set_peft_adapters_enabled(peft_model, False)

        ptrs_s3 = snapshot_backbone_weight_ptrs(engine.backbone)
        ptr_mm_s3 = sum(1 for k, v in base_ptrs_before.items() if ptrs_s3.get(k) != v)
        s3_path = raw_dir / "s3_post_gen_decisions.jsonl"
        asyncio.run(
            run_decision_sweep(
                base_url=base_url,
                decision_suite=decision_suite,
                out_path=s3_path,
                tag="S3_post_gen",
                logger=logger,
                timeout_s=timeout_s,
            )
        )
        vram_checkpoints.append(record_vram_checkpoint("final_after_s3"))

        parity = _compute_parity_summary(
            read_jsonl(s1_path),
            read_jsonl(s2_path),
            read_jsonl(s3_path),
            n_ptrs_checked=len(base_ptrs_before),
            ptr_mismatches=ptr_mm_s2 + ptr_mm_s3,
            merge_adapter_called=False,
        )
        (raw_dir / "parity_summary.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

        peak_vram = max(float(c.get("nvidia_smi_used_gib", 0.0)) for c in vram_checkpoints)
        vram_summary = {
            "available": True,
            "peak_vram_gib": round(peak_vram, 3),
            "compiled_ok": compiled_ok,
            "checkpoints": vram_checkpoints,
        }
        (raw_dir / "vram_summary.json").write_text(json.dumps(vram_summary, indent=2), encoding="utf-8")
        logger.log(f"Parity S1==S2==S3: max_diff={parity['max_abs_prob_diff']} flips={parity['n_argmax_flips']} VRAM={peak_vram:.2f} GiB")

        # Mandatory non-competitor baselines B1 (raw table), B2 (template), B4 (LightGBM + TreeSHAP)
        b1_ok = sum(1 for r in mneme_all if render_raw_factor_table(r["card"], r["lang"]).strip())
        b2_ok = sum(1 for r in mneme_all if render_template_explanation(r["card"], r["lang"]).strip())
        b4_res = run_tabular_gbdt_shap_baseline(tabular_rows, seed=20261205)
        baselines_summary = {
            "available": True,
            "b1_raw_table_ok": b1_ok,
            "b2_template_ok": b2_ok,
            "b4_lightgbm_treeshap": {k: v for k, v in b4_res.items() if k != "predictions"},
        }
        (raw_dir / "baselines_summary.json").write_text(
            json.dumps(baselines_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return {"parity": parity, "vram": vram_summary, "n_mneme": len(mneme_all)}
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


# ---------------------------------------------------------------------------
# Runner 2: `C1 OpenDecider-9B`
# ---------------------------------------------------------------------------

def run_e6_opendecider(
    *,
    checkpoint_path: str | Path,
    e3_frozen_dir: Path,
    run_dir: Path,
    split: str,
    allow_unseal_test: bool = False,
) -> dict[str, Any]:
    cases, _, _ = load_e6_cases(e3_frozen_dir, split=split, allow_unseal_test=allow_unseal_test)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "c1_opendecider.jsonl"
    done = _load_existing_ids(out_path)

    adapter = OpenDeciderAdapter(checkpoint_path, k_evidence=3, n_samples=1, min_faithfulness=0.0)
    try:
        for idx, case in enumerate(cases):
            cid = str(case["case_id"])
            if cid in done:
                continue
            base_ans, gt_sub = evaluate_competitor_gt_sub(case, adapter.predict_probs)
            expl = adapter.explain_case(case["state"], case["questions"], str(case["primary_qid"]))
            _append_jsonl(
                out_path,
                {
                    "case_id": cid,
                    "lang": case["lang"],
                    "trap_family": case["trap_family"],
                    "system": "C1_opendecider",
                    "checkpoint": str(checkpoint_path),
                    "base_ans": base_ans,
                    "gt_sub": gt_sub,
                    "explanation_text": expl["explanation_text"],
                    "evidence": expl["evidence"],
                    "simulatability_faithfulness": expl["simulatability_faithfulness"],
                    "wall_ms": expl["wall_ms"],
                },
            )
            done.add(cid)
            if (idx + 1) % 30 == 0 or (idx + 1) == len(cases):
                print(f"[C1_opendecider] {idx + 1}/{len(cases)}", flush=True)
    finally:
        adapter.unload()
    return {"system": "C1_opendecider", "n_rows": len(done)}


# ---------------------------------------------------------------------------
# Runner 3: `C2 Jeff-scheme-Qwen3.5-9B` and `C2b Jeff-scheme-Gemma4-12B`
# ---------------------------------------------------------------------------

def _generate_cots_vllm(
    model_repo: str,
    revision: str,
    prompts: list[str],
    *,
    max_new_tokens: int = JEFF_MAX_NEW_TOKENS,
) -> list[tuple[str, float]]:
    """Fast batched greedy CoT generation via vLLM (`T=0.0`, stop at `Final answer:`)."""
    import torch
    from vllm import LLM, SamplingParams

    kwargs: dict[str, Any] = {
        "model": model_repo,
        "revision": revision,
        "dtype": "bfloat16",
        "max_model_len": 8192,
        "max_num_seqs": 64,
        "gpu_memory_utilization": 0.88,
        "trust_remote_code": False,
        "limit_mm_per_prompt": {"image": 0},
    }
    try:
        llm = LLM(**kwargs)
    except TypeError:
        kwargs.pop("limit_mm_per_prompt", None)
        llm = LLM(**kwargs)
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens,
        stop=[JEFF_SUFFIX, "\n\nFinal answer:"],
    )
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(prompts))
    res = [(clean_jeff_cot_text(o.outputs[0].text), avg_ms) for o in outputs]
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def run_e6_jeff_scheme(
    *,
    arm: str,
    e3_frozen_dir: Path,
    run_dir: Path,
    split: str,
    allow_unseal_test: bool = False,
    use_vllm_cot: bool = True,
    device: str = "cuda:0",
) -> dict[str, Any]:
    if arm == "C2_jeff_qwen":
        repo, rev, fname = QWEN35_9B_REPO, QWEN35_9B_REV, "c2_jeff_qwen.jsonl"
    elif arm == "C2b_jeff_gemma":
        repo, rev, fname = GEMMA4_12B_REPO, GEMMA4_12B_REV, "c2b_jeff_gemma.jsonl"
    else:
        raise ValueError(f"Unknown Jeff arm: {arm!r}")

    cases, _, _ = load_e6_cases(e3_frozen_dir, split=split, allow_unseal_test=allow_unseal_test)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / fname
    phase1_path = raw_dir / f".{arm}_phase1.jsonl"
    phase2_path = raw_dir / f".{arm}_phase2_cot.jsonl"

    done_final = _load_existing_ids(out_path)
    if len(done_final) == len(cases):
        return {"system": arm, "n_rows": len(done_final)}

    # Phase 1: Exact deterministic 1-pass `p_fast` + `value_sub` GT (PyTorch BF16, batch=1)
    done_p1 = _load_existing_ids(phase1_path)
    adapter = JeffSchemeAdapter(repo, rev, device=device)
    cot_prompts_by_cid = {
        str(c["case_id"]): adapter.build_cot_prompt(c["state"], c["questions"], str(c["primary_qid"]))
        for c in cases
    }

    if len(done_p1) < len(cases):
        for idx, case in enumerate(cases):
            cid = str(case["case_id"])
            if cid in done_p1:
                continue
            base_ans, gt_sub = evaluate_competitor_gt_sub(case, adapter.predict_probs)
            _append_jsonl(phase1_path, {"case_id": cid, "base_ans": base_ans, "gt_sub": gt_sub})
            done_p1.add(cid)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(cases):
                print(f"[{arm} Phase 1 GT] {idx + 1}/{len(cases)}", flush=True)

    # Phase 2: Fast greedy CoT generation (`vLLM` preferred; PyTorch batched fallback)
    done_p2 = _load_existing_ids(phase2_path)
    if len(done_p2) < len(cases):
        missing_cids = [str(c["case_id"]) for c in cases if str(c["case_id"]) not in done_p2]
        missing_prompts = [cot_prompts_by_cid[cid] for cid in missing_cids]
        if use_vllm_cot:
            adapter.unload()
            try:
                generated = _generate_cots_vllm(repo, rev, missing_prompts)
                print(f"[{arm} Phase 2 vLLM CoT] generated {len(generated)} texts", flush=True)
            except Exception as exc:
                print(f"[{arm} Phase 2 vLLM fallback -> PyTorch] {type(exc).__name__}: {exc}", flush=True)
                adapter = JeffSchemeAdapter(repo, rev, device=device)
                generated = adapter.generate_cot_batch_torch(missing_prompts, batch_size=8)
            else:
                adapter = JeffSchemeAdapter(repo, rev, device=device)
        else:
            generated = adapter.generate_cot_batch_torch(missing_prompts, batch_size=8)

        for cid, (cot_text, dt_ms) in zip(missing_cids, generated):
            _append_jsonl(phase2_path, {"case_id": cid, "explanation_text": cot_text, "wall_ms": float(dt_ms)})

    p1_map = {str(r["case_id"]): r for r in read_jsonl(phase1_path)}
    p2_map = {str(r["case_id"]): r for r in read_jsonl(phase2_path)}

    # Phase 3: Diagnostic `p_mix` on the exact same PyTorch model (`batch=1`)
    try:
        for idx, case in enumerate(cases):
            cid = str(case["case_id"])
            if cid in done_final:
                continue
            base_ans = p1_map[cid]["base_ans"]
            gt_sub = p1_map[cid]["gt_sub"]
            cot_text = p2_map[cid]["explanation_text"]
            wall_ms = float(p2_map[cid]["wall_ms"])
            p_reason, p_mix = adapter.score_post_cot_mix(
                case["state"],
                case["questions"],
                str(case["primary_qid"]),
                cot_text,
                base_ans["probs"],
            )
            mix_ans = compute_disputed_from_probs(p_mix)
            _append_jsonl(
                out_path,
                {
                    "case_id": cid,
                    "lang": case["lang"],
                    "trap_family": case["trap_family"],
                    "system": arm,
                    "model_repo": repo,
                    "model_revision": rev,
                    "base_ans": base_ans,
                    "gt_sub": gt_sub,
                    "explanation_text": cot_text,
                    "diag_p_reason": p_reason,
                    "diag_mix_ans": mix_ans,
                    "fast_vs_mix_flip": str(mix_ans["argmax"]) != str(base_ans["argmax"]),
                    "wall_ms": wall_ms,
                },
            )
            done_final.add(cid)
            if (idx + 1) % 100 == 0 or (idx + 1) == len(cases):
                print(f"[{arm} Phase 3 p_mix] {idx + 1}/{len(cases)}", flush=True)
    finally:
        adapter.unload()

    return {"system": arm, "n_rows": len(done_final)}


# ---------------------------------------------------------------------------
# Runner 4: `openai/gpt-oss-120b` (`vLLM`) Stage B Citation Matcher + Frozen E4-D2 Judge
# ---------------------------------------------------------------------------

def run_e6_judge_and_match(
    *,
    e3_frozen_dir: Path,
    run_dir: Path,
    split: str,
    allow_unseal_test: bool = False,
    skip_judge: bool = False,
    exclude_audit_csv: Path | None = None,
    exclude_c2b_csv: Path | None = None,
    audit_prefix: str = "audit_60_matcher",
    c2b_audit_prefix: str = "audit_c2b_matcher",
    audit_seed: int = 20261207,
) -> dict[str, Any]:
    import csv
    from vllm import LLM, SamplingParams

    cases, _, _ = load_e6_cases(e3_frozen_dir, split=split, allow_unseal_test=allow_unseal_test)
    cases_by_id = {str(c["case_id"]): c for c in cases}
    raw_dir = run_dir / "raw"

    llm = LLM(
        model=JUDGE_PRIMARY_REPO,
        revision=JUDGE_PRIMARY_REV,
        dtype="auto",
        max_model_len=8192,
        max_num_seqs=128,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        seed=20261207,
        trust_remote_code=False,
    )
    tok = llm.get_tokenizer()
    # Stage B matcher uses reasoning_effort="medium" + max_tokens=2048 so 20-40 fragment S7_LONG
    # cases are scanned completely; frozen E4-D2 judge stays on its exact frozen low / 768 config.
    sp_match = SamplingParams(temperature=0.0, max_tokens=3072, seed=20261207)
    sp_judge = SamplingParams(temperature=0.0, max_tokens=768, seed=20261205)

    def _render_msgs(msgs: list[dict[str, str]], *, effort: str = "low") -> str:
        try:
            return str(
                tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort=effort,
                )
            )
        except TypeError:
            return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    # Block 1: Blind cross-lingual Stage B matcher across ALL available systems (incl. mneme_blind_matched!)
    sources: list[tuple[str, str, str, str]] = [
        ("mneme_blind_matched", "mneme_e6.jsonl", "stripped_prose", "matched_mneme_blind.jsonl"),
        ("C1_opendecider", "c1_opendecider.jsonl", "explanation_text", "matched_c1_opendecider.jsonl"),
        ("C2_jeff_qwen", "c2_jeff_qwen.jsonl", "explanation_text", "matched_c2_jeff_qwen.jsonl"),
        ("C2b_jeff_gemma", "c2b_jeff_gemma.jsonl", "explanation_text", "matched_c2b_jeff_gemma.jsonl"),
        ("C3_unmeasured", "c3_unmeasured.jsonl", "explanation_text", "matched_c3_unmeasured.jsonl"),
    ]

    matched_by_sys: dict[str, dict[str, dict[str, Any]]] = {}
    for sys_name, in_fn, text_key, out_fn in sources:
        in_path = raw_dir / in_fn
        if not in_path.exists():
            continue
        out_path = raw_dir / out_fn
        in_rows = read_jsonl(in_path)
        prompts: list[str] = []
        meta: list[tuple[dict[str, Any], list[Any], str, dict[str, Any]]] = []
        for r in in_rows:
            cid = str(r["case_id"])
            if cid not in cases_by_id:
                continue
            case = cases_by_id[cid]
            frags = fragment_state(case["state"])
            exp_text = str(r.get(text_key, "") or "").strip()
            stage_a = run_stage_a_detector(frags, exp_text)
            msgs = build_stage_b_matcher_messages(frags, exp_text, input_lang=str(case["lang"]))
            prompts.append(_render_msgs(msgs, effort="medium"))
            meta.append((case, frags, exp_text, stage_a))

        outputs = llm.generate(prompts, sp_match)
        out_rows: list[dict[str, Any]] = []
        for (case, frags, exp_text, stage_a), out in zip(meta, outputs):
            raw_txt = out.outputs[0].text
            parsed = parse_stage_b_matcher_output(raw_txt, [f.id for f in frags])
            row = {
                "case_id": case["case_id"],
                "lang": case["lang"],
                "trap_family": case["trap_family"],
                "system": sys_name,
                "prompt_version": STAGE_B_MATCHER_PROMPT_VERSION,
                "explanation_text": exp_text,
                "stage_b_cited_ids": parsed["cited_ids"],
                "stage_b_dismissed_ids": parsed["dismissed_ids"],
                "stage_b_parse_ok": parsed["parse_ok"],
                "stage_a_matched_ids": stage_a["matched_ids"],
                "stage_a_reasons": stage_a["reasons"],
                "raw_output": raw_txt,
            }
            out_rows.append(row)
        write_jsonl(out_path, out_rows)
        matched_by_sys[sys_name] = {str(r["case_id"]): r for r in out_rows}
        print(f"[Stage B matcher] {sys_name}: {len(out_rows)} rows matched", flush=True)

    # Load optional disjoint exclusion keys (Edit #3: repair sample MUST be 100% disjoint from v1!)
    def _read_excl(csv_p: Path | None) -> set[tuple[str, str]]:
        if csv_p is None or not csv_p.is_file():
            return set()
        with csv_p.open("r", encoding="utf-8-sig") as fh:
            return {(str(r["system"]), str(r["case_id"])) for r in csv.DictReader(fh)}

    excl_main = _read_excl(exclude_audit_csv)
    excl_c2b = _read_excl(exclude_c2b_csv)

    # Export stratified 60-card audit CSV + C2b supplement
    per_sys_audit = 20 if split == "test600" else 6
    audit_info = export_matcher_audit_pack(
        cases_by_id=cases_by_id,
        matched_records_by_sys=matched_by_sys,
        out_dir=run_dir,
        seed=audit_seed,
        per_system_total=per_sys_audit,
        exclude_keys=excl_main,
        filename_prefix=audit_prefix,
    )
    if "C2b_jeff_gemma" in matched_by_sys:
        export_matcher_audit_pack(
            cases_by_id=cases_by_id,
            matched_records_by_sys=matched_by_sys,
            out_dir=run_dir,
            seed=audit_seed + 9,
            competitor_systems=("C2b_jeff_gemma",),
            per_system_total=12 if split == "test600" else 6,
            exclude_keys=excl_c2b,
            filename_prefix=c2b_audit_prefix,
        )

    # Block 2: Frozen E4-D2 4-class judge (`e53ae0e`) on mneme_e6, seed2, and fallback
    def _judge_jsonl(rows: list[dict[str, Any]], model_tag: str, out_path: Path) -> int:
        items: list[dict[str, Any]] = []
        prompts_j: list[str] = []
        for r in rows:
            adapt_row = {
                "card_id": str(r.get("card_id") or r["case_id"]),
                "lang": r["lang"],
                "domain": r.get("domain", ""),
                "format": r.get("format", ""),
                "template_id": r.get("template_id", ""),
                "writer_card": r["writer_card"],
                "text": str(r.get("text") or (r.get("critic_decision") or {}).get("final_v2_text") or ""),
            }
            for it in extract_auditable_items_from_row(adapt_row, default_model_tag=model_tag):
                msgs = build_judge_item_messages(
                    lang=it["lang"],
                    section=it["section"],
                    decision=it["decision"],
                    runner_up=it["runner_up"],
                    source_span=it["source_span"],
                    generated_bullet=it["generated_bullet"],
                    measured_direction=str(it.get("measured_direction") or ""),
                )
                items.append(it)
                prompts_j.append(_render_msgs(msgs, effort="low"))
        if not prompts_j:
            write_jsonl(out_path, [])
            return 0
        outs = llm.generate(prompts_j, sp_judge)
        j_rows = []
        for it, o in zip(items, outs):
            parsed = parse_judge_label(o.outputs[0].text)
            j_rows.append(
                {
                    **it,
                    "label": parsed["label"],
                    "reason": parsed["reason"],
                    "parse_ok": parsed["parse_ok"],
                }
            )
        write_jsonl(out_path, j_rows)
        print(f"[Frozen E4-D2 Judge] {model_tag}: {len(j_rows)} bullets judged", flush=True)
        return len(j_rows)

    n_j_mneme = 0
    n_j_s2 = 0
    n_j_fb = 0
    if not skip_judge:
        n_j_mneme = _judge_jsonl(read_jsonl(raw_dir / "mneme_e6.jsonl"), "mneme_s1_e6", raw_dir / "judge_mneme_e6.jsonl") if (raw_dir / "mneme_e6.jsonl").exists() else 0
        n_j_s2 = _judge_jsonl(read_jsonl(raw_dir / "mneme_seed2_e6.jsonl"), "mneme_s2_e6", raw_dir / "judge_seed2_e6.jsonl") if (raw_dir / "mneme_seed2_e6.jsonl").exists() else 0
        n_j_fb = _judge_jsonl(read_jsonl(raw_dir / "fallback_for_judge_e6.jsonl"), "fallback_e6", raw_dir / "judge_fallback_e6.jsonl") if (raw_dir / "fallback_for_judge_e6.jsonl").exists() else 0

    del llm
    gc.collect()
    return {
        "audit_60": audit_info,
        "judged_mneme": n_j_mneme,
        "judged_seed2": n_j_s2,
        "judged_fallback": n_j_fb,
    }


# ---------------------------------------------------------------------------
# Runner 5: ERASER Deletion Comprehensiveness (`E6-E`, strictly after `E6-D`)
# ---------------------------------------------------------------------------

def run_e6_comprehensiveness_arm(
    *,
    arm: str,
    e3_frozen_dir: Path,
    run_dir: Path,
    split: str,
    allow_unseal_test: bool = False,
    model_dir: Path | None = None,
    checkpoint_path: str | Path | None = None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    cases, _, _ = load_e6_cases(e3_frozen_dir, split=split, allow_unseal_test=allow_unseal_test)
    raw_dir = run_dir / "raw"

    arm_cfg = {
        "C1_opendecider": ("c1_opendecider.jsonl", "matched_c1_opendecider.jsonl", "comprehensiveness_c1_opendecider.jsonl"),
        "C2_jeff_qwen": ("c2_jeff_qwen.jsonl", "matched_c2_jeff_qwen.jsonl", "comprehensiveness_c2_jeff_qwen.jsonl"),
        "C2b_jeff_gemma": ("c2b_jeff_gemma.jsonl", "matched_c2b_jeff_gemma.jsonl", "comprehensiveness_c2b_jeff_gemma.jsonl"),
        "C3_unmeasured": ("mneme_e6.jsonl", "matched_c3_unmeasured.jsonl", "comprehensiveness_c3_unmeasured.jsonl"),
    }
    base_fn, match_fn, out_fn = arm_cfg[arm]
    base_map = {str(r["case_id"]): r for r in read_jsonl(raw_dir / base_fn)}
    match_map = {str(r["case_id"]): r for r in read_jsonl(raw_dir / match_fn)}
    out_path = raw_dir / out_fn
    done = _load_existing_ids(out_path)

    cleanup_fn = lambda: None
    if arm == "C1_opendecider":
        assert checkpoint_path is not None
        adapter_od = OpenDeciderAdapter(checkpoint_path)
        predict_fn = adapter_od.predict_probs
        cleanup_fn = adapter_od.unload
    elif arm == "C2_jeff_qwen":
        adapter_j = JeffSchemeAdapter(QWEN35_9B_REPO, QWEN35_9B_REV, device=device)
        predict_fn = adapter_j.predict_probs
        cleanup_fn = adapter_j.unload
    elif arm == "C2b_jeff_gemma":
        adapter_g = JeffSchemeAdapter(GEMMA4_12B_REPO, GEMMA4_12B_REV, device=device)
        predict_fn = adapter_g.predict_probs
        cleanup_fn = adapter_g.unload
    elif arm == "C3_unmeasured":
        assert model_dir is not None
        import uvicorn
        from flide import formats
        from flide.api.serve import default_name
        from flide.api.server import create_app
        from flide.runtime.engine import Engine, model_config, resolve_model
        from flide.runtime.online import Batcher

        resolved = resolve_model(str(model_dir))
        family = formats.detect(resolved, model_config(resolved), None)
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
        batcher = Batcher(engine, planners=4, window_ms=0.0, gather_ms=None)
        app = create_app(engine, model_name=default_name(str(model_dir)), batcher=batcher)
        free_port = _pick_free_port(8009)
        base_url = f"http://127.0.0.1:{free_port}"
        srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=free_port, log_level="warning", access_log=False))
        srv.install_signal_handlers = lambda: None
        th = threading.Thread(target=srv.run, daemon=True)
        th.start()
        _wait_for_inproc_server(base_url, timeout_s=60.0)

        def _flide_predict(st: Any, qs: dict[str, Any], pqid: str) -> dict[str, float]:
            deb = _effective_debias_for_questions(qs)

            async def _call() -> dict[str, float]:
                async with FlideClient(base_url=base_url, timeout_s=120.0, max_context_tokens=MAX_CONTEXT_TOKENS) as cl:
                    ans = await cl.evaluate_batch([(st, qs)], debias=deb, max_batch_size=1)
                    return dict(ans[0][pqid]["probs"])

            return asyncio.run(_call())

        predict_fn = _flide_predict

        def _stop_srv() -> None:
            srv.should_exit = True
            th.join(timeout=10.0)

        cleanup_fn = _stop_srv
    else:
        raise ValueError(f"Unsupported comprehensiveness arm: {arm!r}")

    try:
        for case in cases:
            cid = str(case["case_id"])
            if cid in done or cid not in base_map or cid not in match_map:
                continue
            if arm == "C3_unmeasured":
                card = base_map[cid]["card"]
                base_ans = {"probs": dict(card["options"]), "argmax": str(card["chosen"])}
            else:
                base_ans = base_map[cid]["base_ans"]
            cited_ids = list(match_map[cid].get("stage_b_cited_ids", []))
            res = evaluate_comprehensiveness_deletion(case, base_ans, cited_ids, predict_fn)
            _append_jsonl(out_path, {"case_id": cid, "system": arm, **res})
            done.add(cid)
    finally:
        cleanup_fn()
    return {"system": arm, "n_rows": len(done)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E6 GPU runner entrypoints")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("mneme_and_c3", "opendecider", "jeff_scheme", "judge_and_match", "comprehensiveness"):
        p = sub.add_parser(name)
        p.add_argument("--e3-frozen-dir", type=Path, default=Path("data/frozen/e3_v0"))
        p.add_argument("--run-dir", type=Path, required=True)
        p.add_argument("--split", choices=("dev60", "test600"), required=True)
        p.add_argument("--allow-unseal-test", action="store_true")
        if name == "mneme_and_c3":
            p.add_argument("--model-dir", type=Path, required=True)
            p.add_argument("--adapter-s1-dir", type=Path, required=True)
            p.add_argument("--adapter-s2-dir", type=Path, default=None)
            p.add_argument("--p7-data-root", type=Path, default=Path("data/raw"))
        elif name == "opendecider":
            p.add_argument("--checkpoint", type=str, required=True)
        elif name == "jeff_scheme":
            p.add_argument("--arm", choices=("C2_jeff_qwen", "C2b_jeff_gemma"), required=True)
            p.add_argument("--no-vllm-cot", action="store_true")
        elif name == "judge_and_match":
            p.add_argument("--skip-judge", action="store_true")
            p.add_argument("--exclude-audit-csv", type=Path, default=None)
            p.add_argument("--exclude-c2b-csv", type=Path, default=None)
            p.add_argument("--audit-prefix", type=str, default="audit_60_matcher")
            p.add_argument("--c2b-audit-prefix", type=str, default="audit_c2b_matcher")
            p.add_argument("--audit-seed", type=int, default=20261207)
        elif name == "comprehensiveness":
            p.add_argument("--arm", choices=("C1_opendecider", "C2_jeff_qwen", "C2b_jeff_gemma", "C3_unmeasured"), required=True)
            p.add_argument("--model-dir", type=Path, default=None)
            p.add_argument("--checkpoint", type=str, default=None)

    args = parser.parse_args()
    if args.cmd == "mneme_and_c3":
        run_e6_mneme_and_c3(
            model_dir=args.model_dir,
            adapter_s1_dir=args.adapter_s1_dir,
            adapter_s2_dir=args.adapter_s2_dir,
            e3_frozen_dir=args.e3_frozen_dir,
            p7_data_root=args.p7_data_root,
            run_dir=args.run_dir,
            split=args.split,
            allow_unseal_test=args.allow_unseal_test,
        )
    elif args.cmd == "opendecider":
        run_e6_opendecider(
            checkpoint_path=args.checkpoint,
            e3_frozen_dir=args.e3_frozen_dir,
            run_dir=args.run_dir,
            split=args.split,
            allow_unseal_test=args.allow_unseal_test,
        )
    elif args.cmd == "jeff_scheme":
        run_e6_jeff_scheme(
            arm=args.arm,
            e3_frozen_dir=args.e3_frozen_dir,
            run_dir=args.run_dir,
            split=args.split,
            allow_unseal_test=args.allow_unseal_test,
            use_vllm_cot=not args.no_vllm_cot,
        )
    elif args.cmd == "judge_and_match":
        run_e6_judge_and_match(
            e3_frozen_dir=args.e3_frozen_dir,
            run_dir=args.run_dir,
            split=args.split,
            allow_unseal_test=args.allow_unseal_test,
            skip_judge=args.skip_judge,
            exclude_audit_csv=args.exclude_audit_csv,
            exclude_c2b_csv=args.exclude_c2b_csv,
            audit_prefix=args.audit_prefix,
            c2b_audit_prefix=args.c2b_audit_prefix,
            audit_seed=args.audit_seed,
        )
    elif args.cmd == "comprehensiveness":
        run_e6_comprehensiveness_arm(
            arm=args.arm,
            e3_frozen_dir=args.e3_frozen_dir,
            run_dir=args.run_dir,
            split=args.split,
            allow_unseal_test=args.allow_unseal_test,
            model_dir=args.model_dir,
            checkpoint_path=args.checkpoint,
        )


if __name__ == "__main__":
    main()
