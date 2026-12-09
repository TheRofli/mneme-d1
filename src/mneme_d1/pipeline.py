"""mneme-d1 user-facing pipeline: decide -> measure -> write -> check, in one process.

    from mneme_d1.pipeline import MnemeD1
    m = MnemeD1.load("path/to/elephant-1", "path/to/adapter")
    out = m.explain(state, questions, lang="en")
    print(out["routing"]["text"])
    m.close()

The code path is the one evaluated in Stage E6 (`eval_e6/colab_e6_runners.py::run_e6_mneme_and_c3`):
one `Flide` engine with `batch_invariant=True` serves decisions; the same weights with an unmerged
LoRA adapter write the text. The adapter and the fast-LoRA patch are active only while text is
generated and are switched off again before the next decision.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

from mneme_d1.experiments.serving.schema import sha256_file

ADAPTER_SHA256 = "2dd57bf7e1c421e4f1e9fb4d6ecdd83914d6f69908a4100aede8e37e893b3822"
ELEPHANT_WEIGHTS_SHA256 = "682f02348dfe4617dd21bba2915c12e805de8cf16327a61e895a831ea681d0ba"

# Frozen measurement constants (`data/frozen/e3_v0/frozen_eval_contract.json`, ADR-032/033).
MEASURE_CONSTANTS: dict[str, Any] = {
    "theta_min_logit": 0.23090345917310373,
    "theta_cap_logit": 0.3514776872580585,
    "k_sel": 4.0,
    "k_warn": 2.8,
    "theta_warn_floor": 0.2,
    "warn_cap_ratio": 0.7,
    "warn_on_unopened_groups": True,
    "theta_empty": 0.15,
}


def attribution_config(lang: str = "en", *, force_explain: bool = False) -> Any:
    from mneme_d1.measure.engine import AttributionConfig

    c = MEASURE_CONSTANTS
    return AttributionConfig(
        lang=lang,
        force_explain=force_explain,
        selection_rule="relative_bg_cap",
        theta_min_logit=float(c["theta_min_logit"]),
        relative_bg_multiplier=float(c["k_sel"]),
        theta_cap_logit=float(c["theta_cap_logit"]),
        max_factors=5,
        completeness_version="v3",
        warn_multiplier=float(c["k_warn"]),
        theta_warn_floor=float(c["theta_warn_floor"]),
        warn_cap_ratio=float(c["warn_cap_ratio"]),
        warn_on_unopened_groups=bool(c["warn_on_unopened_groups"]),
        theta_empty=float(c["theta_empty"]),
        auto_debias_multichoice=True,
        check_format_stability=True,
        run_shapley5_on_incomplete=False,
    )


class MnemeD1:
    """One set of `elephant-1` weights for decisions and for writing explanations."""

    def __init__(self) -> None:
        self._server: Any = None
        self._thread: threading.Thread | None = None
        self._compiled_forward: Any = None
        self.base_url: str = ""

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        adapter_dir: str | Path,
        *,
        device: str = "cuda:0",
        port: int = 8021,
        verify_hashes: bool = True,
        compile_generation: bool = True,
        timeout_s: float = 180.0,
    ) -> "MnemeD1":
        import torch
        import uvicorn
        from flide import formats
        from flide.api.serve import default_name
        from flide.api.server import create_app
        from flide.runtime.engine import Engine, model_config, resolve_model
        from flide.runtime.online import Batcher
        from peft import PeftModel

        from mneme_d1.experiments.writer.colab_e4c_train import E4C_EXPECTED_LORA_MODULES
        from mneme_d1.experiments.pilot_single_process.runner_p7 import (
            _load_causal_tokenizer_and_gen_config,
            _pick_free_port,
            _wait_for_inproc_server,
            _warmup_http_endpoint,
            rebind_fused_weights_zerocopy,
            set_peft_adapters_enabled,
        )

        model_dir, adapter_dir = Path(model_dir), Path(adapter_dir)
        if verify_hashes:
            got = sha256_file(adapter_dir / "adapter_model.safetensors")
            if got != ADAPTER_SHA256:
                raise ValueError(f"writing adapter SHA-256 mismatch: {got}")
            got = sha256_file(model_dir / "model.safetensors")
            if got != ELEPHANT_WEIGHTS_SHA256:
                raise ValueError(f"elephant-1 weights SHA-256 mismatch (must be unchanged): {got}")

        self = cls()
        self._torch = torch
        self._timeout_s = float(timeout_s)
        resolved = resolve_model(str(model_dir))
        family = formats.detect(resolved, model_config(resolved), None)
        self._engine = Engine(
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
        self._causal_lm = self._engine.backbone.causal_lm

        actual_port = _pick_free_port(port)
        batcher = Batcher(self._engine, planners=4, window_ms=0.0, gather_ms=None)
        app = create_app(self._engine, model_name=default_name(str(model_dir)), batcher=batcher)
        cfg = uvicorn.Config(app, host="127.0.0.1", port=actual_port, log_level="warning", access_log=False)
        self._server = uvicorn.Server(cfg)
        self._server.install_signal_handlers = lambda: None
        self._thread = threading.Thread(target=self._server.run, name="mneme-d1-decisions", daemon=True)
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{actual_port}"
        _wait_for_inproc_server(self.base_url, timeout_s=120.0)

        class _Log:
            def log(self, msg: str) -> None:  # quiet logger for helper functions
                pass

        self._log = _Log()
        _warmup_http_endpoint(self.base_url, self._log)

        rebind_fused_weights_zerocopy(self._engine.backbone)
        self._tok = _load_causal_tokenizer_and_gen_config(model_dir, self._causal_lm, self._log)
        self._device = next(self._causal_lm.parameters()).device
        self._peft = PeftModel.from_pretrained(
            self._causal_lm, str(adapter_dir), adapter_name="writer", is_trainable=False
        )
        self._peft.set_adapter("writer")
        self._peft.eval()
        self._set_enabled = set_peft_adapters_enabled
        n_off = self._set_enabled(self._peft, False)
        if n_off != E4C_EXPECTED_LORA_MODULES:
            raise RuntimeError(f"expected {E4C_EXPECTED_LORA_MODULES} LoRA modules, got {n_off}")
        self._compile_generation = bool(compile_generation)
        return self

    # -------------------------------------------------------------- decisions
    async def _decide_async(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        from mneme_d1.decision.flide_client import MAX_CONTEXT_TOKENS, FlideClient
        from mneme_d1.measure.engine import AttributionEngine

        cfg = attribution_config()
        async with FlideClient(self.base_url, timeout_s=self._timeout_s, max_context_tokens=MAX_CONTEXT_TOKENS) as c:
            db = AttributionEngine._effective_debias(questions, cfg)
            return await c.evaluate_one(state, questions, debias=db)

    def decide(self, state: dict[str, Any] | str, questions: dict[str, Any]) -> dict[str, Any]:
        """Decision only: probabilities for every option of every question (adapter is off)."""
        return asyncio.run(self._decide_async(state, questions))

    async def _measure_async(self, state: Any, questions: dict[str, Any], lang: str, force: bool) -> dict[str, Any]:
        from mneme_d1.decision.flide_client import MAX_CONTEXT_TOKENS, FlideClient
        from mneme_d1.measure.engine import AttributionEngine

        async with FlideClient(self.base_url, timeout_s=self._timeout_s, max_context_tokens=MAX_CONTEXT_TOKENS) as c:
            cards = await AttributionEngine(c).explain(
                state=state, questions=questions, config=attribution_config(lang, force_explain=force)
            )
        return {qid: card.to_dict() for qid, card in cards.items()}

    # ------------------------------------------------------------ generation
    def _generate(self, messages: list[dict[str, str]]) -> tuple[str, bool, float]:
        from mneme_d1.experiments.writer.runner_e4a import E4A_MAX_NEW_TOKENS, _generate_one
        from mneme_d1.experiments.pilot_single_process.runner_p7 import _render_chat_prompt

        prompt = _render_chat_prompt(self._tok, messages)
        txt, n_tok, gen_ms, _ = _generate_one(
            model=self._peft,
            raw_causal_lm=self._causal_lm,
            tok=self._tok,
            prompt=prompt,
            device=self._device,
            max_new_tokens=E4A_MAX_NEW_TOKENS,
        )
        return txt, bool(n_tok >= E4A_MAX_NEW_TOKENS), float(gen_ms)

    def _write(self, card: dict[str, Any], lang: str) -> dict[str, Any]:
        from mneme_d1.critic.pipeline import run_critic_loop
        from mneme_d1.experiments.writer.kernels import FastUnmergedLoraPatch, try_enable_fla_triton_conv1d
        from mneme_d1.writer.format_v2 import build_writer_card_v2

        writer_card = build_writer_card_v2(card)
        patch = FastUnmergedLoraPatch(self._peft)
        orig_forward = self._causal_lm.model.forward
        patch.apply()
        try:
            try_enable_fla_triton_conv1d(self._causal_lm, logger_fn=self._log.log)
            if self._compile_generation:
                if self._compiled_forward is None:
                    try:
                        self._compiled_forward = self._torch.compile(orig_forward, mode="default", dynamic=True)
                    except Exception:
                        self._compile_generation = False
                if self._compiled_forward is not None:
                    self._causal_lm.model.forward = self._compiled_forward
            self._peft.set_adapter("writer")
            self._set_enabled(self._peft, True)
            dec = run_critic_loop(
                writer_card,
                lang,
                lambda msgs, _attempt: self._generate(msgs),
                measured_card=card,
                semantic_fn=None,
                max_retries=1,
            )
        finally:
            # Always return to the exact decision state before the next decision is computed.
            self._causal_lm.model.forward = orig_forward
            patch.restore()
            self._set_enabled(self._peft, False)
        d = dec.to_dict()
        return {
            "text": d.get("final_rendered_text"),
            "passed_check": bool(d.get("passed_final")),
            "retry_used": bool(d.get("retries_used")),
            "fallback_used": bool(d.get("fallback_used")),
            "writer_card": writer_card,
        }

    # ---------------------------------------------------------------- public
    def explain(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        *,
        lang: str = "en",
        force: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Decide and, for disputed decisions (or all with `force=True`), measure and write an explanation.

        Returns per question: `probs`, `chosen`, `runner_up`, `margin`, `disputed`, and when explained:
        `text`, `factors_for`, `factors_against`, `main_difference`, `coverage_status`,
        `format_unstable`, check flags and timings. Measured factors are sensitivities of the decision
        to removing a fragment of the input, not a description of the model's reasoning.
        """
        t0 = time.perf_counter()
        cards = asyncio.run(self._measure_async(state, questions, lang, force))
        measure_ms = (time.perf_counter() - t0) * 1000.0
        out: dict[str, dict[str, Any]] = {}
        for qid, card in cards.items():
            row: dict[str, Any] = {
                "probs": dict(card["options"]),
                "chosen": card["chosen"],
                "runner_up": card.get("runner_up"),
                "margin": card.get("margin"),
                "disputed": bool(card.get("disputed")),
                "explained": False,
                "text": None,
            }
            if (force or row["disputed"]) and card.get("strategy") not in (None, "skipped"):
                t1 = time.perf_counter()
                w = self._write(card, lang)
                suff = card.get("sufficiency") or {}
                row.update(
                    {
                        "explained": True,
                        "text": w["text"],
                        "factors_for": card.get("for_factors", []),
                        "factors_against": card.get("against_factors", []),
                        "main_difference": card.get("main_difference"),
                        "coverage_status": suff.get("coverage_status"),
                        "format_unstable": bool((card.get("format_stability") or {}).get("format_unstable", False)),
                        "passed_check": w["passed_check"],
                        "retry_used": w["retry_used"],
                        "fallback_used": w["fallback_used"],
                        "measure_ms": measure_ms,
                        "write_ms": (time.perf_counter() - t1) * 1000.0,
                        "card": card,
                    }
                )
            out[qid] = row
        return out

    def close(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
            if self._thread is not None:
                self._thread.join(timeout=30)
            self._server = None


def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="mneme-d1: decide and explain one input")
    ap.add_argument("--model-dir", required=True, help="unchanged baselabs/elephant-1 snapshot")
    ap.add_argument("--adapter-dir", required=True, help="mneme-d1 writing adapter")
    ap.add_argument("--input", required=True, help='JSON file: {"state": ..., "questions": {...}, "lang": "en"}')
    ap.add_argument("--force", action="store_true", help="explain even if the decision is not disputed")
    args = ap.parse_args()
    req = json.loads(Path(args.input).read_text(encoding="utf-8"))
    m = MnemeD1.load(args.model_dir, args.adapter_dir)
    try:
        res = m.explain(req["state"], req["questions"], lang=req.get("lang", "en"), force=args.force)
    finally:
        m.close()
    for qid, r in res.items():
        print(f"== {qid}: {r['chosen']} (disputed={r['disputed']})")
        print(json.dumps(r["probs"], ensure_ascii=False))
        if r["text"]:
            print(r["text"])


if __name__ == "__main__":
    main()
