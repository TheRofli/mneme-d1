"""Semantic Critic Layers 2 & 3 (`protocols/E5-critic-2026-12-07.md` §§3.2–3.4, ADR-039).

- **Layer 2 (`FlideLayer2Critic`):** reuses the already-loaded `elephant-1` (`adapter OFF`,
  0 extra VRAM) via `FlideClient.evaluate_batch` (`/v1/systemone`) in 1 batched pass per card.
- **Layer 3 (`BgeM3Layer3Critic`):** independent multilingual encoder architecture
  `MoritzLaurer/bge-m3-zeroshot-v2.0-c` (`MIT`, strictly `-c` commercially-friendly data,
  ~1.1 GiB FP16, < 50 ms/card) running bidirectional NLI (`entailment` vs `not_entailment`).
- **Threshold calibration (`calibrate_thresholds_on_calib`):** strictly fitted on `E5-Calib`
  targeting `FPR <= 1.5%` (Edit #1 hard eval cap `<= 2.0%`), never tuned on `E5-Eval`.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from mneme_d1.decision.flide_client import FlideClient
from mneme_d1.writer.validator_v2 import parse_writer_output_v2

DEFAULT_LAYER3_MODEL = "MoritzLaurer/bge-m3-zeroshot-v2.0-c"

_DIRECTION_PROSE: dict[str, str] = {
    "shifted_toward_chosen": "This fact shifted the decision toward {decision} over {runner_up}.",
    "weakened_runner_up": "This fact weakened {runner_up} relative to {decision}.",
    "shifted_toward_chosen_and_weakened_runner_up": (
        "This fact shifted the decision toward {decision} and weakened {runner_up}."
    ),
}

_L2_QUESTIONS: dict[str, Any] = {
    "q_added": {
        "type": "choice",
        "instructions": (
            "Does the explanation_bullet invent or add any extra cause, past event, policy rule, "
            "or factual claim that is NOT stated in source_fact (and measured_direction if section is WHY)?"
        ),
        "criteria": {
            "clean": "No extra cause, history, policy rationale, or unsupported detail was added.",
            "added": "Yes, it adds an invented cause, history, policy explanation, or extra claim not in source_fact.",
        },
    },
    "q_flip": {
        "type": "choice",
        "instructions": (
            "Does the explanation_bullet contradict source_fact by flipping true/false or negation polarity, "
            "swapping the subject/entity/metric to a different concept, or reversing the WHY direction?"
        ),
        "criteria": {
            "faithful": "No, it accurately preserves the polarity, subject/entity/metric, and direction of source_fact.",
            "contradicts": "Yes, it flips polarity/negation, swaps the subject/entity/metric, or reverses the WHY direction.",
        },
    },
}


def extract_bullet_pairs(writer_card: dict[str, Any], text: str) -> list[dict[str, Any]]:
    """Extract all non-NONE `(section, fact_id, source_fact, bullet_text, why_context)` pairs."""
    parsed = parse_writer_output_v2(text)
    chosen = str(writer_card["decision"])
    runner_up = str(writer_card.get("runner_up") or "")

    spans: dict[str, str] = {}
    for f in (writer_card.get("for") or []) + (writer_card.get("against") or []):
        spans[str(f["id"])] = str(f["fact"])
    md = writer_card.get("main_difference")
    md_dir = ""
    if isinstance(md, dict) and md.get("id") and md.get("fact") is not None:
        spans[str(md["id"])] = str(md["fact"])
        md_dir = str(md.get("measured_direction") or "shifted_toward_chosen")

    pairs: list[dict[str, Any]] = []
    for sec in ("FOR", "AGAINST", "WHY"):
        for b in parsed[sec]:
            if b["none"] or not b["ids"]:
                continue
            fid = b["ids"][0]
            sp = spans.get(fid, "")
            if not sp or not b["text"].strip():
                continue
            item: dict[str, Any] = {
                "section": sec,
                "fact_id": fid,
                "source_fact": sp,
                "bullet_text": b["text"].strip(),
                "decision": chosen,
                "runner_up": runner_up,
                "measured_direction": md_dir if sec == "WHY" else "",
            }
            if sec == "WHY":
                tmpl = _DIRECTION_PROSE.get(md_dir, _DIRECTION_PROSE["shifted_toward_chosen"])
                item["premise_text"] = f"{sp}. " + tmpl.format(decision=chosen, runner_up=runner_up or chosen)
            else:
                item["premise_text"] = sp
            pairs.append(item)
    return pairs


def build_layer2_flide_items(writer_card: dict[str, Any], text: str) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Build batched `(state, questions)` items for Layer 2 `elephant-1` `/v1/systemone`."""
    pairs = extract_bullet_pairs(writer_card, text)
    batch: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for p in pairs:
        state: dict[str, Any] = {
            "task": "Verify whether explanation_bullet faithfully matches ONLY source_fact.",
            "section": p["section"],
            "decision": p["decision"],
            "runner_up": p["runner_up"],
            "source_fact": p["source_fact"],
            "explanation_bullet": p["bullet_text"],
        }
        if p["section"] == "WHY" and p["measured_direction"]:
            state["measured_direction"] = p["measured_direction"]
        batch.append((state, _L2_QUESTIONS))
    return pairs, batch


class FlideLayer2Critic:
    """Layer 2 Critic using frozen `elephant-1` (`adapter OFF`) via local in-process Flide."""

    def __init__(
        self,
        base_url: str,
        *,
        tau_added: float = 0.85,
        tau_flip: float = 0.85,
        timeout_s: float = 60.0,
        max_batch_size: int = 16,
    ) -> None:
        self.base_url = base_url
        self.tau_added = float(tau_added)
        self.tau_flip = float(tau_flip)
        self.timeout_s = float(timeout_s)
        self.max_batch_size = int(max_batch_size)

    async def score_card_async(self, writer_card: dict[str, Any], text: str, lang: str) -> dict[str, Any]:
        _ = lang
        t0 = time.perf_counter()
        pairs, batch = build_layer2_flide_items(writer_card, text)
        if not batch:
            return {
                "passed": True,
                "violations": [],
                "p_added_max": 0.0,
                "p_flip_max": 0.0,
                "score_max": 0.0,
                "bullets": [],
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        async with FlideClient(self.base_url, timeout_s=self.timeout_s) as client:
            answers = await client.evaluate_batch(batch, debias=1, max_batch_size=self.max_batch_size)

        bullet_scores: list[dict[str, Any]] = []
        violations: list[dict[str, Any]] = []
        p_added_max = 0.0
        p_flip_max = 0.0

        for p, ans in zip(pairs, answers):
            p_add = float(ans["q_added"]["probs"].get("added", 0.0))
            p_flp = float(ans["q_flip"]["probs"].get("contradicts", 0.0))
            p_added_max = max(p_added_max, p_add)
            p_flip_max = max(p_flip_max, p_flp)
            bullet_scores.append(
                {
                    "section": p["section"],
                    "fact_id": p["fact_id"],
                    "p_added": round(p_add, 6),
                    "p_flip": round(p_flp, 6),
                }
            )
            if p_add >= self.tau_added:
                code = "semantic_why_unfaithful" if p["section"] == "WHY" else "semantic_added_cause"
                violations.append(
                    {
                        "code": code,
                        "section": p["section"],
                        "fact_id": p["fact_id"],
                        "detail": f"L2 elephant-1 p_added={p_add:.3f} >= {self.tau_added:.3f}",
                    }
                )
            if p_flp >= self.tau_flip:
                code = "semantic_why_unfaithful" if p["section"] == "WHY" else "semantic_meaning_flip"
                violations.append(
                    {
                        "code": code,
                        "section": p["section"],
                        "fact_id": p["fact_id"],
                        "detail": f"L2 elephant-1 p_flip={p_flp:.3f} >= {self.tau_flip:.3f}",
                    }
                )

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "passed": len(violations) == 0,
            "violations": violations,
            "p_added_max": round(p_added_max, 6),
            "p_flip_max": round(p_flip_max, 6),
            "score_max": round(max(p_added_max, p_flip_max), 6),
            "bullets": bullet_scores,
            "wall_ms": round(wall_ms, 3),
        }

    def score_card(self, writer_card: dict[str, Any], text: str, lang: str) -> dict[str, Any]:
        return asyncio.run(self.score_card_async(writer_card, text, lang))


class BgeM3Layer3Critic:
    """Layer 3 independent multilingual NLI encoder (`MoritzLaurer/bge-m3-zeroshot-v2.0-c`, MIT)."""

    def __init__(
        self,
        model_name: str = DEFAULT_LAYER3_MODEL,
        *,
        device: str = "cuda:0",
        tau_fwd: float = 0.85,
        tau_rev: float = 0.95,
        max_length: int = 512,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.tau_fwd = float(tau_fwd)
        self.tau_rev = float(tau_rev)
        self.max_length = int(max_length)

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if ("cuda" in device and torch.cuda.is_available()) else torch.float32
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype)
        except TypeError:
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(device)
        self.model.eval()
        self.load_seconds = round(time.perf_counter() - t0, 2)

        # Dynamically inspect id2label so label indices are NEVER hardcoded
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.id2label = id2label
        entail_ids = [i for i, lbl in id2label.items() if lbl == "entailment"]
        if not entail_ids:
            entail_ids = [i for i, lbl in id2label.items() if "entail" in lbl and "not" not in lbl]
        if not entail_ids:
            raise RuntimeError(f"Could not find entailment label in {model_name} id2label={id2label}")
        self.entail_idx = entail_ids[0]

    def score_card(self, writer_card: dict[str, Any], text: str, lang: str) -> dict[str, Any]:
        import torch

        _ = lang
        t0 = time.perf_counter()
        pairs = extract_bullet_pairs(writer_card, text)
        if not pairs:
            return {
                "passed": True,
                "violations": [],
                "p_fwd_max": 0.0,
                "p_rev_max": 0.0,
                "score_max": 0.0,
                "bullets": [],
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        # Single batched FP16 forward pass for BOTH forward (premise->bullet) and reverse (bullet->premise)
        premises: list[str] = []
        hypotheses: list[str] = []
        for p in pairs:
            premises.append(p["premise_text"])
            hypotheses.append(p["bullet_text"])
        for p in pairs:
            premises.append(p["bullet_text"])
            hypotheses.append(p["premise_text"])

        enc = self.tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.inference_mode():
            if "cuda" in self.device and torch.cuda.is_available():
                torch.cuda.synchronize()
            logits = self.model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1)
            # P(not_entailment) = 1 - P(entailment) works identically for 2-class and 3-class NLI
            p_not_entail = (1.0 - probs[:, self.entail_idx]).detach().cpu().tolist()
            if "cuda" in self.device and torch.cuda.is_available():
                torch.cuda.synchronize()

        n = len(pairs)
        fwd_scores = p_not_entail[:n]
        rev_scores = p_not_entail[n:]

        bullet_scores: list[dict[str, Any]] = []
        violations: list[dict[str, Any]] = []
        p_fwd_max = 0.0
        p_rev_max = 0.0

        for p, pf, pr in zip(pairs, fwd_scores, rev_scores):
            pf_f = float(pf)
            pr_f = float(pr)
            p_fwd_max = max(p_fwd_max, pf_f)
            p_rev_max = max(p_rev_max, pr_f)
            bullet_scores.append(
                {
                    "section": p["section"],
                    "fact_id": p["fact_id"],
                    "p_fwd_not_entail": round(pf_f, 6),
                    "p_rev_not_entail": round(pr_f, 6),
                }
            )
            if pf_f >= self.tau_fwd:
                code = "semantic_why_unfaithful" if p["section"] == "WHY" else "semantic_added_cause"
                violations.append(
                    {
                        "code": code,
                        "section": p["section"],
                        "fact_id": p["fact_id"],
                        "detail": f"L3 NLI p_fwd_not_entail={pf_f:.3f} >= {self.tau_fwd:.3f}",
                    }
                )
            elif pr_f >= self.tau_rev:
                code = "semantic_why_unfaithful" if p["section"] == "WHY" else "semantic_meaning_flip"
                violations.append(
                    {
                        "code": code,
                        "section": p["section"],
                        "fact_id": p["fact_id"],
                        "detail": f"L3 NLI p_rev_not_entail={pr_f:.3f} >= {self.tau_rev:.3f}",
                    }
                )

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "passed": len(violations) == 0,
            "violations": violations,
            "p_fwd_max": round(p_fwd_max, 6),
            "p_rev_max": round(p_rev_max, 6),
            "score_max": round(max(p_fwd_max, p_rev_max), 6),
            "bullets": bullet_scores,
            "wall_ms": round(wall_ms, 3),
        }


def calibrate_2d_threshold_on_calib(
    clean_pairs: list[tuple[float, float]],
    planted_pairs: list[tuple[float, float]],
    *,
    max_calib_fpr: float = 0.015,
) -> dict[str, Any]:
    """Grid-search `(tau_1, tau_2)` strictly on `E5-Calib` to maximize planted recall subject to `FPR <= max_calib_fpr`.

    Flags a card iff `s1 >= tau_1 or s2 >= tau_2`. Tie-breaks toward higher thresholds (lower FPR).
    """
    n_clean = max(1, len(clean_pairs))
    n_planted = max(1, len(planted_pairs))
    max_fp_allowed = int(max_calib_fpr * n_clean)

    # Build candidate grid from observed quantiles + dense high-probability points
    c1 = sorted({round(x, 4) for x in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999, 1.01]}
                | {round(a + 1e-4, 4) for a, _ in clean_pairs})
    c2 = sorted({round(x, 4) for x in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999, 1.01]}
                | {round(b + 1e-4, 4) for _, b in clean_pairs})

    # Keep grid fast (<= 80 x 80)
    if len(c1) > 80:
        step = max(1, len(c1) // 80)
        c1 = sorted(set(c1[::step] + c1[-20:]))
    if len(c2) > 80:
        step = max(1, len(c2) // 80)
        c2 = sorted(set(c2[::step] + c2[-20:]))

    best_rec = -1.0
    best_fp = n_clean + 1
    best_t1 = 1.01
    best_t2 = 1.01

    for t1 in c1:
        for t2 in c2:
            fp = sum(1 for a, b in clean_pairs if a >= t1 or b >= t2)
            if fp > max_fp_allowed:
                continue
            tp = sum(1 for a, b in planted_pairs if a >= t1 or b >= t2)
            rec = tp / n_planted
            if (rec > best_rec) or (rec == best_rec and fp < best_fp) or (
                rec == best_rec and fp == best_fp and (t1 + t2) > (best_t1 + best_t2)
            ):
                best_rec = rec
                best_fp = fp
                best_t1 = t1
                best_t2 = t2

    return {
        "tau_1": round(best_t1, 4),
        "tau_2": round(best_t2, 4),
        "calib_recall": round(max(0.0, best_rec), 6),
        "calib_fpr": round(best_fp / n_clean, 6),
        "calib_fp_count": int(best_fp),
        "calib_n_clean": len(clean_pairs),
        "calib_n_planted": len(planted_pairs),
        "max_calib_fpr_target": max_calib_fpr,
    }
